"""Order parameter <t>(T) and its PCA trajectory visualization.

Aligned with units.py::Embedsusceptibility.calculate_orderparameter +
plot_order_parameter_trajectory, decoupled from global CONFIG.
"""
from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def compute_order_parameter(texts, tokenizer, embedding_weight,
                            max_tokens, normalize=True):
    """d-dim <t> over a list of texts."""
    if not texts:
        raise ValueError("empty text list")
    acc = np.zeros(embedding_weight.shape[1], dtype=np.float64)
    for text in texts:
        ids = tokenizer(text, return_tensors="pt", truncation=True,
                        max_length=max_tokens)["input_ids"][0]
        emb = embedding_weight[ids].to(torch.float32)
        if normalize:
            emb = F.normalize(emb, p=2, dim=1)
        acc += emb.mean(dim=0).cpu().numpy()
    return acc / len(texts)


def compute_order_parameters_by_temperature(temperature_results, tokenizer,
                                            embedding_weight, max_tokens,
                                            normalize=True, workers=1):
    """Return {T: <t>(T)}."""
    if workers <= 1:
        return {
            it["temperature"]: compute_order_parameter(
                it["texts"], tokenizer, embedding_weight, max_tokens, normalize)
            for it in temperature_results
        }
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {
            ex.submit(compute_order_parameter, it["texts"], tokenizer,
                      embedding_weight, max_tokens, normalize): it["temperature"]
            for it in temperature_results
        }
        return {T: f.result() for f, T in futs.items()}


def plot_order_parameter_trajectory(order_parameters, output_dir, *,
                                    standardize=True, n_components=3,
                                    mark_endpoints=True,
                                    prefix="order_parameter", dpi=300):
    """Writes <prefix>_pca.pdf, <prefix>_magnitude.pdf, <prefix>.json."""
    temps = np.array(sorted(order_parameters))
    vectors = np.stack([order_parameters[t] for t in temps])
    X = StandardScaler().fit_transform(vectors) if standardize else vectors
    pca = PCA(n_components=min(n_components, X.shape[1]))
    Z = pca.fit_transform(X)
    os.makedirs(output_dir, exist_ok=True)

    # Figure 1: PC1-PC2 trajectory
    fig1, ax1 = plt.subplots(figsize=(7, 6))
    sc = ax1.scatter(Z[:, 0], Z[:, 1], c=temps, cmap="coolwarm",
                     s=80, alpha=0.85, edgecolor="k")
    ax1.plot(Z[:, 0], Z[:, 1], "k-", alpha=0.4)
    if mark_endpoints:
        ax1.scatter(Z[0, 0], Z[0, 1], s=150, facecolors="none",
                    edgecolors="green", linewidth=3, label=f"T={temps[0]:.2f}")
        ax1.scatter(Z[-1, 0], Z[-1, 1], s=150, facecolors="none",
                    edgecolors="red", linewidth=3, label=f"T={temps[-1]:.2f}")
        ax1.legend()
    ax1.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})")
    ax1.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
    ax1.grid(True, alpha=0.3)
    fig1.colorbar(sc, ax=ax1, label="Temperature")
    fig1.tight_layout()
    p1 = os.path.join(output_dir, f"{prefix}_pca.pdf")
    fig1.savefig(p1, bbox_inches="tight", dpi=dpi)
    plt.close(fig1)

    # Figure 2: |<t>| + PC1-3 vs T
    fig2, ax2 = plt.subplots(figsize=(9, 6))
    ax3 = ax2.twinx()
    mags = np.linalg.norm(vectors, axis=1)
    line1, = ax2.plot(temps, mags, "b-o", lw=2, ms=6, mfc="white", mew=2,
                      label="|<t>|")
    ax2.set_xlabel("Temperature")
    ax2.set_ylabel("|<t>|", color="b")
    ax2.tick_params(axis="y", labelcolor="b")
    ax2.grid(True, alpha=0.3)
    pc_lines = []
    for i in range(min(3, Z.shape[1])):
        ln, = ax3.plot(temps, Z[:, i], "o-", lw=2, ms=4,
                       label=f"PC{i+1} ({pca.explained_variance_ratio_[i]:.1%})")
        pc_lines.append(ln)
    ax3.set_ylabel("Principal component value")
    ax3.legend([line1] + pc_lines,
               ["|<t>|"] + [f"PC{i+1}" for i in range(len(pc_lines))],
               loc="upper right")
    fig2.tight_layout()
    p2 = os.path.join(output_dir, f"{prefix}_magnitude.pdf")
    fig2.savefig(p2, bbox_inches="tight", dpi=dpi)
    plt.close(fig2)

    out_json = os.path.join(output_dir, f"{prefix}.json")
    with open(out_json, "w") as f:
        json.dump({
            "temperatures": temps.tolist(),
            "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
            "components": pca.components_.tolist(),
            "projections": Z.tolist(),
            "magnitudes": mags.tolist(),
        }, f, indent=2)

    return {"figure_trajectory": p1, "figure_spectrum": p2, "json": out_json}
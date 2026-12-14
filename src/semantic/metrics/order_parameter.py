"""Order parameter Magnetization \(|M|\)(T) and its PCA trajectory visualization."""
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
    """Writes <prefix>_pca.pdf, <prefix>_magnitude.pdf, <prefix>.json.
    Automatically detects Tc via max gradient of Magnetization \(|M|\).
    """
    temps = np.array(sorted(order_parameters))
    vectors = np.stack([order_parameters[t] for t in temps])
    
    # 1. 计算模长
    mags = np.linalg.norm(vectors, axis=1)

    # 2. 自动检测相变温度 Tc (寻找 Magnetization \(|M|\)变化率最大的点)
    # np.gradient 计算相邻点之间的导数
    gradients = np.abs(np.gradient(mags, temps))
    idx_tc = np.argmax(gradients)
    Tc = temps[idx_tc]

    X = StandardScaler().fit_transform(vectors) if standardize else vectors
    pca = PCA(n_components=min(n_components, X.shape[1]))
    Z = pca.fit_transform(X)
    os.makedirs(output_dir, exist_ok=True)

    # ================= 图 1: PCA 轨迹散点图 =================
    fig1, ax1 = plt.subplots(figsize=(7, 6))
    sc = ax1.scatter(Z[:, 0], Z[:, 1], c=temps, cmap="coolwarm",
                     s=80, alpha=0.85, edgecolor="k")
    ax1.plot(Z[:, 0], Z[:, 1], "k-", alpha=0.4)

    if mark_endpoints:
        ax1.scatter(Z[0, 0], Z[0, 1], s=150, facecolors="none",
                    edgecolors="green", linewidth=2, label=f"Start T={temps[0]:.2f}")
        ax1.scatter(Z[-1, 0], Z[-1, 1], s=150, facecolors="none",
                    edgecolors="red", linewidth=2, label=f"End T={temps[-1]:.2f}")

    # 高亮标注相变点 Tc
    ax1.scatter(Z[idx_tc, 0], Z[idx_tc, 1], s=250, marker='*', color='gold',
                edgecolors='black', linewidth=1.5, zorder=5,
                label=f'Phase Transition\n$T_c \\approx {Tc:.2f}$')
    ax1.annotate(f'$T_c \\approx {Tc:.2f}$', 
                 xy=(Z[idx_tc, 0], Z[idx_tc, 1]), xytext=(10, 15),
                 textcoords='offset points', fontsize=12, fontweight='bold',
                 bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="black", alpha=0.8),
                 arrowprops=dict(arrowstyle="->", connectionstyle="arc3"))

    ax1.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})")
    ax1.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
    ax1.grid(True, alpha=0.3)
    fig1.colorbar(sc, ax=ax1, label="Temperature")
    ax1.legend(loc="best")
    fig1.tight_layout()
    p1 = os.path.join(output_dir, f"{prefix}_pca.pdf")
    fig1.savefig(p1, bbox_inches="tight", dpi=dpi)
    plt.close(fig1)

    # ================= 图 2: 模长 + PC 随温度变化 =================
    fig2, ax2 = plt.subplots(figsize=(9, 6))
    ax3 = ax2.twinx()
    
    line1, = ax2.plot(temps, mags, "b-o", lw=2, ms=6, mfc="white", mew=2,
                      label="Magnetization \(|M|\)")
    ax2.set_xlabel("Temperature")
    ax2.set_ylabel("Magnetization \(|M|\)", color="b")
    ax2.tick_params(axis="y", labelcolor="b")
    ax2.grid(True, alpha=0.3)
    
    # 添加相变点垂直虚线
    ax2.axvline(Tc, color='red', linestyle='--', alpha=0.8, lw=2,
                label=f'$T_c \\approx {Tc:.2f}$')

    pc_lines = []
    for i in range(min(3, Z.shape[1])):
        ln, = ax3.plot(temps, Z[:, i], "o-", lw=2, ms=4,
                       label=f"PC{i+1} ({pca.explained_variance_ratio_[i]:.1%})")
        pc_lines.append(ln)
    ax3.set_ylabel("Principal component value")
    
    # 合并图例
    handles = [line1, ax2.lines[1]] + pc_lines
    labels = ["Magnetization \(|M|\)", f"Phase Trans. ($T_c \\approx {Tc:.2f}$)"] + [f"PC{i+1}" for i in range(len(pc_lines))]
    ax3.legend(handles, labels, loc="upper right")
    
    fig2.tight_layout()
    p2 = os.path.join(output_dir, f"{prefix}_magnitude.pdf")
    fig2.savefig(p2, bbox_inches="tight", dpi=dpi)
    plt.close(fig2)

    # 保存 JSON
    out_json = os.path.join(output_dir, f"{prefix}.json")
    with open(out_json, "w") as f:
        json.dump({
            "temperatures": temps.tolist(),
            "phase_transition_Tc": float(Tc),
            "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
            "components": pca.components_.tolist(),
            "projections": Z.tolist(),
            "magnitudes": mags.tolist(),
        }, f, indent=2)

    print(f"-> Detected phase transition at Tc = {Tc:.4f}")
    return {"figure_trajectory": p1, "figure_spectrum": p2, "json": out_json}
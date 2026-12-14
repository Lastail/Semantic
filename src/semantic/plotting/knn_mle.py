"""kNN-MLE d_hat(k) 诊断子图, 模板 v2 样式."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def plot_knn_mle_fit_subplots(fits, outdir, model_label="model", size_label="L",
                              filename="knn_mle_fits.pdf"):
    if not fits:
        return None
    def _sort_key(x):
        try:
            return int(x)
        except (TypeError, ValueError):
            return 0
    sizes = sorted(fits.keys(), key=_sort_key)
    ncols = min(len(sizes), 3)
    nrows = int(np.ceil(len(sizes) / ncols))
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(5.2 * ncols, 4.4 * nrows), squeeze=False)
    for pos, L in enumerate(sizes):
        ax = axes[pos // ncols][pos % ncols]
        entries = sorted(fits[L], key=lambda z: z[0])
        for n, (T, d_final, ks, d_by_k) in enumerate(entries):
            ks = np.asarray(ks, dtype=float)
            d_by_k = np.asarray(d_by_k, dtype=float)
            if len(ks) != len(d_by_k) or len(ks) == 0:
                continue
            color = CMAP_CUSTOM(n / max(len(entries) - 1, 1))
            ax.plot(ks, d_by_k, marker=".", ms=4, lw=1.6, color=color,
                    label=f"T={T:g}")
            ax.axhline(d_final, color=color, ls=":", lw=1.2, alpha=0.7)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("k (neighbors)")
        ax.set_ylabel(r"$\hat d(k)$")
        ax.text(0.03, 0.92, f"({chr(97 + pos)}) {size_label}={L}",
                transform=ax.transAxes, fontweight="bold", fontsize=14)
        ax.legend(loc="upper left", frameon=False)
    for rest in range(len(sizes), nrows * ncols):
        axes[rest // ncols][rest % ncols].axis("off")
    fig.text(0.99, 0.99, model_label, ha="right", va="top",
             fontsize=12, alpha=0.6)
    fig.tight_layout()
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    out = outdir / filename
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)
    return out


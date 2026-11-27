"""kNN-MLE 诊断图：每个 size(L) 一个子图，画各温度的 d_hat(k) 曲线。

与 2NN 的 QQ 图（plot_fit_subplots_from_fitdata）不同，kNN-MLE 的"拟合
数据"是估计量随 k 的曲线：健康的数据应当在某个 k 区间出现平台，平台值
即可信的内蕴维度；小 k 端被噪声抬高、大 k 端因密度变化/曲率偏移都是
正常现象，判读以平台为准。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def plot_knn_mle_fit_subplots(fits, outdir, model_label="model",
                              size_label="L", filename="knn_mle_fits.pdf"):
    """画各温度的 d_hat(k) 诊断曲线。

    参数
    ----
    fits : {L: [(T, d_final, ks, d_by_k), ...]}
        与 pipeline 的 two_nn fits 同构，但后两元素是 (ks, d_by_k) 曲线。
    outdir : 输出目录（自动创建）。
    filename : 输出 PDF 文件名。

    返回输出文件路径（无数据时返回 None）。
    """
    if not fits:
        return None

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def _sort_key(x):
        try:
            return int(x)
        except (TypeError, ValueError):
            return 0

    sizes = sorted(fits.keys(), key=_sort_key)
    ncols = min(len(sizes), 3)
    nrows = int(np.ceil(len(sizes) / ncols))
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(5 * ncols, 4 * nrows), squeeze=False)
    cmap = plt.get_cmap("viridis")

    for pos, L in enumerate(sizes):
        ax = axes[pos // ncols][pos % ncols]
        entries = sorted(fits[L], key=lambda z: z[0])
        for n, (T, d_final, ks, d_by_k) in enumerate(entries):
            ks = np.asarray(ks, dtype=float)
            d_by_k = np.asarray(d_by_k, dtype=float)
            if len(ks) != len(d_by_k) or len(ks) == 0:
                continue
            color = cmap(n / max(len(entries) - 1, 1))
            ax.plot(ks, d_by_k, marker=".", ms=3, lw=1.0,
                    color=color, label=f"T={T:g}")
            ax.axhline(d_final, color=color, ls=":", lw=0.8, alpha=0.7)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("k (neighbors)")
        ax.set_ylabel(r"$\hat d(k)$")
        ax.set_title(f"{model_label}  {size_label}={L}")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=6)

    for rest in range(len(sizes), nrows * ncols):
        axes[rest // ncols][rest % ncols].axis("off")

    fig.tight_layout()
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    out = outdir / filename
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out

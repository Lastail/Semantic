from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

# 与 fss_analysis.py 保持一致
CMAP_CUSTOM = LinearSegmentedColormap.from_list(
    "custom_red", ["#4A90E2", "#00BFFF", "#FFA500", "#FF0000"]
)


def get_colors(keys):
    """按顺序把 keys 映射到 CMAP_CUSTOM 上。"""
    keys = list(keys)
    n = max(len(keys) - 1, 1)
    return {k: CMAP_CUSTOM(i / n) for i, k in enumerate(keys)}

def plot_id_vs_temperature(outcomes, path, size_label="L"):
    colors = get_colors(outcomes.keys())
    # 兼容 get_colors 返回 list 的情况
    size_order = sorted(outcomes)
    if not isinstance(colors, dict):
        colors = {s: c for s, c in zip(size_order, colors)}

    fig, ax = plt.subplots(figsize=(7.5, 5.4))
    vals = []

    for size in size_order:
        d = outcomes[size]
        yerr = d.get("stds")  # 缺失时为 None，errorbar 允许
        ax.errorbar(
            d["temps"], d["ids"], yerr=yerr,
            marker="o", ms=6, lw=2.2, color=colors[size],
            capsize=3, elinewidth=1.6, label=f"{size}",
        )
        vals.extend(np.asarray(d["ids"]).ravel().tolist())

    # 只有全部为正且跨度 > 30 才使用 log 轴
    if vals:
        vmin, vmax = min(vals), max(vals)
        if vmin > 0 and vmax / vmin > 30:
            ax.set_yscale("log", nonpositive="clip")

    ax.set_xlabel("Temperature")
    ax.set_ylabel("Intrinsic Dimension")
    ax.legend(frameon=False, loc="upper left", title=size_label)
    fig.tight_layout()

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_local_pca(outcomes, lpca_data, path, L):
    """双估计器对比: 灰色虚线 TWO-NN vs 鲜艳实线 Local PCA."""
    fig, ax = plt.subplots(figsize=(7.5, 5.4))
    if L in outcomes:
        d = outcomes[L]
        ax.plot(d["temps"], d["ids"], "s--", color="0.55", lw=2.0, ms=6,
                alpha=0.85, label="Global TWO-NN")
        ax.errorbar(lpca_data["temps"], lpca_data["means"],
                    yerr=lpca_data["stds"], fmt="o-", ms=6, lw=2.2,
                    color=CMAP_CUSTOM(0.85), capsize=3, elinewidth=1.6,
                    label="Local PCA")
        ax.set_xlabel("Temperature")
        ax.set_ylabel("Intrinsic Dimension")
        ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)


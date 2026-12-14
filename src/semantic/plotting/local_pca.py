"""Local PCA vs Temperature, 模板 v2 样式."""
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


def plot_local_pca_vs_temp(outcomes, path):
    Ls = sorted(outcomes)
    colors = get_colors(Ls)
    fig, ax = plt.subplots(figsize=(7.5, 5.4))
    vals = []
    for L in Ls:
        d = outcomes[L]
        ax.errorbar(d["temps"], d["means"], yerr=d["stds"], marker='o', ms=6,
                    lw=2.2, color=colors[L], capsize=3, elinewidth=1.6,
                    label=f"{L}")
        vals += list(d["means"])
    if vals and max(vals) / max(min(vals), 1e-300) > 30:
        ax.set_yscale("log")
    ax.set_xlabel("Temperature")
    ax.set_ylabel("Intrinsic Dimension (Local PCA)")
    ax.legend(frameon=False, loc="upper left", title="L")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)


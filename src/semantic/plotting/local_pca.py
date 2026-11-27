import matplotlib.pyplot as plt
from pathlib import Path

def plot_local_pca_vs_temp(outcomes, path):
    fig, ax = plt.subplots(figsize=(10, 6))
    for L in sorted(outcomes):
        d = outcomes[L]
        ax.errorbar(d["temps"], d["means"], yerr=d["stds"], fmt='o-', capsize=4, label=f"Local PCA L={L}")
    ax.set_xlabel("Temperature")
    ax.set_ylabel("Intrinsic Dimension (Local PCA)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
from pathlib import Path
import matplotlib.pyplot as plt

def plot_id_vs_temperature(outcomes,path,size_label="L"):
    fig,ax=plt.subplots(figsize=(10,6))
    for size in sorted(outcomes):
        d=outcomes[size]; ax.errorbar(d["temps"],d["ids"],yerr=d["stds"],marker="o",capsize=3,label=f"{size_label}={size}")
    ax.set_xlabel("Temperature"); ax.set_ylabel("Intrinsic Dimension"); ax.grid(alpha=.3); ax.legend(); fig.tight_layout()
    Path(path).parent.mkdir(parents=True,exist_ok=True); fig.savefig(path,bbox_inches="tight"); plt.close(fig)

def plot_local_pca(outcomes, lpca_data, path, L):
    """
    outcomes: 原来的 TWO-NN dict
    lpca_data: 刚刚存的 local_pca_L{L}.json 数据
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    
    # 画 TWO-NN 的曲线作为对比
    if L in outcomes:
        d = outcomes[L]
        ax.plot(d["temps"], d["ids"], 's--', color='gray', alpha=0.6, label="Global TWO-NN")
    
    # 画 Local PCA 的曲线 (带方差误差棒)
    ax.errorbar(lpca_data["temps"], lpca_data["means"], yerr=lpca_data["stds"],
                fmt='o-', color='red', capsize=4, label="Local PCA (mean ± std)")
    
    ax.set_xlabel("Temperature")
    ax.set_ylabel("Intrinsic Dimension")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
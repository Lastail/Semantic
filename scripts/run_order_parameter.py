#!/usr/bin/env python3
"""Compute order parameter <t>(T), PCA trajectory, and Binder Cumulant."""
import argparse
import json
import sys
import math
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from safetensors import safe_open
from transformers import AutoTokenizer

# ================= 解决字体渲染的终极补丁 =================
matplotlib.rcParams['mathtext.fontset'] = 'cm'
matplotlib.rcParams['font.family'] = 'serif'
matplotlib.rcParams['axes.unicode_minus'] = False
# =========================================================

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from semantic.config import load_config
from semantic.metrics.order_parameter import (
    compute_order_parameters_by_temperature,
    plot_order_parameter_trajectory,
)

try:
    import scienceplots
    plt.style.use(['science', 'no-latex'])
except ImportError:
    pass

matplotlib.rcParams['mathtext.fontset'] = 'cm'
matplotlib.rcParams['font.family'] = 'serif'
matplotlib.rcParams['axes.unicode_minus'] = False

def resolve(p):
    p = Path(p).expanduser()
    return p if p.is_absolute() else ROOT / p

def _load_config_compat(*paths):
    paths = [str(Path(p)) for p in paths]
    try:
        return load_config(*paths)
    except TypeError:
        return load_config(paths)

def _dig(cfg, dotted):
    cur = cfg
    for part in dotted.split('.'):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return None
    return cur

def _first(cfg, candidates, label):
    for key in candidates:
        v = _dig(cfg, key)
        if v:
            return v
    raise KeyError(
        f"cannot find {label} in config. tried: {candidates}\n"
        f"top-level config keys = {list(cfg)}"
    )

def embedding_weights(model_dir):
    candidates = (
        'model.embed_tokens.weight',
        'model.model.embed_tokens.weight',
        'embed_tokens.weight',
    )
    index = model_dir / 'model.safetensors.index.json'
    found = None
    if index.exists():
        mapping = json.loads(index.read_text())['weight_map']
        for name in candidates:
            if name in mapping:
                found = (model_dir / mapping[name], name)
                break
    else:
        for shard in sorted(model_dir.glob('*.safetensors')):
            with safe_open(str(shard), framework='pt', device='cpu') as f:
                for name in candidates:
                    if name in f.keys():
                        found = (shard, name)
                        break
            if found:
                break
    if found is None:
        raise RuntimeError('cannot find Qwen input embedding tensor in safetensors')
    with safe_open(str(found[0]), framework='pt', device='cpu') as f:
        return f.get_tensor(found[1])


def plot_pc1_pdfs(pc1_data, out_dir):
    """绘制不同温度下 PC1 的概率密度分布 (直方图)"""
    if not pc1_data:
        return
        
    temps = sorted(pc1_data.keys())
    n_temps = len(temps)
    if n_temps == 0:
        return

    # 动态计算子图网格 (4列)
    ncols = 4
    nrows = math.ceil(n_temps / ncols)
    
    fig, axes = plt.subplots(nrows, ncols, figsize=(3 * ncols, 2.5 * nrows), squeeze=False)
    
    # 获取全局的最大最小范围，以便统一坐标轴
    all_vals = np.concatenate([pc1_data[t] for t in temps])
    xmin, xmax = np.percentile(all_vals, 0.5), np.percentile(all_vals, 99.5)

    for i, T in enumerate(temps):
        row, col = i // ncols, i % ncols
        ax = axes[row][col]
        s = pc1_data[T]
        
        # 绘制概率密度直方图 (density=True 转为概率密度)
        ax.hist(s, bins=50, density=True, color='#4A90E2', alpha=0.7, edgecolor='white', linewidth=0.5)
        
        # 画一条 x=0 的参考线 (全局均值位置)
        ax.axvline(0, color='red', linestyle='--', linewidth=1)
        
        ax.set_title(f"T = {T:g}", fontsize=10)
        ax.set_xlim(xmin, xmax)
        ax.tick_params(labelsize=8)
        
        # 隐藏 y 轴刻度，节省空间
        ax.set_yticks([])
        
        # 只在第一列显示 y 轴标签
        if col == 0:
            ax.set_ylabel("PDF", fontsize=9)

    # 如果网格有剩余，隐藏多余的子图
    for j in range(n_temps, nrows * ncols):
        row, col = j // ncols, j % ncols
        axes[row][col].axis('off')

    fig.tight_layout()
    out_file = Path(out_dir) / "pc1_distribution_evolution.pdf"
    fig.savefig(out_file, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved PC1 PDF evolution to {out_file}")


def compute_and_plot_binder(cfg, results, tokenizer, W, out_dir, device):
    """使用全局 PCA 的第一主成分 (1D) 计算经典标量 Binder Cumulant"""
    phys = cfg.get('physics', {})
    sizes = sorted(set(map(int, phys.get('sizes', [500]))))
    if not sizes:
        print("[Binder] Warning: No sizes found in physics config. Skipping.")
        return
        
    batch_size = int(phys.get('batch_size', 32))
    common_ensemble = bool(phys.get('common_ensemble', True))
    max_size = max(sizes)
    
    groups = {}
    for group in results:
        groups.setdefault(float(group['temperature']), []).extend(group['texts'])

    # ================= 步骤 1: 全局 PCA 提取第一主成分 =================
    print("\n[Binder] Step 1: Extracting global PC1 axis...")
    all_M = []
    for T, texts in sorted(groups.items()):
        ids = tokenizer(texts, add_special_tokens=True, truncation=False, padding=False)['input_ids']
        if common_ensemble:
            ids = [x for x in ids if len(x) >= max_size]
        eligible = [x[:max_size] for x in ids]
        if len(eligible) < 2: continue

        m_vectors = []
        for start in range(0, len(eligible), batch_size):
            block = torch.tensor(eligible[start:start + batch_size], device=device)
            with torch.inference_mode():
                m = torch.nn.functional.embedding(block, W).float().mean(dim=1)
            m_vectors.append(m.cpu().numpy().astype(np.float64))
        
        M = np.concatenate(m_vectors, axis=0)
        all_M.append(M)
        
    if not all_M:
        print("[Binder] Error: Not enough data.")
        return

    all_M = np.concatenate(all_M, axis=0) # [N_total, K]
    global_mean = np.mean(all_M, axis=0)  # 全局均值
    
    # 对全局数据做 PCA，只取第一主成分
    all_M_centered = all_M - global_mean
    U, S, Vt = np.linalg.svd(all_M_centered, full_matrices=False)
    V_1d = Vt[0, :]  # 第一主成分方向 [K]
    
    print(f"[Binder] Extracted 1D (PC1) subspace. Top variance ratio: {S[0]/np.sum(S):.3f}")

    # ================= 步骤 2: 逐温度投影与计算 =================
    print(f"[Binder] Step 2: Computing 1D Binder (sizes={sizes})...")
    binder_results = {L: {} for L in sizes}
    pc1_distributions = {} # 用于存储 PDF 绘图数据
    
    for T, texts in sorted(groups.items()):
        ids = tokenizer(texts, add_special_tokens=True, truncation=False, padding=False)['input_ids']
        if common_ensemble:
            ids = [x for x in ids if len(x) >= max_size]
            
        for L in sizes:
            eligible = [x[:L] for x in ids if len(x) >= L]
            if len(eligible) < 2:
                continue
                
            m_vectors = []
            for start in range(0, len(eligible), batch_size):
                block = torch.tensor(eligible[start:start + batch_size], device=device)
                with torch.inference_mode():
                    m = torch.nn.functional.embedding(block, W).float().mean(dim=1)
                m_vectors.append(m.cpu().numpy().astype(np.float64))
                
            M = np.concatenate(m_vectors, axis=0) # shape: [N, K]
            
            # 减去全局均值 -> 投影到 PC1 (得到 1D 坐标)
            M_centered = M - global_mean
            s = M_centered @ V_1d  # shape: [N]
            
            # 保存最大长度时的坐标，用于绘制分布图
            if L == max_size:
                pc1_distributions[T] = s
            
            s2_mean = np.mean(s**2)
            s4_mean = np.mean(s**4)
            
            if s2_mean == 0:
                U_val = 2/3  # 低温极限
            else:
                # 【1D 标量公式】U = 1 - (1 / 3) * <s^4>/<s^2>^2
                ratio = s4_mean / (s2_mean**2)
                U_val = 1.0 - (1.0 / 3.0) * ratio
                
            binder_results[L][T] = U_val
            if L == max_size: 
                print(f'[Binder] T={T:g} L={L} N={len(M)} U={U_val:.6f}', flush=True)
            
    # ================= 步骤 3: 绘图 =================
    print("[Binder] Step 3: Plotting Binder Cumulant and PC1 PDFs...")
    
    # 3.1 绘制 Binder 图
    fig, ax = plt.subplots(figsize=(6, 4))
    from matplotlib.colors import LinearSegmentedColormap
    colors_list = ["#4A90E2", "#00BFFF", "#FFA500", "#FF0000"]
    cmap = LinearSegmentedColormap.from_list("custom_red", colors_list)
    
    n_lengths = len(sizes)
    color_values = np.linspace(0, 1, n_lengths) if n_lengths > 1 else [1.0]
    colors = [cmap(val) for val in color_values]

    for idx, L in enumerate(sizes):
        if not binder_results[L]: continue
        temps = sorted(binder_results[L].keys())
        U_vals = [binder_results[L][t] for t in temps]
        
        ax.plot(temps, U_vals, "o-", label=f"{L}", color=colors[idx], 
                markersize=3, linewidth=1, zorder=2)

    # 自动寻找相邻曲线的交点 Tc
    crossings = []
    for i in range(len(sizes) - 1):
        L1, L2 = sizes[i], sizes[i+1]
        if not binder_results[L1] or not binder_results[L2]: continue
        temps = sorted(set(binder_results[L1].keys()) & set(binder_results[L2].keys()))
        for t1, t2 in zip(temps[:-1], temps[1:]):
            u1_1, u1_2 = binder_results[L1][t1], binder_results[L1][t2]
            u2_1, u2_2 = binder_results[L2][t1], binder_results[L2][t2]
            diff1 = u1_1 - u2_1
            diff2 = u1_2 - u2_2
            if diff1 * diff2 <= 0:  # 符号反转，说明有交点
                t_cross = t1 + (t2 - t1) * (0 - diff1) / (diff2 - diff1)
                crossings.append(t_cross)
                
    if crossings:
        Tc = np.mean(crossings)
        print(f"\n[Binder] Estimated Tc from crossings: {Tc:.4f}")
        ax.axvline(Tc, color='red', linestyle='--', linewidth=1, 
                   label=f'$T_c \\approx {Tc:.2f}$')

    plot_fr = cfg.get('experiment', {}).get('plot_range')
    if plot_fr is not None:
        ax.set_xlim(plot_fr[0], plot_fr[1])

    ax.set_xlabel(r"$T$")
    ax.set_ylabel(r"Binder Cumulant \(U_1\)")
    ax.legend(frameon=False, fontsize=8, loc='upper right', title='L', title_fontsize=8)
    
    out_file = Path(out_dir) / "binder_cumulant.pdf"
    fig.savefig(out_file, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved Binder Cumulant to {out_file}")
    
    # 3.2 绘制 PC1 概率密度演化图
    plot_pc1_pdfs(pc1_distributions, out_dir)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--model-config', required=True)
    p.add_argument('--config', required=True)
    p.add_argument('--input', default=None, help='generation JSON path (overrides config)')
    p.add_argument('--model-path', default=None, help='HF model dir (overrides config)')
    p.add_argument('--out-dir', default=None)
    return p.parse_args()


def main(args):
    cfg = _load_config_compat(
        ROOT / 'configs/default.yaml',
        resolve(args.model_config),
        resolve(args.config),
    )

    if args.input:
        input_path = resolve(args.input)
    else:
        input_path = resolve(_first(cfg, [
            'experiment.input', 'experiment.input_path', 'data.input', 'data.input_path', 'data.path', 'input', 'input_path', 'inputs',
        ], 'input path'))

    if args.model_path:
        model_dir = resolve(args.model_path)
    else:
        model_dir = resolve(_first(cfg, [
            'model.path', 'model.dir', 'model.model_path', 'model.name',
        ], 'model path'))

    if args.out_dir:
        out_dir = resolve(args.out_dir)
    else:
        out_dir = resolve(_first(cfg, [
            'output.dir', 'output.out_dir', 'output.path', 'results.dir',
        ], 'output dir'))

    print(f'[run_order_parameter] input     = {input_path}')
    print(f'[run_order_parameter] model_dir = {model_dir}')
    print(f'[run_order_parameter] out_dir   = {out_dir}')

    op = cfg.get('order_parameter', {'max_tokens': 500, 'normalize': True, 'workers': 8})
    pca = cfg.get('pca', {'standardize': True, 'n_components': 3, 'mark_endpoints': True})
    prefix = _dig(cfg, 'output.prefix') or 'order_parameter'

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    device = _dig(cfg, 'device.device') or 'cpu'
    W = embedding_weights(model_dir).to(device=device, dtype=torch.float32)

    with open(input_path) as f:
        results = json.load(f)

    # 1. 计算并绘制序参量 (Order Parameter) PCA 轨迹
    print("\n[Order Parameter] Starting computation...")
    order = compute_order_parameters_by_temperature(
        results, tokenizer, W,
        max_tokens=op['max_tokens'],
        normalize=op['normalize'],
        workers=op['workers'],
    )
    info = plot_order_parameter_trajectory(
        order, str(out_dir),
        standardize=pca['standardize'],
        n_components=pca['n_components'],
        mark_endpoints=pca['mark_endpoints'],
        prefix=prefix,
    )

    print('[run_order_parameter] wrote:')
    for k, v in info.items():
        print(f'  {k}: {v}')

    # 2. 计算并绘制 Binder Cumulant
    compute_and_plot_binder(cfg, results, tokenizer, W, out_dir, device)
    
    print("\nAll tasks finished successfully!")


if __name__ == '__main__':
    main(parse_args())
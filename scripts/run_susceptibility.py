#!/usr/bin/env python3
"""Standalone physics susceptibility runner; includes pipeline plotting.
v2 changes:
* 3-gram repetition now splits by TOKENS (via the model tokenizer, special
  tokens excluded) instead of whitespace.
v3 changes:
* optional bootstrap sigma for chi, driven by physics.bootstrap in yaml
  (enabled / n_boot / seed / bias_fix). sigma is stored per row in
  susceptibility.json and drawn as error bars when present. Old rows without
  sigma are automatically re-computed on resume when enabled.
* bootstrap is inlined here (no import from src/) to keep this runner
  self-contained; formalism: i (position, summed) / alpha (ensemble, 1/N) /
  beta (replica, 1/B), center rebuilt inside every replica.
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from transformers import AutoTokenizer
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from semantic.config import load_config

# 尝试加载科研绘图风格
try:
    import scienceplots
    plt.style.use(['science', 'no-latex'])
except ImportError:
    pass

# ==================== 全局字体/线宽设置（在 style 之后强制覆盖，不依赖 LaTeX） ====================
plt.rcParams['text.usetex'] = False
plt.rcParams['mathtext.fontset'] = 'stix'      # 公式字体，接近 Times 风格
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman', 'STIXGeneral', 'DejaVu Serif']

# 放大并加粗字体
plt.rcParams['font.size'] = 15
plt.rcParams['axes.titlesize'] = 17
plt.rcParams['axes.labelsize'] = 17
plt.rcParams['axes.labelweight'] = 'bold'
plt.rcParams['xtick.labelsize'] = 14
plt.rcParams['ytick.labelsize'] = 14
plt.rcParams['legend.fontsize'] = 13
plt.rcParams['legend.title_fontsize'] = 14
plt.rcParams['figure.titlesize'] = 18

# 加粗坐标轴与刻度
plt.rcParams['axes.linewidth'] = 1.8
plt.rcParams['xtick.major.width'] = 1.6
plt.rcParams['ytick.major.width'] = 1.6
plt.rcParams['xtick.major.size'] = 6
plt.rcParams['ytick.major.size'] = 6

# 加粗线条与数据点
plt.rcParams['lines.linewidth'] = 2.2
plt.rcParams['lines.markersize'] = 7


def resolve(p):
    p = Path(p).expanduser()
    return p if p.is_absolute() else ROOT / p


def embedding_weights(model_dir):
    """Load only Qwen-style input embedding tensor from safetensors."""
    candidates = ('model.embed_tokens.weight',
                  'model.model.embed_tokens.weight',
                  'embed_tokens.weight')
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
        raise RuntimeError('Cannot find Qwen input embedding tensor in safetensors')
    with safe_open(str(found[0]), framework='pt', device='cpu') as f:
        return f.get_tensor(found[1])


def atomic_json(path, data):
    tmp = Path(str(path) + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    os.replace(tmp, path)


# ==================== 绘图工具函数 ====================
def compute_ngram_repetition(text, n=3, tokenizer=None):
    """n-gram 重复率 = 1 - unique/total。"""
    if tokenizer is not None:
        units = tokenizer(text, add_special_tokens=False,
                          truncation=False)["input_ids"]
    else:
        units = text.split()
    if len(units) < n:
        return 0.0
    ngrams = [tuple(units[i:i+n]) for i in range(len(units)-n+1)]
    total_ngrams = len(ngrams)
    unique_ngrams = len(set(ngrams))
    return 1.0 - (unique_ngrams / total_ngrams)


def bootstrap_sigma(S, L, n_boot=1000, seed=0, bias_fix=False):
    """Bootstrap (chi, sigma)，三层指标：i/alpha/beta。"""
    n = len(S)
    if n < 2:
        return None
    rng = np.random.default_rng(seed)

    def chi_of(rows):
        center = rows.mean(axis=0)
        return float(np.square(rows - center).sum() / (n * L))

    chi = chi_of(S)
    reps = np.empty(n_boot)
    for beta in range(n_boot):
        kappa = rng.integers(0, n, size=n)
        reps[beta] = chi_of(S[kappa])
    sigma = float(reps.std(ddof=1))
    if bias_fix:
        k = n / (n - 1)
        chi *= k
        sigma *= k
    return chi, sigma


def plot_ensemble_counts(data, sizes, tokenizer, outdir):
    """绘制每个温度下，满足最小长度 L 的文本数量。"""
    groups = {}
    for group in data:
        groups.setdefault(float(group['temperature']), []).extend(group['texts'])

    temps = sorted(groups.keys())
    counts = []
    min_req = max(sizes)
    for T in temps:
        texts = groups[T]
        lengths = [len(tokenizer(t, truncation=False)["input_ids"]) for t in texts]
        valid_count = sum(1 for L in lengths if L >= min_req)
        counts.append(valid_count)

    fig, ax = plt.subplots(figsize=(8, 5.4))
    ax.plot(temps, counts, 'o-', color='#4A90E2', linewidth=2.2, markersize=7)
    ax.set_xlabel(r'$T$')
    ax.set_ylabel(f"Valid Texts (Len $\\geq$ {min_req})")
    fig.tight_layout()
    fig.savefig(outdir / "ensemble_size.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved ensemble size to {outdir / 'ensemble_size.pdf'}")


def plot_3gram_repetition(data, outdir, tokenizer=None):
    """绘制 3-gram 均值与波动范围。"""
    groups = {}
    for group in data:
        groups.setdefault(float(group['temperature']), []).extend(group['texts'])

    temps = sorted(groups.keys())
    means, maxs, mins = [], [], []
    for T in temps:
        texts = groups[T]
        scores = [compute_ngram_repetition(t, n=3, tokenizer=tokenizer)
                  for t in texts]
        means.append(np.mean(scores))
        maxs.append(np.max(scores))
        mins.append(np.min(scores))

    fig, ax = plt.subplots(figsize=(8, 5.4))
    ax.plot(temps, means, 'o-', color='#FF4500', linewidth=2.2, markersize=7,
            label='Mean')
    ax.fill_between(temps, mins, maxs, color='#FF4500', alpha=0.15,
                    label='Min-Max')
    ax.set_xlabel(r'$T$')
    ax.set_ylabel("3-gram Repetition")
    ax.legend(frameon=False, fontsize=13, loc="upper left")
    fig.tight_layout()
    fig.savefig(outdir / "3gram_repetition.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved 3-gram repetition to {outdir / '3gram_repetition.pdf'}")


def plot_susceptibility_results(result_path, outdir, sizes=None, fit_range=None):
    """绘制磁化率曲线（对齐 run_fitting.py 的风格）。
    行内带 sigma 时画 bootstrap 误差棒，否则退回折线。
    如果提供了 sizes 列表，则严格按照 sizes 画图。
    如果提供了 fit_range [lo, hi]，则只显示该温度区间。"""
    if not result_path.exists():
        return
    data = json.loads(result_path.read_text())

    if sizes is not None:
        lengths = sorted(sizes)
    else:
        lengths = sorted(set(int(x["length"]) for x in data))

    from matplotlib.colors import LinearSegmentedColormap
    colors_list = ["#4A90E2", "#00BFFF", "#FFA500", "#FF0000"]
    cmap = LinearSegmentedColormap.from_list("custom_red", colors_list)
    n_lengths = len(lengths)
    color_values = np.linspace(0, 1, n_lengths) if n_lengths > 1 else [1.0]
    colors = [cmap(val) for val in color_values]

    fig, ax = plt.subplots(figsize=(8, 5.4))
    for idx, L in enumerate(lengths):
        color = colors[idx]
        rows = sorted(
            (x for x in data if int(x["length"]) == L),
            key=lambda x: float(x["temperature"])
        )
        if not rows:
            print(f"[plot] Warning: YAML size L={L} has no data in JSON, skipping.")
            continue

        temps = [float(x["temperature"]) for x in rows]
        chi = [float(x["susceptibility"]) for x in rows]
        sigmas = [x.get("sigma") for x in rows]

        if all(s is not None for s in sigmas):
            ax.errorbar(temps, chi, yerr=sigmas, fmt="o-", label=f"{L}",
                        color=color, markersize=6, linewidth=2.2,
                        elinewidth=1.6, capsize=3, zorder=2)
        else:
            ax.plot(temps, chi, "o-", label=f"{L}", color=color,
                    markersize=6, linewidth=2.2, zorder=2)

    # 限制 X 轴（温度）显示区间
    if fit_range is not None:
        ax.set_xlim(fit_range[0], fit_range[1])

    ax.set_xlabel(r'$T$')
    ax.set_ylabel(r'$\chi$')
    ax.legend(frameon=False, fontsize=13, loc='upper right',
              title='L', title_fontsize=14)

    fig.tight_layout()
    fig.savefig(outdir / "susceptibility_vs_temperature.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved susceptibility to {outdir / 'susceptibility_vs_temperature.pdf'}")


# ==================== 主计算流程 ====================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-config', required=True)
    ap.add_argument('--config', required=True)
    args = ap.parse_args()

    cfg = load_config(ROOT / 'configs/default.yaml',
                      resolve(args.model_config), resolve(args.config))
    phys = cfg['physics']
    if phys.get('observable') != 'susceptibility' or \
            phys.get('token_source', 'input_embedding') != 'input_embedding':
        raise ValueError('Expected physics.observable=susceptibility and '
                         'token_source=input_embedding')

    sizes = sorted(set(map(int, phys['sizes'])))
    if not sizes or sizes[0] <= 0:
        raise ValueError('Invalid physics.sizes')

    boot = phys.get('bootstrap', {}) or {}
    boot_enabled = bool(boot.get('enabled', False))
    n_boot = int(boot.get('n_boot', 1000))
    boot_seed = int(boot.get('seed', 0))
    bias_fix = bool(boot.get('bias_fix', False))

    device = cfg.get('device', {}).get('device', 'cpu')
    model_dir = resolve(cfg['model']['path'])
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)

    input_path = resolve(cfg['experiment']['input'])
    raw = input_path.read_bytes()
    data = json.loads(raw)

    outdir = resolve(cfg['output']['dir'])
    outdir.mkdir(parents=True, exist_ok=True)

    # ---------------- 1. 绘图阶段 (前置) ----------------
    print("Starting diagnostics plotting...")
    plot_ensemble_counts(data, sizes, tokenizer, outdir)
    plot_3gram_repetition(data, outdir, tokenizer)

    # ---------------- 2. 计算阶段 ----------------
    print("Starting susceptibility calculation...")
    emb = embedding_weights(model_dir).to(device=device, dtype=torch.float32)

    groups = {}
    for group in data:
        groups.setdefault(float(group['temperature']), []).extend(group['texts'])

    manifest_path = outdir / 'susceptibility_identity.json'
    identity = {'input_sha256': hashlib.sha256(raw).hexdigest(),
                'model_path': str(model_dir),
                'sizes': sizes,
                'common_ensemble': bool(phys.get('common_ensemble', True)),
                'method': 'connected_input_embeddings_v1'}
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != identity:
        raise RuntimeError('Different experiment already owns output directory')
    if not manifest_path.exists():
        atomic_json(manifest_path, identity)

    result_path = outdir / 'susceptibility.json'
    results = json.loads(result_path.read_text()) if result_path.exists() else []
    completed = {(float(r['temperature']), int(r['length'])) for r in results
                 if not boot_enabled or r.get('sigma') is not None}

    batch_size = int(phys.get('batch_size', 32))
    if batch_size <= 0:
        raise ValueError('batch_size must be positive')

    for T, texts in sorted(groups.items()):
        ids = tokenizer(texts, add_special_tokens=True, truncation=False,
                        padding=False)['input_ids']
        if phys.get('common_ensemble', True):
            ids = [x for x in ids if len(x) >= max(sizes)]

        for L in sizes:
            if (T, L) in completed:
                print(f'[skip] T={T:g} L={L}', flush=True)
                continue
            eligible = [x[:L] for x in ids if len(x) >= L]
            if len(eligible) < 2:
                print(f'[skip] T={T:g} L={L}: insufficient texts', flush=True)
                continue

            sums = []
            for start in range(0, len(eligible), batch_size):
                block = torch.tensor(eligible[start:start + batch_size],
                                     device=device)
                with torch.inference_mode():
                    s = torch.nn.functional.embedding(block, emb).float().sum(dim=1)
                sums.append(s.cpu().numpy().astype(np.float64))
            S = np.concatenate(sums)

            if boot_enabled:
                chi, sigma = bootstrap_sigma(S, L, n_boot=n_boot,
                                             seed=boot_seed, bias_fix=bias_fix)
                results.append({'temperature': T, 'length': L, 'n': len(S),
                                'susceptibility': chi, 'sigma': sigma})
                atomic_json(result_path, results)
                print(f'[done] T={T:g} L={L} N={len(S)} chi={chi:.9g} '
                      f'sigma={sigma:.6g}', flush=True)
            else:
                center = S.mean(axis=0)
                chi = float(np.square(S - center).sum() / (len(S) * L))
                results.append({'temperature': T, 'length': L, 'n': len(S),
                                'susceptibility': chi})
                atomic_json(result_path, results)
                print(f'[done] T={T:g} L={L} N={len(S)} chi={chi:.9g}',
                      flush=True)

    # ---------------- 3. 绘图阶段 (后置) ----------------
    print("Plotting susceptibility results...")
    plot_fr = cfg.get('experiment', {}).get('plot_range')
    plot_susceptibility_results(result_path, outdir, fit_range=plot_fr)

    print("Pipeline finished successfully!")


if __name__ == '__main__':
    main()

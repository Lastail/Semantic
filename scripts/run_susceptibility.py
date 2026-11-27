#!/usr/bin/env python3
"""Standalone physics susceptibility runner; includes pipeline plotting.

v2 changes:
  * 3-gram repetition now splits by TOKENS (via the model tokenizer,
    special tokens excluded) instead of whitespace.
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

def resolve(p):
    p = Path(p).expanduser()
    return p if p.is_absolute() else ROOT / p

def embedding_weights(model_dir):
    """Load only Qwen-style input embedding tensor from safetensors."""
    candidates = ('model.embed_tokens.weight', 'model.model.embed_tokens.weight', 'embed_tokens.weight')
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
    """n-gram 重复率 = 1 - unique/total。

    tokenizer 给定时按 TOKEN 划分（add_special_tokens=False，去掉 BOS/EOS，
    只统计正文 token）；tokenizer=None 时退回旧的空格划分。
    """
    if tokenizer is not None:
        units = tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
    else:
        units = text.split()
    if len(units) < n:
        return 0.0
    ngrams = [tuple(units[i:i+n]) for i in range(len(units)-n+1)]
    total_ngrams = len(ngrams)
    unique_ngrams = len(set(ngrams))
    return 1.0 - (unique_ngrams / total_ngrams)

def plot_ensemble_counts(data, sizes, tokenizer, outdir):
    """绘制每个温度下，满足最小长度 L 的文本数量"""
    groups = {}
    for group in data:
        groups.setdefault(float(group['temperature']), []).extend(group['texts'])

    temps = sorted(groups.keys())
    counts = []

    # 因为我们要计算磁化率，且 common_ensemble 默认至少需要 max(sizes) 的长度
    min_req = max(sizes)

    for T in temps:
        texts = groups[T]
        # 避免重复 tokenize，这里只统计长度
        lengths = [len(tokenizer(t, truncation=False)["input_ids"]) for t in texts]
        valid_count = sum(1 for L in lengths if L >= min_req)
        counts.append(valid_count)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(temps, counts, 'o-', color='C0', linewidth=2)
    ax.set_xlabel("Temperature")
    ax.set_ylabel(f"Valid Texts (Len >= {min_req})")
    ax.grid(alpha=0.3)
    fig.savefig(outdir / "ensemble_size.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved ensemble size to {outdir / 'ensemble_size.pdf'}")

def plot_3gram_repetition(data, outdir, tokenizer=None):
    """绘制 3-gram 均值与波动范围（tokenizer 给定时按 token 划分）"""
    groups = {}
    for group in data:
        groups.setdefault(float(group['temperature']), []).extend(group['texts'])

    temps = sorted(groups.keys())
    means, maxs, mins = [], [], []

    for T in temps:
        texts = groups[T]
        scores = [compute_ngram_repetition(t, n=3, tokenizer=tokenizer) for t in texts]
        means.append(np.mean(scores))
        maxs.append(np.max(scores))
        mins.append(np.min(scores))

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(temps, means, 'b-o', linewidth=2, markersize=4, label='Mean')
    ax.fill_between(temps, mins, maxs, color='b', alpha=0.15, label='Min-Max')
    ax.set_xlabel("Temperature")
    ax.set_ylabel("3-gram Repetition (token-level)")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    fig.savefig(outdir / "3gram_repetition.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved 3-gram repetition to {outdir / '3gram_repetition.pdf'}")

def plot_susceptibility_results(result_path, outdir):
    """绘制磁化率曲线（沿用 plot_susceptibility.py 的逻辑）"""
    if not result_path.exists():
        return
    data = json.loads(result_path.read_text())
    lengths = sorted(set(int(x["length"]) for x in data))

    fig, ax = plt.subplots(figsize=(6, 4))
    for L in lengths:
        rows = sorted(
            (x for x in data if int(x["length"]) == L),
            key=lambda x: float(x["temperature"])
        )
        if not rows: continue
        temps = [float(x["temperature"]) for x in rows]
        chi = [float(x["susceptibility"]) for x in rows]
        ax.plot(temps, chi, "o-", label=f"L={L}", markersize=4)

    ax.set_xlabel("Temperature")
    ax.set_ylabel("Susceptibility")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.savefig(outdir / "susceptibility_vs_temperature.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved susceptibility to {outdir / 'susceptibility_vs_temperature.pdf'}")

# ==================== 主计算流程 ====================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-config', required=True)
    ap.add_argument('--config', required=True)
    args = ap.parse_args()

    cfg = load_config(ROOT / 'configs/default.yaml', resolve(args.model_config), resolve(args.config))
    phys = cfg['physics']

    if phys.get('observable') != 'susceptibility' or phys.get('token_source', 'input_embedding') != 'input_embedding':
        raise ValueError('Expected physics.observable=susceptibility and token_source=input_embedding')

    sizes = sorted(set(map(int, phys['sizes'])))
    if not sizes or sizes[0] <= 0:
        raise ValueError('Invalid physics.sizes')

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
                'model_path': str(model_dir), 'sizes': sizes,
                'common_ensemble': bool(phys.get('common_ensemble', True)),
                'method': 'connected_input_embeddings_v1'}

    if manifest_path.exists() and json.loads(manifest_path.read_text()) != identity:
        raise RuntimeError('Different experiment already owns output directory')
    if not manifest_path.exists():
        atomic_json(manifest_path, identity)

    result_path = outdir / 'susceptibility.json'
    results = json.loads(result_path.read_text()) if result_path.exists() else []
    completed = {(float(r['temperature']), int(r['length'])) for r in results}

    batch_size = int(phys.get('batch_size', 32))
    if batch_size <= 0:
        raise ValueError('batch_size must be positive')

    for T, texts in sorted(groups.items()):
        ids = tokenizer(texts, add_special_tokens=True, truncation=False, padding=False)['input_ids']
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
                block = torch.tensor(eligible[start:start + batch_size], device=device)
                with torch.inference_mode():
                    s = torch.nn.functional.embedding(block, emb).float().sum(dim=1)
                sums.append(s.cpu().numpy().astype(np.float64))

            S = np.concatenate(sums)
            center = S.mean(axis=0)
            chi = float(np.square(S - center).sum() / (len(S) * L))

            results.append({'temperature': T, 'length': L, 'n': len(S), 'susceptibility': chi})
            atomic_json(result_path, results)
            print(f'[done] T={T:g} L={L} N={len(S)} chi={chi:.9g}', flush=True)

    # ---------------- 3. 绘图阶段 (后置) ----------------
    print("Plotting susceptibility results...")
    plot_susceptibility_results(result_path, outdir)
    print("Pipeline finished successfully!")

if __name__ == '__main__':
    main()

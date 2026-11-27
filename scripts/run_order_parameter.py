#!/usr/bin/env python3
"""Compute order parameter <t>(T) and visualize its PCA trajectory."""
import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from semantic.config import load_config
from semantic.metrics.order_parameter import (
    compute_order_parameters_by_temperature,
    plot_order_parameter_trajectory,
)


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


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--model-config', required=True)
    p.add_argument('--config', required=True)
    p.add_argument('--input', default=None,
                   help='generation JSON path (overrides config)')
    p.add_argument('--model-path', default=None,
                   help='HF model dir (overrides config)')
    p.add_argument('--out-dir', default=None)
    return p.parse_args()


def main(args):
    cfg = _load_config_compat(
        ROOT / 'configs/default.yaml',
        resolve(args.model_config),
        resolve(args.config),
    )

    # --- resolve three paths: CLI wins, else probe common config keys ---
    if args.input:
        input_path = resolve(args.input)
    else:
        input_path = resolve(_first(cfg, [
            'experiment.input', 'experiment.input_path',
            'data.input', 'data.input_path', 'data.path',
            'input', 'input_path', 'inputs',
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

    op = cfg.get('order_parameter', {
        'max_tokens': 500, 'normalize': True, 'workers': 8,
    })
    pca = cfg.get('pca', {
        'standardize': True, 'n_components': 3, 'mark_endpoints': True,
    })
    prefix = _dig(cfg, 'output.prefix') or 'order_parameter'

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    device = _dig(cfg, 'device.device') or 'cpu'
    W = embedding_weights(model_dir).to(device=device, dtype=torch.float32)

    with open(input_path) as f:
        results = json.load(f)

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


if __name__ == '__main__':
    main(parse_args())
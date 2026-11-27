#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from semantic.config import load_config
from semantic.generation.client import make_client
from semantic.metrics.entropy import configure_entropy, sweep_temperatures

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-config", required=True, help="如 configs/qwen32b.yaml")
    ap.add_argument("--config", required=True, help="如 configs/experiments/entropy.yaml")
    args = ap.parse_args()

    # 按顺序合并：default -> model -> experiment
    cfg = load_config(
        ROOT / "configs/default.yaml",
        ROOT / args.model_config,
        ROOT / args.config
    )

    tok = AutoTokenizer.from_pretrained(cfg["model"]["path"])
    
    # 初始化全局 entropy 配置
    configure_entropy(
        make_client(cfg),
        cfg["model"]["api_name"],
        tok,
        cfg["entropy"].get("max_workers", 50)
    )
    
    lohi = cfg["entropy"].get("temperature_range")
    token_lengths = cfg["entropy"].get("token_lengths", [None])
    
    out_dir = ROOT / cfg["project"]["output_dir"] / cfg["experiment"]["name"] / "entropy"
    
    sweep_temperatures(
        data_path=ROOT / cfg["experiment"]["input"],
        out_prefix=str(out_dir),
        mode=cfg["entropy"].get("mode", "both"),
        max_texts=cfg["entropy"].get("max_texts"),
        max_workers=cfg["entropy"].get("max_workers"),
        temps=tuple(lohi) if lohi else None,
        token_lengths=token_lengths
    )

if __name__ == "__main__":
    main()
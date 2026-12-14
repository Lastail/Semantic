#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from transformers import AutoTokenizer  # <--- 新增导入

# ============================================================
# Project root
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(ROOT / "src"),
)

from semantic.config import load_config
from semantic.generation.sampler import collect_samples

# ============================================================
# Utilities
# ============================================================

def resolve(path: str) -> Path:
    p = Path(path).expanduser()
    if p.is_absolute():
        return p
    return ROOT / p

def parse_temperatures(value: str) -> list[float]:
    temps = [float(x.strip()) for x in value.split(",") if x.strip()]
    if not temps:
        raise argparse.ArgumentTypeError("No temperatures provided.")
    return temps

def temperatures_from_config(generation_cfg: dict) -> list[float]:
    temp_cfg = generation_cfg.get("temperatures")
    if not temp_cfg:
        raise ValueError("No temperatures specified...")
        
    if "values" in temp_cfg and temp_cfg["values"]:
        return [float(t) for t in temp_cfg["values"]]

    required = ("start", "stop", "step")
    missing = [key for key in required if key not in temp_cfg]
    if missing:
        raise ValueError("Missing generation.temperatures settings: " + ", ".join(missing))

    start = float(temp_cfg["start"])
    stop = float(temp_cfg["stop"])
    step = float(temp_cfg["step"])

    if step <= 0: raise ValueError("step must be > 0.")
    if stop < start: raise ValueError("stop must be >= start.")

    n_steps_float = (stop - start) / step
    n_steps = int(round(n_steps_float))
    reconstructed_stop = start + n_steps * step

    if abs(reconstructed_stop - stop) > 1e-8:
        raise ValueError("Temperature range is not evenly divisible by step...")

    temps = [round(start + i * step, 10) for i in range(n_steps + 1)]
    return temps

def validate_model_config(cfg: dict) -> None:
    model = cfg.get("model")
    if not model:
        raise ValueError("No model configuration found. Please specify --model-config.")
    required = ("name", "path", "api_name", "endpoint")
    missing = [key for key in required if not model.get(key)]
    if missing:
        raise ValueError("Incomplete model configuration: " + ", ".join(missing))

def validate_generation_config(generation_cfg: dict) -> None:
    required = ("samples_per_temperature", "max_workers", "max_tokens", "min_tokens")
    missing = [key for key in required if key not in generation_cfg]
    if missing:
        raise ValueError("Missing generation settings: " + ", ".join(missing))

    samples = int(generation_cfg["samples_per_temperature"])
    workers = int(generation_cfg["max_workers"])
    max_tokens = int(generation_cfg["max_tokens"])
    min_tokens = int(generation_cfg["min_tokens"])

    if samples <= 0: raise ValueError("samples_per_temperature must be > 0.")
    if workers <= 0: raise ValueError("max_workers must be > 0.")
    if max_tokens <= 0: raise ValueError("max_tokens must be > 0.")
    if min_tokens < 0: raise ValueError("min_tokens must be >= 0.")
    if min_tokens > max_tokens: print("[warning] min_tokens > max_tokens.")

    top_k = int(generation_cfg.get("top_k", 0))
    if top_k < 0: raise ValueError("top_k must be >= 0 (0 disables top-k).")

# ============================================================
# 新增：3-gram 检查与清洗函数
# ============================================================
def compute_ngram_repetition(text: str, tokenizer, n: int = 3) -> float:
    """计算基于 Token 的 3-gram 重复率"""
    if not text:
        return 0.0
    units = tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
    if len(units) < n:
        return 0.0
    ngrams = [tuple(units[i:i+n]) for i in range(len(units)-n+1)]
    return 1.0 - (len(set(ngrams)) / len(ngrams))

def clean_checkpoint(checkpoint_path: Path, max_rep: float, tokenizer):
    """读取 checkpoint，物理剔除 3-gram 重复率超标的条目，并覆写原文件。"""
    if not checkpoint_path.exists() or max_rep <= 0:
        return
    
    lines = checkpoint_path.read_text(encoding="utf-8").strip().split("\n")
    valid_lines = []
    dropped = 0
    
    for line in lines:
        if not line.strip():
            continue
        try:
            data = json.loads(line)
            text = data.get("text", "")
            rep = compute_ngram_repetition(text, tokenizer)
            if rep > max_rep:
                dropped += 1
            else:
                valid_lines.append(line)
        except Exception:
            valid_lines.append(line) # 解析失败则原样保留
            
    if dropped > 0:
        # 物理重写文件
        content = "\n".join(valid_lines) + ("\n" if valid_lines else "")
        checkpoint_path.write_text(content, encoding="utf-8")
        print(f"\n[clean] 剔除了 {dropped} 条 3-gram 重复率 > {max_rep} 的历史数据。")
        print(f"[clean] 本次运行将自动重新生成这部分缺失的样本。\n")
    else:
        print(f"\n[clean] 检查完成，已有数据均满足 3-gram 重复率 <= {max_rep}。\n")


# ============================================================
# Main
# ============================================================
def main() -> None:
    ap = argparse.ArgumentParser(description="Generate temperature-controlled text samples.")
    ap.add_argument("--model-config", required=True, help="Model YAML")
    ap.add_argument("--prompt", required=True, help="Prompt text file.")
    ap.add_argument("--out", required=True, help="Final dataset JSON.")
    ap.add_argument("--temperatures", default=None, help="Optional comma-separated temperature list.")
    ap.add_argument("--samples", type=int, default=None, help="Override samples_per_temperature.")
    ap.add_argument("--max-workers", type=int, default=None, help="Override max_workers.")
    ap.add_argument("--max-tokens", type=int, default=None, help="Override max_tokens.")
    ap.add_argument("--min-tokens", type=int, default=None, help="Override min_tokens.")
    ap.add_argument("--top-k", type=int, default=None, help="Override top_k sampling.")
    ap.add_argument("--retries", type=int, default=3, help="Retries for failed requests.")
    ap.add_argument("--no-resume", action="store_true", help="Ignore/delete existing checkpoint.")
    args = ap.parse_args()

    default_cfg = ROOT / "configs" / "default.yaml"
    model_cfg = resolve(args.model_config)
    cfg = load_config(default_cfg, model_cfg)
    validate_model_config(cfg)

    generation = cfg.setdefault("generation", {})
    overrides = {
        "samples_per_temperature": args.samples,
        "max_workers": args.max_workers,
        "max_tokens": args.max_tokens,
        "min_tokens": args.min_tokens,
        "top_k": args.top_k,
    }
    for key, value in overrides.items():
        if value is not None:
            generation[key] = value

    validate_generation_config(generation)

    if args.temperatures is not None:
        temps = parse_temperatures(args.temperatures)
        temperature_source = "command line"
    else:
        temps = temperatures_from_config(generation)
        temperature_source = "YAML"

    prompt_path = resolve(args.prompt)
    if not prompt_path.exists():
        raise FileNotFoundError(f"Prompt not found: {prompt_path}")
    prompt = prompt_path.read_text(encoding="utf-8")

    out_path = resolve(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    
    checkpoint_path = out_path.with_suffix(out_path.suffix + ".checkpoint.jsonl")
    metadata_path = out_path.with_suffix(out_path.suffix + ".metadata.json")

    # ========================================================
    # 新增：启动前清理 Checkpoint
    # ========================================================
    max_rep = float(generation.get("max_3gram_repetition", 0.0))
    if max_rep > 0 and not args.no_resume:
        tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["path"], trust_remote_code=True)
        clean_checkpoint(checkpoint_path, max_rep, tokenizer)

    # ========================================================
    # Metadata
    # ========================================================
    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_config": str(model_cfg),
        "model_name": cfg["model"]["name"],
        "model_path": cfg["model"]["path"],
        "api_name": cfg["model"]["api_name"],
        "endpoint": cfg["model"]["endpoint"],
        "prompt_file": str(prompt_path),
        "temperature_source": temperature_source,
        "temperatures": temps,
        "samples_per_temperature": int(generation["samples_per_temperature"]),
        "max_workers": int(generation["max_workers"]),
        "max_tokens": int(generation["max_tokens"]),
        "min_tokens": int(generation["min_tokens"]),
        "top_k": int(generation.get("top_k", 0)),
        "thinking_enabled": bool(generation.get("thinking_enabled", False)),
        "max_3gram_repetition": max_rep, # <--- 写入元数据
        "resume": not args.no_resume,
        "checkpoint_file": str(checkpoint_path),
    }

    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=" * 80)
    print("Generation configuration")
    print("=" * 80)
    print(f"model          : {metadata['model_name']}")
    print(f"model path     : {metadata['model_path']}")
    print(f"endpoint       : {metadata['endpoint']}")
    print(f"prompt         : {prompt_path}")
    print(f"samples / T    : {metadata['samples_per_temperature']}")
    print(f"max tokens     : {metadata['max_tokens']}")
    print(f"min tokens     : {metadata['min_tokens']}")
    print(f"top_k          : {metadata['top_k']}")
    print(f"workers        : {metadata['max_workers']}")
    print(f"thinking       : {metadata['thinking_enabled']}")
    print(f"max 3gram rep  : {metadata['max_3gram_repetition']}") # <--- 打印输出
    print(f"temperatures   : {temps}")
    print(f"temperature src: {temperature_source}")
    print(f"resume         : {metadata['resume']}")
    print("=" * 80)

    # ========================================================
    # Generate
    # ========================================================
    results = collect_samples(
        cfg=cfg,
        prompt=prompt,
        temperatures=temps,
        checkpoint_path=checkpoint_path,
        resume=not args.no_resume,
        retries=args.retries,
    )

    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nDone       : {out_path}")
    print(f"Metadata   : {metadata_path}")
    print(f"Checkpoint : {checkpoint_path}")

if __name__ == "__main__":
    main()
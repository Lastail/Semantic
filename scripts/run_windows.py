#!/usr/bin/env python3
"""
窗口采样脚本：从超长生成文本中，随机截取指定 token 长度的子文本。
输入: qwen32b_wiki_en_260930.json (4000+ tokens)
输出: qwen32b_wiki_en_260930_window3000.json
"""
import argparse
import json
import random
from pathlib import Path
from transformers import AutoTokenizer

def main():
    parser = argparse.ArgumentParser(description="Random window sampling for long texts.")
    parser.add_argument("--input", required=True, help="输入的数据 JSON 文件")
    parser.add_argument("--model", required=True, help="Tokenizer 模型路径 (用于准确计算 token 边界)")
    parser.add_argument("--target_len", type=int, default=3000, help="目标截取长度 (默认: 3000)")
    parser.add_argument("--seed", type=int, default=42, help="随机种子 (默认: 42)")
    args = parser.parse_args()

    input_path = Path(args.input).resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"文件不存在: {input_path}")

    output_path = input_path.parent / f"{input_path.stem}_window{args.target_len}{input_path.suffix}"

    print(f"Loading data from: {input_path}")
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    print(f"Loading tokenizer: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    random.seed(args.seed)
    windowed_data = []
    
    print("\n" + "="*50)
    print(f"Target Window Size: {args.target_len} tokens")
    print(f"{'Temperature':>12} | {'Original':>10} | {'Valid':>10}")
    print("-" * 50)

    for group in data:
        T = float(group["temperature"])
        texts = group["texts"]
        valid_texts = []

        for text in texts:
            # 获取全部 token IDs (不加入 special tokens 以防影响截取长度)
            ids = tokenizer(text, add_special_tokens=False)["input_ids"]
            
            # 如果文本比目标长度还短，直接放弃或全保留（这里选择跳过，保证所有样本长度一致）
            if len(ids) < args.target_len:
                continue
            
            # 随机选择一个起始位置
            # 范围是 [0, 总长度 - 目标长度]
            max_start = len(ids) - args.target_len
            start = random.randint(0, max_start)
            
            # 截取目标长度
            window_ids = ids[start : start + args.target_len]
            
            # 解码回文本（skip_special_tokens=True 防止截取出奇怪的标记）
            window_text = tokenizer.decode(window_ids, skip_special_tokens=True, clean_up_tokenization_spaces=True)
            
            valid_texts.append(window_text)

        if len(valid_texts) == 0:
            print(f"{T:12.2f} | {len(texts):10d} | {0:10d} (Dropped)")
            continue

        windowed_data.append({
            "temperature": T,
            "texts": valid_texts
        })

        print(f"{T:12.2f} | {len(texts):10d} | {len(valid_texts):10d}")

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(windowed_data, f, indent=2, ensure_ascii=False)

    print("="*50)
    print(f"Done! Saved to: {output_path}")

if __name__ == "__main__":
    main()
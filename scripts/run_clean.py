#!/usr/bin/env python3
"""
数据清洗脚本：基于 3-gram 重复率过滤退化样本，并统一下采样系综大小。
输入: qwen32b_wiki_en_260930.json
输出: qwen32b_wiki_en_260930_clean.json
"""
import argparse
import json
import random
from pathlib import Path

def compute_ngram_repetition(text, n=3):
    """计算文本的 3-gram 重复率"""
    words = text.split()
    if len(words) < n:
        return 0.0
    ngrams = [tuple(words[i:i+n]) for i in range(len(words)-n+1)]
    total_ngrams = len(ngrams)
    unique_ngrams = len(set(ngrams))
    return 1.0 - (unique_ngrams / total_ngrams)

def main():
    parser = argparse.ArgumentParser(description="Clean text data based on 3-gram repetition.")
    parser.add_argument("--input", required=True, help="输入的数据 JSON 文件")
    parser.add_argument("--threshold", type=float, default=0.15, help="3-gram 重复率阈值 (默认: 0.15)")
    parser.add_argument("--seed", type=int, default=42, help="随机下采样的随机种子，保证可复现 (默认: 42)")
    args = parser.parse_args()

    input_path = Path(args.input).resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"文件不存在: {input_path}")

    # 输出文件路径
    output_path = input_path.parent / f"{input_path.stem}_clean{input_path.suffix}"

    print(f"Loading data from: {input_path}")
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # 1. 按温度分组并进行 3-gram 过滤
    temp_to_valid_texts = {}
    temp_to_original_counts = {}

    for group in data:
        T = float(group["temperature"])
        texts = group["texts"]
        temp_to_original_counts[T] = len(texts)
        
        valid_texts = []
        for text in texts:
            if compute_ngram_repetition(text, n=3) <= args.threshold:
                valid_texts.append(text)
                
        temp_to_valid_texts[T] = valid_texts

    # 2. 统计所有温度中，经过清洗后最小的系综大小
    # 过滤掉可能清洗后变成 0 的温度（通常只会在极高温度出现）
    valid_temps = [T for T, texts in temp_to_valid_texts.items() if len(texts) > 0]
    if not valid_temps:
        raise RuntimeError("所有温度的数据均被清洗为空，请检查阈值是否过严。")

    min_N = min(len(temp_to_valid_texts[T]) for T in valid_temps)
    
    print("\n" + "="*50)
    print(f"Filtering completed. Threshold: {args.threshold}")
    print(f"Target ensemble size (min_N): {min_N}")
    print("="*50)
    print(f"{'Temperature':>12} | {'Original':>10} | {'Valid':>10} | {'Sampled':>10}")
    print("-" * 50)

    if min_N < 3:
        print("\n[WARNING] min_N < 3. TWO-NN requires at least 3 samples per temperature. The results may be unstable.")

    # 3. 统一下采样并构建输出数据
    random.seed(args.seed)
    cleaned_data = []

    for T in sorted(temp_to_valid_texts.keys()):
        valid_list = temp_to_valid_texts[T]
        
        if len(valid_list) == 0:
            print(f"{T:12.2f} | {temp_to_original_counts[T]:10d} | {0:10d} | {0:10d} (Dropped)")
            continue

        # 如果当前温度的有效文本大于 min_N，则随机抽取 min_N 个
        if len(valid_list) > min_N:
            sampled_texts = random.sample(valid_list, min_N)
        else:
            sampled_texts = valid_list

        # 保持原数据结构
        cleaned_data.append({
            "temperature": T,
            "texts": sampled_texts
        })
        
        print(f"{T:12.2f} | {temp_to_original_counts[T]:10d} | {len(valid_list):10d} | {len(sampled_texts):10d}")

    # 4. 保存结果
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(cleaned_data, f, indent=2, ensure_ascii=False)

    print("="*50)
    print(f"Done! Saved to: {output_path}")

if __name__ == "__main__":
    main()
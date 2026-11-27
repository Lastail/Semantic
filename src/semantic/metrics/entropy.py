from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Optional
import time
import numpy as np
from semantic.data.preprocessing import split_sentences

_CLIENT = None
_MODEL_NAME = None
_TOKENIZER = None
ENTROPY_MAX_WORKERS = 50

# 句末标点集合（修复了原脚本未定义的 bug）
_SENT_END = set([".", "!", "?", "。", "！", "？"])


def configure_entropy(client, model_name, tokenizer, max_workers=50):
    global _CLIENT, _MODEL_NAME, _TOKENIZER, ENTROPY_MAX_WORKERS
    _CLIENT, _MODEL_NAME, _TOKENIZER, ENTROPY_MAX_WORKERS = client, model_name, tokenizer, max_workers


def get_client():
    if _CLIENT is None:
        raise RuntimeError("Call configure_entropy first")
    return _CLIENT


def get_model_name():
    if _MODEL_NAME is None:
        raise RuntimeError("Call configure_entropy first")
    return _MODEL_NAME


def get_tokenizer():
    if _TOKENIZER is None:
        raise RuntimeError("Call configure_entropy first")
    return _TOKENIZER


def tokenize(text, tokenizer):
    """返回不含 BOS 的 token id 列表。"""
    return tokenizer.encode(text, add_special_tokens=False)


def _initial_token_id(tokenizer):
    """选择两端的共同初始条件 token。"""
    for attr in ("bos_token_id", "eos_token_id"):
        tok = getattr(tokenizer, attr, None)
        if tok is not None:
            return tok
    return None


def _prepend_initial(ids, init_tok):
    """在序列最前加初始 token。"""
    return ([init_tok] + list(ids)) if init_tok is not None else list(ids)


def _concat(list_of_lists):
    out = []
    for lst in list_of_lists:
        out.extend(lst)
    return out


def split_sentences(text):
    """按句末标点切分句子。"""
    text = (text or "").strip()
    if not text:
        return []
    blocks = []
    buf = []
    for ch in text:
        buf.append(ch)
        if ch in _SENT_END:
            blocks.append("".join(buf).strip())
            buf = []
    return blocks


# ==================== 核心：NLL 计算 ====================
def _raw_completion_json(client, model_name, ids):
    """用 /v1/completions 一次性取回 prompt 各 token 的条件对数概率。"""
    resp = client.completions.with_raw_response.create(
        model=model_name,
        prompt=ids,
        max_tokens=1,
        echo=True,
        logprobs=1,
        temperature=1.0,
        extra_body={"prompt_logprobs": 1},
    )
    try:
        return resp.json()
    except AttributeError:
        return json.loads(resp.text)


def _extract_prompt_logprobs(data):
    """从原始 JSON 中取出每个 prompt token 的条件 log p。"""
    choice = data["choices"][0]

    plp = choice.get("prompt_logprobs")
    if plp is not None:
        out = []
        for entry in plp:
            if not entry:
                out.append(None)
                continue
            if isinstance(entry, dict):
                top = max(entry.values(),
                          key=lambda x: x["logprob"] if isinstance(x, dict) else getattr(x, "logprob"))
            else:
                top = entry[0]
            out.append(top["logprob"] if isinstance(top, dict) else getattr(top, "logprob"))
        return out

    lp = choice.get("logprobs")
    if lp is not None:
        tlp = lp.get("token_logprobs") or []
        return [None] + [v for v in tlp[1:-1]]

    raise RuntimeError(
        "响应中没有 prompt_logprobs / logprobs，无法得到逐 token 对数概率。"
        "请确认服务端（vLLM/SGLang）支持 logprobs，且开启了 /v1/completions 端点。"
    )


def compute_nll(ids, client=None, model_name=None):
    """计算 token id 序列的负对数似然 NLL，带重试机制。"""
    client = client or get_client()
    model_name = model_name or get_model_name()

    for attempt in range(3):
        try:
            data = _raw_completion_json(client, model_name, ids)
            logps = _extract_prompt_logprobs(data)
            vals = [lp for lp in logps[1:] if lp is not None]
            if not vals:
                raise RuntimeError("未取到任何逐 token 对数概率（序列可能过短）")
            return -sum(vals), len(vals)
        except Exception as e:
            if attempt == 2:
                raise e
            time.sleep(1) # 休息 1 秒后重试


# ==================== 熵产生（单条文本） ====================
def entropy_production_single(text, client=None, model_name=None, tokenizer=None, mode="both", max_tokens: Optional[int] = None):
    """对单条文本计算熵产生，并支持指定截断长度 max_tokens。"""
    tokenizer = tokenizer or get_tokenizer()
    init_tok = _initial_token_id(tokenizer)
    ids = tokenize(text, tokenizer)

    # 如果配置了长度，进行硬截断
    if max_tokens is not None and len(ids) > max_tokens:
        ids = ids[:max_tokens]

    result = {
        "n_tokens": len(ids),
        "sigma_token": None,
        "sigma_token_per_token": None,
        "sigma_block": None,
        "sigma_block_per_token": None,
        "n_blocks": 0,
    }

    # ---- token 级 ----
    if mode in ("both", "token"):
        fwd_ids = _prepend_initial(ids, init_tok)
        rev_ids = _prepend_initial(list(reversed(ids)), init_tok)
        nll_fwd, n_fwd = compute_nll(fwd_ids, client, model_name)
        nll_rev, _ = compute_nll(rev_ids, client, model_name)
        sigma = nll_rev - nll_fwd
        result["sigma_token"] = float(sigma)
        result["sigma_token_per_token"] = float(sigma / n_fwd) if n_fwd else None

    # ---- 句子级 / block 级 ----
    if mode in ("both", "block"):
        # 将截断后的 ids 还原成文本，再做 block 切分，保证对比基准一致
        trunc_text = tokenizer.decode(ids, skip_special_tokens=True)
        blocks = split_sentences(trunc_text)
        result["n_blocks"] = len(blocks)
        if len(blocks) >= 2:
            block_ids = [tokenize(b, tokenizer) for b in blocks]
            fwd_trunc = _prepend_initial(_concat(block_ids), init_tok)
            rev_trunc = _prepend_initial(_concat(list(reversed(block_ids))), init_tok)
            nll_fwd, n_fwd = compute_nll(fwd_trunc, client, model_name)
            nll_rev, _ = compute_nll(rev_trunc, client, model_name)
            sigma = nll_rev - nll_fwd
            result["sigma_block"] = float(sigma)
            result["sigma_block_per_token"] = float(sigma / n_fwd) if n_fwd else None

    return result


# ==================== 批量计算 ====================
def compute_text_entropy(texts, client=None, model_name=None, tokenizer=None, mode="both",
                         max_workers=None, show_progress=True, max_tokens=None):
    """对一批文本计算熵产生。"""
    client = client or get_client()
    model_name = model_name or get_model_name()
    tokenizer = tokenizer or get_tokenizer()
    max_workers = max_workers or ENTROPY_MAX_WORKERS

    if show_progress:
        from tqdm import tqdm
    else:
        def tqdm(x, **kw):
            return x

    def _work(item):
        idx, text = item
        try:
            return idx, entropy_production_single(text, client, model_name, tokenizer, mode, max_tokens), None
        except Exception as e:
            err_msg = str(e).replace("\n", " ")[:150]
            return idx, None, f"{type(e).__name__}: {err_msg}"

    results = [None] * len(texts)

    if max_workers <= 1:
        for idx, text in tqdm(list(enumerate(texts)), desc="文本熵产生"):
            _, r, err = _work((idx, text))
            if err:
                print(f"[{idx}] 失败: {err}")
            results[idx] = r
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = [ex.submit(_work, (i, t)) for i, t in enumerate(texts)]
            for fut in tqdm(futs, desc="文本熵产生"):
                idx, r, err = fut.result()
                if err:
                    print(f"[{idx}] 失败: {err}")
                results[idx] = r

    return results


# ==================== 按温度扫描 ====================
def load_results(data_path):
    with open(data_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        for key in ("results_prompt", "two_nn_results", "results"):
            if key in data:
                return data[key]
        raise ValueError("JSON dict 中未找到 results_prompt / two_nn_results / results 字段")
    return data


def sweep_temperatures(data_path, out_prefix, mode="both", max_texts=None,
                       max_workers=None, temps=None, token_lengths=None):
    entries = load_results(data_path)
    out_dir = os.path.dirname(out_prefix) or "."
    os.makedirs(out_dir, exist_ok=True)

    client = get_client()
    model_name = get_model_name()
    tokenizer = get_tokenizer()

    if token_lengths is None:
        token_lengths = [None]

    per_temp = {}
    for entry in entries:
        t = entry["temperature"]
        if temps is not None and not (temps[0] <= t <= temps[1]):
            continue
        texts = entry["texts"]
        per_temp[t] = texts[:max_texts] if max_texts is not None else texts

    temps_sorted = sorted(per_temp.keys())
    
    # 数据结构：agg[L][T]
    agg = {L: {} for L in token_lengths}
    per_sample_all = {L: [] for L in token_lengths}

    for L in token_lengths:
        L_label = "full" if L is None else str(L)
        print(f"\n{'='*40} 扫描系统尺寸 L = {L_label} {'='*40}")
        
        for t in temps_sorted:
            print(f"\n=== 温度 {t} (L={L_label}) ===")
            res = compute_text_entropy(per_temp[t], client, model_name, tokenizer, mode, max_workers, max_tokens=L)
            
            token_vals = [r["sigma_token_per_token"] for r in res if r and r["sigma_token_per_token"] is not None]
            block_vals = [r["sigma_block_per_token"] for r in res if r and r["sigma_block_per_token"] is not None]
            token_raw = [r["sigma_token"] for r in res if r and r["sigma_token"] is not None]

            def _stat(vals):
                if not vals:
                    return {"mean": None, "std": None, "n": 0}
                return {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "n": len(vals)}

            agg[L][t] = {
                "token": _stat(token_vals),
                "block": _stat(block_vals),
                "fluctuation_check_token": float(np.mean(np.exp(-np.array(token_raw)))) if token_raw else None,
            }
            per_sample_all[L].append({"temperature": t, "results": res})

    out_json = out_prefix + ".json"
    serializable_agg = {str(k): v for k, v in agg.items()}
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"aggregate": serializable_agg, "per_sample": {str(k): v for k, v in per_sample_all.items()}}, f, ensure_ascii=False, indent=2)
    print(f"\n结果已保存: {out_json}")

    _plot_entropy_vs_temperature(agg, out_prefix, token_lengths)
    return agg


def _plot_entropy_vs_temperature(agg, out_prefix, token_lengths):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 6))
    
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(token_lengths)))
    markers = ['o', 's', '^', 'D', 'v', '*', '+']

    for idx, L in enumerate(token_lengths):
        L_label = "Full" if L is None else f"L={L}"
        temps = sorted(agg[L].keys())
        xs, ys, es = [], [], []
        
        for t in temps:
            m = agg[L][t]["token"]["mean"]
            if m is None:
                continue
            xs.append(t)
            ys.append(m)
            es.append(agg[L][t]["token"]["std"])
            
        if xs:
            ax.errorbar(xs, ys, yerr=es, marker=markers[idx % len(markers)], 
                        capsize=3, label=f"{L_label}", color=colors[idx], alpha=0.8)

    ax.set_xlabel("Temperature")
    ax.set_ylabel("Entropy production per token (\(\sigma/T\))")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    out_pdf = out_prefix + ".pdf"
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"曲线已保存: {out_pdf}")
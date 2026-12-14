"""Static mean using ONLY the input embedding weight; no full model load."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoTokenizer
from .mean_base import MeanVectorRepresentation
from sklearn.neighbors import NearestNeighbors


class StaticMeanRepresentation(MeanVectorRepresentation):
    method = "static_mean"

    def __init__(self, model_path, device="cuda:0", dtype="float16",
                 batch_size=4, normalize=False, **kwargs):
        super().__init__(model_path, device, dtype, batch_size, normalize)
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path, trust_remote_code=True
        )
        self.embedding = self._load_embedding_only()
        self.vector_dim = int(self.embedding.embedding_dim)

        # # ==================== 新增：加载停用词表 ====================
        # # 这里使用最基础的英文停用词，你也可以根据需要扩充（比如引入 NLTK 的库）
        # stop_words = {"the", "a", "an", "and", "or", "but", "is", "are", "was", 
        #               "were", "be", "been", "to", "of", "in", "for", "on", "with", 
        #               "as", "by", "at", "this", "that", "these", "those", "it", 
        #               "its", "from", "which", "can", "will", "we", "they", "their"}
        # self.stop_word_ids = set()
        # for w in stop_words:
        #     # 注意：英文在分词时，开头是否有空格会产生不同的 token ID（比如 " the" 和 "the"）
        #     # 为了彻底过滤，两种形式都要加进去
        #     ids1 = self.tokenizer.encode(w, add_special_tokens=False)
        #     ids2 = self.tokenizer.encode(" " + w, add_special_tokens=False)
        #     self.stop_word_ids.update(ids1)
        #     self.stop_word_ids.update(ids2)
        # print(f"[static_mean] Loaded {len(self.stop_word_ids)} stop-word token IDs.", flush=True)
        # # ============================================================
        
        print(f"[static_mean] loaded embedding only: {tuple(self.embedding.weight.shape)}",
              flush=True)

    def _load_embedding_only(self):
        folder = Path(self.model_path)
        candidates = (
            "model.embed_tokens.weight",
            "model.model.embed_tokens.weight",
            "transformer.wte.weight",
            "embed_tokens.weight",
        )
        index_path = folder / "model.safetensors.index.json"
        shard = None
        name = None

        if index_path.exists():
            index = json.loads(index_path.read_text(encoding="utf-8"))
            weight_map = index["weight_map"]
            for candidate in candidates:
                if candidate in weight_map:
                    name, shard = candidate, folder / weight_map[candidate]
                    break
        else:
            shards = sorted(folder.glob("*.safetensors"))
            for candidate in candidates:
                for file in shards:
                    with safe_open(str(file), framework="pt", device="cpu") as f:
                        if candidate in f.keys():
                            name, shard = candidate, file
                            break
                if shard is not None:
                    break

        if shard is None:
            raise RuntimeError(
                "Could not locate input embedding tensor in safetensors weights. "
                "This loader supports Qwen-style safetensors checkpoints; "
                "verify the tensor name and model format."
            )

        with safe_open(str(shard), framework="pt", device="cpu") as f:
            weight = f.get_tensor(name)

        if weight.ndim != 2:
            raise ValueError(f"Embedding tensor has shape {tuple(weight.shape)}")

        # Keep only the embedding weights on the requested device.
        torch_dtype = getattr(torch, self.dtype)
        module = torch.nn.Embedding.from_pretrained(
            weight.to(dtype=torch_dtype), freeze=True
        ).to(self.device).eval()
        return module
        
    # def _encode_batch(self, rows):
    #     ids = torch.tensor(rows, dtype=torch.long, device=self.device)
    
    #     with torch.inference_mode():
    #         h = self.embedding(ids).float()          # [B, L, D]
    
    #         # 1. 构造 mask，排除 padding
    #         pad_id = self.tokenizer.pad_token_id
    #         if pad_id is None:
    #             mask = torch.ones_like(ids, dtype=torch.bool)
    #         else:
    #             mask = ids.ne(pad_id)                # [B, L]
    
    #         # 兜底：某行若全是 pad，至少保留一个位置
    #         mask = mask | (~mask.any(dim=1, keepdim=True))
    
    #         mask_f = mask.unsqueeze(-1).float()      # [B, L, 1]，转 float 便于乘除
    #         n = mask_f.sum(dim=1).clamp(min=1.0)     # [B, 1]，有效 token 数
    
    #         # 2. mean：只对有效 token 平均
    #         mean = (h * mask_f).sum(dim=1) / n       # [B, D]
    
    #         # 3. std：逐维标准差（只统计有效 token）
    #         diff = h - mean.unsqueeze(1)             # [B, L, D]
    #         var = ((diff ** 2) * mask_f).sum(dim=1) / n   # [B, D]
    #         std = torch.sqrt(var + 1e-8)             # [B, D]，加 eps 防梯度/数值问题
    
    #         # 4. 拼接
    #         x = torch.cat([mean, std], dim=1)        # [B, 2D]
    
    #     return x.cpu().numpy().astype(np.float32, copy=False)
    
    def _encode_batch(self, rows):
        # # ==================== 新增：过滤逻辑 ====================
        # filtered_rows = []
        # for row in rows:
        #     # 过滤掉属于停用词的 token
        #     filtered = [i for i in row if i not in self.stop_word_ids]
            
        #     # 兜底：如果一段文本全是由停用词组成（比如 "the a an"），过滤后变空了
        #     # 那么放一个任意的特殊 token（如 pad_token_id 或 eos_token_id），防止报错
        #     if not filtered:
        #         safe_id = self.tokenizer.pad_token_id
        #         if safe_id is None:
        #             safe_id = self.tokenizer.eos_token_id if self.tokenizer.eos_token_id is not None else 0
        #         filtered = [safe_id]
        #     filtered_rows.append(filtered)
        
        # # 用过滤后的 rows 来做 Tensor
        # ids = torch.tensor(filtered_rows, dtype=torch.long, device=self.device)
        # # ============================================================
        
        ids = torch.tensor(rows, dtype=torch.long, device=self.device)
        with torch.inference_mode():
            x = self.embedding(ids).float().mean(dim=1)
        return x.cpu().numpy().astype(np.float32, copy=False)

        
    def get_vectors(self, texts, max_tokens):
        """返回 (N, D) 的 numpy 向量矩阵，专门给 Local PCA 使用。"""
        vecs = []
        for text in texts:
            # 注意：不加入 special_tokens 可以稍微减少噪声
            ids = self.tokenizer(text, add_special_tokens=False, truncation=True, max_length=max_tokens)["input_ids"]
            if not ids:
                vecs.append(np.zeros(self.vector_dim, dtype=np.float32))
                continue
                
            # 借用父类的单批处理方法
            v = self._encode_batch([ids])[0]
            vecs.append(v)
            
        return np.array(vecs)
    def compute_neighbors(self, texts, L, cache_path):
        """重写基类方法：完全绕过父类的批量拼装 bug，直接用自己算的向量找邻居"""
        cache_path = Path(cache_path) if cache_path else None
        
        # 读取缓存
        if cache_path and cache_path.exists():
            try:
                data = np.load(cache_path)
                return data["r1"], data["r2"]
            except Exception:
                pass
                
        # 自己算向量（因为 get_vectors 里是逐条处理的，绝对不会报维度错误）
        vecs = self.get_vectors(texts, L)
        if len(vecs) < 3:
            raise ValueError(f"样本数不足 3 个，当前 {len(vecs)}")
            
        # 找邻居
        nn = NearestNeighbors(n_neighbors=3, metric='euclidean')
        nn.fit(vecs)
        dist, _ = nn.kneighbors(vecs)
        r1 = dist[:, 1]
        r2 = dist[:, 2]
        
        # 存缓存
        if cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache_path, r1=r1, r2=r2)
            
        return r1, r2

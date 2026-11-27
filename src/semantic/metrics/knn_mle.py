"""MacKay 修正版 kNN-MLE 内蕴维度（intrinsic dimension）估计。

参考文献
--------
- Levina & Bickel (2004), "Maximum Likelihood Estimation of Intrinsic
  Dimension", NIPS 17.  （泊松过程近似下对近邻距离做 MLE）
- MacKay & Ghahramani (2005), "Comments on 'Maximum Likelihood Estimation
  of Intrinsic Dimension'", http://www.inference.org.uk/mackay/dimension
  （指出应"平均逆再取逆"，即对逐点估计量做调和平均，避免逐点估计量的
  重尾（k=2 时尾指数恰为 1、均值无穷）绑架算术平均。）

估计量
------
逐点（k 近邻）:
    d_hat_i(k) = [ (1/(k-1)) * Σ_{j=1}^{k-1} log(T_k(i)/T_j(i)) ]^{-1}

MacKay 修正（对全部 log 比值池化，等价于对 {d_hat_i(k)} 按点做调和平均）:
    d_hat_k = [ 1/(N*(k-1)) * Σ_i Σ_{j=1}^{k-1} log(T_k(i)/T_j(i)) ]^{-1}

多 k 池化（本项目默认，k_min..k_max 内所有 log 比值进同一个伪似然）:
    d_hat = Σ_k N*(k-1) / Σ_k Σ_i S_i(k),
    其中 S_i(k) = Σ_{j=1}^{k-1} log(T_k(i)/T_j(i))
                = (k-1)*log T_k(i) - Σ_{j=1}^{k-1} log T_j(i)

实现说明
--------
- 用 cumsum 把 S_i(k) 向量化，一次 kneighbors 调用同时得到所有 k 的估计；
- 误差条两层：bootstrap（对点重采样）或解析 delta-method
  （SE(d_hat) ≈ d_hat^2 * std(Z_i)/sqrt(N)，k=2 时精确退化为 d/sqrt(N)，
  即指数族 Fisher 信息）。两者都建立在"点独立"近似上：对照实验
  （球面/立方体各 200-300 次独立重复）显示近邻共享造成的点间正相关会把
  真实散布再放大约 1.3-1.5 倍——报告绝对误差时建议乘 ~1.4，
  做 (T,L) 间的相对加权（如 FSS collapse）时无需修正；
- 零距离（重复文本/重复 token 序列）按 two_nn.py 的惯例用 eps 兜底并在
  diagnostics 里计数——重复点会同时污染 2NN 和 kNN-MLE，出现大量 n_zero
  时应先对语料去重。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def _knn_distances(vecs, k_max, metric="euclidean"):
    """返回 (N, k_max) 距离矩阵，第 0 列是第 1 近邻（自身已剔除）。"""
    from sklearn.neighbors import NearestNeighbors

    nn = NearestNeighbors(n_neighbors=k_max + 1, metric=metric, n_jobs=-1)
    nn.fit(vecs)
    dist = nn.kneighbors(vecs)[0][:, 1:]
    return np.asarray(dist, dtype=np.float64)


def knn_mle_from_distances(dist, k_min=2, k_max=None,
                           n_bootstrap=0, seed=0, eps=1e-12):
    """从 (N, K) 近邻距离矩阵计算 MacKay 修正 kNN-MLE。

    参数
    ----
    dist : (N, K) array，第 j 列是到第 j+1 近邻的距离（不含自身）。
    k_min, k_max : 参与池化的 k 范围，要求 k_min >= 2（k=1 没有可用比值）。
    n_bootstrap : 对数据点重采样的次数（>=2 才生效），给出误差条。
    seed : bootstrap 随机种子。
    eps : 零距离兜底值（与 metrics/two_nn.py 一致）。

    返回 dict:
        final         -- 池化后的最终 ID 估计（多 k 伪似然 MLE）
        std           -- final 的误差条：bootstrap 标准差（未开启时为
                         解析 delta-method 值，见 se_delta）
        ks            -- 参与估计的 k 列表
        d_by_k        -- 逐 k 的 d_hat(k)（诊断用，观察平台）
        std_by_k      -- 逐 k 估计量的 bootstrap 标准差
        se_delta      -- 解析（delta method, cluster-robust）标准差：
                         d_hat = 1/mean(Z_i)，SE ≈ d_hat^2*std(Z_i)/sqrt(N)；
                         k=2 时精确等于 d/sqrt(N)（Fisher 信息）
        se_by_k_delta -- 逐 k 的解析标准差
        n_zero        -- 零距离计数（重复点警告）
        n_points      -- 参与估计的点数
    """
    dist = np.asarray(dist, dtype=np.float64)
    if dist.ndim != 2:
        raise ValueError(f"dist must be 2-D (N, K), got shape {dist.shape}")
    N, K = dist.shape
    if N < 3:
        raise ValueError(f"Too few points for kNN-MLE: N={N}")
    if k_max is None:
        k_max = K
    k_max = int(min(k_max, K))
    k_min = int(k_min)
    if k_min < 2:
        raise ValueError("k_min must be >= 2 (k=1 has no neighbor pairs)")
    if k_max < k_min:
        raise ValueError(f"k_max={k_max} < k_min={k_min} (N={N}, K={K})")

    n_zero = int(np.sum(dist == 0))
    if n_zero:
        dist = np.where(dist == 0, eps, dist)

    L = np.log(dist)                 # L[:, j] = log T_{j+1}
    prefix = np.cumsum(L, axis=1)    # prefix[:, m] = Σ_{j=1..m+1} log T_j

    ks = np.arange(k_min, k_max + 1)          # (Kk,)
    m = (ks - 1).astype(np.float64)           # 每个 k 贡献的比值个数 k-1
    # S[:, a] = Σ_{j=1..k-1} log(T_k/T_j) = (k-1)*log T_k - prefix(k-1)
    S = m[None, :] * L[:, ks - 1] - prefix[:, ks - 2]   # (N, Kk)

    weights = N * m                           # 每列 (k) 的总比值数 N*(k-1)
    final = float(weights.sum() / S.sum())    # 多 k 池化 MLE

    # 逐 k 估计量：d_hat(k) = (k-1) / mean_i S_i(k)
    d_by_k = m / S.mean(axis=0)

    # ---- 解析误差条（delta method，cluster-robust）----
    # 池化估计 d_hat = 1/mean_i(Z_i)，Z_i = Σ_k S_i(k)/Σ_k (k-1)，跨点 iid
    # （点内跨 k、跨 j 共享 T_k 的相关被 Z_i 的"簇"结构自动吸收）。
    # SE(d_hat) ≈ d_hat^2 * std(Z_i)/sqrt(N)；k=2 时退化为 d/sqrt(N)。
    # 注意"点独立"近似：真实散布实测放大 ~1.3-1.5 倍（见模块 docstring）。
    Z = S.sum(axis=1) / m.sum()                       # (N,)
    se_delta = float(final ** 2 * Z.std(ddof=1) / np.sqrt(N))
    V = S / m[None, :]                                # 每点每 k 的平均 log 比值
    se_by_k_delta = (d_by_k ** 2) * V.std(axis=0, ddof=1) / np.sqrt(N)

    std = float("nan")
    std_by_k = np.full(len(ks), np.nan)
    if n_bootstrap and int(n_bootstrap) > 1:
        rng = np.random.default_rng(seed)
        nb = int(n_bootstrap)
        finals = np.empty(nb)
        by_k = np.empty((nb, len(ks)))
        for b in range(nb):
            idx = rng.integers(0, N, size=N)
            Sb = S[idx]
            finals[b] = weights.sum() / Sb.sum()
            by_k[b] = m / Sb.mean(axis=0)
        std = float(np.std(finals, ddof=1))
        std_by_k = np.std(by_k, axis=0, ddof=1)

    return {
        "final": final,
        "std": std,
        "ks": ks.tolist(),
        "d_by_k": d_by_k.tolist(),
        "std_by_k": std_by_k.tolist(),
        "se_delta": se_delta,
        "se_by_k_delta": se_by_k_delta.tolist(),
        "n_zero": n_zero,
        "n_points": int(N),
    }


def compute_knn_mle_dimension(vecs, k_min=2, k_max=32, n_bootstrap=100,
                              seed=0, max_points=None, metric="euclidean",
                              cache_path=None, return_fit_data=False):
    """项目入口：向量矩阵 (N, D) → MacKay 修正 kNN-MLE 内蕴维度。

    与 pipeline 的对接约定（镜像 two_nn 分支）：
    - return_fit_data=True 时返回
      (final, std, ks, d_by_k, diag)，其中 (ks, d_by_k) 是画 d_hat(k)
      诊断曲线的拟合数据，diag 是可 json 序列化的 diagnostics 字典；
    - cache_path 缓存的是 (N', k_max) 距离矩阵。注意缓存与 max_points/
      seed 绑定：改动这两个参数后需删除旧缓存文件。

    k 范围自动截断：k_max 生效值 = min(k_max, N-1)；若 min(k_max, N-1)
    仍 < k_min 则抛 ValueError（点太少），由 pipeline 的 try/except 跳过。
    """
    vecs = np.asarray(vecs)
    N = len(vecs)
    if N < 3:
        raise ValueError(f"Too few points for kNN-MLE: N={N}")
    eff_k_max = int(min(k_max, N - 1))
    if eff_k_max < k_min:
        raise ValueError(
            f"Not enough points: N={N}, need N-1 >= k_min={k_min}")

    # 可选子采样：kNN 距离计算是 O(N^2)（小样本 sklearn brute/auto 足够，
    # 点数 >1e4 时建议设 max_points，或换 faiss）。
    if max_points and N > int(max_points):
        rng = np.random.default_rng(seed)
        keep = rng.choice(N, size=int(max_points), replace=False)
        vecs = vecs[keep]

    cache_path = Path(cache_path) if cache_path else None
    dist = None
    if cache_path and cache_path.exists():
        try:
            cached = np.load(cache_path)["dist"]
            if cached.ndim == 2 and cached.shape[1] >= eff_k_max \
                    and cached.shape[0] == len(vecs):
                dist = cached[:, :eff_k_max]
        except Exception:
            dist = None
    if dist is None:
        dist = _knn_distances(vecs, eff_k_max, metric=metric)
        if cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache_path, dist=dist)

    res = knn_mle_from_distances(dist, k_min=k_min, k_max=eff_k_max,
                                 n_bootstrap=n_bootstrap, seed=seed)
    if not np.isfinite(res["std"]):
        # n_bootstrap 未开启（0/1）时，std 降级为解析 delta-method 误差条，
        # 保证 errorbar 永远有值
        res["std"] = res["se_delta"]
    if return_fit_data:
        return res["final"], res["std"], res["ks"], res["d_by_k"], res
    return res["final"]

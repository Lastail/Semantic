#!/usr/bin/env python3
"""Data-collapse fitting for susceptibility results (v2: Chebyshev parametric scaling function).

Model (log space; LINEAR in gamma/nu and in the polynomial coefficients):
    ln chi(T, L) = (gamma/nu) * ln L  +  sum_{k=0}^{K} a_k * ChebT_k(z),
    x = t * L^(1/nu),  t = (T - Tc)/Tc,
    z = linear map of x onto [-1, 1] over the data x-window.

Fit strategy (no interpolation anywhere -- every raw data point enters the
residuals directly):
    * outer: 2D scan over (Tc, nu)   [coarse + 2 local refinement rounds]
    * inner: exact linear least squares for (gamma/nu, a_k) given (Tc, nu)
    * K chosen automatically as the smallest degree whose SSE is within 5%
      of the largest K tried (plateau rule); table printed.

Errors (delta method, as decided):
    * gamma/nu : exact covariance  sigma_hat^2 * (X^T X)^{-1}  from the
                 linear inner problem at the optimum;
    * Tc, nu   : 1D profile cost, 1-sigma = Delta-cost = 1 crossing, with
                 cost normalized by sigma_hat^2 = SSE_min / (n - p),
                 p = K + 3 (K+1 Chebyshev coeffs + gamma/nu + Tc + nu).
    * a drop-one-temperature stability line is printed as a DIAGNOSTIC only
      (it measures grid-coverage sensitivity, not statistical error).

Independent cross-check: chi_max(L) ~ L^(gamma/nu) log-log slope.

Power-law estimator suite (primary, assumption-free -- no scaling-function
parametrization at all; answers "the divergent function is a power law"):
    * peak drift   T*(L) = Tc + a*L^(-1/nu)      -> Tc, nu      (joint fit)
    * peak height  chi_max(L) ~ L^(gamma/nu)     -> gamma/nu
    * peak width   FWHM(L) ~ L^(-1/nu)           -> nu (independent)
Peaks are refined by log-parabola interpolation; sizes whose peak or
half-max crossings are clipped by fit_range are excluded from these fits
(with a printed warning).

Usage (same nohup form as run_susceptibility.py):
    nohup python -u scripts/run_fitting.py \
        --config configs/experiments/qwen32b_susceptibility.yaml \
        > logs/qwen32b_susceptibility_fitting.log 2>&1 &

All parameters live in the SAME experiment yaml, under an optional 'fss'
section (every key optional; missing section = all defaults):
    fss:
      fit_range: [1.2, 1.4]  # 只用此 T 区间内的数据 (推荐: 括住所有 L 的峰位和 Tc 的小区间)
      window: 8.0            # 幅度二次截断 (fit_range 给定后一般不触发)
      degree: 10             # Chebyshev 阶数上限 (plateau 规则自动往小取)
      n_grid: 60             # Tc 粗扫步数
      fix_nu: null           # 固定 nu (collapse 分支), 如 1.0
      fix_gamma_nu: null     # 固定 gamma/nu (collapse 分支), 如 1.75
      result: null           # chi 数据路径, 默认 <output.dir>/susceptibility.json
      out_dir: null          # 拟合输出目录, 默认 <output.dir>
"""
import argparse
import json
from pathlib import Path

import numpy as np
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import scienceplots
    plt.style.use(['science', 'no-latex'])
except ImportError:
    pass


# ==================== 数据加载 ====================

def load_curves(path, bias_fix=True):
    """susceptibility.json -> {L: (Ts_sorted, chis)}。

    bias_fix: 主脚本用样本均值估 center, E[chi_hat] = chi*(N-1)/N;
    按每格 n 乘 n/(n-1) 消掉这个已知 O(1/N) 偏置。
    """
    data = json.loads(Path(path).read_text())
    raw = {}
    for r in data:
        L = int(r['length'])
        raw.setdefault(L, {}).setdefault(float(r['temperature']), []).append(
            (float(r['susceptibility']), int(r.get('n', 0))))
    curves = {}
    for L, m in raw.items():
        Ts = np.array(sorted(m))
        chis = []
        for T in Ts:
            vals = m[T]
            chi = np.mean([v[0] for v in vals])
            n = max(v[1] for v in vals)
            if bias_fix and n > 1:
                chi *= n / (n - 1.0)
            chis.append(chi)
        curves[L] = (Ts, np.array(chis))
    return curves


def flatten(curves, window=8.0):
    """展平 + 拟合窗口截断: 只保留 ln chi > max(ln chi) - window 的点。

    深尾点会把 z 窗口撑得极宽, 主曲线特征被挤到 z 的一小角, 有限 K 的
    Chebyshev 分辨不开 -> 模型形式误差污染 gamma/nu (合成测试实测)。
    截断阈值只依赖数据本身 (与候选参数无关), 可预先确定。
    """
    lnL, T, lnchi = [], [], []
    for L, (Ts, chis) in curves.items():
        lnL.append(np.full(Ts.shape, np.log(L)))
        T.append(Ts)
        lnchi.append(np.log(np.maximum(chis, 1e-300)))
    lnL = np.concatenate(lnL); T = np.concatenate(T)
    lnchi = np.concatenate(lnchi)
    keep = lnchi > lnchi.max() - window
    if keep.sum() < 20:
        raise SystemExit(f'Fit window too small: only {keep.sum()} points kept '
                         f'(threshold ln chi > max - {window}). Increase fss.window in the yaml.')
    return {'lnL': lnL[keep], 'T': T[keep], 'lnchi': lnchi[keep],
            'n_dropped': int((~keep).sum())}


# ==================== 拟合核心 ====================

def fit_inner(flat, Tc, nu, K, fixed_gamma=None):
    """给定 (Tc, nu): 闭式线性解 (gamma/nu, a_k)。fixed_gamma 不为 None 时固定 gamma/nu。
    返回 None 表示不可解。"""
    if Tc <= 0 or nu <= 0:
        return None
    T, lnL, y = flat['T'], flat['lnL'], flat['lnchi']
    x = ((T - Tc) / Tc) * np.exp(lnL / nu)
    xlo, xhi = x.min(), x.max()
    if not np.isfinite(xlo) or xhi <= xlo:
        return None
    z = 2.0 * (x - xlo) / (xhi - xlo) - 1.0
    if fixed_gamma is not None:
        X = np.polynomial.chebyshev.chebvander(z, K)
        ya = y - fixed_gamma * lnL
        poly, _, rank, _ = np.linalg.lstsq(X, ya, rcond=None)
        if rank < K + 1:
            return None
        coef = np.concatenate([[fixed_gamma], poly])
        r = X @ poly - ya
    else:
        X = np.column_stack([lnL, np.polynomial.chebyshev.chebvander(z, K)])
        coef, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
        if rank < K + 2:
            return None
        r = X @ coef - y
    return {'coef': coef, 'sse': float(r @ r), 'xlo': xlo, 'xhi': xhi}


def scan(flat, K, fixed=None, coarse_steps=60, refine_steps=25):
    """外层 (Tc, nu) 粗扫 + 两轮局部细化。fixed: {'nu'|'gamma_nu': v or None}。
    fixed['nu'] 给定时 nu 网格退化为单点; fixed['gamma_nu'] 传入 fit_inner。"""
    fixed = fixed or {}
    fg = fixed.get('gamma_nu')
    fnu = fixed.get('nu')
    Ts = flat['T']
    span = Ts.max() - Ts.min()
    best = (np.inf, None, None, None)
    nu_g0 = [fnu] if fnu else np.geomspace(0.3, 4.0, 30)
    Tc_g0 = np.linspace(Ts.min() + 0.05 * span, Ts.max() - 0.05 * span, coarse_steps)
    for Tc in Tc_g0:
        for nu in nu_g0:
            f = fit_inner(flat, Tc, nu, K, fixed_gamma=fg)
            if f and f['sse'] < best[0]:
                best = (f['sse'], Tc, nu, f)
    for _ in range(2):
        sse0, Tc0, nu0, _ = best
        Tc_g = np.linspace(Tc0 - 0.02 * span, Tc0 + 0.02 * span, refine_steps)
        nu_g = [fnu] if fnu else np.geomspace(max(0.1, nu0 / 1.7), nu0 * 1.7, refine_steps)
        for Tc in Tc_g:
            for nu in nu_g:
                f = fit_inner(flat, Tc, nu, K, fixed_gamma=fg)
                if f and f['sse'] < best[0]:
                    best = (f['sse'], Tc, nu, f)
    return best


def choose_K(flat, k_list=(4, 6, 8, 10, 12, 14), fixed=None):
    """plateau 规则: 取 SSE 进入最优 5% 以内的最小 K。"""
    table = []
    for K in k_list:
        b = scan(flat, K, fixed=fixed)
        table.append((K, b[0], b[1], b[2]))
    sse_min = min(t[1] for t in table)
    chosen = next(K for K, s, _, _ in table if s <= 1.05 * sse_min)
    return chosen, table


# ==================== delta 误差 ====================

def profile_axis(flat, sse_min, sigma2, Tc0, nu0, span, axis, K, fixed=None):
    """1D profile cost (另一个非线性参数局部重扫), 归一化后找 Delta-cost=1 交点。
    fixed['nu'] 给定时 nu 轴 profile 无意义, 调用方跳过。"""
    fixed = fixed or {}
    fg = fixed.get('gamma_nu')
    fnu = fixed.get('nu')
    if axis == 'Tc':
        grid = np.linspace(Tc0 - 0.03 * span, Tc0 + 0.03 * span, 81)
        nu_grid = [fnu] if fnu else np.geomspace(max(0.1, nu0 / 3), nu0 * 3, 41)
    else:
        grid = np.geomspace(max(0.1, nu0 / 3), nu0 * 3, 81)
    center = Tc0 if axis == 'Tc' else nu0
    vals = []
    for g in grid:
        ss = []
        if axis == 'Tc':
            for nu in nu_grid:
                f = fit_inner(flat, g, nu, K, fixed_gamma=fg)
                if f:
                    ss.append(f['sse'])
        else:
            for Tc in np.linspace(Tc0 - 0.02 * span, Tc0 + 0.02 * span, 41):
                f = fit_inner(flat, Tc, g, K, fixed_gamma=fg)
                if f:
                    ss.append(f['sse'])
        vals.append(min(ss) if ss else np.inf)
    vals = np.array(vals)
    cn = (vals - sse_min) / sigma2
    imin = int(np.argmin(cn))
    lo = hi = None
    for i in range(len(grid) - 1):   # 从极小点向两侧找穿越 level=1
        a, b = cn[i], cn[i + 1]
        if not (np.isfinite(a) and np.isfinite(b)) or (a - 1.0) * (b - 1.0) > 0:
            continue
        x = grid[i] + (1.0 - a) / (b - a) * (grid[i + 1] - grid[i])
        if x < center:
            lo = x if lo is None else min(lo, x)
        elif x > center:
            hi = x if hi is None else max(hi, x)
    return grid, cn, lo, hi


# ==================== 幂律估计器套件 (无主曲线参数化) ====================

def apply_fit_range(curves, lo, hi):
    """只保留 T in [lo, hi] 的数据点 (主截断)。每条 L 至少留 3 点。"""
    out = {}
    for L, (Ts, chis) in curves.items():
        m = (Ts >= lo) & (Ts <= hi)
        if m.sum() >= 3:
            out[L] = (Ts[m], chis[m])
        else:
            print(f"[fit_range] L={L}: only {m.sum()} points in [{lo}, {hi}] -> dropped (need >= 3)")
    return out


def _quad_cross(Ts, ln, i, j, lv):
    """局部二次插值解 ln chi(T) = lv 在节点段 [Ts[i], Ts[j]] 内的根。
    线性插值在凹的 ln chi 上有随 L 增长的系统偏差 (MC 实测 FWHM 斜率偏 ~10%),
    二次插值对二次型精确。失败/无根时回退线性。"""
    n = len(Ts)
    if j - i != 1:
        return float(np.interp(lv, [ln[i], ln[j]], [Ts[i], Ts[j]]))
    idx = [i - 1, i, j] if i - 1 >= 0 else [i, j, j + 1]
    if idx[-1] >= n or len(set(idx)) < 3:
        return float(np.interp(lv, [ln[i], ln[j]], [Ts[i], Ts[j]]))
    xs = np.array([Ts[k] for k in idx])
    ys = np.array([ln[k] for k in idx])
    c2, c1, c0 = np.polyfit(xs, ys, 2)
    disc = c1 * c1 - 4 * c2 * (c0 - lv)
    if c2 == 0 or disc < 0:
        return float(np.interp(lv, [ln[i], ln[j]], [Ts[i], Ts[j]]))
    for r in ((-c1 - np.sqrt(disc)) / (2 * c2), (-c1 + np.sqrt(disc)) / (2 * c2)):
        if Ts[i] <= r <= Ts[j]:
            return float(r)
    return float(np.interp(lv, [ln[i], ln[j]], [Ts[i], Ts[j]]))


_F1Q = [(1, 3.31), (2, 1.94), (3, 1.56), (4, 1.42), (5, 1.34), (7, 1.24),
        (10, 1.16), (20, 1.09), (50, 1.03)]


def _delta1_level(dof):
    """profile 1σ 阈值 = F(1, dof) 的 68.3% 分位 (= t^2); 大 dof 收敛到 1。
    dof 小 (如 4 个尺寸拟 3 参) 时 Δcost=1 会严重低估误差。"""
    dof = max(int(dof), 1)
    pts = sorted([(1.0 / d, v) for d, v in _F1Q] + [(0.0, 1.0)])
    return float(np.interp(1.0 / dof, [p[0] for p in pts], [p[1] for p in pts]))


def peak_quantities(curves):
    """每条 L 曲线的峰量:
      T*:      峰位, 对数抛物线细化
      chi_max: 峰高, 同上细化
      W:       FWHM (半高两交点之差); 交点出界 (被 fit_range 截断) 则记 None
      clipped: 峰顶落在数据边界上 (fit_range 太窄) -> 从幂律拟合中剔除
    """
    out = {}
    for L, (Ts, chis) in sorted(curves.items()):
        k = int(np.argmax(chis))
        Tp, cp = float(Ts[k]), float(chis[k])
        if 0 < k < len(Ts) - 1:
            y0, y1, y2 = np.log(chis[k - 1]), np.log(chis[k]), np.log(chis[k + 1])
            den = y0 - 2 * y1 + y2
            if den != 0:
                h = Ts[1] - Ts[0]
                Tp = float(Ts[k] + 0.5 * (y0 - y2) / den * h)
                # 顶点值 y_v = y1 - b^2/(4a), b=(y2-y0)/2h, a=den/2h^2 -> 系数是 8*den
                cp = float(np.exp(y1 - (y2 - y0) ** 2 / (8.0 * den)))
        lni = np.log(np.maximum(chis, 1e-300))
        lv = np.log(0.5 * cp)
        kl = k
        while kl > 0 and lni[kl - 1] >= lv:
            kl -= 1
        kr = k
        while kr < len(Ts) - 1 and lni[kr + 1] >= lv:
            kr += 1
        W = None
        if kl > 0 and kr < len(Ts) - 1:
            tl = _quad_cross(Ts, lni, kl - 1, kl, lv)
            tr = _quad_cross(Ts, lni, kr, kr + 1, lv)
            W = tr - tl
        out[L] = {'T*': Tp, 'chi_max': cp, 'W': W,
                  'clipped': bool(k == 0 or k == len(Ts) - 1)}
    return out


def drift_fit(curves, pq):
    """T*(L) = Tc + a*L^(-1/nu): 给定 nu 线性解 (Tc, a), 外层扫 nu。
    峰位被 fit_range 截断的 L 剔除。"""
    pts = [(L, pq[L]['T*']) for L in sorted(pq) if not pq[L]['clipped']]
    if len(pts) < 3:
        return None
    Ls = np.array([p[0] for p in pts], float)
    Tst = np.array([p[1] for p in pts], float)

    def sse_at(nu):
        X = np.column_stack([np.ones_like(Ls), Ls ** (-1.0 / nu)])
        coef, _, rank, _ = np.linalg.lstsq(X, Tst, rcond=None)
        r = X @ coef - Tst
        return float(r @ r), coef

    best = (np.inf, None, None)
    for nu in np.geomspace(0.3, 4.0, 100):
        s, c = sse_at(nu)
        if s < best[0]:
            best = (s, nu, c)
    for _ in range(2):
        s0, nu0, _ = best
        for nu in np.geomspace(max(0.1, nu0 / 1.5), nu0 * 1.5, 60):
            s, c = sse_at(nu)
            if s < best[0]:
                best = (s, nu, c)
    sse, nu, coef = best
    n = len(Ls)
    sigma2 = sse / max(n - 3, 1)
    # nu 的 1σ 区间: profile SSE 的 Delta=1 区域; Tc 误差沿该山谷取 Tc(nu) 散布
    # (Tc 与 nu 强反相关, 固定 nu 处的线性协方差会严重低估 Tc 误差)
    grid = np.geomspace(max(0.1, nu / 3), nu * 3, 201)
    cn = np.full(grid.shape, np.inf)
    tc_valley = {}
    level = _delta1_level(n - 3)
    for i, nu2 in enumerate(grid):
        s, c = sse_at(nu2)
        cn[i] = (s - sse) / sigma2
        tc_valley[nu2] = c[0]
    inside = np.isfinite(cn) & (cn <= level)
    if inside.any():
        nu_lo = float(grid[inside].min())
        nu_hi = float(grid[inside].max())
        tc_vals = [tc_valley[g] for g in grid[inside]]
        tc_err = float((max(tc_vals) - min(tc_vals)) / 2.0)
    else:
        nu_lo = nu_hi = None
        X = np.column_stack([np.ones_like(Ls), Ls ** (-1.0 / nu)])
        cov = sigma2 * np.linalg.pinv(X.T @ X)
        tc_err = float(np.sqrt(max(cov[0, 0], 0.0)))
    return {'Tc': float(coef[0]), 'a': float(coef[1]), 'nu': float(nu),
            'Tc_err': tc_err, 'nu_lo': nu_lo, 'nu_hi': nu_hi,
            'sse': sse, 'n': n, 'fit_range_used': (float(Ls.min()), float(Ls.max()))}


def height_fit(curves, pq):
    """chi_max(L) ~ L^(gamma/nu): log-log 斜率 (峰高经对数抛物线细化)。"""
    pts = [(L, pq[L]['chi_max']) for L in sorted(pq) if not pq[L]['clipped']]
    if len(pts) < 3:
        return None
    Ls = np.array([p[0] for p in pts], float)
    cm = np.array([p[1] for p in pts], float)
    slope, intercept = np.polyfit(np.log(Ls), np.log(cm), 1)
    resid = np.log(cm) - (slope * np.log(Ls) + intercept)
    dof = max(len(Ls) - 2, 1)
    s_err = np.sqrt((resid ** 2).sum() / dof / ((np.log(Ls) - np.log(Ls).mean()) ** 2).sum())
    return {'gamma_nu': float(slope), 'err': float(s_err), 'n': len(pts)}


def width_fit(curves, pq):
    """FWHM(L) ~ L^(-1/nu): log-log 斜率取负倒数 -> 独立的 nu 估计。"""
    pts = [(L, pq[L]['W']) for L in sorted(pq)
           if pq[L]['W'] is not None and not pq[L]['clipped']]
    if len(pts) < 3:
        return None
    Ls = np.array([p[0] for p in pts], float)
    Ws = np.array([p[1] for p in pts], float)
    slope, intercept = np.polyfit(np.log(Ls), np.log(Ws), 1)
    if slope >= 0:
        return {'nu': None, 'err': None, 'slope': float(slope), 'n': len(pts)}
    resid = np.log(Ws) - (slope * np.log(Ls) + intercept)
    dof = max(len(Ls) - 2, 1)
    s_err = np.sqrt((resid ** 2).sum() / dof / ((np.log(Ls) - np.log(Ls).mean()) ** 2).sum())
    return {'nu': float(-1.0 / slope), 'err': float(s_err / slope ** 2),
            'slope': float(slope), 'n': len(pts)}


# ==================== collapse 分支的独立交叉验证 (chi_max 标度, 已被 height_fit 覆盖) ===


def plot_power_law(pq, drift, wfit, outdir):
    """峰位漂移与峰宽的幂律拟合图。"""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    # T*(L)
    ax = axes[0]
    Ls = np.array(sorted(pq), float)
    Tst = np.array([pq[L]['T*'] for L in sorted(pq)])
    ax.plot(Ls, Tst, 'o', markersize=6, label=r'$T^*(L)$ (refined)')
    if drift:
        Lg = np.linspace(Ls.min(), Ls.max(), 200)
        ax.plot(Lg, drift['Tc'] + drift['a'] * Lg ** (-1.0 / drift['nu']), '-',
                label=f"fit: $T_c$={drift['Tc']:.4f}, $\\nu$={drift['nu']:.3f}")
        ax.axhline(drift['Tc'], color='k', linestyle='--', linewidth=1,
                   label=f"$T_c$ = {drift['Tc']:.4f}")
    ax.set_xlabel('L'); ax.set_ylabel(r'$T^*$')
    ax.set_title(r'peak drift: $T^*(L)=T_c+aL^{-1/\nu}$')
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    # FWHM
    ax = axes[1]
    pts = sorted((L, pq[L]['W']) for L in pq if pq[L]['W'] is not None)
    if pts:
        Ls_w = np.array([p[0] for p in pts], float)
        Ws = np.array([p[1] for p in pts], float)
        ax.loglog(Ls_w, Ws, 'o', markersize=6, label=r'FWHM$(L)$')
        if wfit and wfit.get('nu'):
            Lg = np.linspace(Ls_w.min(), Ls_w.max(), 200)
            b = np.exp(np.mean(np.log(Ws) + (1.0 / wfit['nu']) * np.log(Ls_w)))
            ax.loglog(Lg, b * Lg ** (-1.0 / wfit['nu']), '-',
                      label=f"fit: $\\nu$={wfit['nu']:.3f} ± {wfit['err']:.3f}")
    ax.set_xlabel('L'); ax.set_ylabel('FWHM')
    ax.set_title(r'peak width: $\mathrm{FWHM}\sim L^{-1/\nu}$')
    ax.legend(fontsize=8); ax.grid(alpha=0.3, which='both')
    fig.tight_layout()
    fig.savefig(outdir / 'power_law_drift.pdf', bbox_inches='tight')
    plt.close(fig)
    print(f"[plot] Saved power-law drift/width to {outdir / 'power_law_drift.pdf'}")


# ==================== 图像 ====================

def plot_fit(curves, flat, best, K, outdir, rms):
    sse, Tc, nu, fit = best
    g = fit['coef'][0]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
    for L, (Ts, chis) in sorted(curves.items()):
        ax1.plot(Ts, chis, 'o-', markersize=4, label=f'L={L}')
        x = ((Ts - Tc) / Tc) * L ** (1.0 / nu)
        y = chis * L ** (-g)
        ax2.plot(x, y, 'o', markersize=4, label=f'L={L}')
    xs = np.linspace(fit['xlo'], fit['xhi'], 400)
    z = 2.0 * (xs - fit['xlo']) / (fit['xhi'] - fit['xlo']) - 1.0
    master = np.exp(np.polynomial.chebyshev.chebvander(z, K) @ fit['coef'][1:])
    ax2.plot(xs, master, 'k-', linewidth=1.5, label='scaling function')
    ax1.set_yscale('log'); ax2.set_yscale('log')
    ax1.set_xlabel('Temperature'); ax1.set_ylabel(r'$\chi$')
    ax1.set_title('Raw data'); ax1.legend(fontsize=8); ax1.grid(alpha=0.3)
    ax2.set_xlabel(r'$t\,L^{1/\nu}$'); ax2.set_ylabel(r'$\chi\,L^{-\gamma/\nu}$')
    ax2.set_title(f'Tc={Tc:.4f}, $\\nu$={nu:.4f}, $\\gamma/\\nu$={g:.4f}, rms={rms:.3g}')
    ax2.legend(fontsize=8); ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(outdir / 'collapse_fit.pdf', bbox_inches='tight')
    plt.close(fig)
    print(f"[plot] Saved collapse fit to {outdir / 'collapse_fit.pdf'}")


def plot_cost_map(flat, best, K, sigma2, outdir, coarse_steps=80):
    sse_min, Tc0, nu0, _ = best
    Ts = flat['T']
    span = Ts.max() - Ts.min()
    Tc_g = np.linspace(Ts.min() + 0.02 * span, Ts.max() - 0.02 * span, coarse_steps)
    nu_g = np.geomspace(max(0.15, nu0 / 3), nu0 * 3, 50)
    Z = np.full((len(nu_g), len(Tc_g)), np.nan)
    for i, nu in enumerate(nu_g):
        for j, Tc in enumerate(Tc_g):
            f = fit_inner(flat, Tc, nu, K)
            if f:
                Z[i, j] = f['sse']
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    pc = ax.pcolormesh(Tc_g, nu_g, np.log10(np.maximum(Z, 1e-300)),
                       shading='auto', cmap='viridis')
    ax.contour(Tc_g, nu_g, Z, levels=[sse_min + sigma2],
               colors='r', linewidths=1.5)
    ax.plot(Tc0, nu0, 'r*', markersize=14,
            label=f'best ({Tc0:.3f}, {nu0:.3f})')
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], color='r', lw=1.5,
                      label=r'$\Delta\mathrm{cost}=1$ (1$\sigma$)'),
               Line2D([0], [0], marker='*', color='r', lw=0,
                      markersize=12, label='best fit')]
    fig.colorbar(pc, ax=ax, label=r'$\log_{10}$ SSE')
    ax.set_xlabel('Tc'); ax.set_ylabel(r'$\nu$')
    ax.set_title('Cost surface (inner fit minimized)')
    ax.legend(handles=handles)
    fig.tight_layout()
    fig.savefig(outdir / 'collapse_cost_map.pdf', bbox_inches='tight')
    plt.close(fig)
    print(f"[plot] Saved cost map to {outdir / 'collapse_cost_map.pdf'}")


# ==================== 主流程 ====================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True,
                    help='experiment yaml (same file run_susceptibility.py uses)')
    args = ap.parse_args()

    ROOT = Path(__file__).resolve().parents[1]

    def resolve(p):
        p = Path(p).expanduser()
        return p if p.is_absolute() else ROOT / p

    cfg_path = resolve(args.config)
    cfg = yaml.safe_load(cfg_path.read_text()) or {}
    phys = cfg.get('physics') or {}
    if phys.get('observable') not in (None, 'susceptibility'):
        raise SystemExit(f"physics.observable={phys['observable']!r}, expected 'susceptibility'")
    fit_cfg = cfg.get('fss') or {}
    if 'output' not in cfg or 'dir' not in (cfg.get('output') or {}):
        raise SystemExit('output.dir missing in the yaml')

    out_dir = resolve(cfg['output']['dir'])
    result = resolve(fit_cfg['result']) if fit_cfg.get('result') else out_dir / 'susceptibility.json'
    outdir = resolve(fit_cfg['out_dir']) if fit_cfg.get('out_dir') else out_dir
    outdir.mkdir(parents=True, exist_ok=True)
    window = float(fit_cfg.get('window', 8.0))
    degree = int(fit_cfg.get('degree', 10))
    n_grid = int(fit_cfg.get('n_grid', 60))
    fixed = {'nu': fit_cfg.get('fix_nu'), 'gamma_nu': fit_cfg.get('fix_gamma_nu')}

    print(f"[config] {cfg_path}")
    print(f"[config] result={result}")
    print(f"[config] out={outdir}  window={window}  degree={degree}  n_grid={n_grid}  "
          f"fix_nu={fixed['nu']}  fix_gamma_nu={fixed['gamma_nu']}")
    if not result.exists():
        raise SystemExit(f'Result file not found: {result}\n'
                         f'(run run_susceptibility.py first, or set fss.result in the yaml)')

    curves = load_curves(result)
    fr = fit_cfg.get('fit_range')
    if fr:
        lo, hi = float(fr[0]), float(fr[1])
        n_before = sum(len(c[0]) for c in curves.values())
        curves = apply_fit_range(curves, lo, hi)
        n_after = sum(len(c[0]) for c in curves.values())
        print(f"[fit_range] keeping T in [{lo}, {hi}]: {n_before} -> {n_after} points")
        if not curves:
            raise SystemExit('fit_range left no usable data — widen it.')
    flat = flatten(curves, window=window)
    n = len(flat['T'])
    Ls = sorted(curves)
    print(f"[data] L = {Ls}, fit points = {n} (dropped {flat['n_dropped']} deep-tail points)")
    if len(Ls) < 2 or n < 30:
        raise SystemExit('Need >= 2 sizes and >= 30 points for parametric collapse fitting.')

    # --- K 选择 (plateau 规则) ---
    k_list = tuple(k for k in (4, 6, 8, 10, 12, 14) if k <= degree) or (degree,)
    K, k_table = choose_K(flat, k_list, fixed=fixed)
    print("[K scan] SSE by Chebyshev degree:")
    for k, s, _, _ in k_table:
        mark = ' <- chosen' if k == K else ''
        print(f"    K={k:>2}: SSE = {s:.5g}{mark}")

    # --- 全局拟合 ---
    best = scan(flat, K, fixed=fixed, coarse_steps=n_grid)
    sse, Tc, nu, fit = best
    p = K + 3
    sigma2 = sse / max(n - p, 1)
    g = fit['coef'][0]
    resid = flat['lnchi'] - _model_lnchi(flat, Tc, nu, K, fit)
    rms = float(np.sqrt(np.mean(resid ** 2)))
    print(f"[best] Tc={Tc:.4f}  nu={nu:.4f}  gamma/nu={g:.4f}  "
          f"SSE={sse:.5g}  rms(ln)={rms:.4g}")
    if rms > 0.05:
        print(f"[warn] rms(ln residual)={rms:.3g} is large: the master-curve features are "
              f"likely unresolved on the T grid (model-form error dominates). Densify T "
              f"sampling near the transition and/or enlarge fss.window; treat delta errors "
              f"with caution.")

    # --- delta 误差 ---
    span = flat['T'].max() - flat['T'].min()
    Xerr = {}
    for axis in ('Tc', 'nu'):
        if axis == 'nu' and fixed.get('nu'):
            Xerr[axis] = {'lo': nu, 'hi': nu, 'err_minus': 0.0, 'err_plus': 0.0}
            print(f"[delta] nu = {nu:.4f}  (fixed by config)")
            continue
        grid, cn, lo, hi = profile_axis(flat, sse, sigma2, Tc, nu, span, axis, K, fixed=fixed)
        v0 = Tc if axis == 'Tc' else nu
        elo = (v0 - lo) if lo is not None else None
        ehi = (hi - v0) if hi is not None else None
        Xerr[axis] = {'lo': lo, 'hi': hi, 'err_minus': elo, 'err_plus': ehi}
        fmt = lambda u: 'unbounded' if u is None else f'{u:.4f}'
        print(f"[delta] {axis} = {v0:.4f}  1sigma range: [{fmt(lo)}, {fmt(hi)}]")
    # gamma/nu: 线性内层问题的精确协方差
    if fixed.get('gamma_nu') is not None:
        g_err = 0.0
        print(f"[delta] gamma/nu = {g:.4f}  (fixed by config)")
    else:
        x = ((flat['T'] - Tc) / Tc) * np.exp(flat['lnL'] / nu)
        z = 2.0 * (x - fit['xlo']) / (fit['xhi'] - fit['xlo']) - 1.0
        X = np.column_stack([flat['lnL'], np.polynomial.chebyshev.chebvander(z, K)])
        cov = sigma2 * np.linalg.pinv(X.T @ X)
        g_err = float(np.sqrt(max(cov[0, 0], 0.0)))
        print(f"[delta] gamma/nu = {g:.4f} ± {g_err:.4f}  (linear covariance)")

    # --- 稳定性诊断 (非误差条) ---
    shifts = {'Tc': [], 'nu': [], 'gamma_nu': []}
    for Td in np.unique(flat['T']):
        keep = flat['T'] != Td
        sub = {k: v[keep] for k, v in flat.items() if k != 'n_dropped'}
        b = scan(sub, K, fixed=fixed, coarse_steps=20, refine_steps=11)
        if np.isfinite(b[0]):
            shifts['Tc'].append(b[1] - Tc)
            shifts['nu'].append(b[2] - nu)
            shifts['gamma_nu'].append(b[3]['coef'][0] - g)
    for k, v in shifts.items():
        if v:
            print(f"[stability] drop-one-T max|shift| {k}: {np.max(np.abs(v)):.4f}  (diagnostic only)")

    # --- 幂律估计器套件 (无主曲线参数化, 主估计) ---
    pq = peak_quantities(curves)
    clipped = [L for L in pq if pq[L]['clipped']]
    if clipped:
        print(f"[power-law] warn: peaks clipped by fit_range for L={clipped} -> "
              f"excluded from power-law fits; widen fss.fit_range to include all peak "
              f"positions (they shift with L)")
    drift = drift_fit(curves, pq)
    if drift:
        nu_rng = (f"{drift['nu_lo']:.4f}" if drift['nu_lo'] is not None else 'unbounded',
                  f"{drift['nu_hi']:.4f}" if drift['nu_hi'] is not None else 'unbounded')
        print(f"[power-law] peak drift  (T*=Tc+aL^-1/nu, n={drift['n']}): "
              f"Tc={drift['Tc']:.4f}±{drift['Tc_err']:.4f}  nu={drift['nu']:.4f} "
              f"1sigma=[{nu_rng[0]}, {nu_rng[1]}]")
    else:
        print("[power-law] peak drift: not enough unclipped sizes (>= 3 needed)")
    hfit = height_fit(curves, pq)
    if hfit:
        print(f"[power-law] peak height (chi_max~L^gamma/nu, n={hfit['n']}): "
              f"gamma/nu={hfit['gamma_nu']:.4f} ± {hfit['err']:.4f}")
    wfit = width_fit(curves, pq)
    if wfit:
        if wfit.get('nu'):
            print(f"[power-law] peak width  (FWHM~L^-1/nu, n={wfit['n']}): "
                  f"nu={wfit['nu']:.4f} ± {wfit['err']:.4f}")
        else:
            print(f"[power-law] peak width: slope {wfit['slope']:.4f} >= 0 -- FWHM not shrinking; "
                  f"check the data / fit_range")
    else:
        print("[power-law] peak width: not enough sizes with in-range half-max crossings")

    # --- collapse 分支的独立交叉验证 ---
    slope, s_err = (hfit['gamma_nu'], hfit['err']) if hfit else (float('nan'), float('nan'))
    print("[peaks] refined peak positions T*(L) (from power-law module):")
    for L in sorted(pq):
        print(f"    L={L:>5}: T* = {pq[L]['T*']:.4f}  chi_max = {pq[L]['chi_max']:.5g}"
              + ("  [clipped]" if pq[L]['clipped'] else ""))

    # --- 图像与摘要 ---
    plot_fit(curves, flat, best, K, outdir, rms)
    plot_cost_map(flat, best, K, sigma2, outdir)
    plot_power_law(pq, drift, wfit, outdir)

    summary = {
        'config': str(cfg_path),
        'best': {'Tc': Tc, 'nu': nu, 'gamma_nu': g},
        'delta_errors': {'Tc': Xerr['Tc'], 'nu': Xerr['nu'], 'gamma_nu': g_err},
        'fixed': {k: v for k, v in fixed.items() if v is not None},
        'K': K, 'K_scan': [(k, s) for k, s, _, _ in k_table],
        'SSE': sse, 'sigma2_hat': sigma2, 'rms_ln_residual': rms,
        'power_law': {'drift': drift, 'height': hfit, 'width': wfit,
                      'peaks': {str(L): pq[L] for L in pq}},
        'fit_range': [float(fr[0]), float(fr[1])] if fr else None,
        'peaks': {str(L): pq[L]['T*'] for L in pq},
        'n_points': n, 'window': window,
    }
    out = outdir / 'collapse_fit.json'
    tmp = Path(str(out) + '.tmp')
    tmp.write_text(json.dumps(summary, indent=2))
    tmp.replace(out)
    print(f"[done] summary -> {out}")


def _model_lnchi(flat, Tc, nu, K, fit):
    x = ((flat['T'] - Tc) / Tc) * np.exp(flat['lnL'] / nu)
    z = 2.0 * (x - fit['xlo']) / (fit['xhi'] - fit['xlo']) - 1.0
    return (fit['coef'][0] * flat['lnL']
            + np.polynomial.chebyshev.chebvander(z, K) @ fit['coef'][1:])


if __name__ == '__main__':
    main()

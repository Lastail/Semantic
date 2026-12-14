#!/usr/bin/env python3
"""Data-collapse fitting for susceptibility results (v3: B-spline parametric scaling function).

Model (log space; LINEAR in gamma/nu and in the polynomial coefficients):
    ln chi(T, L) = (gamma/nu) * ln L  +  sum_{k=0}^{K} a_k * B-spline_k(z),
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
                 p = K + 3 (K+1 B-spline coeffs + gamma/nu + Tc + nu).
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
      fit_range: [1.2, 1.4]  # 只用此 T 区间内的数据
      window: 8.0            # 幅度二次截断
      degree: 10             # B-spline 基函数数量上限 (建议 10)
      n_grid: 60             # Tc 粗扫步数
      bin_size: 1            # 相邻 T 点分箱均值
      fix_nu: null           # 固定 nu
      fix_gamma_nu: null     # 固定 gamma/nu
      result: null           # chi 数据路径
      out_dir: null          # 拟合输出目录
"""
import argparse
import json
from pathlib import Path

import numpy as np
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.interpolate import BSpline

try:
    import scienceplots
    plt.style.use(['science', 'no-latex'])
except ImportError:
    pass


# ==================== 数据加载 ====================

def load_curves(path, bias_fix=True):
    """susceptibility.json -> {L: (Ts_sorted, chis)}。"""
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
    """展平 + 拟合窗口截断。"""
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


# ==================== 拟合核心 (B样条插值基) ====================

def get_bspline_basis(z, n_basis, degree=3):
    """生成 B 样条基矩阵 (局部插值基, 增加边界钳制)。"""
    degree = min(degree, n_basis - 1)
    if degree < 1:
        return None

    zmin, zmax = -1.0, 1.0
    # 强行钳制 z 在 [-1, 1] 之间，防止边界浮点溢出
    z = np.clip(z, zmin, zmax) 
    
    n_internal = n_basis - degree - 1
    if n_internal < 0:
        n_internal = 0
        
    if n_internal > 0:
        internal_knots = np.linspace(zmin, zmax, n_internal + 2)[1:-1]
    else:
        internal_knots = np.array([])
        
    # 边界重复 degree + 1 次
    knots = np.concatenate(([zmin]*(degree+1), internal_knots, [zmax]*(degree+1)))
    actual_basis = len(knots) - degree - 1
    
    X = np.zeros((len(z), actual_basis))
    for i in range(actual_basis):
        c = np.zeros(actual_basis)
        c[i] = 1.0
        spl = BSpline(knots, c, degree, extrapolate=False)
        X[:, i] = spl(z)
        
    X = np.nan_to_num(X, nan=0.0)
    return X


def fit_inner(flat, Tc, nu, K, fixed_gamma=None):
    """给定 (Tc, nu): 闭式线性解 (gamma/nu, a_k)。"""
    if Tc <= 0 or nu <= 0:
        return None
    T, lnL, y = flat['T'], flat['lnL'], flat['lnchi']
    x = ((T - Tc) / Tc) * np.exp(lnL / nu)
    xlo, xhi = x.min(), x.max()
    if not np.isfinite(xlo) or xhi <= xlo:
        return None
    z = 2.0 * (x - xlo) / (xhi - xlo) - 1.0
    
    X_poly = get_bspline_basis(z, K, degree=3)
    if X_poly is None:
        return None
        
    if fixed_gamma is not None:
        X = X_poly
        ya = y - fixed_gamma * lnL
        poly, _, rank, _ = np.linalg.lstsq(X, ya, rcond=None)
        # B样条允许一定程度的秩亏 (局部无数据), 只要不低于 80% 即可
        if rank < X.shape[1] * 0.8:
            return None
        coef = np.concatenate([[fixed_gamma], poly])
        r = X @ poly - ya
    else:
        X = np.column_stack([lnL, X_poly])
        coef, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
        if rank < X.shape[1] * 0.8:
            return None
        r = X @ coef - y
    return {'coef': coef, 'sse': float(r @ r), 'xlo': xlo, 'xhi': xhi, 'degree': 3}


def scan(flat, K, fixed=None, coarse_steps=60, refine_steps=25):
    """外层 (Tc, nu) 粗扫 + 两轮局部细化。"""
    fixed = fixed or {}
    fg = fixed.get('gamma_nu')
    fnu = fixed.get('nu')
    Ts = flat['T']
    span = Ts.max() - Ts.min()
    best = (np.inf, None, None, None)
    nu_g0 = [fnu] if fnu else np.geomspace(0.3, 4.0, 30)
    Tc_g0 = np.linspace(Ts.min() + 0.4 * span, Ts.max() - 0.4 * span, coarse_steps)
    # Tc_g0 = np.linspace(1.3, 1.45, coarse_steps)    
    for Tc in Tc_g0:
        for nu in nu_g0:
            f = fit_inner(flat, Tc, nu, K, fixed_gamma=fg)
            if f and f['sse'] < best[0]:
                best = (f['sse'], Tc, nu, f)
                
    # 如果粗扫全挂了，返回 inf 避免后面的减法类型错误
    if best[1] is None:
        return np.inf, None, None, None
        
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


def choose_K(flat, k_list=(6, 8, 10, 12, 14), fixed=None):
    """plateau 规则: 取 SSE 进入最优 5% 以内的最小 K。"""
    table = []
    for K in k_list:
        b = scan(flat, K, fixed=fixed)
        # 如果某个 K 彻底崩了 (SSE=inf)，将其剔除
        if np.isfinite(b[0]):
            table.append((K, b[0], b[1], b[2]))
            
    if not table:
        raise SystemExit("All K scans failed (SSE=inf). Check data quality or fit range.")
        
    sse_min = min(t[1] for t in table)
    chosen = next(K for K, s, _, _ in table if s <= 1.05 * sse_min)
    return chosen, table


# ==================== delta 误差 ====================

def profile_axis(flat, sse_min, sigma2, Tc0, nu0, span, axis, K, fixed=None):
    """1D profile cost 扫描。"""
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
    lo = hi = None
    for i in range(len(grid) - 1):
        a, b = cn[i], cn[i + 1]
        if not (np.isfinite(a) and np.isfinite(b)) or (a - 1.0) * (b - 1.0) > 0:
            continue
        x = grid[i] + (1.0 - a) / (b - a) * (grid[i + 1] - grid[i])
        if x < center:
            lo = x if lo is None else min(lo, x)
        elif x > center:
            hi = x if hi is None else max(hi, x)
    return grid, cn, lo, hi


# ==================== 幂律估计器套件 ====================

def apply_fit_range(curves, lo, hi):
    """只保留 T in [lo, hi] 的数据点。"""
    out = {}
    for L, (Ts, chis) in curves.items():
        m = (Ts >= lo) & (Ts <= hi)
        if m.sum() >= 3:
            out[L] = (Ts[m], chis[m])
        else:
            print(f"[fit_range] L={L}: only {m.sum()} points in [{lo}, {hi}] -> dropped (need >= 3)")
    return out


def bin_curves(curves, b):
    """相邻 b 个 T 点合并为一格。"""
    if b <= 1:
        return curves, None
    out, err = {}, {}
    for L, (Ts, chis) in curves.items():
        starts = list(range(0, len(Ts), b))
        Tb = np.array([Ts[i:i + b].mean() for i in starts])
        cb = np.array([chis[i:i + b].mean() for i in starts])
        eb = np.full(len(starts), np.nan)
        for j, i in enumerate(starts):
            k = len(chis[i:i + b])
            if k >= 2:
                eb[j] = chis[i:i + b].std(ddof=1) / np.sqrt(k)
        out[L] = (Tb, cb)
        err[L] = eb
    return out, err


def _quad_cross(Ts, ln, i, j, lv):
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
    dof = max(int(dof), 1)
    pts = sorted([(1.0 / d, v) for d, v in _F1Q] + [(0.0, 1.0)])
    return float(np.interp(1.0 / dof, [p[0] for p in pts], [p[1] for p in pts]))


def peak_quantities(curves):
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


# ==================== 图像 ====================

def plot_power_law(pq, drift, wfit, outdir):
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0))
    cm_ = plt.get_cmap("viridis")
    ax = axes[0]
    Ls = np.array(sorted(pq), float)
    Tst = np.array([pq[L]['T*'] for L in sorted(pq)])
    ax.plot(Ls, Tst, 'o', ms=4, color=cm_(0.3), label=r'$T^*(L)$ (refined)')
    if drift:
        Lg = np.linspace(Ls.min(), Ls.max(), 200)
        ax.plot(Lg, drift['Tc'] + drift['a'] * Lg ** (-1.0 / drift['nu']),
                'k-', lw=1.2, label=f"fit: $\\nu$={drift['nu']:.3f}")
        ax.axhline(drift['Tc'], color='0.4', ls='--', lw=0.8,
                   label=f"$T_c$={drift['Tc']:.4f}")
    ax.set_xlabel('L')
    ax.set_ylabel(r'$T^*$')
    ax.text(0.03, 0.92, '(a)', transform=ax.transAxes, fontweight='bold')
    ax.legend(frameon=False, fontsize=8, loc='upper right')
    
    ax = axes[1]
    pts = sorted((L, pq[L]['W']) for L in pq if pq[L]['W'] is not None)
    if pts:
        Ls_w = np.array([p[0] for p in pts], float)
        Ws = np.array([p[1] for p in pts], float)
        ax.loglog(Ls_w, Ws, 'o', ms=4, color=cm_(0.7), label=r'$\mathrm{FWHM}(L)$')
        if wfit and wfit.get('nu'):
            Lg = np.linspace(Ls_w.min(), Ls_w.max(), 200)
            b = np.exp(np.mean(np.log(Ws) + (1.0 / wfit['nu']) * np.log(Ls_w)))
            ax.loglog(Lg, b * Lg ** (-1.0 / wfit['nu']), 'k-', lw=1.2,
                      label=f"fit: $\\nu$={wfit['nu']:.3f}±{wfit['err']:.3f}")
    ax.set_xlabel('L')
    ax.set_ylabel('FWHM')
    ax.text(0.03, 0.92, '(b)', transform=ax.transAxes, fontweight='bold')
    ax.legend(frameon=False, fontsize=8, loc='upper right')
    fig.tight_layout()
    fig.savefig(outdir / 'power_law_drift.pdf', bbox_inches='tight')
    plt.close(fig)


def plot_fit(curves, flat, best, K, outdir, rms, window=8.0, err=None, raw=None):
    sse, Tc, nu, fit = best
    g = fit['coef'][0]
    cm_ = plt.get_cmap('viridis')
    Ls_sorted = sorted(curves)
    colors = {L: cm_(i / max(len(Ls_sorted) - 1, 1)) for i, L in enumerate(Ls_sorted)}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.0))

    chi_all = [c for L in Ls_sorted for c in curves[L][1]]
    ln_max = np.log(max(max(chi_all), 1e-300))
    thr = ln_max - window

    if max(chi_all) / max(min(chi_all), 1e-300) > 30:
        ax1.set_yscale('log')
    if raw is not None:
        for L in Ls_sorted:
            ax1.plot(raw[L][0], raw[L][1], '.', ms=1.5, color='0.78',
                     alpha=0.55, zorder=1, lw=0)
    for L in Ls_sorted:
        Ts, chis = curves[L]
        if err is not None:
            e = np.where(np.isfinite(err[L]), err[L], 0.0)
            ax1.errorbar(Ts, chis, yerr=e, fmt='o-', ms=3, lw=1, elinewidth=1,
                         capsize=2, color=colors[L], label=f'{L}', zorder=2)
        else:
            ax1.plot(Ts, chis, 'o-', ms=3, lw=1, color=colors[L], label=f'{L}')
    ax1.axvline(Tc, ls='--', c='k', lw=0.8)
    ax1.set_xlabel('T')
    ax1.set_ylabel(r'$\chi$')
    ax1.legend(frameon=False, fontsize=8, loc='upper right', title='L', title_fontsize=8)

    ax2.axvspan(fit['xlo'], fit['xhi'], color='0.88', zorder=0)
    yvals = []
    for L in Ls_sorted:
        Ts, chis = curves[L]
        x = ((Ts - Tc) / Tc) * L ** (1.0 / nu)
        y = chis * L ** (-g)
        yvals += list(y)
        inw = np.log(np.maximum(chis, 1e-300)) > thr
        if err is None:
            for xi, yi, ci in zip(x, y, np.log(np.maximum(chis, 1e-300))):
                if ci > thr:
                    ax2.plot(xi, yi, 'o', ms=3.5, color=colors[L])
                else:
                    ax2.plot(xi, yi, 'o', ms=4, mfc='none', mec=colors[L], alpha=0.45)
        else:
            eb = np.where(np.isfinite(err[L]), err[L], 0.0) * L ** (-g)
            if inw.any():
                ax2.errorbar(x[inw], y[inw], yerr=eb[inw], fmt='o', ms=3.5,
                             color=colors[L], elinewidth=1, capsize=2, zorder=2)
            if (~inw).any():
                ax2.errorbar(x[~inw], y[~inw], yerr=eb[~inw], fmt='o', ms=4,
                             mfc='none', mec=colors[L], alpha=0.45,
                             elinewidth=1, capsize=2, zorder=2)
                             
    xs = np.linspace(fit['xlo'], fit['xhi'], 400)
    z = 2.0 * (xs - fit['xlo']) / (fit['xhi'] - fit['xlo']) - 1.0
    
    X_plot = get_bspline_basis(z, K, degree=fit.get('degree', 3))
    master = np.exp(X_plot @ fit['coef'][1:])
    ax2.plot(xs, master, 'k-', lw=1.5, label='master')
    
    if max(yvals) / max(min(yvals), 1e-300) > 30:
        ax2.set_yscale('log')
    ax2.set_xlabel(r'$t\,L^{1/\nu}$')
    ax2.set_ylabel(r'$\chi\,L^{-\gamma/\nu}$')
    ax2.set_xlim(fit['xlo'] - 0.05 * (fit['xhi'] - fit['xlo']),
                 fit['xhi'] + 0.05 * (fit['xhi'] - fit['xlo']))
    ax2.text(0.97, 0.95,
             f'$T_c$={Tc:.4f}\n$\\nu$={nu:.4f}\n$\\gamma/\\nu$={g:.4f}\nK={K}  rms={rms:.3g}',
             transform=ax2.transAxes, fontsize=8,
             ha='right', va='top',
             bbox=dict(boxstyle='round', fc='white', ec='0.7', alpha=0.9))
    ax2.legend(frameon=False, fontsize=8, loc='upper left')
    fig.tight_layout()
    fig.savefig(outdir / 'collapse_fit.pdf', bbox_inches='tight')
    plt.close(fig)
    print(f"[plot] Saved collapse fit to {outdir / 'collapse_fit.pdf'}")


def plot_cost_map(flat, best, K, sigma2, outdir, coarse_steps=80):
    sse_min, Tc0, nu0, _ = best
    if Tc0 is None or nu0 is None:
        print("[warn] Skip cost map plotting due to empty best fit.")
        return
        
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
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    pc = ax.pcolormesh(Tc_g, nu_g, np.log10(np.maximum(Z, 1e-300)),
                       shading='auto', cmap='viridis')
    ax.contour(Tc_g, nu_g, Z, levels=[sse_min + sigma2], colors='r', linewidths=1.5)
    ax.plot(Tc0, nu0, 'r*', ms=14)
    handles = [Line2D([0], [0], color='r', lw=1.5,
                      label=r'$\Delta\mathrm{cost}=1$ (1$\sigma$)'),
               Line2D([0], [0], marker='*', color='r', lw=0, markersize=12,
                      label=f'best ({Tc0:.3f}, {nu0:.3f})')]
    fig.colorbar(pc, ax=ax, label=r'$\log_{10}$ SSE')
    ax.set_xlabel(r'$T_c$')
    ax.set_ylabel(r'$\nu$')
    ax.legend(handles=handles, frameon=False, fontsize=8, loc='upper right')
    fig.tight_layout()
    fig.savefig(outdir / 'collapse_cost_map.pdf', bbox_inches='tight')
    plt.close(fig)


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
    bin_size = int(fit_cfg.get('bin_size', 1))
    fixed = {'nu': fit_cfg.get('fix_nu'), 'gamma_nu': fit_cfg.get('fix_gamma_nu')}

    print(f"[config] {cfg_path}")
    print(f"[config] result={result}")
    print(f"[config] out={outdir}  window={window}  degree={degree}  n_grid={n_grid}  "
          f"bin_size={bin_size}  fix_nu={fixed['nu']}  fix_gamma_nu={fixed['gamma_nu']}")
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
    if bin_size > 1:
        nb0 = sum(len(c[0]) for c in curves.values())
        curves_raw = curves
        curves, bin_err = bin_curves(curves, bin_size)
        nb1 = sum(len(c[0]) for c in curves.values())
        print(f"[bin] bin_size={bin_size}: {nb0} -> {nb1} points "
              f"(相邻 {bin_size} 点均值分箱; 误差棒=箱内 SEM, 噪声~1/sqrt({bin_size}))")
    else:
        curves_raw, bin_err = None, None
    flat = flatten(curves, window=window)
    n = len(flat['T'])
    Ls = sorted(curves)
    print(f"[data] L = {Ls}, fit points = {n} (dropped {flat['n_dropped']} deep-tail points)")
    if len(Ls) < 2 or n < 30:
        raise SystemExit('Need >= 2 sizes and >= 30 points for parametric collapse fitting.')

    # 👇 关键修改：B样条基础起步必须 6，否则低阶极易秩亏报错
    k_list = tuple(k for k in (6, 8, 10, 12, 14) if k <= degree) or (degree,)
    K, k_table = choose_K(flat, k_list, fixed=fixed)
    print("[K scan] SSE by B-spline degrees:")
    for k, s, _, _ in k_table:
        mark = ' <- chosen' if k == K else ''
        print(f"    K={k:>2}: SSE = {s:.5g}{mark}")

    best = scan(flat, K, fixed=fixed, coarse_steps=n_grid)
    sse, Tc, nu, fit = best
    if Tc is None:
        raise SystemExit("Global fit failed to find any valid solution. Check data/bin/range.")
        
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
        
    if fixed.get('gamma_nu') is not None:
        g_err = 0.0
        print(f"[delta] gamma/nu = {g:.4f}  (fixed by config)")
    else:
        x = ((flat['T'] - Tc) / Tc) * np.exp(flat['lnL'] / nu)
        z = 2.0 * (x - fit['xlo']) / (fit['xhi'] - fit['xlo']) - 1.0
        X_poly = get_bspline_basis(z, K, degree=fit.get('degree', 3))
        X = np.column_stack([flat['lnL'], X_poly])
        cov = sigma2 * np.linalg.pinv(X.T @ X)
        g_err = float(np.sqrt(max(cov[0, 0], 0.0)))
        print(f"[delta] gamma/nu = {g:.4f} ± {g_err:.4f}  (linear covariance)")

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

    print("[peaks] refined peak positions T*(L) (from power-law module):")
    for L in sorted(pq):
        print(f"    L={L:>5}: T* = {pq[L]['T*']:.4f}  chi_max = {pq[L]['chi_max']:.5g}"
              + ("  [clipped]" if pq[L]['clipped'] else ""))

    plot_fit(curves, flat, best, K, outdir, rms, window, err=bin_err, raw=curves_raw)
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
        'n_points': n, 'window': window, 'bin_size': bin_size,
    }
    out = outdir / 'collapse_fit.json'
    tmp = Path(str(out) + '.tmp')
    tmp.write_text(json.dumps(summary, indent=2))
    tmp.replace(out)
    print(f"[done] summary -> {out}")


def _model_lnchi(flat, Tc, nu, K, fit):
    x = ((flat['T'] - Tc) / Tc) * np.exp(flat['lnL'] / nu)
    z = 2.0 * (x - fit['xlo']) / (fit['xhi'] - fit['xlo']) - 1.0
    X_poly = get_bspline_basis(z, K, degree=fit.get('degree', 3))
    return (fit['coef'][0] * flat['lnL'] + X_poly @ fit['coef'][1:])


if __name__ == '__main__':
    main()
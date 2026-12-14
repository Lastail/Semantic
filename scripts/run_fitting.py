#!/usr/bin/env python3
"""Data-collapse fitting for susceptibility results (v3: peak_ratio cutoff)."""
import argparse
import json
from pathlib import Path

import numpy as np
import yaml

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap

try:
    import scienceplots
    plt.style.use(['science', 'no-latex'])
except ImportError:
    pass

# ==================== 全局字体/线宽设置（不依赖 LaTeX） ====================
# 关闭 LaTeX 渲染，改用 Matplotlib 内置 math 字体（无需安装 LaTeX 即可正常显示公式）
plt.rcParams['text.usetex'] = False
plt.rcParams['mathtext.fontset'] = 'stix'      # 公式字体，接近 Times 风格
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif']

# 放大并加粗字体
plt.rcParams['font.size'] = 15
plt.rcParams['axes.titlesize'] = 17
plt.rcParams['axes.labelsize'] = 17
plt.rcParams['axes.labelweight'] = 'bold'
plt.rcParams['xtick.labelsize'] = 14
plt.rcParams['ytick.labelsize'] = 14
plt.rcParams['legend.fontsize'] = 13
plt.rcParams['legend.title_fontsize'] = 14
plt.rcParams['figure.titlesize'] = 18

# 加粗坐标轴与刻度
plt.rcParams['axes.linewidth'] = 1.8
plt.rcParams['xtick.major.width'] = 1.6
plt.rcParams['ytick.major.width'] = 1.6
plt.rcParams['xtick.major.size'] = 6
plt.rcParams['ytick.major.size'] = 6

# 加粗线条与数据点
plt.rcParams['lines.linewidth'] = 2.2
plt.rcParams['lines.markersize'] = 7


# ==================== 数据加载 ====================
def load_curves(path, bias_fix=True):
    """susceptibility.json -> (curves, sigmas)。"""
    data = json.loads(Path(path).read_text())
    raw = {}
    for r in data:
        L = int(r['length'])
        raw.setdefault(L, {}).setdefault(float(r['temperature']), []).append(
            (float(r['susceptibility']), int(r.get('n', 0)), r.get('sigma')))

    curves, sigmas = {}, {}
    any_sig = False
    for L, m in raw.items():
        Ts = np.array(sorted(m))
        chis, sgs = [], []
        for T in Ts:
            vals = m[T]
            chi = np.mean([v[0] for v in vals])
            n = max(v[1] for v in vals)
            svals = [v[2] for v in vals]
            if all(s is not None for s in svals):
                s = float(np.sqrt(sum(sv ** 2 for sv in svals)) / len(svals))
                any_sig = True
            else:
                s = np.nan
            if bias_fix and n > 1:
                chi *= n / (n - 1.0)
                if np.isfinite(s):
                    s *= n / (n - 1.0)
            chis.append(chi)
            sgs.append(s)
        curves[L] = (Ts, np.array(chis))
        sigmas[L] = (Ts, np.array(sgs))
    return curves, (sigmas if any_sig else None)


def flatten(curves, window=8.0, sig=None):
    """展平 + 拟合窗口截断 + 计算对数空间误差。"""
    lnL, T, lnchi, S = [], [], [], []
    for L, (Ts, chis) in curves.items():
        lnL.append(np.full(Ts.shape, np.log(L)))
        T.append(Ts)
        lnchi.append(np.log(np.maximum(chis, 1e-300)))
        if sig is not None and L in sig:
            S.append(sig[L][1])
        else:
            S.append(np.full(Ts.shape, np.nan))
    lnL = np.concatenate(lnL); T = np.concatenate(T)
    lnchi = np.concatenate(lnchi); S = np.concatenate(S)

    keep = lnchi > lnchi.max() - window
    if keep.sum() < 20:
        raise SystemExit(f'Fit window too small: only {keep.sum()} points kept '
                         f'(threshold ln chi > max - {window}). Increase fss.window in the yaml.')
    s_keep = S[keep]
    chi_keep = np.exp(lnchi[keep])
    s_log = s_keep / chi_keep
    sig_flat = s_log if (np.all(np.isfinite(s_log)) and np.all(s_log > 0)) else None
    return {'lnL': lnL[keep], 'T': T[keep], 'lnchi': lnchi[keep], 'sig': sig_flat,
            'n_dropped': int((~keep).sum())}


def apply_peak_ratio(curves, ratio, sig=None):
    """核心修改: 只保留 chi > ratio * chi_max 的数据点。"""
    if ratio is None or ratio <= 0:
        return curves, sig
    out, out_sig = {}, {}
    for L, (Ts, chis) in curves.items():
        if len(chis) == 0:
            continue
        chi_max = np.max(chis)
        m = chis >= ratio * chi_max
        if m.sum() >= 3:
            out[L] = (Ts[m], chis[m])
            if sig is not None and L in sig:
                out_sig[L] = (Ts[m], sig[L][1][m])
        else:
            print(f"[peak_ratio] Warning: L={L} has <3 points after ratio={ratio} cutoff. Dropped.")
    return out, (out_sig if (sig is not None and out_sig) else None)


# ==================== 拟合核心 ====================
def fit_inner(flat, Tc, nu, K, fixed_gamma=None):
    """给定 (Tc, nu): 闭式线性解 (gamma/nu, a_k)。执行加权最小二乘 (WLS)。"""
    if Tc <= 0 or nu <= 0:
        return None
    T, lnL, y = flat['T'], flat['lnL'], flat['lnchi']
    x = ((T - Tc) / Tc) * np.exp(lnL / nu)
    xlo, xhi = x.min(), x.max()
    if not np.isfinite(xlo) or xhi <= xlo:
        return None
    z = 2.0 * (x - xlo) / (xhi - xlo) - 1.0

    sig = flat.get('sig')
    if sig is not None:
        w = 1.0 / (sig ** 2)
        sqrt_w = np.sqrt(w)
    else:
        sqrt_w = None

    if fixed_gamma is not None:
        X = np.polynomial.chebyshev.chebvander(z, K)
        ya = y - fixed_gamma * lnL
        X_w = X * sqrt_w[:, None] if sqrt_w is not None else X
        ya_w = ya * sqrt_w if sqrt_w is not None else ya
        poly, _, rank, _ = np.linalg.lstsq(X_w, ya_w, rcond=None)
        if rank < K + 1:
            return None
        coef = np.concatenate([[fixed_gamma], poly])
        r = X @ poly - ya
    else:
        X = np.column_stack([lnL, np.polynomial.chebyshev.chebvander(z, K)])
        X_w = X * sqrt_w[:, None] if sqrt_w is not None else X
        y_w = y * sqrt_w if sqrt_w is not None else y
        coef, _, rank, _ = np.linalg.lstsq(X_w, y_w, rcond=None)
        if rank < K + 2:
            return None
        r = X @ coef - y

    if sqrt_w is not None:
        sse = float(np.sum((r * sqrt_w) ** 2))
    else:
        sse = float(r @ r)
    return {'coef': coef, 'sse': sse, 'xlo': xlo, 'xhi': xhi}


def scan(flat, K, fixed=None, coarse_steps=60, refine_steps=25):
    """外层 (Tc, nu) 粗扫 + 两轮局部细化。"""
    fixed = fixed or {}
    fg = fixed.get('gamma_nu')
    fnu = fixed.get('nu')
    Ts = flat['T']
    span = Ts.max() - Ts.min()

    best = (np.inf, None, None, None)
    nu_g0 = [fnu] if fnu else np.geomspace(0.3, 4.0, 30)
    Tc_g0 = np.linspace(Ts.min() + 0.1 * span, Ts.max() - 0.1 * span, coarse_steps)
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


# ==================== Fisher 全参数误差 ====================
def fisher_covariance(flat, Tc, nu, K, fit, sigma2, fixed=None):
    fixed = fixed or {}
    T, lnL, y = flat['T'], flat['lnL'], flat['lnchi']
    a = fit['coef'][1:]

    x = ((T - Tc) / Tc) * np.exp(lnL / nu)
    z = 2.0 * (x - fit['xlo']) / (fit['xhi'] - fit['xlo']) - 1.0
    sc = 2.0 / (fit['xhi'] - fit['xlo'])
    dz_dTc = sc * (-(T / Tc ** 2) * np.exp(lnL / nu))
    dz_dnu = sc * (-x * lnL / nu ** 2)

    Tv = np.polynomial.chebyshev.chebvander(z, K)
    dT = np.column_stack([np.polynomial.chebyshev.Chebyshev.basis(k).deriv()(z)
                          for k in range(K + 1)])
    dm_dz = dT @ a

    colnames, cols = [], []
    if not fixed.get('Tc'):
        colnames.append('Tc'); cols.append(dm_dz * dz_dTc)
    if not fixed.get('nu'):
        colnames.append('nu'); cols.append(dm_dz * dz_dnu)
    if fixed.get('gamma_nu') is None:
        colnames.append('gamma_nu'); cols.append(lnL)
    for k in range(K + 1):
        colnames.append(f'a{k}'); cols.append(Tv[:, k])
    J = np.column_stack(cols)
    n, p = len(T), len(colnames)

    sig = flat.get('sig')
    if sig is not None:
        w = 1.0 / sig ** 2
        cov = np.linalg.pinv((J * w[:, None]).T @ J)
        resid = y - _model_lnchi(flat, Tc, nu, K, fit)
        chi2_dof = float(np.sum(resid ** 2 * w)) / max(n - p, 1)
        mode = (f'weighted (per-point bootstrap sigma, absolute; '
                f'chi2/dof = {chi2_dof:.2f})')
    else:
        cov = sigma2 * np.linalg.pinv(J.T @ J)
        chi2_dof = None
        mode = 'uniform (sigma2_hat = SSE/(n-p) from residuals)'
    return cov, colnames, mode, chi2_dof


# ==================== delta 误差 ====================
def profile_axis(flat, sse_min, sigma2, Tc0, nu0, span, axis, K, fixed=None):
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
def bin_curves(curves, b, sig=None):
    if b <= 1:
        return curves, None, sig
    out, err, sg = {}, {}, {}
    for L, (Ts, chis) in curves.items():
        starts = list(range(0, len(Ts), b))
        Tb = np.array([Ts[i:i + b].mean() for i in starts])
        cb = np.array([chis[i:i + b].mean() for i in starts])
        eb = np.full(len(starts), np.nan)
        for j, i in enumerate(starts):
            k = len(chis[i:i + b])
            if k >= 2:
                eb[j] = chis[i:i + b].std(ddof=1) / np.sqrt(k)
        if sig is not None and L in sig:
            s0 = sig[L][1]
            sb = np.full(len(starts), np.nan)
            for j, i in enumerate(starts):
                seg = s0[i:i + b]
                if np.all(np.isfinite(seg)) and len(seg) >= 1:
                    sb[j] = np.sqrt(np.sum(seg ** 2)) / len(seg)
            sg[L] = (Tb, sb)
        else:
            sg[L] = (Tb, np.full(len(starts), np.nan))
        out[L] = (Tb, cb)
        err[L] = eb
    return out, err, sg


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
            'Tc_err': tc_err, 'nu_lo': nu_lo, 'nu_hi': nu_hi, 'sse': sse, 'n': n,
            'fit_range_used': (float(Ls.min()), float(Ls.max()))}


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
    cmap_custom = LinearSegmentedColormap.from_list(
        "custom_red", ["#4A90E2", "#00BFFF", "#FFA500", "#FF0000"]
    )
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.4))

    ax = axes[0]
    Ls = np.array(sorted(pq), float)
    Tst = np.array([pq[L]['T*'] for L in sorted(pq)])
    cvals = np.linspace(0, 1, len(Ls)) if len(Ls) > 1 else [1.0]
    ax.scatter(Ls, Tst, c=cvals, cmap=cmap_custom, s=60, zorder=3,
               label=r'$T^*(L)$ (refined)')
    if drift:
        Lg = np.linspace(Ls.min(), Ls.max(), 200)
        ax.plot(Lg, drift['Tc'] + drift['a'] * Lg ** (-1.0 / drift['nu']), 'k-',
                lw=2.5, label=f"fit: $\\nu$={drift['nu']:.3f}")
        ax.axhline(drift['Tc'], color='0.4', ls='--', lw=1.6,
                   label=f"$T_c$={drift['Tc']:.4f}")
    ax.set_xlabel('L')
    ax.set_ylabel(r'$T^*$')
    ax.text(0.03, 0.92, '(a)', transform=ax.transAxes, fontweight='bold', fontsize=16)
    ax.legend(frameon=False, fontsize=13, loc='upper right')

    ax = axes[1]
    pts = sorted((L, pq[L]['W']) for L in pq if pq[L]['W'] is not None)
    if pts:
        Ls_w = np.array([p[0] for p in pts], float)
        Ws = np.array([p[1] for p in pts], float)
        cvals_w = np.linspace(0, 1, len(Ls_w)) if len(Ls_w) > 1 else [1.0]
        ax.scatter(Ls_w, Ws, c=cvals_w, cmap=cmap_custom, s=60, zorder=3,
                   label=r'$\mathrm{FWHM}(L)$')
        ax.set_xscale('log')
        ax.set_yscale('log')
        if wfit and wfit.get('nu'):
            Lg = np.linspace(Ls_w.min(), Ls_w.max(), 200)
            b = np.exp(np.mean(np.log(Ws) + (1.0 / wfit['nu']) * np.log(Ls_w)))
            ax.loglog(Lg, b * Lg ** (-1.0 / wfit['nu']), 'k-', lw=2.5,
                      label=f"fit: $\\nu$={wfit['nu']:.3f}±{wfit['err']:.3f}")
    ax.set_xlabel('L')
    ax.set_ylabel('FWHM')
    ax.text(0.03, 0.92, '(b)', transform=ax.transAxes, fontweight='bold', fontsize=16)
    ax.legend(frameon=False, fontsize=13, loc='upper right')

    fig.tight_layout()
    fig.savefig(outdir / 'power_law_drift.pdf', bbox_inches='tight')
    plt.close(fig)
    print(f"[plot] Saved power-law drift/width to {outdir / 'power_law_drift.pdf'}")


def plot_fit(curves, flat, best, K, outdir, rms, window=8.0, err=None, raw=None,
             perr=None, sig_all=None):
    sse, Tc, nu, fit = best
    g = fit['coef'][0]
    cmap_custom = LinearSegmentedColormap.from_list(
        "custom_red", ["#4A90E2", "#00BFFF", "#FFA500", "#FF0000"]
    )
    Ls_sorted = sorted(curves)
    n_L = len(Ls_sorted)
    color_vals = np.linspace(0, 1, n_L) if n_L > 1 else [1.0]
    colors = {L: cmap_custom(val) for L, val in zip(Ls_sorted, color_vals)}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.4))

    chi_all = [c for L in Ls_sorted for c in curves[L][1]]
    ln_max = np.log(max(max(chi_all), 1e-300))
    thr = ln_max - window

    if max(chi_all) / max(min(chi_all), 1e-300) > 30:
        ax1.set_yscale('log')

    if raw is not None:
        for L in Ls_sorted:
            ax1.plot(raw[L][0], raw[L][1], '.', ms=2.5, color='0.78', alpha=0.55,
                     zorder=1, lw=0)

    for L in Ls_sorted:
        Ts, chis = curves[L]
        if err is not None and L in err:
            e = np.where(np.isfinite(err[L]), err[L], 0.0)
        elif sig_all is not None and L in sig_all:
            e = np.where(np.isfinite(sig_all[L][1]), sig_all[L][1], 0.0)
        else:
            e = None
        if e is not None:
            ax1.errorbar(Ts, chis, yerr=e, fmt='o-', ms=6, lw=2.2, elinewidth=1.6,
                         capsize=3, color=colors[L], label=f'{L}', zorder=2)
        else:
            ax1.plot(Ts, chis, 'o-', ms=6, lw=2.2, color=colors[L], label=f'{L}')

    ax1.axvline(Tc, ls='--', c='k', lw=1.6)
    ax1.set_xlabel('T')
    ax1.set_ylabel(r'$\chi$')
    ax1.legend(frameon=False, fontsize=13, loc='upper right', title='L',
               title_fontsize=14)

    ax2.axvspan(fit['xlo'], fit['xhi'], color='0.88', zorder=0)
    yvals = []
    for L in Ls_sorted:
        Ts, chis = curves[L]
        x = ((Ts - Tc) / Tc) * L ** (1.0 / nu)
        y = chis * L ** (-g)
        yvals += list(y)
        inw = np.log(np.maximum(chis, 1e-300)) > thr
        if err is not None and L in err:
            eb = np.where(np.isfinite(err[L]), err[L], 0.0) * L ** (-g)
        elif sig_all is not None and L in sig_all:
            eb = np.where(np.isfinite(sig_all[L][1]), sig_all[L][1], 0.0) * L ** (-g)
        else:
            eb = None
        if eb is None:
            for xi, yi, ci in zip(x, y, np.log(np.maximum(chis, 1e-300))):
                if ci > thr:
                    ax2.plot(xi, yi, 'o', ms=6, color=colors[L])
                else:
                    ax2.plot(xi, yi, 'o', ms=7, mfc='none', mec=colors[L], alpha=0.45)
        else:
            if inw.any():
                ax2.errorbar(x[inw], y[inw], yerr=eb[inw], fmt='o', ms=6,
                             color=colors[L], elinewidth=1.6, capsize=3, zorder=2)
            if (~inw).any():
                ax2.errorbar(x[~inw], y[~inw], yerr=eb[~inw], fmt='o', ms=7,
                             mfc='none', mec=colors[L], alpha=0.45, elinewidth=1.6,
                             capsize=3, zorder=2)

    xs = np.linspace(fit['xlo'], fit['xhi'], 400)
    z = 2.0 * (xs - fit['xlo']) / (fit['xhi'] - fit['xlo']) - 1.0
    master = np.exp(np.polynomial.chebyshev.chebvander(z, K) @ fit['coef'][1:])
    ax2.plot(xs, master, 'k-', lw=2.8, label='master')

    if max(yvals) / max(min(yvals), 1e-300) > 30:
        ax2.set_yscale('log')
    ax2.set_xlabel(r'$t\,L^{1/\nu}$')
    ax2.set_ylabel(r'$\chi\,L^{-\gamma/\nu}$')
    ax2.set_xlim(fit['xlo'] - 0.02 * (fit['xhi'] - fit['xlo']),
                 fit['xhi'] + 0.05 * (fit['xhi'] - fit['xlo']))

    # 图例放右下角（空白区），不再与曲线冲突
    ax2.legend(frameon=False, fontsize=13, loc='upper right')

    # ===== 拟合参数框：放到整张图下方 =====
    if perr is not None:
        box = (f'$T_c$={Tc:.4f}$\\pm${perr["Tc"]:.4f}    '
               f'$\\nu$={nu:.4f}$\\pm${perr["nu"]:.4f}    '
               f'$\\gamma/\\nu$={g:.4f}$\\pm${perr["gamma_nu"]:.4f}    '
               f'K={K}  rms={rms:.3g} (Fisher 1$\\sigma$)')
    else:
        box = (f'$T_c$={Tc:.4f}    $\\nu$={nu:.4f}    $\\gamma/\\nu$={g:.4f}    '
               f'K={K}  rms={rms:.3g}')

    fig.tight_layout(rect=[0, 0.03, 1, 1])   # 底部留 8% 空间给参数框
    fig.text(0.5, 0.01, box, ha='center', va='bottom',
             fontsize=14, fontweight='bold')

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

    fig, ax = plt.subplots(figsize=(8.5, 5.8))
    pc = ax.pcolormesh(Tc_g, nu_g, np.log10(np.maximum(Z, 1e-300)),
                       shading='auto', cmap='viridis')
    ax.contour(Tc_g, nu_g, Z, levels=[sse_min + sigma2], colors='r', linewidths=2.2)
    ax.plot(Tc0, nu0, 'r*', ms=16)

    handles = [Line2D([0], [0], color='r', lw=2.2,
                      label=r'$\Delta\mathrm{cost}=1$ (1$\sigma$)'),
               Line2D([0], [0], marker='*', color='r', lw=0, markersize=14,
                      label=f'best ({Tc0:.3f}, {nu0:.3f})')]
    fig.colorbar(pc, ax=ax, label=r'$\log_{10}$ SSE')
    ax.set_xlabel(r'$T_c$')
    ax.set_ylabel(r'$\nu$')
    ax.legend(handles=handles, frameon=False, fontsize=13, loc='upper right')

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

    cfg_sizes = phys.get('sizes', [])
    if cfg_sizes:
        cfg_sizes = sorted(map(int, cfg_sizes))

    out_dir = resolve(cfg['output']['dir'])
    result = resolve(fit_cfg['result']) if fit_cfg.get('result') else out_dir / 'susceptibility.json'
    outdir = resolve(fit_cfg['out_dir']) if fit_cfg.get('out_dir') else out_dir
    outdir.mkdir(parents=True, exist_ok=True)

    window = float(fit_cfg.get('window', 8.0))
    degree = int(fit_cfg.get('degree', 10))
    n_grid = int(fit_cfg.get('n_grid', 60))
    bin_size = int(fit_cfg.get('bin_size', 1))
    fixed = {'nu': fit_cfg.get('fix_nu'), 'gamma_nu': fit_cfg.get('fix_gamma_nu')}
    peak_ratio = fit_cfg.get('peak_ratio')
    if peak_ratio is not None:
        peak_ratio = float(peak_ratio)

    print(f"[config] {cfg_path}")
    print(f"[config] result={result}")
    print(f"[config] out={outdir} window={window} degree={degree} n_grid={n_grid} "
          f"bin_size={bin_size} peak_ratio={peak_ratio} fix_nu={fixed['nu']} "
          f"fix_gamma_nu={fixed['gamma_nu']}")

    if not result.exists():
        raise SystemExit(f'Result file not found: {result}\n'
                         f'(run run_susceptibility.py first, or set fss.result in the yaml)')

    curves, sig_all = load_curves(result)

    if cfg_sizes:
        extra = [L for L in curves if L not in cfg_sizes]
        if extra:
            print(f"[config] Warning: found L={extra} in JSON not listed in physics.sizes. "
                  f"Ignoring them.")
        for L in extra:
            del curves[L]
            if sig_all is not None and L in sig_all:
                del sig_all[L]
        missing = [L for L in cfg_sizes if L not in curves]
        if missing:
            print(f"[config] Warning: configured L={missing} are missing from the result "
                  f"file. They will not be used.")
    if len(curves) < 2:
        raise SystemExit(f"Need >= 2 sizes to fit. Only found {list(curves.keys())} "
                         f"after filtering by physics.sizes.")

    if sig_all is not None:
        n_sig = int(sum(np.isfinite(sig_all[L][1]).sum() for L in sig_all))
        print(f"[sigma] bootstrap sigma available at {n_sig} points "
              f"(Fisher errors will use them as absolute weights)")
    else:
        print("[sigma] no bootstrap sigma in JSON -> Fisher errors use "
              "uniform sigma2_hat mode (enable physics.bootstrap and re-run "
              "run_susceptibility.py for absolute errors)")

    # ========================================================
    # 核心修改：在截断之前提取 peak_quantities，避免半高数据被切掉
    # ========================================================
    pq = peak_quantities(curves)

    # 核心修改：替换原有的 fit_range，改用 peak_ratio 截断
    if peak_ratio is not None:
        n_before = sum(len(c[0]) for c in curves.values())
        curves, sig_all = apply_peak_ratio(curves, peak_ratio, sig=sig_all)
        n_after = sum(len(c[0]) for c in curves.values())
        print(f"[peak_ratio] keeping chi > {peak_ratio} * chi_max: "
              f"{n_before} -> {n_after} points")
        if cfg_sizes:
            dropped_by_range = [L for L in cfg_sizes if L not in curves]
            if dropped_by_range:
                print(f"[peak_ratio] Warning: L={dropped_by_range} were dropped because "
                      f"they have <3 points after cutoff.")
        if not curves:
            raise SystemExit(f'peak_ratio={peak_ratio} left no usable data — lower it.')
    else:
        print("[peak_ratio] not specified, using all points within window.")

    if bin_size > 1:
        nb0 = sum(len(c[0]) for c in curves.values())
        curves_raw = curves
        curves, bin_err, sig_all = bin_curves(curves, bin_size, sig=sig_all)
        nb1 = sum(len(c[0]) for c in curves.values())
        print(f"[bin] bin_size={bin_size}: {nb0} -> {nb1} points "
              f"(相邻 {bin_size} 点均值分箱; 误差棒=箱内 SEM, 噪声~1/sqrt({bin_size}))")
    else:
        curves_raw, bin_err = None, None

    flat = flatten(curves, window=window, sig=sig_all)
    n = len(flat['T'])
    Ls = sorted(curves)
    print(f"[data] L = {Ls}, fit points = {n} (dropped {flat['n_dropped']} deep-tail points)")

    if len(Ls) < 2 or n < 30:
        raise SystemExit('Need >= 2 sizes and >= 30 points for parametric collapse fitting.')

    k_list = tuple(k for k in (4, 6, 8, 10, 12, 14) if k <= degree) or (degree,)
    K, k_table = choose_K(flat, k_list, fixed=fixed)
    print("[K scan] SSE by Chebyshev degree:")
    for k, s, _, _ in k_table:
        mark = ' <- chosen' if k == K else ''
        print(f"  K={k:>2}: SSE = {s:.5g}{mark}")

    best = scan(flat, K, fixed=fixed, coarse_steps=n_grid)
    sse, Tc, nu, fit = best
    p = K + 3
    sigma2 = sse / max(n - p, 1)
    g = fit['coef'][0]
    resid = flat['lnchi'] - _model_lnchi(flat, Tc, nu, K, fit)
    rms = float(np.sqrt(np.mean(resid ** 2)))
    print(f"[best] Tc={Tc:.4f} nu={nu:.4f} gamma/nu={g:.4f} "
          f"SSE={sse:.5g} rms(ln)={rms:.4g}")
    if rms > 0.05:
        print(f"[warn] rms(ln residual)={rms:.3g} is large: the master-curve features are "
              f"likely unresolved on the T grid (model-form error dominates). Densify T "
              f"sampling near the transition and/or enlarge fss.window; treat delta errors "
              f"with caution.")

    cov, colnames, fmode, chi2_dof = fisher_covariance(flat, Tc, nu, K, fit, sigma2, fixed)
    diag = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    idx = {nm: i for i, nm in enumerate(colnames)}
    perr = {'Tc': float(diag[idx['Tc']]) if 'Tc' in idx else 0.0,
            'nu': float(diag[idx['nu']]) if 'nu' in idx else 0.0,
            'gamma_nu': float(diag[idx['gamma_nu']]) if 'gamma_nu' in idx else 0.0}
    print(f"[fisher] mode: {fmode}")
    print(f"[fisher] Tc={Tc:.4f}±{perr['Tc']:.4f} nu={nu:.4f}±{perr['nu']:.4f} "
          f"gamma/nu={g:.4f}±{perr['gamma_nu']:.4f}")

    corr_names = [nm for nm in ('Tc', 'nu', 'gamma_nu') if nm in idx]
    C3 = None
    if len(corr_names) >= 2:
        ii = [idx[a] for a in corr_names]
        d3 = diag[ii]
        C3 = cov[np.ix_(ii, ii)] / np.sqrt(np.outer(d3, d3))
        print("[fisher] correlation:")
        print("           " + " ".join(f"{a:>9}" for a in corr_names))
        for a, row in zip(corr_names, C3):
            print(f"  {a:>8} " + " ".join(f"{v:9.3f}" for v in row))
        if chi2_dof is not None and chi2_dof > 1.3:
            print(f"[fisher] warn: chi2/dof = {chi2_dof:.2f} >> 1 -> model-form error exceeds "
                  f"bootstrap sigma; scale all Fisher errors by sqrt(chi2/dof) = "
                  f"{np.sqrt(chi2_dof):.2f}")

    span = flat['T'].max() - flat['T'].min()
    Xerr = {}
    for axis in ('Tc', 'nu'):
        if axis == 'nu' and fixed.get('nu'):
            Xerr[axis] = {'lo': nu, 'hi': nu, 'err_minus': 0.0, 'err_plus': 0.0}
            print(f"[delta] nu = {nu:.4f} (fixed by config)")
            continue
        grid, cn, lo, hi = profile_axis(flat, sse, sigma2, Tc, nu, span, axis, K,
                                        fixed=fixed)
        v0 = Tc if axis == 'Tc' else nu
        elo = (v0 - lo) if lo is not None else None
        ehi = (hi - v0) if hi is not None else None
        Xerr[axis] = {'lo': lo, 'hi': hi, 'err_minus': elo, 'err_plus': ehi}
        fmt = lambda u: 'unbounded' if u is None else f'{u:.4f}'
        print(f"[delta] {axis} = {v0:.4f} 1sigma range: [{fmt(lo)}, {fmt(hi)}]")

    if fixed.get('gamma_nu') is not None:
        g_err = 0.0
        print(f"[delta] gamma/nu = {g:.4f} (fixed by config)")
    else:
        x = ((flat['T'] - Tc) / Tc) * np.exp(flat['lnL'] / nu)
        z = 2.0 * (x - fit['xlo']) / (fit['xhi'] - fit['xlo']) - 1.0
        X = np.column_stack([flat['lnL'],
                             np.polynomial.chebyshev.chebvander(z, K)])
        covg = sigma2 * np.linalg.pinv(X.T @ X)
        g_err = float(np.sqrt(max(covg[0, 0], 0.0)))
        print(f"[delta] gamma/nu = {g:.4f} ± {g_err:.4f} (linear covariance)")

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
            print(f"[stability] drop-one-T max|shift| {k}: {np.max(np.abs(v)):.4f} "
                  f"(diagnostic only)")

    clipped = [L for L in pq if pq[L]['clipped']]
    if clipped:
        print(f"[power-law] warn: peaks clipped by data boundary for L={clipped} -> "
              f"excluded from power-law fits; widen data T-range to include all peak "
              f"positions.")

    drift = drift_fit(curves, pq)
    if drift:
        nu_rng = (f"{drift['nu_lo']:.4f}" if drift['nu_lo'] is not None else 'unbounded',
                  f"{drift['nu_hi']:.4f}" if drift['nu_hi'] is not None else 'unbounded')
        print(f"[power-law] peak drift (T*=Tc+aL^-1/nu, n={drift['n']}): "
              f"Tc={drift['Tc']:.4f}±{drift['Tc_err']:.4f} nu={drift['nu']:.4f} "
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
            print(f"[power-law] peak width (FWHM~L^-1/nu, n={wfit['n']}): "
                  f"nu={wfit['nu']:.4f} ± {wfit['err']:.4f}")
        else:
            print(f"[power-law] peak width: slope {wfit['slope']:.4f} >= 0 -- FWHM not "
                  f"shrinking; check the data / peak_ratio")
    else:
        print("[power-law] peak width: not enough sizes with in-range half-max crossings")

    slope, s_err = (hfit['gamma_nu'], hfit['err']) if hfit else (float('nan'), float('nan'))
    print("[peaks] refined peak positions T*(L) (from power-law module):")
    for L in sorted(pq):
        print(f"  L={L:>5}: T* = {pq[L]['T*']:.4f} chi_max = {pq[L]['chi_max']:.5g}"
              + (" [clipped]" if pq[L]['clipped'] else ""))

    plot_fit(curves, flat, best, K, outdir, rms, window, err=bin_err, raw=curves_raw,
             perr=perr, sig_all=sig_all)
    plot_cost_map(flat, best, K, sigma2, outdir)
    plot_power_law(pq, drift, wfit, outdir)

    corr_out = ({a: {b: float(C3[ia, ib]) for ib, b in enumerate(corr_names)}
                 for ia, a in enumerate(corr_names)} if C3 is not None else {})

    summary = {
        'config': str(cfg_path),
        'best': {'Tc': Tc, 'nu': nu, 'gamma_nu': g},
        'fisher_errors': {'mode': fmode, 'errors': perr, 'chi2_dof': chi2_dof,
                          'correlation': corr_out},
        'delta_errors': {'Tc': Xerr['Tc'], 'nu': Xerr['nu'], 'gamma_nu': g_err},
        'fixed': {k: v for k, v in fixed.items() if v is not None},
        'K': K,
        'K_scan': [(k, s) for k, s, _, _ in k_table],
        'SSE': sse,
        'sigma2_hat': sigma2,
        'rms_ln_residual': rms,
        'power_law': {'drift': drift, 'height': hfit, 'width': wfit,
                      'peaks': {str(L): pq[L] for L in pq}},
        'peak_ratio': peak_ratio,
        'peaks': {str(L): pq[L]['T*'] for L in pq},
        'n_points': n,
        'window': window,
        'bin_size': bin_size,
    }
    out = outdir / 'collapse_fit.json'
    tmp = Path(str(out) + '.tmp')
    tmp.write_text(json.dumps(summary, indent=2))
    tmp.replace(out)
    print(f"[done] summary -> {out}")


def _model_lnchi(flat, Tc, nu, K, fit):
    x = ((flat['T'] - Tc) / Tc) * np.exp(flat['lnL'] / nu)
    z = 2.0 * (x - fit['xlo']) / (fit['xhi'] - fit['xlo']) - 1.0
    return (fit['coef'][0] * flat['lnL'] +
            np.polynomial.chebyshev.chebvander(z, K) @ fit['coef'][1:])


if __name__ == '__main__':
    main()

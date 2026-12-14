import os, numpy as np, matplotlib.pyplot as plt
from scipy.optimize import minimize
from numpy.polynomial import Chebyshev
from matplotlib.colors import LinearSegmentedColormap

# ==================== 全局字体/线宽设置 ====================
plt.rcParams['text.usetex'] = False
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif']
plt.rcParams['font.size'] = 15
plt.rcParams['axes.titlesize'] = 17
plt.rcParams['axes.labelsize'] = 17
plt.rcParams['axes.labelweight'] = 'bold'
plt.rcParams['xtick.labelsize'] = 14
plt.rcParams['ytick.labelsize'] = 14
plt.rcParams['legend.fontsize'] = 13
plt.rcParams['axes.linewidth'] = 1.8
plt.rcParams['xtick.major.width'] = 1.6
plt.rcParams['ytick.major.width'] = 1.6
plt.rcParams['lines.linewidth'] = 2.2
plt.rcParams['lines.markersize'] = 6

# 鲜艳配色: 蓝 -> 青 -> 橙 -> 红
CMAP_CUSTOM = LinearSegmentedColormap.from_list(
    "custom_red", ["#4A90E2", "#00BFFF", "#FFA500", "#FF0000"]
)


def perform_data_collapse(outcomes, output_fig_path, guess_Tc=1.4, guess_nu=1.0,
                          guess_xi=0.0, poly_degrees=[5, 6, 7, 8], L_subsets=None,
                          bin_size=1, fix_Tc=None):
    """数据坍缩主函数（仅样式更新，逻辑与原版一致）."""
    L_vals = sorted(outcomes.keys())

    if isinstance(poly_degrees, int):
        poly_degrees = [poly_degrees]
    if isinstance(poly_degrees, str):
        try:
            poly_degrees = [int(x.strip()) for x in poly_degrees.strip("[]").split(",") if x.strip()]
        except Exception:
            poly_degrees = [5]

    def _bin_data(temps, ids, stds=None, b_size=1):
        if b_size <= 1:
            return temps, ids, stds
        n = len(temps)
        n_bins = n // b_size
        bt, bi, bs = [], [], []
        for i in range(n_bins):
            s = i * b_size
            e = s + b_size
            bt.append(np.mean(temps[s:e]))
            bi.append(np.mean(ids[s:e]))
            if stds is not None:
                bs.append(np.sqrt(np.sum(np.array(stds[s:e])**2)) / b_size)
        if n % b_size > 0:
            s = n_bins * b_size
            bt.append(np.mean(temps[s:]))
            bi.append(np.mean(ids[s:]))
            if stds is not None:
                bs.append(np.sqrt(np.sum(np.array(stds[s:])**2)) / (n - s))
        return np.array(bt), np.array(bi), (np.array(bs) if stds is not None else None)

    raw_temps, raw_ids = [], []
    binned_temps, binned_ids, binned_stds = [], [], []
    for L in L_vals:
        d = outcomes[L]
        temps = np.array(d['temps'])
        ids_arr = np.array(d['ids'])
        stds_arr = np.array(d.get('stds')) if 'stds' in d else None
        idx = np.argsort(temps)
        temps, ids_arr = temps[idx], ids_arr[idx]
        if stds_arr is not None:
            stds_arr = stds_arr[idx]
        raw_temps.append(temps)
        raw_ids.append(ids_arr)
        bt, bi, bs = _bin_data(temps, ids_arr, stds_arr, bin_size)
        binned_temps.append(bt)
        binned_ids.append(bi)
        binned_stds.append(bs)

    def fit_polynomial_chebyshev(x_data, y_data, degree):
        mask = np.isfinite(x_data) & np.isfinite(y_data)
        x_clean, y_clean = x_data[mask], y_data[mask]
        if len(x_clean) < degree + 1:
            return None, None, 1e9
        coefs = Chebyshev.fit(x_clean, y_clean, degree)
        y_fit = coefs(x_clean)
        residual = np.sqrt(np.sum((y_clean - y_fit)**2)) / np.sqrt(np.sum(y_clean**2))
        return coefs, y_fit, residual

    def compute_and_optimize_residuals(params, poly_degree, L_subset):
        if fix_Tc is not None:
            nu, xi = params
            Tc = fix_Tc
        else:
            Tc, nu, xi = params
        if nu <= 0 or Tc <= 0:
            return 1e9
        all_x, all_y = [], []
        for i, L in enumerate(L_vals):
            if L not in L_subset:
                continue
            temps = binned_temps[i]
            ids_arr = binned_ids[i]
            t = (temps - Tc) / Tc
            x = L ** (1.0 / nu) * t
            y_scaled = ids_arr / (L ** xi)
            mask = np.isfinite(x) & np.isfinite(y_scaled)
            all_x.extend(x[mask])
            all_y.extend(y_scaled[mask])
        if len(all_x) == 0:
            return 1e9
        all_x, all_y = np.array(all_x), np.array(all_y)
        if len(all_x) < poly_degree + 1:
            return 1e9
        _, _, residual = fit_polynomial_chebyshev(all_x, all_y, poly_degree)
        return residual if residual is not None else 1e9

    all_results = []
    for poly_degree in poly_degrees:
        print(f"degree={poly_degree}")
        if fix_Tc is not None:
            init_params = [guess_nu, guess_xi]
        else:
            init_params = [guess_Tc, guess_nu, guess_xi]
        res = minimize(
            lambda params: compute_and_optimize_residuals(params, poly_degree, L_vals),
            init_params, method='Nelder-Mead',
            options={'maxiter': 3000, 'xatol': 1e-6, 'fatol': 1e-8})
        if res.success:
            if fix_Tc is not None:
                nu_opt, xi_opt = res.x
                Tc_opt = fix_Tc
            else:
                Tc_opt, nu_opt, xi_opt = res.x
            residual = res.fun
            all_results.append({'Tc': Tc_opt, 'nu': nu_opt, 'xi': xi_opt,
                                'residual': residual, 'poly_degree': poly_degree})
            print(f"  成功: Tc={Tc_opt:.4f}, nu={nu_opt:.4f}, xi={xi_opt:.4f}, ε={residual:.6f}")
        else:
            print(f"  优化失败: {res.message}")

    if not all_results:
        raise ValueError("所有拟合均失败。")

    residuals = [r['residual'] for r in all_results]
    best_idx = np.argmin(residuals)
    best_result = all_results[best_idx]
    Tc_best = best_result['Tc']
    nu_best = best_result['nu']
    xi_best = best_result['xi']
    best_poly_degree = best_result['poly_degree']

    all_x_plot, all_y_plot = [], []
    for i, L in enumerate(L_vals):
        temps = binned_temps[i]
        ids_arr = binned_ids[i]
        t = (temps - Tc_best) / Tc_best
        x = L ** (1.0 / nu_best) * t
        y_scaled = ids_arr / (L ** xi_best)
        mask = np.isfinite(x) & np.isfinite(y_scaled)
        all_x_plot.extend(x[mask])
        all_y_plot.extend(y_scaled[mask])
    all_x_plot, all_y_plot = np.array(all_x_plot), np.array(all_y_plot)
    p_best, y_fit, _ = fit_polynomial_chebyshev(all_x_plot, all_y_plot, best_poly_degree)

    # ================= 绘图部分（样式已更新） =================
    # 鲜艳配色: 蓝 -> 青 -> 橙 -> 红
    colors = {L: CMAP_CUSTOM(i / max(len(L_vals) - 1, 1))
              for i, L in enumerate(L_vals)}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4))

    # (a) 分箱结果展示
    for i, L in enumerate(L_vals):
        ax1.plot(raw_temps[i], raw_ids[i], '.', color='0.8',
                 markersize=2.5, alpha=0.5, zorder=1)
        std_err = binned_stds[i] if binned_stds[i] is not None else None
        ax1.errorbar(binned_temps[i], binned_ids[i], yerr=std_err,
                     fmt='o-', color=colors[L], markersize=6, linewidth=2.2,
                     capsize=3, elinewidth=1.6, label=f'{L}', zorder=2)
    ax1.set_xlabel('Temperature (T)')
    ax1.set_ylabel('Intrinsic Dimension')
    ax1.set_title(f'Binned ID curves (bin_size={bin_size})', fontweight='bold')
    ax1.legend(loc='upper left', frameon=False, title='L', title_fontsize=14)
    ax1.grid(alpha=0.2)

    # (b) 数据坍缩结果
    for i, L in enumerate(L_vals):
        t = (binned_temps[i] - Tc_best) / Tc_best
        x = L ** (1.0 / nu_best) * t
        y_scaled = binned_ids[i] / (L ** xi_best)
        mask = np.isfinite(x) & np.isfinite(y_scaled)
        std_err = binned_stds[i] if binned_stds[i] is not None else None
        if std_err is not None:
            std_err = std_err / (L ** xi_best)
        ax2.errorbar(x[mask], y_scaled[mask],
                     yerr=std_err[mask] if std_err is not None else None,
                     fmt='o', markersize=6, color=colors[L],
                     capsize=3, elinewidth=1.6, alpha=0.9, zorder=2)
    xx = np.linspace(all_x_plot.min(), all_x_plot.max(), 400)
    ax2.plot(xx, p_best(xx), 'k-', linewidth=2.8, label='master curve', zorder=3)
    ax2.text(0.97, 0.97,
             f'$T_c={Tc_best:.4f}$\n$\\nu={nu_best:.4f}$\n$\\xi={xi_best:.4f}$'
             f'\nK={best_poly_degree}  $\\epsilon$={best_result["residual"]:.3g}',
             transform=ax2.transAxes, fontsize=13, fontweight='bold',
             ha='right', va='top',
             bbox=dict(boxstyle='round', fc='white', ec='0.5', alpha=0.9))
    ax2.set_xlabel(r'$t\,L^{1/\nu}$')
    ax2.set_ylabel(r'$I_d / L^{\xi}$')
    ax2.set_title('Data Collapse', fontweight='bold')
    ax2.legend(loc='upper left', frameon=False)
    ax2.grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(output_fig_path, bbox_inches='tight', dpi=300)
    plt.close(fig)

    return {
        'Tc': np.mean([r['Tc'] for r in all_results]),
        'Tc_std': np.std([r['Tc'] for r in all_results]),
        'nu': np.mean([r['nu'] for r in all_results]),
        'nu_std': np.std([r['nu'] for r in all_results]),
        'xi': np.mean([r['xi'] for r in all_results]),
        'xi_std': np.std([r['xi'] for r in all_results]),
        'Tc_best': Tc_best,
        'nu_best': nu_best,
        'xi_best': xi_best,
        'all_results': all_results,
    }

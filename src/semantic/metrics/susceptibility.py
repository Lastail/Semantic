"""Connected positional susceptibility, population ensemble convention.

Bootstrap error bars follow the three-layer formalism:

    i     (Roman)  token position      -- summed, never averaged over
    alpha (Greek)  ensemble member    -- averaged over, 1/N
    beta  (Greek)  bootstrap replica  -- averaged over, 1/B

The point estimator (vector-sum form) is algebraically identical to the
strict double-sum definition:

    chi = (1/L) sum_ij [<e_i.e_j> - <e_i>.<e_j>]
        = (1/(N L)) sum_alpha |s^(alpha) - center|^2,
    s^(alpha) = sum_i e_i^(alpha),  center = (1/N) sum_alpha s^(alpha).

This module is a parallel branch: the original
``susceptibility_from_token_embeddings`` is kept unchanged; bootstrap is
added alongside it, not replacing anything.
"""
import numpy as np


def _position_sums(samples, length=None):
    """alpha layer: s^(alpha) = sum_i e_i^(alpha).

    Parameters
    ----------
    samples : iterable of [tokens, dim] arrays; all must have >= length tokens.
    length  : common token length L; defaults to the shortest sample.

    Returns
    -------
    (sums [N, dim], length)

    The position layer is only ever summed here; nothing downstream
    touches it, so bootstrap resampling at the alpha layer leaves the
    position structure intact.
    """
    xs = [np.asarray(x, dtype=np.float64) for x in samples]
    if not xs:
        raise ValueError('No samples')
    if length is None:
        length = min(x.shape[0] for x in xs)
    if length <= 0 or any(x.ndim != 2 or len(x) < length for x in xs):
        raise ValueError('Samples must be 2D and contain at least L tokens')
    if len({x.shape[1] for x in xs}) != 1:
        raise ValueError('Embedding dimensions differ')
    sums = np.stack([x[:length].sum(axis=0) for x in xs])
    if not np.isfinite(sums).all():
        raise ValueError('Nonfinite embeddings')
    return sums, length


def susceptibility_from_token_embeddings(samples, length=None):
    """Point estimate -- unchanged from the original workflow.

    chi = (1/L) sum_ij [<e_i.e_j> - <e_i>.<e_j>]
    Uses the algebraically identical vector-sum identity, no LxL matrix.
    """
    sums, length = _position_sums(samples, length)
    n = len(sums)
    center = sums.mean(axis=0)
    return float(np.square(sums - center).sum() / (n * length))


def bootstrap_susceptibility(samples, length=None, n_boot=1000, seed=0,
                             bias_fix=False):
    """Bootstrap sigma for the connected positional susceptibility.

    For each replica beta, draw kappa_alpha^(beta) ~ Uniform{1..N} with
    replacement, rebuild the ensemble, and recompute BOTH the center and
    chi inside the replica -- nothing from the original estimate leaks in.

    Parameters
    ----------
    samples  : iterable of [tokens, dim] arrays (one generated text each).
    length   : common token length L (defaults to shortest sample).
    n_boot   : number of bootstrap replicas B.
    seed     : RNG seed for reproducible sigma.
    bias_fix : multiply point estimate and every replica by N/(N-1).
               The plug-in estimator carries a (N-1)/N downward bias.
               Keep False if load_curves already applies this factor
               (avoids double correction); set True if it does not.
               Point estimate and replicas always share the convention,
               so chi and sigma stay on the same scale.

    Returns
    -------
    (chi, sigma)
        chi   : point estimate, same convention as the replicas.
        sigma : std over replicas (ddof=1), i.e.
                sqrt( 1/(B-1) sum_beta (chi*_beta - mean_beta chi*)^2 ).
    """
    sums, length = _position_sums(samples, length)
    n = len(sums)
    if n < 2:
        raise ValueError('Need >= 2 samples for bootstrap')
    rng = np.random.default_rng(seed)

    def _chi(rows):
        # Same functional form as the point estimate, evaluated on one
        # (possibly resampled) ensemble. The center is rebuilt from `rows`
        # only -- reusing the global center would freeze the mean and
        # undercount the variance contributed by mean estimation itself.
        center = rows.mean(axis=0)
        val = np.square(rows - center).sum() / (len(rows) * length)
        return val * n / (n - 1) if bias_fix else val

    chi = _chi(sums)
    reps = np.empty(n_boot)
    for beta in range(n_boot):
        # kappa^(beta): the only new randomness; i/j layers untouched
        kappa = rng.integers(0, n, size=n)  # with replacement
        reps[beta] = _chi(sums[kappa])
    sigma = float(reps.std(ddof=1))
    return float(chi), sigma


def susceptibility_curve(per_temperature, length=None, n_boot=1000, seed=0,
                         bias_fix=False):
    """Bootstrap (chi, sigma) at each temperature, ready for errorbar plots.

    Parameters
    ----------
    per_temperature : mapping temperature -> samples
        ({T: iterable of [tokens, dim] arrays}); insertion order kept.

    Returns
    -------
    (temperatures, chis, sigmas) as np.ndarray triplets, so that
        plt.errorbar(T, chi, yerr=sigma, ...)
    plots the curve with bootstrap statistical error bars.
    """
    temperatures, chis, sigmas = [], [], []
    for t in sorted(per_temperature):
        chi, sigma = bootstrap_susceptibility(
            per_temperature[t], length=length, n_boot=n_boot, seed=seed,
            bias_fix=bias_fix)
        temperatures.append(t)
        chis.append(chi)
        sigmas.append(sigma)
    return np.asarray(temperatures), np.asarray(chis), np.asarray(sigmas)


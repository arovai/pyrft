"""Height inference, for single Z and T fields; see docs/mathematics.md.

SPM-derived formulas and numerical conventions:
Copyright (C) 1999-2022 Wellcome Centre for Human Neuroimaging.
Original algorithm authors: Karl Friston, Thomas Nichols, Guillaume Flandin, Andrew Holmes.
Python adaptation: 2026. Licensed under GPL-2.0-only.
"""

import math
import numpy as np
from scipy import optimize, special, stats

EPS = np.finfo(float).eps


def _validate(stat, df):
    if stat not in ("Z", "T"):
        raise ValueError("stat must be Z or T; F/conjunctions are not implemented")
    if stat == "T" and (df is None or not np.isfinite(df) or df <= 1):
        raise ValueError("T fields require finite residual df > 1")


def _tail(u, stat, df):
    # Reproduce SPM's normal-CDF subtraction, rather than stable norm.sf.
    if stat == "Z":
        return float(1 - (0.5 + 0.5 * special.erf(u / math.sqrt(2))))
    return float(0.5 * special.betainc(df / 2, 0.5, df / (df + u * u)))


def ec_densities(u, stat="Z", df=None):
    """Raw EC densities rho_0,...,rho_3 in SPM resel units.

    u is a finite nonnegative scalar; df is residual df for T fields.
    The 4 log(2) normalization is already included: do not apply it twice.
    """
    _validate(stat, df)
    if not np.isfinite(u) or u < 0:
        raise ValueError("u must be finite and nonnegative")
    a = 4 * math.log(2)
    if stat == "Z":
        c = math.exp(-u * u / 2)
        return np.array(
            [
                _tail(u, stat, df),
                math.sqrt(a) / (2 * math.pi) * c,
                a / (2 * math.pi) ** 1.5 * c * u,
                a**1.5 / (2 * math.pi) ** 2 * c * (u * u - 1),
            ]
        )
    b = math.exp(special.gammaln((df + 1) / 2) - special.gammaln(df / 2))
    c = (1 + u * u / df) ** ((1 - df) / 2)
    return np.array(
        [
            _tail(u, stat, df),
            math.sqrt(a) / (2 * math.pi) * c,
            a / (2 * math.pi) ** 1.5 * c * u / math.sqrt(df / 2) * b,
            a**1.5 / (2 * math.pi) ** 2 * c * ((df - 1) * u * u / df - 1),
        ]
    )


def _validate_method(method, voxels):
    if method not in ("rft", "spm"):
        raise ValueError("method must be rft or spm")
    if method == "spm" and voxels is None:
        raise ValueError("method=spm requires an explicit voxel count")


def _resels(resels):
    r = np.asarray(resels, dtype=float)
    if r.ndim != 1 or not 1 <= len(r) <= 4 or not np.all(np.isfinite(r)):
        raise ValueError("resels must be a finite vector of length 1..4")
    nz = np.flatnonzero(r)
    if not len(nz) or r[nz[-1]] <= 0:
        raise ValueError("last nonzero resel count must be positive")
    return r[: nz[-1] + 1]


def height_probability(u, resels, stat="Z", df=None, voxels=None, *, method="rft"):
    """Return height FWE probability and auditable intermediates.

    Single field, upper tail, no extent restriction.
    method="rft" always selects RFT, even if voxels is supplied.
    method="spm" allows the documented RFT/Bonferroni selection.
    Negative lower-dimensional resel counts are allowed (mask topology).
    Low u is computable but the high-threshold RFT approximation may fail.
    """
    _validate_method(method, voxels)
    r = _resels(resels)
    rho = ec_densities(u, stat, df)
    used = np.maximum(rho[: len(r)], EPS)  # SPM clamps each density
    terms = r * used
    expected = float(terms.sum())
    if expected + EPS <= 0:
        raise ValueError("nonpositive Poisson mean for this threshold/geometry")
    # Match spm_Pcdf's double subtraction, including cancellation in tails.
    p_rf = float(1 - (1 - special.gammainc(1, expected + EPS)))
    bonf = None
    if voxels is not None:
        if not np.isfinite(voxels) or voxels < 1 or int(voxels) != voxels:
            raise ValueError("voxels must be a positive integer")
        bonf = min(1.0, voxels * _tail(u, stat, df))
    eligible = bonf is not None and not (len(resels) == 1 and r[0] == 1)
    selected = "bonferroni" if method == "spm" and eligible and bonf < p_rf else "rft"
    return dict(
        ec_raw=rho.tolist(),
        ec_used=used.tolist(),
        contributions=terms.tolist(),
        expected_ec=expected,
        p_rft=p_rf,
        p_bonferroni=bonf,
        p_fwe=bonf if selected == "bonferroni" else p_rf,
        method=selected,
    )


def _spm_t_ppf(q, df):
    """SPM invTcdf via invBcdf's interval tolerance, not SciPy's quantile."""
    if q == 1:
        return math.inf
    target = 2 * (1 - q)
    lo, hi, x = 0.0, 1.0, 0.5
    flo = -target
    while hi - lo > 1e-8:
        fx = special.betainc(df / 2, 0.5, x) - target
        if flo * fx > 0:
            lo, flo = x, fx
        else:
            hi = x
        x = lo + (hi - lo) / 2
    return math.sqrt(df / x - df)


def height_threshold(alpha, resels, stat="Z", df=None, voxels=None, *, method="rft"):
    """Invert the high-threshold branch; return RF/Bonferroni/final thresholds.

    Uses bracketed Brent inversion, not SPM's finite-difference Newton method.
    Restricts alpha to (0,0.1] and requires a root >= 1. Numerical agreement
    must be judged with the benchmark tolerances, not bitwise equality.
    """
    _validate(stat, df)
    _validate_method(method, voxels)
    _resels(resels)
    if not np.isfinite(alpha) or not 0 < alpha <= 0.1:
        raise ValueError("alpha must lie in (0, 0.1]")

    def f(u):
        return height_probability(u, resels, stat, df, voxels)["p_rft"] - alpha

    lo, hi = 1.0, 8.0
    if f(lo) <= 0:
        raise ValueError("no supported high-threshold root above 1")
    while f(hi) > 0:
        hi *= 2
        if hi > 1e8:
            raise ValueError("unable to bracket a finite threshold")
    rf = float(optimize.brentq(f, lo, hi, xtol=1e-11))
    bonf = None
    if voxels is not None:
        # SPM's spm_u uses inverse CDF at 1-alpha/S.
        q = 1 - alpha / voxels
        bonf = float(stats.norm.ppf(q) if stat == "Z" else _spm_t_ppf(q, df))
    r = _resels(resels)
    eligible = bonf is not None and not (len(resels) == 1 and r[0] == 1)
    selected = "bonferroni" if method == "spm" and eligible and bonf < rf else "rft"
    return dict(
        threshold_rft=rf,
        threshold_bonferroni=bonf,
        threshold=bonf if selected == "bonferroni" else rf,
        method=selected,
    )

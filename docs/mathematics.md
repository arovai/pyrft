# Mathematical specification

## Equations and exact conventions

Let a = 4 log(2), u be height and nu be residual df. The raw EC densities are:

| d | Z field rho_d(u) | T field rho_d(u) |
|---|---|---|
| 0 | 1-Phi(u) | P(T_nu >= u) |
| 1 | sqrt(a)/(2 pi) exp(-u²/2) | sqrt(a)/(2 pi) c |
| 2 | a/(2 pi)^(3/2) u exp(-u²/2) | a/(2 pi)^(3/2) c u b / sqrt(nu/2) |
| 3 | a^(3/2)/(2 pi)² (u²-1) exp(-u²/2) | a^(3/2)/(2 pi)² c ((nu-1)u²/nu-1) |

Here c=(1+u²/nu)^((1-nu)/2), b=Gamma((nu+1)/2)/Gamma(nu/2).
These densities use **SPM resel normalization**, including a. Geometrical intrinsic
volumes in a different normalization cannot be substituted without conversion.

For n=1, SPM's Toeplitz/conjunction construction simplifies algebraically to
`contributions[d] = R[d] * max(rho[d], eps)`. Trailing zero resels are dropped;
intermediate zero resels are retained. Negative lower-dimensional resels are
allowed because of mask topology. Arbitrary vectors need not represent real masks.

`expected_ec = sum(contributions)` estimates E[chi(A_u)] and, at high u, the
expected number of clusters/maxima. The height probability is approximated by
`1 - exp(-(expected_ec + eps))`. The code deliberately reproduces SPM's
Poisson-CDF subtraction, and its machine-epsilon density floor. Likewise the
Z tail uses SPM's erf/CDF subtraction. This can lose precision in extreme tails;
it is a compatibility convention, not a recommended general tail algorithm.
The T upper tail uses the incomplete beta function, as SPM does for negative T.

With S voxels, `p_bonferroni = min(1, S * p_uncorrected)`. With method="spm", pyrft selects the smaller
of RFT and Bonferroni probabilities, except for scalar R=1, where it keeps the RFT
branch. In SPM, `[1,0,0,0]` does not trigger this scalar exception; the
Python implementation deliberately preserves that distinction. The same rule applies to thresholds. The point-domain RFT branch still
uses the Poisson transform and therefore is not exactly the marginal tail.

Python inverts the RFT probability with a bracketed Brent solver. SPM uses two
finite-difference Newton stages (first expected EC, then Poisson probability).
This is a deliberate implementation difference: numerical equivalence within a
specified tolerance, not a claim of bitwise identical arithmetic. Bonferroni
thresholds use inverse CDF at `1-alpha/S`, following SPM's spm_u convention.
For T, the inverse beta CDF is computed by bisection with interval width <= 1e-8,
matching spm_invBcdf. Retaining this legacy tolerance is intentional; it can
differ from SciPy's more accurate T quantile.

High-threshold approximations can be inappropriate at low u; a returned number
is not an endorsement of the approximation. No two-sided correction is implicit.


## References

- Worsley et al. (1996), Human Brain Mapping 4:58-73.
  https://pubmed.ncbi.nlm.nih.gov/20408186/
- Ostwald et al., revised 2021, *Random field theory-based p-values*.
  https://arxiv.org/abs/1808.04075

Implementation comparisons are maintained in
https://github.com/arovai/pyrft-spm-validation. Scientific calibration is deferred.

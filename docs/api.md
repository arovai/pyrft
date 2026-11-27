# API and pipeline integration

Import from `pyrft`. Inputs are scalar; batch callers can loop over their contrasts.

## ec_densities(u, stat="Z", df=None)

Returns a NumPy array of four raw EC densities, dimensions 0 through 3. `u` must
be finite and nonnegative. `stat` is `"Z"` or `"T"`. For T, `df` is the finite
residual degrees of freedom and must exceed 1; Z ignores `df`.

## height_probability(u, resels, stat="Z", df=None, voxels=None, *, method="rft")

`resels` is a finite 1D vector of length 1..4 in the normalization described in
mathematics.md. The last nonzero component must be positive. Lower-dimensional
components may be negative because of topology. Supplied vectors are not checked
for realizability as image masks. `voxels`, when supplied, is a positive integer.

Returns:

| Key | Meaning |
|---|---|
| ec_raw | Four raw densities |
| ec_used | Densities after numerical floor, truncated to search dimension |
| contributions | Resel-weighted density contributions |
| expected_ec | Sum of contributions |
| p_rft | Poisson approximation to height FWE probability |
| p_bonferroni | Bonferroni probability, or None without voxel count |
| p_fwe | Selected probability |
| method | Actual selected branch: rft or bonferroni |

## height_threshold(alpha, resels, stat="Z", df=None, voxels=None, *, method="rft")

Returns `threshold_rft`, `threshold_bonferroni` (None without voxel count),
`threshold` (selected result), and `method` (actual branch).

The initial supported inversion domain is `0 < alpha <= 0.1`, with a
high-threshold root at or above 1. Inputs outside the domain, invalid Poisson
means, and failure to bracket a root below the search limit raise `ValueError`.
Very low residual df may yield no supported finite RFT root in 3D. This function
still computes the RFT branch before optional selection; it is not a standalone
Bonferroni-only solver.

## Method selection

- `method="rft"`: select RFT, regardless of supplied voxel count.
- `method="spm"`: require `voxels`; select the smaller RFT/Bonferroni result,
  except for the documented scalar point-domain exception.

No silent fallback from invalid or unsupported RFT inputs is performed. Record
the requested method, actual selected branch, pyrft version, df, resels, alpha,
tail convention, mask provenance, and any voxel count with pipeline outputs.

A critical threshold can fail even when evaluating a probability at a supplied
height is possible. Finite numerical output does not guarantee that high-threshold
RFT assumptions are appropriate for the data.

## Volumetric neuroimaging

`threshold_map` accepts 3D arrays/NIfTI images and an explicit mask. It returns a
`MapThresholdResult` with a threshold, thresholded map/image, and JSON-compatible
metadata. Supply FWHM, GLM residuals, or explicitly enable approximate map-only
smoothness estimation. See [the neuroimaging guide](neuroimaging.md) for signatures,
units, preprocessing requirements, geometry and estimator equations.

Lower-level helpers: `mask_geometry`, `resels_from_mask`,
`estimate_smoothness_residuals`, `estimate_smoothness_map`.

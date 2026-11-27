# Neuroimaging height-FWE inference

## What is needed

A Z/T score map by itself does not identify null-field smoothness. For volumetric
RFT inference, provide a genuinely 3D statistic map, an explicit search mask, and
exactly one smoothness source:

1. `fwhm`: an independently estimated Gaussian-component smoothness, not merely
   the applied preprocessing kernel (intrinsic smoothness also contributes).
2. `residuals`: the GLM residual stack, with residual degrees of freedom.
3. `estimate_from_map=True`: a deliberately approximate map-only estimate,
   assuming a mostly-null field. Signal can bias this estimate. T maps are
   Gaussianized before estimation, introducing a further approximation.

For T inference `df` is the scalar residual degrees of freedom. It is never
inferred from image extrema, filename, or a guessed sample size.

## Array API

```python
from pyrft import threshold_map

result = threshold_map(
    t_scores, mask, stat="T", df=30, residuals=glm_residuals,
    residual_df=30, alpha=0.05, tail="two-sided",
)
threshold = result.threshold
thresholded_scores = result.thresholded_map
provenance = result.metadata
```

Maps/masks are `(x,y,z)` arrays; residuals are `(x,y,z,n)` with samples on the
**last** axis. This API requires all three spatial dimensions to have size >= 2.
The lower-level geometry routine also supports singleton dimensions.

`tail` can be `positive` (default), `negative`, or `two-sided`. A negative-tail
result uses cutoff `-result.threshold`. Two-sided inference uses alpha/2 in each
tail and retains scores with absolute value at least the resulting threshold.
This uses a union-bound allocation, not a new exact two-sided RFT distribution.

`method="rft"` always returns the RFT threshold. `method="spm"` explicitly enables
the existing optional RFT/Bonferroni selection and records the actual branch.

## NIfTI API and CLI

Install the `nifti` extra: `python -m pip install '.[nifti]'` from a checkout.
Paths to `.nii`/`.nii.gz`, NiBabel NIfTI images, and arrays are supported. Image
inputs produce a floating-point NIfTI image; array inputs produce an array.

```python
import json
import nibabel as nib
from pyrft import threshold_map

result = threshold_map("tstat.nii.gz", "mask.nii.gz", stat="T", df=30,
                       fwhm=[8, 9, 10], fwhm_units="mm")
nib.save(result.thresholded_map, "tstat_fwe.nii.gz")
with open("tstat_fwe.json", "w") as stream:
    json.dump(result.metadata, stream, indent=2, allow_nan=False)
```

```bash
pyrft-threshold tstat.nii.gz --mask mask.nii.gz --stat T --df 30 \
  --residuals residuals.nii.gz --residual-df 30 --tail two-sided \
  --output tstat_fwe.nii.gz --report tstat_fwe.json

pyrft-threshold zstat.nii.gz --mask mask.nii.gz --fwhm 8 9 10 \
  --fwhm-units mm --output zstat_fwe.nii.gz --report zstat_fwe.json
```

The CLI is also available as `python -m pyrft.cli`.

The adapter checks image shapes and affine grids without implicit resampling.
Rotated and left-handed orthogonal grids are supported; sheared grids are rejected.
Voxel sizes come from affine column lengths. NIfTI metre/micron units are converted
to mm; unspecified spatial units are assumed mm with a warning. For arrays,
provide `voxel_sizes` in mm if physical FWHM is supplied or mm provenance is wanted.
FWHM axis order follows the data array, not fixed world x/y/z after reorientation.

Scores outside the mask are ignored and output as zero, even if nonfinite. Scores
and residuals inside the mask must be finite. Masks use finite nonzero values as
included voxels; an empty mask is rejected. No threshold-based mask is inferred.
NIfTI qform/sform and score values are preserved; output dtype is floating point.

## Mask geometry: complete lattice cells

`mask_geometry(mask)` counts vertices P, axis edges Ex/Ey/Ez, faces Fxy/Fxz/Fyz,
and cubes C. A cell is included only if all its vertices are in the mask. Thus
voxels represent lattice vertices, not filled voxel boxes. For a full rectangular
mask the interval lengths are `(nx-1, ny-1, nz-1)`.

With rx/ry/rz = reciprocal FWHM in voxels:

```text
R0 = P - Ex - Ey - Ez + Fxy + Fxz + Fyz - C
R1 = (Ex-Fxy-Fxz+C)rx + (Ey-Fxy-Fyz+C)ry + (Ez-Fxz-Fyz+C)rz
R2 = (Fxy-C)rx*ry + (Fxz-C)rx*rz + (Fyz-C)ry*rz
R3 = C*rx*ry*rz
```

This accounts for topology, boundary contributions, and anisotropic widths.
It is not the approximation `voxel_count/prod(FWHM)`.
`resels_from_mask(mask, fwhm, voxel_sizes=None)` exposes the calculation directly.

## Residual-based smoothness

`estimate_smoothness_residuals(residuals, mask, residual_df=..., standardized=False,
n_observations=None)` does not refit or whiten the model. Inputs must be residuals
from the intended fitted/whitened GLM, in the same spatial grid as the map.

For the full raw stack e, standardize each voxel by:

```text
s(x) = sqrt(sum_i e_i(x)^2 / residual_df)
v_i(x) = e_i(x) / s(x)
```

No additional centering/detrending is silently performed. With `standardized=True`,
inputs must already be `e/sqrt(ResMS)`, not unit-length residual vectors and not
arbitrarily z-scored time series. A subset is allowed only in this standardized
mode with `n_observations` set to the original sample size. The caller is
responsible for identifying whether the standardized stack is a subset.

At each valid anchor, forward differences define g_i. For m supplied images and
n original observations, the local roughness covariance is:

```text
Lambda(x) = n/(residual_df*m) * sum_i g_i(x) g_i(x)^T
```

Define local resel density `r(x)=sqrt(det(Lambda(x))/(4 log(2))^3)` and directional
roughness `a_j(x)=sqrt(Lambda_jj(x)/(4 log(2)))`. Mean these over valid anchors and
set `b_j = mean(r)^(1/3) * mean(a_j) / prod(mean(a_j))^(1/3)`.
The reported equivalent axis FWHM is `1/b_j`. Off-diagonal derivative covariance
contributes through the determinant. The global axis widths summarize roughness;
they do not represent a full spatially varying metric on the search region.

**Boundary convention:** use only anchors whose complete forward 2x2x2 cube lies
inside the search mask. This excludes background and image-edge extrapolation.
The full mask still determines the inference geometry. This differs from passing
the full mask directly to SPM's estimator. The companion repository compares
arithmetic on explicitly matched stencils; it does not claim unconditional
end-to-end equivalence to SPM's default boundary treatment.

Degenerate variance/roughness and insufficient valid stencils raise errors.
Gradient accumulation is streamed by residual volume, but the residual stack is
currently loaded into memory. Very large 4D datasets may need substantial RAM.

## Map-only smoothness: explicit approximation

`estimate_smoothness_map(stat_map, mask, stat="Z", df=None)` emits
`MapSmoothnessWarning`. For Z, estimate global roughness by mean gradient outer
products divided by spatial variance after mean subtraction. For T, first apply
`z = Phi^-1(F_t(t; df))`, using sign symmetry and log tails for numerical stability.
This does not establish exact Gaussian-component roughness for a T field.
Equivalent axis FWHM is obtained from the resulting global covariance as above.

Output provenance marks this source `stat_map_approximate`, so pipelines can
require residual-based or supplied smoothness explicitly. No automatic signal
removal, censoring, or undocumented correction is applied.

## Scope and checks

The tests verify analytic geometry, deterministic arithmetic, units, masking,
array/NIfTI behavior and CLI output. External SPM comparisons are in
[pyrft-spm-validation](https://github.com/arovai/pyrft-spm-validation).
Scientific FWE calibration remains deferred. A width below three voxels on any
axis emits a lattice-approximation diagnostic; larger widths do not guarantee
validity. Nonstationarity and oblique roughness are summarized by global axis
widths. Cluster inference and surfaces remain unsupported.

## References

- Worsley et al. (1996), *A unified statistical approach for determining significant
  signals in images of cerebral activation*: https://pubmed.ncbi.nlm.nih.gov/20408186/
- Kiebel et al. (1999), *Robust smoothness estimation in statistical parametric maps
  using standardized residuals from the GLM*: https://doi.org/10.1006/nimg.1999.0508
- SPM geometry and residual-estimation source: https://github.com/spm/spm/tree/25.01.02

# pyrft

Transparent random field theory (RFT) height inference in Python. The package
computes family-wise error (FWE) probabilities and critical heights for a single
upper-tail **Z or T field**, given resel counts or a masked 3D neuroimaging map. NumPy and SciPy are its only
runtime dependencies. MATLAB and image-processing frameworks are not required.

Version 0.2 adds mask-derived resels, residual-based smoothness estimation, an
explicit approximate map-only estimator, and optional NIfTI input/output. It does
**not** implement cluster-extent inference, F fields, conjunctions or surfaces.
Scientific calibration studies remain deferred.

## Install

From the repository checkout:

```bash
python -m pip install .
# Optional NIfTI input/output and command-line tool:
python -m pip install '.[nifti]'
# Development:
python -m pip install -e '.[test]'
```

PyPI publication is not part of this initial repository setup. Once published,
the intended command will be `python -m pip install pyrft`.

## Use

```python
from pyrft import height_probability, height_threshold

resels = [1, 20, 100, 500]  # R0, R1, R2, R3; not a voxel count or FWHM
p = height_probability(5.0, resels, stat="T", df=30)
u = height_threshold(0.05, resels, stat="T", df=30)
print(p["p_fwe"], u["threshold"])
print(p["ec_raw"], p["contributions"], p["expected_ec"])

# Explicit optional RFT/Bonferroni selection:
u_selected = height_threshold(
    0.05, resels, stat="T", df=30, voxels=100_000, method="spm"
)
print(u_selected["threshold"], u_selected["method"])
```

`method="rft"` is the default and always selects the RFT result, even when a
voxel count is provided. `method="spm"` requires a voxel count and exposes which
branch was actually selected. All outputs are plain dictionaries containing
Python scalars and lists, suitable for JSON and pipeline provenance.

- [API and integration](docs/api.md)
- [Equations, units, approximations, and numerical conventions](docs/mathematics.md)
- [Development and release checks](CONTRIBUTING.md)
- [GitHub Actions template and activation](ci/README.md)

## Threshold a neuroimaging map

```python
from pyrft import threshold_map

# Preferred when model residuals are available (full raw stack, samples last):
result = threshold_map(
    "tstat.nii.gz", "mask.nii.gz", stat="T", df=30,
    residuals="residuals.nii.gz", residual_df=30, alpha=0.05,
)
print(result.threshold, result.metadata["fwhm_mm"], result.metadata["resels"])

# Alternatively, supply independently estimated smoothness:
result = threshold_map(
    "zstat.nii.gz", "mask.nii.gz", fwhm=[8, 8, 10], fwhm_units="mm",
)

# Map alone: explicitly request an approximate, potentially signal-biased estimate.
result = threshold_map(
    "zstat.nii.gz", "mask.nii.gz", estimate_from_map=True,
)
```

Use arrays instead of image paths to avoid the optional NIfTI dependency. A search
mask is always required; nonzero scores are never used as an implicit mask.
For T maps, residual degrees of freedom must be supplied. A map does not identify
null-field smoothness independently of signal. Prefer residuals or independently
estimated FWHM; map-only estimation emits a warning and records its approximation.

```bash
pyrft-threshold zstat.nii.gz --mask mask.nii.gz --estimate-from-map \
  --alpha 0.05 --output zstat_fwe.nii.gz --report zstat_fwe.json
```

The output contains surviving original scores and zeros elsewhere. JSON records
FWHM, resels, geometry, degrees of freedom, tail convention, method and warnings.
See [the neuroimaging guide](docs/neuroimaging.md) for residual preparation,
units, two-sided inference, numerical conventions, and limitations.

## External comparison

Versioned SPM comparison scripts, fixtures, and numerical reports are maintained
separately in [pyrft-spm-validation](https://github.com/arovai/pyrft-spm-validation).
The package contains no MATLAB scripts or external reference fixtures. Numerical
agreement with another implementation does not establish statistical calibration.

## License and provenance

GPL-2.0-only; see [LICENSE](LICENSE) and [NOTICE](NOTICE). The implementation adapts
algorithms from SPM and retains their attribution. It is an independent project.

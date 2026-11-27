# pyrft

Transparent random field theory (RFT) height inference in Python. The package
computes family-wise error (FWE) probabilities and critical heights for a single
upper-tail **Z or T field**, given resel counts. NumPy and SciPy are its only
runtime dependencies. MATLAB and image-processing frameworks are not required.

This is an initial, limited implementation. It does **not** estimate resels or
smoothness from images, implement cluster-extent inference, F fields, conjunctions,
or implicit two-sided tests. Scientific calibration studies are deferred.

## Install

From the repository checkout:

```bash
python -m pip install .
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

## External comparison

Versioned SPM comparison scripts, fixtures, and numerical reports are maintained
separately in [pyrft-spm-validation](https://github.com/arovai/pyrft-spm-validation).
The package contains no MATLAB scripts or external reference fixtures. Numerical
agreement with another implementation does not establish statistical calibration.

## License and provenance

GPL-2.0-only; see [LICENSE](LICENSE) and [NOTICE](NOTICE). The implementation adapts
algorithms from SPM and retains their attribution. It is an independent project.

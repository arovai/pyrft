# Development

Use Python >= 3.10 and a virtual environment.

```bash
python -m pip install -e '.[test]' build
python -m pytest
python -m build
```

Tests here check mathematical identities, numerical behavior, and API contracts.
External software comparisons belong to pyrft-spm-validation. Scientific
calibration studies are out of scope for the initial release.

Before release, install the wheel and source distribution independently into
clean environments and run tests outside the source checkout. The CI template in ci/github-actions.yml performs this
for Python 3.10–3.13 when enabled; see ci/README.md. Do not claim compatibility beyond a published,
versioned external comparison report.

PyPI publication is a separate release action. No automatic upload workflow or
credentials are included. Preserve GPL attribution when changing derived code.

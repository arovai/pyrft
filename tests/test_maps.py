"""Array and real NIfTI pipeline contracts."""

import json
import numpy as np
import pytest
from numpy.testing import assert_allclose

from pyrft import (
    threshold_map,
    height_threshold,
    resels_from_mask,
    MapSmoothnessWarning,
)


def test_known_fwhm_matches_core_and_preserves_scores():
    data = np.zeros((9, 10, 11))
    data[4, 5, 6] = 12
    mask = np.ones(data.shape, bool)
    result = threshold_map(data, mask, fwhm=4)
    expected = height_threshold(0.05, resels_from_mask(mask, 4))["threshold"]
    assert result.threshold == expected
    assert result.thresholded_map[4, 5, 6] == 12
    assert result.metadata["surviving_voxels"] == 1
    assert result.metadata["smoothness"]["source"] == "supplied"
    json.dumps(result.metadata, allow_nan=False)


def test_tail_selection_and_two_sided_alpha():
    data = np.zeros((9, 10, 11))
    data[4, 5, 6] = 12
    data[5, 5, 6] = -12
    mask = np.ones(data.shape)
    a = threshold_map(data, mask, fwhm=4, tail="positive")
    b = threshold_map(data, mask, fwhm=4, tail="negative")
    c = threshold_map(data, mask, fwhm=4, tail="two-sided")
    assert a.metadata["surviving_voxels"] == b.metadata["surviving_voxels"] == 1
    assert c.metadata["surviving_voxels"] == 2
    assert c.threshold > a.threshold
    assert c.metadata["per_tail_alpha"] == 0.025


def test_mask_is_search_space_and_nonfinite_policy():
    data = np.zeros((9, 10, 11))
    mask = np.ones(data.shape, bool)
    data[0, 0, 0] = np.nan
    mask[0, 0, 0] = False
    out = threshold_map(data, mask, fwhm=4)
    assert out.thresholded_map[0, 0, 0] == 0
    mask[0, 0, 0] = True
    with pytest.raises(ValueError):
        threshold_map(data, mask, fwhm=4)


def test_residual_route_and_explicit_map_route():
    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng(4)
    data = gaussian_filter(rng.normal(size=(14, 15, 16)), 1.6)
    mask = np.ones(data.shape, bool)
    with pytest.warns(MapSmoothnessWarning):
        approximate = threshold_map(data, mask, estimate_from_map=True)
    assert approximate.metadata["smoothness"]["source"] == "stat_map_approximate"
    residuals = np.stack(
        [gaussian_filter(rng.normal(size=data.shape), 1.6) for _ in range(12)], axis=-1
    )
    result = threshold_map(data, mask, residuals=residuals, residual_df=10)
    assert result.metadata["smoothness"]["source"] == "residuals"
    assert np.isfinite(result.threshold)


def test_input_routes_and_t_df_are_required():
    data = np.zeros((4, 4, 4))
    m = np.ones(data.shape)
    for kwargs in [
        {},
        {"fwhm": 4, "estimate_from_map": True},
        {"fwhm": 4, "stat": "T"},
        {"fwhm": 4, "fwhm_units": "mm"},
        {"fwhm": 4, "residual_df": 10},
    ]:
        with pytest.raises(ValueError):
            threshold_map(data, m, **kwargs)


def nifti(data, affine):
    nib = pytest.importorskip("nibabel")
    image = nib.Nifti1Image(data, affine)
    image.header.set_xyzt_units("mm")
    return image


def test_nifti_file_io_physical_units_and_output_dtype(tmp_path):
    nib = pytest.importorskip("nibabel")
    data = np.zeros((9, 10, 11), np.int16)
    data[4, 5, 6] = 12
    affine = np.diag([-2.0, 3.0, 4.0, 1.0])
    affine[:3, 3] = [30, 40, 50]
    image = nifti(data, affine)
    mask = nifti(np.ones(data.shape, np.uint8), affine)
    image.set_qform(affine, code=2)
    image.set_sform(affine, code=4)
    path = tmp_path / "stat.nii.gz"
    maskpath = tmp_path / "mask.nii.gz"
    nib.save(image, path)
    nib.save(mask, maskpath)
    result = threshold_map(path, maskpath, fwhm=[8, 12, 16], fwhm_units="mm")
    assert_allclose(result.metadata["fwhm_vox"], [4, 4, 4])
    assert_allclose(result.thresholded_map.affine, affine)
    assert result.thresholded_map.header["qform_code"] == 2
    assert result.thresholded_map.header["sform_code"] == 4
    assert result.thresholded_map.get_data_dtype() == np.float64
    output = tmp_path / "thresholded.nii.gz"
    nib.save(result.thresholded_map, output)
    assert nib.load(output).get_fdata()[4, 5, 6] == 12


def test_misaligned_sheared_and_mismatched_residual_grids():
    a = np.eye(4)
    data = np.zeros((5, 5, 5))
    m = np.ones(data.shape, np.uint8)
    b = a.copy()
    b[0, 3] = 10
    with pytest.raises(ValueError, match="grid"):
        threshold_map(nifti(data, a), nifti(m, b), fwhm=4)
    b = a.copy()
    b[0, 1] = 0.2
    with pytest.raises(ValueError, match="sheared"):
        threshold_map(nifti(data, b), m, fwhm=4)
    with pytest.raises(ValueError, match="grid"):
        threshold_map(
            nifti(data, a),
            nifti(m, a),
            residuals=nifti(np.ones((5, 5, 5, 6)), np.diag([2.0, 2.0, 2.0, 1.0])),
            residual_df=5,
        )


def test_nifti_meter_unit_conversion():
    image = nifti(np.zeros((5, 6, 7)), np.diag([0.002, 0.003, 0.004, 1]))
    image.header.set_xyzt_units("meter")
    result = threshold_map(
        image, np.ones(image.shape), fwhm=[8, 12, 16], fwhm_units="mm"
    )
    assert_allclose(result.metadata["fwhm_vox"], [4, 4, 4])


def test_cli_roundtrip(tmp_path):
    nib = pytest.importorskip("nibabel")
    from pyrft.cli import main

    image = nifti(np.zeros((7, 8, 9)), np.eye(4))
    mask = nifti(np.ones(image.shape, np.uint8), np.eye(4))
    statpath = tmp_path / "z.nii.gz"
    maskpath = tmp_path / "mask.nii.gz"
    output = tmp_path / "out.nii.gz"
    report = tmp_path / "report.json"
    nib.save(image, statpath)
    nib.save(mask, maskpath)
    assert (
        main(
            [
                str(statpath),
                "--mask",
                str(maskpath),
                "--fwhm",
                "4",
                "--output",
                str(output),
                "--report",
                str(report),
            ]
        )
        == 0
    )
    assert nib.load(output).shape == image.shape
    metadata = json.loads(report.read_text())
    assert metadata["stat"] == "Z"
    assert metadata["smoothness"]["source"] == "supplied"


def test_nifti2_coordinates_and_unknown_unit_warning():
    nib = pytest.importorskip("nibabel")
    image = nib.Nifti2Image(np.zeros((5, 6, 7)), np.diag([2.0, 3.0, 4.0, 1.0]))
    with pytest.warns(UserWarning, match="unspecified"):
        result = threshold_map(image, np.ones(image.shape), fwhm=4)
    assert isinstance(result.thresholded_map, nib.Nifti2Image)
    assert result.metadata["warnings"]
    assert_allclose(result.metadata["affine"], image.affine)


def test_cli_rejects_input_overwrite(tmp_path):
    from pyrft.cli import main

    path = tmp_path / "input.nii.gz"
    path.write_bytes(b"preserve this input")
    with pytest.raises(SystemExit):
        main(
            [
                str(path),
                "--mask",
                str(path),
                "--fwhm",
                "4",
                "--output",
                str(path),
                "--report",
                str(tmp_path / "report.json"),
            ]
        )
    assert path.read_bytes() == b"preserve this input"


def test_map_t_inference_uses_supplied_degrees_of_freedom():
    scores = np.zeros((9, 10, 11))
    mask = np.ones(scores.shape, bool)
    result = threshold_map(scores, mask, stat="T", df=30, fwhm=4)
    expected = height_threshold(0.05, resels_from_mask(mask, 4), stat="T", df=30)
    assert result.threshold == expected["threshold"]

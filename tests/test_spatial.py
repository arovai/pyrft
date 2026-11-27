"""Analytic geometry and estimator contracts; not a calibration study."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.ndimage import gaussian_filter

from pyrft import (
    resels_from_mask,
    estimate_smoothness_residuals,
    estimate_smoothness_map,
    MapSmoothnessWarning,
)
from pyrft.spatial import derivative_mask


def test_box_intrinsic_volumes():
    shape = (5, 7, 9)
    fwhm = np.array([2.0, 3.0, 4.0])
    lengths = (np.array(shape) - 1) / fwhm
    x, y, z = lengths
    assert_allclose(
        resels_from_mask(np.ones(shape), fwhm),
        [1, x + y + z, x * y + x * z + y * z, x * y * z],
    )


def test_singleton_plane_and_point():
    assert_allclose(resels_from_mask(np.ones((5, 4, 1)), 2), [1, 3.5, 3, 0])
    assert_allclose(resels_from_mask(np.ones((1, 1, 1)), 2), [1, 0, 0, 0])


def test_topology_hole_and_disconnected_vertices():
    mask = np.ones((3, 3, 3), bool)
    mask[1, 1, 1] = False
    assert resels_from_mask(mask, 1)[0] == 2
    mask = np.zeros((3, 3, 3), bool)
    mask[0, 0, 0] = mask[2, 2, 2] = True
    assert_allclose(resels_from_mask(mask, 2), [2, 0, 0, 0])


def test_geometry_axis_permutation_and_physical_units():
    mask = np.ones((5, 7, 9), bool)
    mask[1:3, 2:4, 3:5] = False
    assert_allclose(
        resels_from_mask(mask, [2, 3, 4]),
        resels_from_mask(mask.transpose(2, 0, 1), [4, 2, 3]),
    )
    assert_allclose(
        resels_from_mask(mask, [4, 9, 16], voxel_sizes=[2, 3, 4]),
        resels_from_mask(mask, [2, 3, 4]),
    )


def test_forward_stencils_ignore_background():
    mask = np.zeros((7, 7, 7), bool)
    mask[1:6, 1:6, 1:6] = True
    assert derivative_mask(mask).sum() == 4**3
    field = np.random.default_rng(42).normal(size=mask.shape)
    with pytest.warns(MapSmoothnessWarning):
        a = estimate_smoothness_map(field, mask)
    field[~mask] = 1e9
    with pytest.warns(MapSmoothnessWarning):
        b = estimate_smoothness_map(field, mask)
    assert a == b


def test_residual_axis_linear_fields_have_known_roughness():
    # Four residual volumes: independent unit gradients and a constant field.
    x, y, z = np.indices((4, 5, 6), dtype=float)
    data = np.stack([x, y, z, np.ones_like(x)], axis=-1)
    result = estimate_smoothness_residuals(
        data, np.ones(x.shape), residual_df=4, standardized=True
    )
    assert_allclose(result["mean_derivative_covariance"], np.eye(3) / 4)
    assert_allclose(result["fwhm_vox"], np.repeat(np.sqrt(16 * np.log(2)), 3))


def test_raw_residual_standardization_and_scale_invariance():
    data = np.random.default_rng(1).normal(size=(7, 8, 9, 12))
    mask = np.ones(data.shape[:3], bool)
    sd = np.sqrt(np.sum(data**2, axis=-1) / 10)
    a = estimate_smoothness_residuals(data, mask, residual_df=10)
    b = estimate_smoothness_residuals(
        data / sd[..., None], mask, residual_df=10, standardized=True
    )
    c = estimate_smoothness_residuals(data * 5, mask, residual_df=10)
    assert_allclose(a["fwhm_vox"], b["fwhm_vox"])
    assert_allclose(a["fwhm_vox"], c["fwhm_vox"])


def test_subset_correction_has_expected_scale():
    data = np.random.default_rng(2).normal(size=(6, 7, 8, 6))
    m = np.ones(data.shape[:3], bool)
    a = estimate_smoothness_residuals(data, m, residual_df=6, standardized=True)
    b = estimate_smoothness_residuals(
        data, m, residual_df=6, standardized=True, n_observations=12
    )
    assert_allclose(b["fwhm_vox"], np.array(a["fwhm_vox"]) / np.sqrt(2))


def test_map_estimator_z_t_conversion_and_offset_scale_invariance():
    from scipy import stats

    z = gaussian_filter(np.random.default_rng(3).normal(size=(15, 16, 17)), 1.5)
    z = z / z.std()
    m = np.ones(z.shape, bool)
    t = stats.t.ppf(stats.norm.cdf(z), 30)
    with pytest.warns(MapSmoothnessWarning):
        a = estimate_smoothness_map(z, m)
    with pytest.warns(MapSmoothnessWarning):
        b = estimate_smoothness_map(t, m, stat="T", df=30)
    with pytest.warns(MapSmoothnessWarning):
        c = estimate_smoothness_map(4 * z + 7, m)
    assert_allclose(a["fwhm_vox"], b["fwhm_vox"], rtol=1e-9)
    assert_allclose(a["fwhm_vox"], c["fwhm_vox"])


@pytest.mark.parametrize(
    "mask,fwhm",
    [
        (np.zeros((3, 3, 3)), 3),
        (np.ones((3, 3)), 3),
        (np.ones((3, 3, 3)), [1, 2]),
        (np.ones((3, 3, 3)), 0),
    ],
)
def test_invalid_geometry(mask, fwhm):
    with pytest.raises(ValueError):
        resels_from_mask(mask, fwhm)


def test_unusable_smoothness_inputs():
    m = np.ones((4, 4, 4), bool)
    with pytest.raises(ValueError):
        estimate_smoothness_residuals(np.zeros((4, 4, 4, 5)), m, residual_df=4)
    with pytest.raises(ValueError):
        estimate_smoothness_residuals(
            np.ones((4, 4, 4, 5)), m, residual_df=4, n_observations=10
        )
    with pytest.warns(MapSmoothnessWarning), pytest.raises(ValueError):
        estimate_smoothness_map(np.ones(m.shape), m)
    with pytest.raises(ValueError):
        estimate_smoothness_map(np.ones(m.shape), m, stat="T", df=None)
    with pytest.raises(ValueError):
        estimate_smoothness_residuals(np.ones((4, 4, 4, 5)), m, residual_df=6)

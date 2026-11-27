"""Mask geometry and global spatial smoothness in voxel coordinates.

Cubical-complex resel formulas adapted from spm_resels_vol.c, John Ashburner,
Copyright (C) 1998-2022 Wellcome Centre for Human Neuroimaging.
Residual roughness aggregation follows spm_est_smoothness.m, Stefan Kiebel and
Tom Nichols, Copyright (C) 2002-2022 Wellcome Centre for Human Neuroimaging.
Python adaptations: 2026; GPL-2.0-only. See docs/neuroimaging.md for boundaries.
"""

from itertools import combinations, product
import warnings

import numpy as np
from scipy import special, stats


class MapSmoothnessWarning(UserWarning):
    """Observed-map smoothness is only an approximate null-field estimate."""


def _mask(mask):
    array = np.asarray(mask)
    if array.ndim != 3 or not np.all(np.isfinite(array)):
        raise ValueError("mask must be a finite 3D array")
    array = array != 0
    if not np.any(array):
        raise ValueError("mask must contain at least one voxel")
    return array


def _triple(value, name):
    array = np.asarray(value, dtype=float)
    if array.ndim == 0:
        array = np.repeat(array, 3)
    if array.shape != (3,) or not np.all(np.isfinite(array)) or np.any(array <= 0):
        raise ValueError(f"{name} must be a positive finite scalar or length-3 vector")
    return array


def mask_geometry(mask):
    """Count included vertices, axis edges, faces, and cubes on the voxel lattice.

    Voxels are lattice vertices, NOT filled voxel boxes. A full (nx,ny,nz)
    mask spans (nx-1,ny-1,nz-1) lattice intervals. See docs for topology.
    """
    m = _mask(mask)
    counts = {}
    for dimension in range(1, 4):
        for axes in combinations(range(3), dimension):
            shape = tuple(n - (axis in axes) for axis, n in enumerate(m.shape))
            included = np.ones(shape, dtype=bool)
            for corner in product((0, 1), repeat=dimension):
                offsets = dict(zip(axes, corner))
                slices = tuple(
                    slice(offsets.get(a, 0), offsets.get(a, 0) + shape[a])
                    for a in range(3)
                )
                included &= m[slices]
            counts[axes] = int(np.count_nonzero(included))
    return dict(
        vertices=int(m.sum()),
        edges=[counts[(a,)] for a in range(3)],
        faces=[counts[(0, 1)], counts[(0, 2)], counts[(1, 2)]],
        cubes=counts[(0, 1, 2)],
    )


def resels_from_mask(mask, fwhm, *, voxel_sizes=None):
    """Return R0..R3 for a mask and axis-aligned FWHM.

    FWHM is in voxels unless voxel_sizes is supplied, in which case FWHM and
    voxel_sizes must use the same physical unit and both follow image axes.
    """
    width = _triple(fwhm, "fwhm")
    if voxel_sizes is not None:
        width = width / _triple(voxel_sizes, "voxel_sizes")
    g = mask_geometry(mask)
    ex, ey, ez = g["edges"]
    fxy, fxz, fyz = g["faces"]
    c = g["cubes"]
    x, y, z = 1 / width
    return np.array(
        [
            g["vertices"] - ex - ey - ez + fxy + fxz + fyz - c,
            (ex - fxy - fxz + c) * x
            + (ey - fxy - fyz + c) * y
            + (ez - fxz - fyz + c) * z,
            (fxy - c) * x * y + (fxz - c) * x * z + (fyz - c) * y * z,
            c * x * y * z,
        ],
        dtype=float,
    )


def derivative_mask(mask):
    """Anchors whose complete forward 2x2x2 interpolation cube is in-mask."""
    m = _mask(mask)
    if any(n < 2 for n in m.shape):
        raise ValueError("smoothness estimation requires a genuinely 3D image")
    valid = np.ones(tuple(n - 1 for n in m.shape), dtype=bool)
    for corner in product((0, 1), repeat=3):
        valid &= m[tuple(slice(i, i + n - 1) for i, n in zip(corner, m.shape))]
    result = np.zeros(m.shape, dtype=bool)
    result[:-1, :-1, :-1] = valid
    return result


def _coordinates(mask):
    anchors = derivative_mask(mask)
    if anchors.sum() < 4:
        raise ValueError(
            "mask has fewer than four complete forward derivative stencils"
        )
    return np.where(anchors)


def _gradients(field, coords):
    origin = field[coords]
    gradients = []
    for axis in range(3):
        neighbour = list(coords)
        neighbour[axis] = neighbour[axis] + 1
        gradients.append(field[tuple(neighbour)] - origin)
    return np.stack(gradients, axis=-1)


def _equivalent_fwhm(covariance, *, local):
    diagonal = np.sqrt(np.diagonal(covariance, axis1=-2, axis2=-1) / (4 * np.log(2)))
    determinants = np.maximum(np.linalg.det(covariance), 0)
    density = np.sqrt(determinants / (4 * np.log(2)) ** 3)
    if local:
        diagonal = diagonal.mean(axis=0)
        density = float(density.mean())
    if not np.isfinite(density) or density <= 0 or np.any(diagonal <= 0):
        raise ValueError(
            "spatial roughness is degenerate; finite 3D smoothness cannot be estimated"
        )
    roughness = density ** (1 / 3) * diagonal / np.prod(diagonal) ** (1 / 3)
    return 1 / roughness, float(density)


def estimate_smoothness_residuals(
    residuals, mask, *, residual_df, standardized=False, n_observations=None
):
    """Estimate global FWHM from a last-axis stack of GLM residuals.

    Raw residuals must be the FULL residual stack. They are standardized by
    sqrt(sum(e**2)/residual_df), without extra centering. If standardized=True,
    supplied images must already be e/sqrt(ResMS); a subset is allowed only
    with n_observations set to the original full sample size. Temporal
    whitening/model preparation remains the caller's responsibility.
    """
    m = _mask(mask)
    r = np.asarray(residuals, dtype=float)
    if r.ndim != 4 or r.shape[:3] != m.shape or r.shape[3] < 4:
        raise ValueError(
            "residuals must have shape (x,y,z,n) with n >= 4 matching mask"
        )
    n = r.shape[3] if n_observations is None else n_observations
    if not np.isfinite(n) or int(n) != n or n < r.shape[3]:
        raise ValueError("n_observations must be an integer >= supplied residual count")
    if not np.isfinite(residual_df) or not 0 < residual_df <= n:
        raise ValueError("residual_df must be positive and <= n_observations")
    if not standardized and n != r.shape[3]:
        raise ValueError(
            "raw residuals require the full stack; subsets must be standardized"
        )
    if not np.all(np.isfinite(r[m])):
        raise ValueError("residuals contain nonfinite values inside the search mask")
    rss = np.sum(r[m] ** 2, axis=-1)
    if np.any(rss <= np.finfo(float).tiny):
        raise ValueError("residuals have zero variance inside the search mask")
    scale = np.ones(m.shape)
    if not standardized:
        scale[m] = np.sqrt(rss / residual_df)
    coords = _coordinates(m)
    covariance = np.zeros((len(coords[0]), 3, 3))
    # Stream gradients by volume: do not allocate a 4D gradient tensor.
    for i in range(r.shape[3]):
        field = r[..., i] / scale
        gradients = _gradients(field, coords)
        covariance += np.einsum("vi,vj->vij", gradients, gradients)
    covariance *= n / (residual_df * r.shape[3])
    fwhm, density = _equivalent_fwhm(covariance, local=True)
    return dict(
        fwhm_vox=fwhm.tolist(),
        resels_per_voxel=density,
        derivative_voxels=len(coords[0]),
        source="residuals",
        standardized_input=bool(standardized),
        residual_df=float(residual_df),
        n_observations=int(n),
        supplied_volumes=r.shape[3],
        mean_derivative_covariance=covariance.mean(axis=0).tolist(),
    )


def estimate_smoothness_map(stat_map, mask, *, stat="Z", df=None):
    """Approximate smoothness from an observed map, assuming a mostly-null field.

    T scores are Gaussianized using their marginal CDF before spatial
    estimation. This is a proxy, not an exact recovery of Gaussian component
    smoothness. Signal can bias either estimator. Prefer model residuals.
    """
    m = _mask(mask)
    field = np.asarray(stat_map, dtype=float)
    if field.shape != m.shape or not np.all(np.isfinite(field[m])):
        raise ValueError("stat_map must be finite inside the mask and match its shape")
    if stat not in ("Z", "T"):
        raise ValueError("stat must be Z or T")
    if stat == "T" and (df is None or not np.isfinite(df) or df <= 1):
        raise ValueError("T fields require finite residual df > 1")
    warnings.warn(
        "Map-only smoothness assumes a mostly-null field and may be biased by signal; "
        "prefer residuals or an independently estimated FWHM. T Gaussianization is "
        "an additional approximation.",
        MapSmoothnessWarning,
        stacklevel=2,
    )
    if stat == "T":
        field = field.copy()
        values = field[m]
        # One-tail log probabilities preserve both signs and avoid 1-CDF cancellation.
        field[m] = -np.sign(values) * special.ndtri_exp(
            stats.t.logsf(np.abs(values), df)
        )
    values = field[m]
    variance = float(np.mean((values - values.mean()) ** 2))
    if not np.isfinite(variance) or variance <= np.finfo(float).tiny:
        raise ValueError("statistic map has no estimable spatial variance")
    coords = _coordinates(m)
    gradients = _gradients(field, coords)
    covariance = gradients.T @ gradients / (len(gradients) * variance)
    fwhm, density = _equivalent_fwhm(covariance, local=False)
    return dict(
        fwhm_vox=fwhm.tolist(),
        resels_per_voxel=density,
        derivative_voxels=len(coords[0]),
        source="stat_map_approximate",
        gaussianized_t=stat == "T",
        spatial_variance=variance,
        mean_derivative_covariance=covariance.tolist(),
    )

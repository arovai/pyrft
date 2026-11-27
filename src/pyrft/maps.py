"""Array/NIfTI adapters for spatial FWE height thresholding."""

from dataclasses import dataclass
import os
import warnings

import numpy as np

from . import __version__
from .height import height_threshold, _validate
from .spatial import (
    _mask,
    _triple,
    estimate_smoothness_map,
    estimate_smoothness_residuals,
    resels_from_mask,
    mask_geometry,
)


@dataclass
class MapThresholdResult:
    """Thresholded data/image plus JSON-compatible inference provenance."""

    threshold: float
    thresholded_map: object
    metadata: dict


def _load(value):
    if isinstance(value, (str, os.PathLike)):
        try:
            import nibabel as nib
        except ImportError as exc:
            raise ImportError(
                "NIfTI input requires pip install 'pyrft[nifti]'"
            ) from exc
        return nib.load(os.fspath(value))
    return value


def _array(value):
    return np.asarray(
        value.dataobj if hasattr(value, "dataobj") else value, dtype=float
    )


def _voxel_sizes(image):
    affine = np.asarray(image.affine, dtype=float)
    if affine.shape != (4, 4) or not np.all(np.isfinite(affine)):
        raise ValueError("image affine must be finite and 4x4")
    matrix = affine[:3, :3]
    sizes = np.linalg.norm(matrix, axis=0)
    if np.any(sizes <= 0):
        raise ValueError("image has a singular affine")
    direction = matrix / sizes
    if not np.allclose(direction.T @ direction, np.eye(3), atol=1e-5, rtol=0):
        raise ValueError(
            "sheared image affines are unsupported; resample explicitly first"
        )
    units = image.header.get_xyzt_units()[0]
    factors = {"mm": 1.0, "meter": 1000.0, "micron": 0.001}
    if units not in factors:
        warnings.warn(
            "NIfTI spatial units are unspecified; affine lengths are assumed to be mm.",
            UserWarning,
            stacklevel=3,
        )
    return sizes * factors.get(units, 1.0), units


def _check_grid(reference, other, name):
    if hasattr(reference, "affine") and hasattr(other, "affine"):
        rs, _ = _voxel_sizes(reference)
        osizes, _ = _voxel_sizes(other)
        # Compare world coordinates after bringing spatial units to millimetres.
        ra = np.asarray(reference.affine, float).copy()
        oa = np.asarray(other.affine, float).copy()
        ra[:3] *= (rs / np.linalg.norm(ra[:3, :3], axis=0))[0]
        oa[:3] *= (osizes / np.linalg.norm(oa[:3, :3], axis=0))[0]
        if not np.allclose(ra, oa, rtol=0, atol=1e-5):
            raise ValueError(
                f"{name} affine/grid does not match statistic image; no implicit resampling"
            )


def threshold_map(
    stat_map,
    mask,
    *,
    stat="Z",
    df=None,
    alpha=0.05,
    fwhm=None,
    fwhm_units="vox",
    residuals=None,
    residual_df=None,
    standardized_residuals=False,
    n_observations=None,
    estimate_from_map=False,
    voxel_sizes=None,
    tail="positive",
    method="rft",
):
    """Compute a global height-FWE threshold for a 3D Z/T array or NIfTI image.

    Supply exactly one smoothness route: known fwhm, residuals, or
    estimate_from_map=True (approximate, potentially signal-biased).
    A search mask is mandatory. T requires residual df. FWHM uses image-axis
    order; units are vox or mm. Two-sided inference splits alpha across tails.
    For NIfTI input output is a floating NIfTI image; for arrays it is an array.
    See docs/neuroimaging.md for estimation assumptions and limitations.
    """
    _validate(stat, df)
    if tail not in ("positive", "negative", "two-sided"):
        raise ValueError("tail must be positive, negative or two-sided")
    if not np.isfinite(alpha) or not 0 < alpha <= 0.1:
        raise ValueError("alpha must lie in (0, 0.1]")
    if fwhm_units not in ("vox", "mm"):
        raise ValueError("fwhm_units must be vox or mm")
    routes = (
        int(fwhm is not None)
        + int(residuals is not None)
        + int(bool(estimate_from_map))
    )
    if routes != 1:
        raise ValueError(
            "supply exactly one of fwhm, residuals, or estimate_from_map=True"
        )
    if residuals is None and (
        residual_df is not None or standardized_residuals or n_observations is not None
    ):
        raise ValueError("residual options require residuals")
    image, mask_image = _load(stat_map), _load(mask)
    data = _array(image)
    m = _mask(_array(mask_image))
    if data.ndim != 3 or any(n < 2 for n in data.shape) or data.shape != m.shape:
        raise ValueError(
            "stat_map must be genuinely 3D and have the same shape as mask"
        )
    if not np.all(np.isfinite(data[m])):
        raise ValueError("stat_map has nonfinite values inside the search mask")
    _check_grid(image, mask_image, "mask")
    image_like = hasattr(image, "affine")
    unit = "not_applicable"
    if image_like:
        sizes, unit = _voxel_sizes(image)
        if voxel_sizes is not None and not np.allclose(
            _triple(voxel_sizes, "voxel_sizes"), sizes
        ):
            raise ValueError("voxel_sizes disagrees with image affine")
    else:
        sizes = None if voxel_sizes is None else _triple(voxel_sizes, "voxel_sizes")
    if fwhm_units == "mm" and (fwhm is None or sizes is None):
        raise ValueError(
            "mm FWHM requires supplied fwhm and voxel sizes or a NIfTI image"
        )
    if fwhm is not None:
        width = _triple(fwhm, "fwhm")
        if fwhm_units == "mm":
            width = width / sizes
        smoothness = dict(source="supplied", fwhm_vox=width.tolist())
    elif residuals is not None:
        residual_image = _load(residuals)
        _check_grid(image, residual_image, "residuals")
        rdf = residual_df if residual_df is not None else df
        if rdf is None:
            raise ValueError(
                "residual_df is required to estimate smoothness from residuals"
            )
        smoothness = estimate_smoothness_residuals(
            _array(residual_image),
            m,
            residual_df=rdf,
            standardized=standardized_residuals,
            n_observations=n_observations,
        )
        width = np.asarray(smoothness["fwhm_vox"])
    else:
        smoothness = estimate_smoothness_map(data, m, stat=stat, df=df)
        width = np.asarray(smoothness["fwhm_vox"])
    messages = []
    if image_like and unit == "unknown":
        messages.append(
            "NIfTI spatial units are unspecified; affine lengths are assumed mm."
        )
    if smoothness["source"] == "stat_map_approximate":
        messages.append(
            "Map-only smoothness assumes a mostly-null field; signal and T Gaussianization can bias it."
        )
    if np.any(width < 3):
        message = "Estimated/supplied FWHM is below 3 voxels on at least one axis; the continuous-field approximation may be poor."
        warnings.warn(message, UserWarning, stacklevel=2)
        messages.append(message)
    resels = resels_from_mask(m, width)
    tail_alpha = alpha / 2 if tail == "two-sided" else alpha
    inference = height_threshold(
        tail_alpha, resels, stat, df, int(m.sum()), method=method
    )
    threshold = inference["threshold"]
    if tail == "positive":
        survives = data >= threshold
    elif tail == "negative":
        survives = data <= -threshold
    else:
        survives = np.abs(data) >= threshold
    output = np.where(m & survives, data, 0.0)
    if image_like:
        header = image.header.copy()
        header.set_data_dtype(np.float64)
        # Preserve NIfTI-1/2 class and coordinate transforms, never integer dtype.
        output_image = image.__class__(output, image.affine, header)
    else:
        output_image = output
    metadata = dict(
        pyrft_version=__version__,
        stat=stat,
        df=None if df is None else float(df),
        alpha=float(alpha),
        per_tail_alpha=float(tail_alpha),
        tail=tail,
        requested_method=method,
        **inference,
        resels=resels.tolist(),
        mask_voxels=int(m.sum()),
        lattice_geometry=mask_geometry(m),
        smoothness=smoothness,
        fwhm_vox=width.tolist(),
        voxel_sizes_mm=None if sizes is None else sizes.tolist(),
        fwhm_mm=None if sizes is None else (width * sizes).tolist(),
        nifti_spatial_units=unit,
        warnings=messages,
        surviving_voxels=int(np.count_nonzero(m & survives)),
        shape=list(data.shape),
        affine=None if not image_like else np.asarray(image.affine).tolist(),
        inputs=dict(
            stat_map=os.fspath(stat_map)
            if isinstance(stat_map, (str, os.PathLike))
            else None,
            mask=os.fspath(mask) if isinstance(mask, (str, os.PathLike)) else None,
            residuals=os.fspath(residuals)
            if isinstance(residuals, (str, os.PathLike))
            else None,
        ),
    )
    return MapThresholdResult(float(threshold), output_image, metadata)

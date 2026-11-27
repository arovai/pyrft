"""Command-line NIfTI height-FWE thresholding."""

import argparse
import json
from pathlib import Path

from .maps import threshold_map


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stat_map", help="3D Z/T NIfTI image")
    parser.add_argument(
        "--mask", required=True, help="Search-space mask on the same grid"
    )
    parser.add_argument("--stat", choices=["Z", "T"], default="Z")
    parser.add_argument(
        "--df", type=float, help="Residual degrees of freedom (required for T)"
    )
    parser.add_argument("--alpha", type=float, default=0.05)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--fwhm", type=float, nargs="+", help="One or three axis widths"
    )
    source.add_argument(
        "--residuals", help="4D GLM residuals, samples on the last axis"
    )
    source.add_argument(
        "--estimate-from-map",
        action="store_true",
        help="Use approximate observed-map smoothness",
    )
    parser.add_argument("--fwhm-units", choices=["vox", "mm"], default="vox")
    parser.add_argument("--residual-df", type=float)
    parser.add_argument("--standardized-residuals", action="store_true")
    parser.add_argument("--n-observations", type=int)
    parser.add_argument(
        "--tail", choices=["positive", "negative", "two-sided"], default="positive"
    )
    parser.add_argument("--method", choices=["rft", "spm"], default="rft")
    parser.add_argument("--output", required=True, help="Thresholded NIfTI output path")
    parser.add_argument(
        "--report", required=True, help="JSON inference provenance output path"
    )
    args = parser.parse_args(argv)
    if args.fwhm is not None and len(args.fwhm) not in (1, 3):
        parser.error("--fwhm requires one or three values")
    if Path(args.output).resolve() == Path(args.report).resolve():
        parser.error("--output and --report must differ")
    inputs = [args.stat_map, args.mask, args.residuals]
    outputs = [args.output, args.report]
    if any(
        Path(o).resolve() == Path(i).resolve() for o in outputs for i in inputs if i
    ):
        parser.error("output paths must not overwrite input images")
    try:
        import nibabel as nib
    except ImportError as exc:
        parser.error("NIfTI CLI requires pip install 'pyrft[nifti]': " + str(exc))
    try:
        result = threshold_map(
            args.stat_map,
            args.mask,
            stat=args.stat,
            df=args.df,
            alpha=args.alpha,
            fwhm=args.fwhm[0] if args.fwhm and len(args.fwhm) == 1 else args.fwhm,
            fwhm_units=args.fwhm_units,
            residuals=args.residuals,
            residual_df=args.residual_df,
            standardized_residuals=args.standardized_residuals,
            n_observations=args.n_observations,
            estimate_from_map=args.estimate_from_map,
            tail=args.tail,
            method=args.method,
        )
        report = dict(
            result.metadata,
            inputs=dict(
                stat_map=args.stat_map, mask=args.mask, residuals=args.residuals
            ),
        )
        payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
        nib.save(result.thresholded_map, args.output)
        Path(args.report).write_text(payload)
    except (
        ValueError,
        ImportError,
        OSError,
        nib.filebasedimages.ImageFileError,
    ) as exc:
        parser.error(str(exc))
    print(
        f"FWE height threshold: {result.threshold:.10g}; surviving voxels: {result.metadata['surviving_voxels']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

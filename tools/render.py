"""Render replay snapshots, with optional point filtering."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Inference output directory containing replay/",
    )
    parser.add_argument("--view-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--preview-frame",
        type=int,
        help="Render only this recording frame as a still image",
    )
    parser.add_argument(
        "--filter",
        dest="filter_points",
        action="store_true",
        help="Filter points before rendering",
    )
    filtering = parser.add_argument_group("Point filtering", "Used only with --filter")
    filtering.add_argument("--confidence", type=float, default=3.0)
    filtering.add_argument("--min-valid-ratio", type=float, default=0.0)
    filtering.add_argument(
        "--selection", choices=["per_state", "intersection"], default="per_state"
    )
    filtering.add_argument(
        "--sample-grid", type=int, nargs=2, default=[100, 100], metavar=("ROWS", "COLS")
    )
    filtering.add_argument(
        "--mask-dir",
        type=Path,
        help="Per-frame single-channel masks; nonzero pixels are eligible",
    )
    args = parser.parse_args(argv)
    recording = args.root / "replay"
    from slam3r.replay.renderer import render

    if args.filter_points:
        from slam3r.replay.geometry import prepare

        with TemporaryDirectory(prefix="slam3r-replay-") as workspace:
            selected = Path(workspace) / "points"
            prepare(
                recording,
                selected,
                args.confidence,
                args.min_valid_ratio,
                args.selection,
                args.sample_grid,
                args.mask_dir,
            )
            report = render(selected, args.view_config, args.output, args.preview_frame)
    else:
        report = render(recording, args.view_config, args.output, args.preview_frame)
    if args.preview_frame is None:
        print(f"Saved {args.output}; video frames: {report['video_frames']}")
    else:
        print(f"Saved preview to {args.output}")


if __name__ == "__main__":
    main()

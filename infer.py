"""Reconstruct an RGB image sequence or video."""

import argparse
import math
from pathlib import Path

import yaml

DEFAULTS = dict(
    device="cuda:0",
    pattern="*.png",
    video_fps=20.0,
    max_frames=0,
    max_points=500000,
    save_frames=False,
    save_replay=False,
    replay_fps=None,
    compile="none",
    salad_amp=False,
    token_cache_gb=4.0,
)

DEFAULT_PIPELINE = Path(__file__).resolve().parent / "configs/pipeline.yaml"

PIPELINE_FIXED = dict(
    anchor_reuse_max_age=60,
    salad_resolution=224,
    group_query_depth_relative=0.15,
    batch_start_motion_max_scales=0.8,
    loop_depth_relative=0.15,
    nonkeyframe_spike_factor=8.0,
)

PIPELINE_KEYS = {
    "da3_ffn_chunk",
    "da3_query_fusion",
    "da3_g2c_offload_threshold",
    "buffer_size",
    "confidence_min",
    "salad_reuse_ratio",
    "num_anchors",
    "anchor_conf_threshold",
    "group_query_overlap_min",
    "reference_query_overlap_min",
    "max_register_batch",
    "keyframe_add_relative_translation_threshold",
    "keyframe_add_rotation_threshold_deg",
    "loop_cooldown_keyframe",
    "loop_min_keyframe_gap",
    "loop_candidates",
    "loop_overlap_min",
    "loop_pose_rotation_max_deg",
    "loop_pose_translation_max_scales",
    "nonkeyframe_batch_size",
    "bootstrap_keyframe_count",
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", dest="config", metavar="YAML", type=Path, required=True,
        help="Model settings YAML",
    )
    parser.add_argument(
        "--config",
        dest="pipeline_config",
        metavar="YAML",
        type=Path,
        default=DEFAULT_PIPELINE,
        help="Pipeline overrides YAML",
    )
    parser.add_argument(
        "--input", type=Path, required=True, help="Image directory or video file"
    )
    parser.add_argument(
        "--output",
        type=Path, required=True,
        help="New result directory; existing directories are not overwritten",
    )
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--salad-checkpoint", type=Path)
    parser.add_argument("--device")
    parser.add_argument(
        "--pattern", help="Image filename pattern; files are sorted by name"
    )
    parser.add_argument(
        "--video-fps",
        type=float, help="Video sampling rate (default: 20 FPS; no frame duplication)",
    )
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--max-points", type=int)
    parser.add_argument(
        "--save-frames",
        action=argparse.BooleanOptionalAction, default=None,
        help="Export final per-frame depth, confidence, and cameras",
    )
    parser.add_argument(
        "--save_replay",
        action="store_true", default=None,
        help="Record replay snapshots including non-memory updates after G2C",
    )
    parser.add_argument(
        "--replay-fps",
        type=float, help="Replay FPS (default: video sampling rate, or 20 for images)",
    )
    parser.add_argument(
        "--compile",
        choices=("none", "default", "reduce-overhead"),
        help="Optional torch.compile mode for hot inference kernels (default: none)",
    )
    parser.add_argument(
        "--salad-amp",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Run SALAD retrieval in AMP BF16/FP16 (near-lossless speedup; default: false)",
    )
    parser.add_argument(
        "--token-cache-gb",
        type=float,
        help="CPU RAM cap in GiB for caching non-keyframe tokens across loop refinement (default: 4.0; 0 disables)",
    )
    overrides = vars(parser.parse_args(argv))
    with overrides["config"].open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    allowed = set(DEFAULTS) | {
        "model",
        "resolutions",
        "checkpoint",
        "salad_checkpoint",
    }
    if not isinstance(config, dict) or set(config) - allowed:
        parser.error("Config must be a mapping containing only supported parameters")
    with DEFAULT_PIPELINE.open(encoding="utf-8") as stream:
        pipeline = yaml.safe_load(stream)
    if not isinstance(pipeline, dict) or set(pipeline) != PIPELINE_KEYS:
        parser.error("Default pipeline config must contain all supported pipeline keys")
    pipeline_path = overrides["pipeline_config"].resolve()
    if pipeline_path != DEFAULT_PIPELINE.resolve():
        with pipeline_path.open(encoding="utf-8") as stream:
            custom_pipeline = yaml.safe_load(stream)
        if not isinstance(custom_pipeline, dict) or set(custom_pipeline) - PIPELINE_KEYS:
            parser.error("Pipeline config must be a mapping with only supported keys")
        pipeline.update(custom_pipeline)
    values = dict(DEFAULTS, **PIPELINE_FIXED, **pipeline, **config)
    values.update({key: value for key, value in overrides.items() if value is not None})
    if values.get("model") not in ("da3_giant", "vggt_omega"):
        parser.error("model must be da3_giant or vggt_omega")
    for key in ["checkpoint", "salad_checkpoint"]:
        if not values.get(key):
            parser.error(f"Missing config or command-line parameter: {key}")
        values[key] = str(Path(values[key]).expanduser().resolve())
    resolutions = values.get("resolutions")
    patch = 14 if values["model"] == "da3_giant" else 16
    if (
        not isinstance(resolutions, list)
        or not resolutions
        or any(
            not isinstance(size, (list, tuple))
            or len(size) != 2
            or any(type(side) is not int or side <= 0 or side % patch for side in size)
            or size[0] < size[1]
            for size in resolutions
        )
    ):
        parser.error(
            "resolutions must list [long side, short side] pairs "
            f"with positive multiples of {patch}"
        )
    if not math.isfinite(values["video_fps"]) or values["video_fps"] <= 0:
        parser.error("video_fps must be finite and positive")
    if values["replay_fps"] is not None and (
        not math.isfinite(values["replay_fps"]) or values["replay_fps"] <= 0
    ):
        parser.error("replay_fps must be finite and positive")
    if values["max_frames"] < 0 or values["max_points"] < 1:
        parser.error("max_frames must be nonnegative and max_points must be positive")
    if not math.isfinite(values["token_cache_gb"]) or values["token_cache_gb"] < 0:
        parser.error("token_cache_gb must be finite and nonnegative")
    if not (values["input"].is_dir() or values["input"].is_file()):
        parser.error("input must be an existing image directory or video file")
    if values["output"].exists():
        parser.error("output already exists; choose a new result directory")
    if type(values["buffer_size"]) is not int or (
        values["buffer_size"] != -1 and values["buffer_size"] < 1
    ):
        parser.error("buffer_size must be -1 or a positive integer")
    for key in ["da3_ffn_chunk", "da3_query_fusion"]:
        if type(values[key]) is not bool:
            parser.error(f"{key} must be true or false")
    if (
        type(values["da3_g2c_offload_threshold"]) is not int
        or values["da3_g2c_offload_threshold"] < 0
    ):
        parser.error("da3_g2c_offload_threshold must be a nonnegative integer")
    for key in [
        "num_anchors",
        "max_register_batch",
        "nonkeyframe_batch_size",
        "loop_min_keyframe_gap",
        "loop_candidates",
    ]:
        if type(values[key]) is not int or values[key] < 1:
            parser.error(f"{key} must be a positive integer")
    for key in [
        "salad_reuse_ratio",
        "group_query_overlap_min",
        "reference_query_overlap_min",
        "loop_overlap_min",
    ]:
        if not 0 < values[key] <= 1:
            parser.error(f"{key} must be in (0, 1]")
    if (
        type(values["bootstrap_keyframe_count"]) is not int
        or values["bootstrap_keyframe_count"] < 2
    ):
        parser.error("bootstrap_keyframe_count must be an integer >= 2")
    if (
        type(values["loop_cooldown_keyframe"]) is not int
        or values["loop_cooldown_keyframe"] < 0
    ):
        parser.error("loop_cooldown_keyframe must be a nonnegative integer")
    for key in [
        "confidence_min",
        "anchor_conf_threshold",
        "keyframe_add_relative_translation_threshold",
        "keyframe_add_rotation_threshold_deg",
        "loop_pose_rotation_max_deg",
        "loop_pose_translation_max_scales",
    ]:
        if not math.isfinite(values[key]) or values[key] < 0:
            parser.error(f"{key} must be finite and nonnegative")
    for key in ["config", "pipeline_config", "input", "output"]:
        values[key] = str(values[key].resolve())
    if not str(values["device"]).startswith("cuda"):
        parser.error("Inference requires a CUDA GPU")
    return argparse.Namespace(**values)


def main():
    args = parse_args()
    from slam3r.pipeline.slam import run

    run(args)


if __name__ == "__main__":
    main()

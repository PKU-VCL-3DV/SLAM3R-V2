#!/usr/bin/env bash
set -euo pipefail

# Defaults; command-line options override these settings. Run from the repository root.
MODEL_CONFIG="configs/da3_giant.yaml"       # Use configs/vggt_omega.yaml for Omega.
PIPELINE_CONFIG="configs/pipeline.yaml"
INPUT="data/walkthrough"             # Image directory or video file.
OUTPUT="outputs/walkthrough_da3"     # Must be a new directory.
PATTERN="*.jpg"                      # Image input only; use *.png for PNG.
VIDEO_FPS=20                          # Video input only; never duplicates frames.
DEVICE="cuda:0"
MAX_FRAMES=0                          # 0: all frames; counted after video sampling.
MAX_POINTS=500000                     # Maximum points in the exported PLY.
SAVE_FRAMES=false                     # Export final per-frame depth/confidence/cameras.
SAVE_REPLAY=false                     # Record snapshots for render_video.sh.
REPLAY_FPS=""                         # Empty: sampled video FPS, or 20 for images.
CHECKPOINT=""                         # Empty: use the model config.

args=(
  --model "$MODEL_CONFIG" --config "$PIPELINE_CONFIG"
  --input "$INPUT" --output "$OUTPUT"
  --pattern "$PATTERN" --video-fps "$VIDEO_FPS" --device "$DEVICE"
  --max-frames "$MAX_FRAMES" --max-points "$MAX_POINTS"
)
if [[ "$SAVE_FRAMES" == true ]]; then
  args+=(--save-frames)
else
  args+=(--no-save-frames)
fi
if [[ "$SAVE_REPLAY" == true ]]; then args+=(--save_replay); fi
if [[ -n "$REPLAY_FPS" ]]; then args+=(--replay-fps "$REPLAY_FPS"); fi
if [[ -n "$CHECKPOINT" ]]; then args+=(--checkpoint "$CHECKPOINT"); fi

python infer.py "${args[@]}" "$@"

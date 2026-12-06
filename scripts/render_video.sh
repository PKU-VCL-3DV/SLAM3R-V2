#!/usr/bin/env bash
set -euo pipefail

# Defaults; command-line options override these settings. Run from the repository root.
ROOT="outputs/office"                 # Inference output directory.
OUTPUT="outputs/office/global.mp4"
VIEW_CONFIG="configs/view.json"       # Global/Chase view, resolution and playback speed.
FILTER=true                         # Filter snapshots before rendering.
CONFIDENCE=3
MIN_VALID_RATIO=0                     # Retain at least this fraction of eligible points.
SELECTION="intersection"                 # per_state or intersection; intersection needs ratio 0.
GRID_ROWS=100
GRID_COLS=100
MASK_DIR=""                          # Optional 000000.png, etc.; reconstruction resolution.
PREVIEW_FRAME=""                     # Optional zero-based frame; set OUTPUT to a PNG path.

args=(--root "$ROOT" --output "$OUTPUT" --view-config "$VIEW_CONFIG")
if [[ "$FILTER" == true ]]; then
  args+=(--filter --confidence "$CONFIDENCE" --min-valid-ratio "$MIN_VALID_RATIO"
         --selection "$SELECTION" --sample-grid "$GRID_ROWS" "$GRID_COLS")
  if [[ -n "$MASK_DIR" ]]; then args+=(--mask-dir "$MASK_DIR"); fi
fi
if [[ -n "$PREVIEW_FRAME" ]]; then args+=(--preview-frame "$PREVIEW_FRAME"); fi

python -m tools.render "${args[@]}" "$@"

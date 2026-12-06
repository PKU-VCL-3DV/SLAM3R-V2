import copy
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

POINT_FIELDS = ("xyz", "rgb", "pixel_ids", "confidence", "sample_slots")


def candidate_pixels(shape, grid, frame_id):
    h, w = shape
    rows, cols = grid
    if (
        type(rows) is not int
        or type(cols) is not int
        or not (0 < rows <= h and 0 < cols <= w)
    ):
        raise ValueError("Sampling grid must not exceed depth resolution")
    rng = np.random.default_rng(frame_id + 33)
    yy, xx = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
    y = np.minimum(((yy + rng.random(yy.shape)) * h / rows).astype(int), h - 1)
    x = np.minimum(((xx + rng.random(xx.shape)) * w / cols).astype(int), w - 1)
    return np.unique(y.ravel() * w + x.ravel())


def project_snapshot(frame, pixels, colors, mask=None):
    depth, confidence = frame["depth"], frame["depth_conf"]
    k, pose = frame["intrinsics"], frame["c2w"]
    y, x = np.divmod(pixels, depth.shape[1])
    d, scores = depth.ravel()[pixels], confidence.ravel()[pixels]
    eligible = frame["valid_mask"].ravel()[pixels].astype(bool)
    eligible &= np.isfinite(d) & (d > 0) & np.isfinite(scores)
    if mask is not None:
        if mask.shape != depth.shape:
            raise ValueError("Sky mask dimensions must match predicted depth")
        eligible &= mask.ravel()[pixels] > 0
    rays = np.stack([x, y, np.ones_like(x)], 1) @ np.linalg.inv(k).T
    xyz = (rays * d[:, None]) @ pose[:3, :3].T + pose[:3, 3]
    eligible &= np.isfinite(xyz).all(1)
    return dict(
        xyz=xyz[eligible].astype("float32"),
        rgb=colors[eligible],
        pixel_ids=pixels[eligible],
        confidence=scores[eligible],
        sample_slots=np.flatnonzero(eligible).astype("int32"),
        candidate_count=np.int32(len(pixels)),
        c2w=pose,
        intrinsics=k,
    )


def threshold_points(data, frame_id, threshold, ratio):
    if not np.isfinite(threshold) or not 0 <= ratio <= 1:
        raise ValueError(
            "confidence must be finite and min_valid_ratio must be in [0, 1]"
        )
    confidence = data["confidence"]
    keep = confidence >= threshold
    above = int(keep.sum())
    minimum = int(np.ceil(len(confidence) * ratio))
    if above < minimum:
        tie = np.random.default_rng(frame_id + 1033).random(int(data["candidate_count"]))
        rank = np.lexsort((tie[data["sample_slots"]], -confidence))
        keep[rank[:minimum]] = True
    result = {k: (v[keep] if k in POINT_FIELDS else v) for k, v in data.items()}
    return result, dict(
        eligible=len(confidence),
        above_threshold=above,
        kept=int(keep.sum()),
        floor_added=int(keep.sum()) - above,
    )


def read_manifest(root):
    root = Path(root)
    meta = json.loads((root / "manifest.json").read_text())
    if meta["format_version"] != 1 or meta["geometry"] not in ("depth", "points"):
        raise ValueError("Unsupported replay snapshot format")
    if not meta["complete"] or meta["committed_frames"] != meta["frames"]:
        raise ValueError("Recording must be complete before filtering or rendering")
    return meta


def load_snapshot(root, meta, directory, frame_id, grid):
    root = Path(root)
    with np.load(
        root / "states" / directory / f"{frame_id:06d}.npz", allow_pickle=False
    ) as data:
        frame = {key: data[key] for key in data.files}
    if meta["geometry"] == "points":
        return frame
    pixels = candidate_pixels(frame["depth"].shape, grid, frame_id)
    with Image.open(root / "rgb" / f"{frame_id:06d}.png") as image:
        colors = np.asarray(image.convert("RGB")).reshape(-1, 3)[pixels]
    return project_snapshot(frame, pixels, colors)


def prepare(recording, output, threshold, ratio, mode, grid, mask_dir=None):
    if not np.isfinite(threshold) or not 0 <= ratio <= 1:
        raise ValueError(
            "confidence must be finite and min_valid_ratio must be in [0, 1]"
        )
    if mode not in ("per_state", "intersection") or mode == "intersection" and ratio > 0:
        raise ValueError("Intersection selection requires min_valid_ratio=0")
    recording, output = Path(recording).resolve(), Path(output).resolve()
    meta = read_manifest(recording)
    if meta["geometry"] != "depth":
        raise ValueError(
            "Filtering requires full depth snapshots; removed pixels cannot be restored"
        )
    candidate_pixels(tuple(reversed(meta["resolution"])), grid, 0)
    output.mkdir(parents=True, exist_ok=False)
    shutil.copytree(recording / "rgb", output / "rgb")
    result_meta = copy.deepcopy(meta)
    result_meta.update(geometry="points", sample_grid=list(grid), complete=False)
    (output / "manifest.json").write_text(
        json.dumps(result_meta, ensure_ascii=False, indent=2) + "\n"
    )
    versions = {i: ["initial"] for i in range(meta["frames"])}
    for event in meta["events"]:
        for frame_id in event["frame_ids"]:
            versions[frame_id].append(event["directory"])
    reports = []
    for frame_id, folders in tqdm(
        versions.items(), desc="Filtering replay points", unit="frame",
        dynamic_ncols=True,
    ):
        mask = None
        if mask_dir is not None:
            with Image.open(Path(mask_dir) / f"{frame_id:06d}.png") as image:
                mask = np.asarray(image)
            if mask.shape != tuple(reversed(meta["resolution"])):
                raise ValueError(
                    "Masks must be single-channel images matching the depth resolution"
                )
        snapshots, local_reports = [], []
        for directory in folders:
            data = load_snapshot(recording, meta, directory, frame_id, grid)
            if mask is not None:
                keep = mask.ravel()[data["pixel_ids"]] > 0
                data = {
                    key: value[keep] if key in POINT_FIELDS else value
                    for key, value in data.items()
                }
            selected, report = threshold_points(data, frame_id, threshold, ratio)
            snapshots.append(selected)
            local_reports.append(dict(frame=frame_id, state=directory, **report))
        if mode == "intersection":
            common = snapshots[0]["pixel_ids"]
            for data in snapshots[1:]:
                common = np.intersect1d(common, data["pixel_ids"])
            for data in snapshots:
                keep = np.isin(data["pixel_ids"], common)
                for key in POINT_FIELDS:
                    data[key] = data[key][keep]
        for directory, data, report in zip(folders, snapshots, local_reports):
            report["kept_before_intersection"] = report["kept"]
            report["kept"] = len(data["xyz"])
            reports.append(report)
            path = output / "states" / directory / f"{frame_id:06d}.npz"
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, **data)
    audit = dict(
        selection=mode,
        confidence=threshold,
        min_valid_ratio=ratio,
        snapshots=len(reports),
        details=reports,
    )
    (output / "filter_report.json").write_text(json.dumps(audit, indent=2) + "\n")
    result_meta.update(
        complete=True,
        filtering=dict(selection=mode, confidence=threshold, min_valid_ratio=ratio),
    )
    (output / "manifest.json").write_text(
        json.dumps(result_meta, ensure_ascii=False, indent=2) + "\n"
    )
    return audit

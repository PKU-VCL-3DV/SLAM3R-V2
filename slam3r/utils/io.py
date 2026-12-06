import json
import time

import numpy as np
import trimesh

from .image import image_from_cache


def save_frame(directory, frame_id, frame):
    np.savez(
        directory / f"{frame_id:06d}.npz",
        **{key: value.numpy() for key, value in frame.items()},
    )


def sample_frame_points(frame, image, count, rng, confidence_min):
    """Sample valid pixels within the point budget before backprojection."""
    valid = (frame["valid_mask"] & (frame["depth_conf"] >= confidence_min)).numpy()
    candidates = np.flatnonzero(valid)
    selected = rng.choice(candidates, min(count, len(candidates)), replace=False)
    y, x = np.unravel_index(selected, valid.shape)
    pixels = np.stack([x, y, np.ones_like(x)], axis=1).astype(np.float32)
    rays = pixels @ np.linalg.inv(frame["intrinsics"].numpy()).T
    local = rays * frame["depth"].numpy()[y, x, None]
    pose = frame["c2w"].numpy()
    points = local @ pose[:3, :3].T + pose[:3, 3]
    colors = (
        ((image[:, y, x].T.numpy() + 1) * 127.5).round().clip(0, 255).astype(np.uint8)
    )
    return points, colors


def export_results(output, frame_count, frames, image_cache, args, summary):
    started = time.perf_counter()
    np.save(
        output / "c2w.npy",
        np.stack([frames[i]["c2w"].numpy() for i in range(frame_count)]),
    )
    np.save(
        output / "intrinsics.npy",
        np.stack([frames[i]["intrinsics"].numpy() for i in range(frame_count)]),
    )
    point_chunks, color_chunks = [], []
    rng = np.random.default_rng(0)
    per_frame, remainder = divmod(args.max_points, frame_count)
    for frame_id in range(frame_count):
        image = image_from_cache(image_cache, frame_id)
        xyz, rgb = sample_frame_points(
            frames[frame_id],
            image,
            per_frame + (frame_id < remainder),
            rng,
            args.confidence_min,
        )
        point_chunks.append(xyz)
        color_chunks.append(rgb)
        if args.save_frames:
            save_frame(output / "frames", frame_id, frames[frame_id])
    points = np.concatenate(point_chunks)
    colors = np.concatenate(color_chunks)
    trimesh.PointCloud(points, colors).export(output / "reconstruction.ply")
    summary["points"] = len(points)
    summary["export_seconds"] = time.perf_counter() - started
    summary["total_seconds"] = summary["inference_seconds"] + summary["export_seconds"]
    summary["total_wall_seconds"] = summary["total_seconds"] + summary["replay_seconds"]
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

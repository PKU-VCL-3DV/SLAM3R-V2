import json
import time
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

from .refill import refine_nonkeyframes_for_replay

FIELDS = ("c2w", "intrinsics", "depth", "depth_conf", "valid_mask")


def arrays(frame):
    return {key: frame[key].detach().cpu().numpy() for key in FIELDS}


def write_json(path, data):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    temporary.replace(path)


class ReplayRecorder:
    def __init__(self, output, resolution, fps, model):
        self.root = Path(output) / "replay"
        self.root.mkdir()
        (self.root / "rgb").mkdir()
        (self.root / "states/initial").mkdir(parents=True)
        self.seconds = 0.0
        self.refine_nonkeyframes_seconds = 0.0
        self.latest = {}
        self.meta = dict(
            format_version=1,
            geometry="depth",
            complete=False,
            frames=0,
            committed_frames=0,
            fps=fps,
            resolution=list(resolution),
            model=model,
            image_names=[],
            timestamps=[],
            mem_ids=[],
            events=[],
        )
        self._flush()

    def _flush(self):
        write_json(self.root / "manifest.json", self.meta)

    def _snapshot(self, directory, frame_id, frame):
        relative = f"states/{directory}/{frame_id:06d}.npz"
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **arrays(frame))
        self.latest[frame_id] = relative

    def commit(self, frame_id, rgb, frame, is_keyframe, *, name, timestamp):
        started = time.perf_counter()
        if frame_id != self.meta["committed_frames"]:
            raise ValueError(
                "Replay frames must be committed in order "
                "without overwriting initial states"
            )
        image = rgb.permute(1, 2, 0).cpu().numpy()
        if image.dtype != np.uint8:
            raise ValueError("Replay RGB must use the uint8 image cache")
        Image.fromarray(image).save(self.root / "rgb" / f"{frame_id:06d}.png")
        self._snapshot("initial", frame_id, frame)
        self.meta["committed_frames"] += 1
        self.meta["frames"] = self.meta["committed_frames"]
        self.meta["image_names"].append(name)
        self.meta["timestamps"].append(timestamp)
        if is_keyframe:
            self.meta["mem_ids"].append(frame_id)
        self._flush()
        self.seconds += time.perf_counter() - started

    def _event(
        self, kind, at, reference, keyframe_ids, patch, refine_nonkeyframes_seconds=0.0
    ):
        if not patch or any(i >= self.meta["committed_frames"] for i in patch):
            raise ValueError("Replay events may only update committed frames")
        directory = (
            "final_refill" if kind == "final" else f"event_{len(self.meta['events']):03d}"
        )
        for frame_id, frame in tqdm(
            sorted(patch.items()), desc="Saving replay snapshots", unit="frame",
            dynamic_ncols=True, leave=False,
        ):
            self._snapshot(directory, frame_id, frame)
        keyframes = set(self.meta["mem_ids"])
        self.meta["events"].append(
            dict(
                id=len(self.meta["events"]),
                kind=kind,
                frame=at,
                anchor=reference,
                memory_ids=list(keyframe_ids),
                frame_ids=sorted(patch),
                directory=directory,
                nonmem_count=sum(i not in keyframes for i in patch),
                refill_seconds=refine_nonkeyframes_seconds,
            )
        )
        self._flush()

    def correction(
        self, kind, model, keyframes, frames, image_cache, detail, args, device
    ):
        started = time.perf_counter()
        updated, seconds = refine_nonkeyframes_for_replay(
            model, keyframes, frames, image_cache, detail, args, device
        )
        patch = {i: frames[i] for i in detail["memory_ids"]}
        patch.update(updated)
        self._event(
            kind,
            detail["current_id"],
            detail["anchor_id"],
            detail["memory_ids"],
            patch,
            seconds,
        )
        self.refine_nonkeyframes_seconds += seconds
        self.seconds += time.perf_counter() - started

    def finish(self, frames):
        started = time.perf_counter()
        if self.meta["committed_frames"] != len(frames):
            raise RuntimeError(
                "Initial snapshots are incomplete; recording cannot be finalized"
            )
        # Verify that final replay geometry matches the reconstruction.
        changed = {}
        for frame_id in tqdm(
            range(self.meta["frames"]), desc="Finalizing replay snapshots", unit="frame",
            dynamic_ncols=True, leave=False,
        ):
            final = arrays(frames[frame_id])
            with np.load(
                self.root / self.latest[frame_id], allow_pickle=False
            ) as previous:
                if any(not np.array_equal(final[key], previous[key]) for key in FIELDS):
                    changed[frame_id] = frames[frame_id]
        if changed:
            self._event("final", self.meta["frames"] - 1, None, [], changed)
        self.meta["complete"] = True
        self.meta["recording_seconds"] = self.seconds + time.perf_counter() - started
        self.meta["display_refill_seconds"] = self.refine_nonkeyframes_seconds
        self._flush()
        self.seconds += time.perf_counter() - started

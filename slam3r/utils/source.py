import collections
from concurrent.futures import ThreadPoolExecutor
import math
import os
import queue
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from .image import image_from_cache, preprocess_pil, select_resolution


@dataclass(frozen=True)
class Frame:
    index: int
    rgb: np.ndarray
    name: str
    timestamp: float | None


class FrameSource(ABC):
    fps: float | None
    frame_count: int | None

    @abstractmethod
    def __iter__(self):
        """Yield frames in sequence until end of input."""

    def close(self):
        """Release input resources."""

    @property
    def info(self):
        return dict(
            type=self.kind,
            path=str(self.path),
            fps=self.fps,
            frame_count=self.frame_count,
        )


class ImageSource(FrameSource):
    kind = "images"

    def __init__(self, path, pattern="*.png", fps=20.0):
        self.path = Path(path).resolve()
        self.paths = sorted(self.path.glob(pattern))
        self.fps = fps
        self.frame_count = len(self.paths)

    def __iter__(self):
        for index, path in enumerate(self.paths):
            with Image.open(path) as image:
                rgb = np.asarray(image.convert("RGB")).copy()
            yield Frame(index, rgb, path.name, index / self.fps)


class VideoSource(FrameSource):
    kind = "video"

    def __init__(self, path, fps=20.0):
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Video FPS must be finite and positive")
        self.path = Path(path).resolve()
        self.capture = cv2.VideoCapture(str(self.path), cv2.CAP_FFMPEG)
        if not self.capture.isOpened():
            self.close()
            raise ValueError(f"Cannot open video: {self.path}")
        detected_fps = self.capture.get(cv2.CAP_PROP_FPS)
        self.source_fps = (
            detected_fps if math.isfinite(detected_fps) and detected_fps > 0 else None
        )
        self.fps = min(fps, self.source_fps) if self.source_fps is not None else fps
        # Keep frame count unknown until EOF; do not scan ahead.
        self.frame_count = None

    def __iter__(self):
        count, source_index, next_sample_time = 0, 0, 0.0
        subsample = self.source_fps is None or self.fps < self.source_fps
        try:
            while True:
                success, bgr = self.capture.read()
                if not success:
                    break
                timestamp = self.capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                name = f"frame_{source_index:06d}"
                source_index += 1
                if subsample and timestamp + 1e-9 < next_sample_time:
                    continue
                next_sample_time = (
                    math.floor(timestamp * self.fps + 1e-9) + 1
                ) / self.fps
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                yield Frame(count, rgb, name, timestamp)
                count += 1
            self.frame_count = count
        finally:
            self.close()

    @property
    def info(self):
        return dict(super().info, source_fps=self.source_fps)

    def close(self):
        self.capture.release()


def open_source(path, pattern="*.png", fps=None, video_fps=20.0):
    path = Path(path)
    if path.is_dir():
        return ImageSource(path, pattern, fps if fps is not None else 20.0)
    if path.is_file():
        return VideoSource(path, video_fps)
    raise FileNotFoundError(path)


class FrameReader:
    def __init__(
        self,
        source,
        resolutions,
        max_frames=0,
        *,
        prefetch=0,
        salad_resolution=None,
    ):
        self.source = source
        self.iterator = iter(source)
        self.resolutions = resolutions
        self.resolution = None
        self.max_frames = max_frames
        self.fps = source.fps if source.fps is not None else 20.0
        self.cache = {}
        self.salad_cache = {}
        self.names = []
        self.timestamps = []
        self.done = False
        self._prefetch_size = int(prefetch)
        self._salad_resolution = (
            int(salad_resolution) if salad_resolution is not None else None
        )
        self._queue = None
        self._stop_event = None
        self._worker = None

    def _preprocess_pil_pair(self, pil_rgb, resolution):
        cropped = preprocess_pil(pil_rgb, resolution)
        uint8_chw = (
            torch.from_numpy(np.asarray(cropped).copy())
            .permute(2, 0, 1)
            .contiguous()
        )
        salad_chw = None
        if self._salad_resolution is not None:
            resized = cropped.resize(
                (self._salad_resolution, self._salad_resolution),
                Image.Resampling.BILINEAR,
            )
            salad_chw = (
                torch.from_numpy(np.asarray(resized).copy())
                .permute(2, 0, 1)
                .contiguous()
            )
        return uint8_chw, salad_chw

    def _preprocess_one(self, frame, resolution):
        return self._preprocess_pil_pair(Image.fromarray(frame.rgb), resolution)

    def _load_and_preprocess_path(self, index, path, fps, resolution):
        with Image.open(path) as image:
            rgb_img = image.convert("RGB")
            uint8_chw, salad_chw = self._preprocess_pil_pair(rgb_img, resolution)
        return (path.name, index / fps, resolution, uint8_chw, salad_chw)

    def _start_prefetch(self):
        if self._prefetch_size <= 0 or self._worker is not None:
            return
        self._queue = queue.Queue(maxsize=self._prefetch_size)
        self._stop_event = threading.Event()
        self._worker = threading.Thread(
            target=self._prefetch_loop, name="slam3r-frame-prefetch", daemon=True
        )
        self._worker.start()

    def _put_item(self, item):
        while not self._stop_event.is_set():
            try:
                self._queue.put(item, timeout=0.05)
                return True
            except queue.Full:
                continue
        return False

    def _prefetch_loop(self):
        produced = len(self.cache)
        resolution = self.resolution
        num_workers = max(2, min(6, (os.cpu_count() or 4)))
        window = max(self._prefetch_size, num_workers * 2)
        try:
            if type(self.source) is ImageSource:
                paths = self.source.paths
                fps = self.source.fps
                total = len(paths)
                if self.max_frames:
                    total = min(total, self.max_frames)
                if produced >= total:
                    self._put_item(("eof", None))
                    return
                if resolution is None:
                    with Image.open(paths[produced]) as first_img:
                        resolution = select_resolution(first_img.size, self.resolutions)
                pending = collections.deque()
                next_submit = produced
                with ThreadPoolExecutor(max_workers=num_workers) as pool:
                    while not self._stop_event.is_set():
                        while next_submit < total and len(pending) < window:
                            idx = next_submit
                            pending.append(
                                pool.submit(
                                    self._load_and_preprocess_path,
                                    idx,
                                    paths[idx],
                                    fps,
                                    resolution,
                                )
                            )
                            next_submit += 1
                        if not pending:
                            self._put_item(("eof", None))
                            return
                        payload = pending.popleft().result()
                        produced += 1
                        if not self._put_item(("frame", payload)):
                            return
                return

            pending = collections.deque()
            eof = False
            with ThreadPoolExecutor(max_workers=min(4, num_workers)) as pool:
                while not self._stop_event.is_set():
                    while not eof and len(pending) < window:
                        if self.max_frames and (produced + len(pending)) >= self.max_frames:
                            eof = True
                            break
                        try:
                            frame = next(self.iterator)
                        except StopIteration:
                            eof = True
                            break
                        if resolution is None:
                            resolution = select_resolution(
                                frame.rgb.shape[1::-1], self.resolutions
                            )
                        res = resolution
                        fut = pool.submit(self._preprocess_one, frame, res)
                        pending.append((frame.name, frame.timestamp, res, fut))
                    if not pending:
                        self._put_item(("eof", None))
                        return
                    name, timestamp, res, fut = pending.popleft()
                    uint8_chw, salad_chw = fut.result()
                    produced += 1
                    if not self._put_item(
                        ("frame", (name, timestamp, res, uint8_chw, salad_chw))
                    ):
                        return
        except BaseException as exc:
            self._put_item(("error", exc))

    def _stop_prefetch(self):
        if self._worker is not None:
            self._stop_event.set()
            while True:
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    break
            self._worker.join(timeout=5.0)
            self._worker = None
            self._queue = None
            self._stop_event = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._stop_prefetch()
        self.source.close()

    @property
    def frame_count(self):
        if self.done:
            return len(self.cache)
        count = self.source.frame_count
        if self.max_frames:
            return min(count, self.max_frames) if count is not None else self.max_frames
        return count

    def has_frame(self, index):
        if index < len(self.cache):
            return True
        if self._prefetch_size > 0 and self._worker is None and not self.done:
            self._start_prefetch()
        while index >= len(self.cache):
            if self.done or (self.max_frames and len(self.cache) >= self.max_frames):
                self.done = True
                return False
            if self._worker is not None:
                kind, payload = self._queue.get()
                if kind == "eof":
                    self.done = True
                    return False
                if kind == "error":
                    self.done = True
                    raise payload
                name, timestamp, resolution, uint8_chw, salad_chw = payload
                if self.resolution is None:
                    self.resolution = resolution
                frame_id = len(self.cache)
                self.cache[frame_id] = uint8_chw
                if salad_chw is not None:
                    self.salad_cache[frame_id] = salad_chw
                self.names.append(name)
                self.timestamps.append(
                    timestamp if timestamp is not None else frame_id / self.fps
                )
            else:
                try:
                    frame = next(self.iterator)
                except StopIteration:
                    self.done = True
                    return False
                if self.resolution is None:
                    self.resolution = select_resolution(
                        frame.rgb.shape[1::-1], self.resolutions
                    )
                uint8_chw, salad_chw = self._preprocess_one(frame, self.resolution)
                frame_id = len(self.cache)
                self.cache[frame_id] = uint8_chw
                if salad_chw is not None:
                    self.salad_cache[frame_id] = salad_chw
                self.names.append(frame.name)
                self.timestamps.append(
                    frame.timestamp if frame.timestamp is not None else frame_id / self.fps
                )
        return True

    def image(self, index):
        if not self.has_frame(index):
            raise IndexError(index)
        return image_from_cache(self.cache, index)

    def image_uint8(self, index):
        if not self.has_frame(index):
            raise IndexError(index)
        return self.cache[index]

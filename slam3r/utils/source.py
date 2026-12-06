import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from .image import image_from_cache, preprocess_image, select_resolution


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
    def __init__(self, source, resolutions, max_frames=0):
        self.source = source
        self.iterator = iter(source)
        self.resolutions = resolutions
        self.resolution = None
        self.max_frames = max_frames
        self.fps = source.fps if source.fps is not None else 20.0
        self.cache = {}
        self.names = []
        self.timestamps = []
        self.done = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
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
        while index >= len(self.cache):
            if self.done or self.max_frames and len(self.cache) >= self.max_frames:
                self.done = True
                return False
            try:
                frame = next(self.iterator)
            except StopIteration:
                self.done = True
                return False
            if self.resolution is None:
                self.resolution = select_resolution(
                    frame.rgb.shape[1::-1], self.resolutions
                )
            image = preprocess_image(Image.fromarray(frame.rgb), self.resolution)
            frame_id = len(self.cache)
            self.cache[frame_id] = (
                ((image + 1.0) * 127.5).round().to(torch.uint8).contiguous()
            )
            self.names.append(frame.name)
            self.timestamps.append(
                frame.timestamp if frame.timestamp is not None else frame_id / self.fps
            )
        return True

    def image(self, index):
        if not self.has_frame(index):
            raise IndexError(index)
        return image_from_cache(self.cache, index)

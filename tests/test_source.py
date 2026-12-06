import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import imageio_ffmpeg
import numpy as np
import torch
from PIL import Image

import infer
from slam3r.pipeline.slam import run
from slam3r.utils.source import (
    Frame,
    FrameReader,
    FrameSource,
    ImageSource,
    VideoSource,
    open_source,
)


class GeneratedSource(FrameSource):
    kind = "generated"
    path = "generated"
    fps = None
    frame_count = None

    def __init__(self, frames):
        self.frames = frames
        self.read_count = 0
        self.closed = False

    def __iter__(self):
        for i, rgb in enumerate(self.frames):
            self.read_count += 1
            yield Frame(i, rgb, str(i), None)

    def close(self):
        self.closed = True


class SourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.images = cls.root / "frames"
        cls.images.mkdir()
        cls.rgb = [
            np.random.default_rng(i).integers(0, 256, (24, 32, 3), dtype=np.uint8)
            for i in range(4)
        ]
        for i, rgb in enumerate(cls.rgb):
            Image.fromarray(rgb).save(cls.images / f"{i:06d}.png")
        cls.video = cls.root / "test video.mkv"
        cls.fast_video = cls.root / "30fps.mkv"
        for video, fps in [(cls.video, 5), (cls.fast_video, 30)]:
            subprocess.run(
                [
                    imageio_ffmpeg.get_ffmpeg_exe(),
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-s",
                    "32x24",
                    "-r",
                    str(fps),
                    "-i",
                    "-",
                    "-c:v",
                    "ffv1",
                    "-pix_fmt",
                    "bgr0",
                    "-threads",
                    "1",
                    str(video),
                ],
                input=b"".join(rgb.tobytes() for rgb in cls.rgb),
                check=True,
            )

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_image_and_lossless_video_rgb_are_identical(self):
        source = VideoSource(self.video)
        self.assertIsNone(source.frame_count)
        self.assertEqual(source.fps, 5.0)
        video = list(source)
        images = list(ImageSource(self.images, fps=5.0))
        self.assertEqual(source.frame_count, 4)
        self.assertFalse(source.capture.isOpened())
        self.assertEqual(len(video), len(images))
        for i, (a, b) in enumerate(zip(video, images)):
            self.assertEqual(a.index, b.index)
            self.assertEqual(a.timestamp, b.timestamp)
            np.testing.assert_array_equal(a.rgb, self.rgb[i])
            np.testing.assert_array_equal(a.rgb, b.rgb)

    def test_preprocessed_cache_is_identical(self):
        with FrameReader(VideoSource(self.video), [[32, 24]]) as video:
            with FrameReader(ImageSource(self.images), [[32, 24]]) as images:
                for i in range(4):
                    self.assertTrue(torch.equal(video.image(i), images.image(i)))
                    self.assertTrue(torch.equal(video.cache[i], images.cache[i]))
                self.assertFalse(video.has_frame(4))
                self.assertEqual(video.frame_count, 4)

    def test_unknown_length_is_lazy_and_cached(self):
        source = GeneratedSource(self.rgb)
        with FrameReader(source, [[32, 24]]) as reader:
            self.assertIsNone(reader.frame_count)
            self.assertEqual(source.read_count, 0)
            first = reader.image(0)
            self.assertEqual(source.read_count, 1)
            self.assertTrue(torch.equal(reader.image(0), first))
            self.assertEqual(source.read_count, 1)
            self.assertTrue(reader.has_frame(3))
            self.assertFalse(reader.has_frame(4))
            self.assertEqual(reader.frame_count, 4)
            self.assertEqual(reader.timestamps, [0.0, 0.05, 0.1, 0.15])
        self.assertTrue(source.closed)

    def test_limit_does_not_read_extra_frames(self):
        source = GeneratedSource(self.rgb)
        with FrameReader(source, [[32, 24]], max_frames=2) as reader:
            self.assertTrue(reader.has_frame(1))
            self.assertFalse(reader.has_frame(2))
            self.assertEqual(source.read_count, 2)
            self.assertEqual(reader.frame_count, 2)
        self.assertTrue(source.closed)

    def test_exception_closes_input(self):
        source = GeneratedSource(self.rgb)
        with self.assertRaisesRegex(RuntimeError, "inference failed"):
            with FrameReader(source, [[32, 24]]) as reader:
                reader.image(0)
                raise RuntimeError("inference failed")
        self.assertTrue(source.closed)

    def test_higher_target_fps_does_not_duplicate_or_retime_frames(self):
        source = VideoSource(self.video, fps=10.0)
        with FrameReader(source, [[32, 24]]) as reader:
            self.assertEqual(reader.fps, 5.0)
            reader.image(3)
            np.testing.assert_allclose(reader.timestamps, [0.0, 0.2, 0.4, 0.6])
            self.assertFalse(reader.has_frame(4))
        self.assertFalse(source.capture.isOpened())

    def test_default_video_sampling_uses_source_timestamps(self):
        source = VideoSource(self.fast_video)
        self.assertEqual(source.fps, 20.0)
        self.assertEqual(source.info["source_fps"], 30.0)
        self.assertIsNone(source.frame_count)
        frames = list(source)
        self.assertEqual(source.frame_count, 3)
        for index, (frame, original) in enumerate(zip(frames, [0, 2, 3])):
            self.assertEqual(frame.index, index)
            self.assertEqual(frame.name, f"frame_{original:06d}")
            self.assertAlmostEqual(frame.timestamp, original / 30.0, places=3)
            np.testing.assert_array_equal(frame.rgb, self.rgb[original])
        self.assertFalse(source.capture.isOpened())

    def test_lower_video_sampling_rate(self):
        source = VideoSource(self.video, fps=2.5)
        frames = list(source)
        self.assertEqual(source.fps, 2.5)
        self.assertEqual(source.frame_count, 2)
        for frame, original in zip(frames, [0, 2]):
            self.assertAlmostEqual(frame.timestamp, original / 5.0)
            np.testing.assert_array_equal(frame.rgb, self.rgb[original])

    def test_sampled_video_remains_lazy_and_limit_stops_decoding(self):
        source = VideoSource(self.fast_video)
        with FrameReader(source, [[32, 24]], max_frames=2) as reader:
            self.assertEqual(source.capture.get(cv2.CAP_PROP_POS_FRAMES), 0)
            reader.image(0)
            self.assertEqual(source.capture.get(cv2.CAP_PROP_POS_FRAMES), 1)
            reader.image(1)
            self.assertEqual(source.capture.get(cv2.CAP_PROP_POS_FRAMES), 3)
            self.assertFalse(reader.has_frame(2))
            self.assertEqual(source.capture.get(cv2.CAP_PROP_POS_FRAMES), 3)
            self.assertEqual(reader.frame_count, 2)
        self.assertFalse(source.capture.isOpened())

    def test_irregular_timestamps_do_not_cause_catchup_bursts(self):
        timestamps = [0.0, 0.04, 0.2, 0.21, 0.25, 0.3]
        capture = Mock()
        capture.isOpened.return_value = True
        capture.get.side_effect = lambda key: (
            30.0
            if key == cv2.CAP_PROP_FPS
            else timestamps[capture.read.call_count - 1] * 1000
        )
        capture.read.side_effect = [(True, self.rgb[0][..., ::-1])] * len(
            timestamps
        ) + [(False, None)]
        with patch("slam3r.utils.source.cv2.VideoCapture", return_value=capture):
            frames = list(VideoSource(self.fast_video))
        np.testing.assert_allclose(
            [frame.timestamp for frame in frames], [0.0, 0.2, 0.25, 0.3]
        )
        self.assertEqual([frame.index for frame in frames], [0, 1, 2, 3])
        capture.release.assert_called_once()

    def test_low_fps_timestamp_jitter_keeps_all_frames(self):
        timestamps = [0.0, 0.199, 0.4, 0.599]
        capture = Mock()
        capture.isOpened.return_value = True
        capture.get.side_effect = lambda key: (
            5.0
            if key == cv2.CAP_PROP_FPS
            else timestamps[capture.read.call_count - 1] * 1000
        )
        capture.read.side_effect = [(True, rgb[..., ::-1]) for rgb in self.rgb] + [
            (False, None)
        ]
        with patch("slam3r.utils.source.cv2.VideoCapture", return_value=capture):
            source = VideoSource(self.video)
            frames = list(source)
        self.assertEqual(source.fps, 5.0)
        self.assertEqual(len(frames), 4)
        np.testing.assert_allclose([frame.timestamp for frame in frames], timestamps)
        for frame, rgb in zip(frames, self.rgb):
            np.testing.assert_array_equal(frame.rgb, rgb)

    def test_sampling_rate_is_independent_of_replay_fps_and_image_input(self):
        source = open_source(self.fast_video, fps=7.0, video_fps=20.0)
        self.assertEqual(source.fps, 20.0)
        self.assertEqual(len(list(source)), 3)
        images = open_source(self.images, fps=7.0, video_fps=1.0)
        self.assertEqual(images.fps, 7.0)
        self.assertEqual(len(list(images)), 4)

    def test_video_fps_cli_default_override_and_invalid_values(self):
        argv = [
            "--model",
            str(Path(__file__).resolve().parents[1] / "configs/da3_giant.yaml"),
            "--input",
            str(self.fast_video),
            "--output",
            str(self.root / "new"),
        ]
        self.assertEqual(infer.parse_args(argv).video_fps, 20.0)
        self.assertEqual(infer.parse_args(argv + ["--video-fps", "12"]).video_fps, 12.0)
        for invalid in ["0", "-1", "nan", "inf"]:
            with self.subTest(fps=invalid), patch("sys.stderr"):
                with self.assertRaises(SystemExit):
                    infer.parse_args(argv + ["--video-fps", invalid])
                with self.assertRaises(ValueError):
                    VideoSource(self.video, fps=float(invalid))

    def test_gray_and_rgba_images_are_converted_to_rgb(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            Image.fromarray(np.full((24, 32), 30, dtype=np.uint8)).save(path / "0.png")
            Image.fromarray(np.full((24, 32, 4), 80, dtype=np.uint8)).save(
                path / "1.png"
            )
            for frame, value in zip(ImageSource(path), [30, 80]):
                self.assertEqual(frame.rgb.shape, (24, 32, 3))
                self.assertTrue(np.all(frame.rgb == value))

    def test_too_few_frames_fail_before_loading_model(self):
        config = Path(__file__).resolve().parents[1] / "configs/da3_giant.yaml"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            for count in [0, 1]:
                if count:
                    Image.fromarray(self.rgb[0]).save(path / "0.png")
                args = infer.parse_args(
                    [
                        "--model",
                        str(config),
                        "--input",
                        directory,
                        "--output",
                        str(path / "new"),
                    ]
                )
                with patch("slam3r.pipeline.slam.load_model") as model:
                    with self.assertRaisesRegex(ValueError, "at least two"):
                        run(args)
                    model.assert_not_called()
                self.assertFalse((path / "new").exists())

import contextlib
import io
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from slam3r.replay.geometry import read_manifest
from slam3r.replay.recorder import ReplayRecorder
from tools.render import main


class RenderCLITests(unittest.TestCase):
    def recording(self, directory):
        recorder = ReplayRecorder(directory, [2, 2], 20.0, "test")
        frames = {}
        for i in range(2):
            frames[i] = dict(
                c2w=torch.eye(4),
                intrinsics=torch.eye(3),
                depth=torch.ones(2, 2),
                depth_conf=torch.full((2, 2), 4.0),
                valid_mask=torch.ones(2, 2, dtype=torch.bool),
            )
            recorder.commit(
                i,
                torch.zeros(3, 2, 2, dtype=torch.uint8),
                frames[i],
                True,
                name=f"{i}.png",
                timestamp=i / 20.0,
            )
        recorder.finish(frames)
        return recorder.root

    def test_without_filter_uses_original_recording(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            root = self.recording(directory)
            with patch("slam3r.replay.geometry.prepare") as prepare:
                with patch(
                    "slam3r.replay.renderer.render", return_value={"video_frames": 1}
                ) as render:
                    main(
                        [
                            "--root",
                            str(root.parent),
                            "--view-config",
                            "configs/view.json",
                            "--output",
                            "video.mp4",
                        ]
                    )
            prepare.assert_not_called()
            self.assertEqual(render.call_args.args[0], root)

    def test_filter_and_render_keep_raw_recording_and_remove_cache(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            root = self.recording(directory)
            before = (root / "manifest.json").read_bytes()
            selected = []

            def render(points, *args):
                selected.append(points)
                self.assertEqual(read_manifest(points)["geometry"], "points")
                with np.load(points / "states/initial/000000.npz") as data:
                    self.assertEqual(len(data["xyz"]), 4)
                return {"video_frames": 1}

            with patch("slam3r.replay.renderer.render", side_effect=render):
                main(
                    [
                        "--root",
                        str(root.parent),
                        "--view-config",
                        "configs/view.json",
                        "--output",
                        "video.mp4",
                        "--filter",
                        "--confidence",
                        "3",
                        "--sample-grid",
                        "2",
                        "2",
                    ]
                )
            self.assertFalse(selected[0].parent.exists())
            self.assertEqual((root / "manifest.json").read_bytes(), before)

    def test_render_failure_also_removes_filter_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.recording(directory)
            selected = []

            def fail(points, *args):
                selected.append(points)
                raise RuntimeError("encoding failed")

            with patch("slam3r.replay.renderer.render", side_effect=fail):
                with self.assertRaisesRegex(RuntimeError, "encoding failed"):
                    main(
                        [
                            "--root",
                            str(root.parent),
                            "--view-config",
                            "configs/view.json",
                            "--output",
                            "video.mp4",
                            "--filter",
                            "--sample-grid",
                            "2",
                            "2",
                        ]
                    )
            self.assertFalse(selected[0].parent.exists())
            self.assertTrue(read_manifest(root)["complete"])


if __name__ == "__main__":
    unittest.main()

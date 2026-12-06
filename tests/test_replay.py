import io
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from slam3r.replay.geometry import (
    candidate_pixels,
    prepare,
    project_snapshot,
    read_manifest,
    threshold_points,
)
from slam3r.replay.recorder import ReplayRecorder
from slam3r.replay.refill import refine_nonkeyframes_for_replay


def frame(depth=1.0, x=0.0):
    pose = torch.eye(4)
    pose[0, 3] = x
    return dict(
        c2w=pose,
        intrinsics=torch.eye(3),
        depth=torch.full((2, 2), float(depth)),
        depth_conf=torch.full((2, 2), 4.0),
        valid_mask=torch.ones(2, 2, dtype=torch.bool),
    )


def recording(path, n=3):
    recorder = ReplayRecorder(path, [2, 2], 20.0, "test")
    frames = {i: frame(x=i * 0.1) for i in range(n)}
    for i in range(n):
        recorder.commit(
            i,
            torch.full((3, 2, 2), 40, dtype=torch.uint8),
            frames[i],
            i in [0, n - 1],
            name=f"{i}.png",
            timestamp=i / 20.0,
        )
    return (recorder, frames)


class RecorderTests(unittest.TestCase):
    def test_first_event_and_final_are_independent(self):
        with tempfile.TemporaryDirectory() as temp:
            recorder, frames = recording(temp)
            with self.assertRaises(ValueError):
                read_manifest(recorder.root)
            patch_frame = frame(depth=2.0)
            detail = dict(memory_ids=[0, 2], current_id=2, anchor_id=0)
            with patch(
                "slam3r.replay.refill.refine_nonkeyframes",
                return_value=({1: patch_frame}, {}),
            ):
                recorder.correction(
                    "loop",
                    None,
                    {0: None, 2: None},
                    frames,
                    {},
                    detail,
                    SimpleNamespace(anchor_conf_threshold=1.5, nonkeyframe_batch_size=16),
                    torch.device("cpu"),
                )
            self.assertEqual(float(frames[1]["depth"][0, 0]), 1.0)
            with np.load(recorder.root / "states/initial/000001.npz") as z:
                self.assertEqual(z["depth"][0, 0], 1.0)
            with np.load(recorder.root / "states/event_000/000001.npz") as z:
                self.assertEqual(z["depth"][0, 0], 2.0)
            recorder.finish(frames)
            meta = read_manifest(recorder.root)
            self.assertEqual(
                [(e["kind"], e["frame"]) for e in meta["events"]],
                [("loop", 2), ("final", 2)],
            )
            self.assertEqual(meta["events"][0]["frame_ids"], [0, 1, 2])
            self.assertEqual(meta["events"][0]["nonmem_count"], 1)
            with np.load(recorder.root / "states/final_refill/000001.npz") as z:
                self.assertEqual(z["depth"][0, 0], 1.0)

    def test_no_loop_and_repeated_commit(self):
        with tempfile.TemporaryDirectory() as temp:
            recorder, frames = recording(temp, 2)
            with self.assertRaises(ValueError):
                recorder.commit(
                    0,
                    torch.zeros(3, 2, 2, dtype=torch.uint8),
                    frames[0],
                    True,
                    name=f"{0}.png",
                    timestamp=0 / 20.0,
                )
            with self.assertRaises(ValueError):
                recorder._event("loop", 1, 0, [0], {2: frame()})
            recorder.finish(frames)
            self.assertEqual(read_manifest(recorder.root)["events"], [])

    def test_refine_nonkeyframes_preserves_all_random_states(self):
        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)
        py, np_state, torch_state = (
            random.getstate(),
            np.random.get_state(),
            torch.get_rng_state().clone(),
        )

        def predict(*args, **kwargs):
            random.random()
            np.random.random()
            torch.rand(4)
            return ({1: frame(2)}, {})

        with patch("slam3r.replay.refill.refine_nonkeyframes", side_effect=predict):
            updated, _ = refine_nonkeyframes_for_replay(
                None,
                {0: None, 2: None},
                {1: frame()},
                {},
                dict(memory_ids=[0, 2], current_id=2),
                SimpleNamespace(anchor_conf_threshold=1.5, nonkeyframe_batch_size=16),
                torch.device("cpu"),
            )
        self.assertEqual(set(updated), {1})
        self.assertEqual(random.getstate(), py)
        np.testing.assert_array_equal(np.random.get_state()[1], np_state[1])
        self.assertTrue(torch.equal(torch.get_rng_state(), torch_state))

    def test_refine_nonkeyframes_exception_restores_rng(self):
        torch.manual_seed(7)
        before = torch.get_rng_state().clone()

        def fail(*args, **kwargs):
            torch.rand(4)
            raise RuntimeError("refill failed")

        with patch("slam3r.replay.refill.refine_nonkeyframes", side_effect=fail):
            with self.assertRaisesRegex(RuntimeError, "refill failed"):
                refine_nonkeyframes_for_replay(
                    None,
                    {0: None, 2: None},
                    {1: frame()},
                    {},
                    dict(memory_ids=[0, 2], current_id=2),
                    SimpleNamespace(anchor_conf_threshold=1.5, nonkeyframe_batch_size=16),
                    torch.device("cpu"),
                )
        self.assertTrue(torch.equal(before, torch.get_rng_state()))


class GeometryTests(unittest.TestCase):
    def test_rgb_and_depth_correspond(self):
        f = {k: v.numpy() for k, v in frame(x=2).items()}
        f["depth"] = np.array([[1, 0], [np.nan, 2]], dtype="float32")
        colors = np.arange(12, dtype="uint8").reshape(4, 3)
        data = project_snapshot(f, np.arange(4), colors)
        np.testing.assert_array_equal(data["pixel_ids"], [0, 3])
        np.testing.assert_array_equal(data["xyz"], [[2, 0, 1], [4, 2, 2]])
        np.testing.assert_array_equal(data["rgb"], colors[[0, 3]])

    def test_mask_and_empty_frame_cannot_be_filled(self):
        f = {k: v.numpy() for k, v in frame().items()}
        data = project_snapshot(
            f, np.arange(4), np.zeros((4, 3), "uint8"), mask=np.array([[0, 0], [0, 1]])
        )
        result, audit = threshold_points(data, 0, 10, 1.0)
        np.testing.assert_array_equal(result["pixel_ids"], [3])
        self.assertEqual(audit["eligible"], 1)
        f["valid_mask"][:] = False
        data = project_snapshot(f, np.arange(4), np.zeros((4, 3), "uint8"))
        result, audit = threshold_points(data, 0, 10, 1.0)
        self.assertEqual(len(result["xyz"]), 0)
        self.assertEqual(audit["floor_added"], 0)

    def test_floor_and_tie_order(self):
        data = dict(
            confidence=np.array([8.0, 4.0, 2.0, 1.0, 0.5]),
            sample_slots=np.arange(5),
            candidate_count=np.int32(5),
            pixel_ids=np.arange(5),
            xyz=np.zeros((5, 3)),
            rgb=np.zeros((5, 3)),
        )
        result, audit = threshold_points(data, 3, 5, 0.5)
        np.testing.assert_array_equal(result["pixel_ids"], [0, 1, 2])
        self.assertEqual(audit["floor_added"], 2)
        data["confidence"][:] = 1
        a, _ = threshold_points(data, 3, 5, 0.5)
        b, _ = threshold_points(data, 3, 5, 0.5)
        np.testing.assert_array_equal(a["pixel_ids"], b["pixel_ids"])

    def test_bad_grid_and_intersection_floor(self):
        for grid in [[0, 1], [3, 1], [1.5, 1]]:
            with self.assertRaises(ValueError):
                candidate_pixels((2, 2), grid, 0)
        with self.assertRaises(ValueError):
            prepare("missing", "unused", 3, 0.25, "intersection", [1, 1])

    def test_filter_is_self_contained_and_keeps_source(self):
        with tempfile.TemporaryDirectory() as temp:
            recorder, frames = recording(temp, 2)
            recorder.finish(frames)
            source = (recorder.root / "manifest.json").read_bytes()
            target = Path(temp) / "selected"
            prepare(recorder.root, target, 3, 0, "intersection", [2, 2])
            self.assertEqual(read_manifest(target)["geometry"], "points")
            self.assertTrue((target / "rgb/000000.png").is_file())
            self.assertEqual((recorder.root / "manifest.json").read_bytes(), source)
            with np.load(target / "states/initial/000000.npz") as z:
                np.testing.assert_array_equal(z["rgb"], np.full((4, 3), 40))
            with self.assertRaises(FileExistsError):
                prepare(recorder.root, target, 3, 0, "intersection", [2, 2])
            with self.assertRaises(ValueError):
                prepare(target, Path(temp) / "again", 3, 0, "per_state", [2, 2])


class TimelineTests(unittest.TestCase):
    def test_fractional_playback_has_no_frame_count_drift(self):
        from slam3r.replay.renderer import VideoWriter

        writer = VideoWriter.__new__(VideoWriter)
        writer.cfg = dict(output_fps=24.0)
        writer.clock, writer.frames = (0.0, 0)
        writer.process = SimpleNamespace(stdin=io.BytesIO())
        anchor = SimpleNamespace(image=lambda *args: Image.new("RGB", (2, 2)))
        for frame_id in range(1000):
            writer.emit(1 / (29.97 * 2.5), anchor, frame_id)
        writer.emit(0.5, anchor, 999)
        expected = round((1000 / (29.97 * 2.5) + 0.5) * 24)
        self.assertEqual(writer.frames, expected)
        self.assertEqual(len(writer.process.stdin.getvalue()), expected * 12)

    def test_view_is_right_handed_and_rejects_degenerate_up(self):
        from slam3r.replay.renderer import look_at

        view = look_at(np.array([2.0, -3.0, -4.0]), np.zeros(3), [0, -1, 0])
        np.testing.assert_allclose(view[:3, :3] @ view[:3, :3].T, np.eye(3), atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(view[:3, :3]), 1.0)
        with self.assertRaises(ValueError):
            look_at(np.array([0, 1, 0]), np.zeros(3), [0, -1, 0])


if __name__ == "__main__":
    unittest.main()

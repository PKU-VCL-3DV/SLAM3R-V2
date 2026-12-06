import contextlib
import io
import json
import tempfile
import time
import unittest
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from slam3r.pipeline.memory import (
    RetrievalBuffer,
    batch_pose_keyframe_decisions,
    make_keyframe,
    update_keyframe_geometry,
)
from slam3r.pipeline.slam import _Pipeline
from slam3r.retrieval import SaladRetriever
from slam3r.utils.frames import (
    empty_conditions,
    register_batch_cached,
    register_one,
    register_one_cached,
)
from slam3r.utils.geometry import overlap_reference, query_overlap, world_points


def frame(x=0.0):
    pose = torch.eye(4)
    pose[0, 3] = x
    return dict(
        c2w=pose,
        intrinsics=torch.eye(3),
        depth=torch.ones(1, 1),
        depth_conf=torch.ones(1, 1),
        valid_mask=torch.ones(1, 1, dtype=torch.bool),
    )


class PipelineUtilityTests(unittest.TestCase):
    def test_overlap_is_bidirectional_and_symmetric(self):
        device = torch.device("cpu")
        data = frame()
        data["depth"] = torch.ones(2, 2)
        data["depth_conf"] = torch.ones(2, 2)
        data["valid_mask"] = torch.ones(2, 2, dtype=torch.bool)
        image = torch.zeros(3, 2, 2)
        full = make_keyframe(0, image, torch.zeros(1), data, device)
        masked = dict(data, valid_mask=torch.tensor([[True, False], [False, False]]))
        partial = make_keyframe(1, image, torch.zeros(1), masked, device)
        a = query_overlap(full, overlap_reference(masked, device), device, 0.15)
        b = query_overlap(partial, overlap_reference(data, device), device, 0.15)
        self.assertEqual(a["overlap"], 0.25)
        self.assertEqual(b["overlap"], 0.25)
        self.assertEqual(sorted(a["directional"]), [0.25, 1.0])
        self.assertEqual(sorted(b["directional"]), [0.25, 1.0])

    def test_admission_scans_each_frame_against_last_admitted_keyframe(self):
        reference = make_keyframe(
            0,
            torch.zeros(3, 1, 1),
            torch.zeros(1),
            frame(),
            torch.device("cpu"),
        )
        decisions = batch_pose_keyframe_decisions(
            reference,
            [frame(x) for x in [0.1, 0.3, 0.4, 0.6]],
            0.2,
            20.0,
        )
        self.assertEqual(decisions, [False, True, False, True])

    def test_geometry_update_preserves_features_and_returns_focal_change(self):
        device = torch.device("cpu")
        entry = make_keyframe(0, torch.zeros(3, 1, 1), torch.zeros(1), frame(), device)
        keyframes, frames = {0: entry}, {0: entry.frame}
        image, token = entry.image_gpu, entry.token_gpu
        changed = frame(1.0)
        changed["intrinsics"][0, 0] = 2
        changed["intrinsics"][1, 1] = 3
        delta = update_keyframe_geometry(keyframes, frames, 0, changed, device)
        torch.testing.assert_close(delta, torch.tensor([1.0, 2.0], dtype=torch.float64))
        self.assertIs(frames[0], changed)
        self.assertIs(entry.image_gpu, image)
        self.assertIs(entry.token_gpu, token)
        torch.testing.assert_close(entry.points_world, world_points(changed))
        torch.testing.assert_close(entry.points_world_gpu, world_points(changed))

    def test_reference_retry_updates_only_an_accepted_cache(self):
        for batch_size, accepted in ((1, True), (1, False), (5, True), (5, False)):
            with self.subTest(batch_size=batch_size, accepted=accepted):
                args = SimpleNamespace(
                    max_register_batch=batch_size,
                    batch_start_motion_max_scales=0.8,
                    anchor_conf_threshold=1.5,
                )
                pipeline = _Pipeline(args, None)
                original, retried = frame(2.0), frame(0.1)
                reference, retry_reference = torch.eye(4), torch.eye(4) * 2
                original_cache, retry_cache = object(), object()
                pipeline.cached_anchor_conditions = (original_cache, reference, 1.0)
                pipeline.cached_reference_id = 0
                pipeline.keyframes = {0: object(), 10: object()}
                pipeline.frames = {0: frame()}
                pipeline.device = torch.device("cpu")
                pipeline.model = Mock()
                pipeline.model.prepare_anchor.return_value = retry_cache
                pipeline.timing = dict(register=0.0, scene_prepare=0.0, overlap=0.0)
                pipeline.events = io.StringIO()
                batch = [
                    dict(
                        frame_id=1,
                        image=object(),
                        token=object(),
                        scores={},
                        anchor_candidate_overlaps={0: 0.2, 10: 0.9},
                    )
                ]
                with (
                    patch(
                        "slam3r.pipeline.slam.register_one_cached",
                        side_effect=[original, retried],
                    ),
                    patch(
                        "slam3r.pipeline.slam.register_batch_cached",
                        side_effect=[[original], [retried]],
                    ),
                    patch(
                        "slam3r.pipeline.slam.batch_start_motion_ratio",
                        side_effect=[2.0, 0.2 if accepted else 2.0],
                    ),
                    patch(
                        "slam3r.pipeline.slam.build_anchor_views",
                        return_value=([], retry_reference, 2.0),
                    ),
                    patch("slam3r.pipeline.slam.upload_anchor_views", return_value=[]),
                ):
                    result = pipeline.register_batch(batch, [0, 10])
                self.assertIs(result[0], retried if accepted else original)
                self.assertEqual(pipeline.cached_reference_id, 10 if accepted else 0)
                self.assertIs(
                    pipeline.cached_anchor_conditions[0],
                    retry_cache if accepted else original_cache,
                )
                self.assertEqual(set(pipeline.frames), {0})
                event = json.loads(pipeline.events.getvalue())
                self.assertEqual(event["attempts"], 1)
                self.assertEqual(event["resolved"], accepted)

    def test_registration_helpers_return_predictions_without_timing(self):
        def prediction(batch):
            return dict(
                pose=torch.eye(4).repeat(batch, 1, 1),
                camera_intrinsics=torch.eye(3).repeat(batch, 1, 1),
                depthmap=torch.ones(batch, 2, 2, 1),
                depth_conf=torch.ones(batch, 2, 2),
            )

        image, token, reference = torch.zeros(3, 2, 2), torch.zeros(1, 3), torch.eye(4)
        raw = prediction(1)
        model = Mock(return_value=[raw, raw])
        model.register_queries.side_effect = [raw, prediction(2)]
        with (
            patch("torch.cuda.synchronize"),
            patch("torch.autocast", return_value=contextlib.nullcontext()),
        ):
            one = register_one(
                model, empty_conditions([image]), image, token, reference, 1.0, 0, "cpu"
            )
            cached = register_one_cached(
                model, object(), image, token, reference, 1.0, "cpu"
            )
            batch = register_batch_cached(
                model, object(), [image, image], [token, token], reference, 1.0, "cpu"
            )
        self.assertIsInstance(one, dict)
        self.assertIsInstance(cached, dict)
        self.assertEqual(len(batch), 2)
        for output in [one, cached, *batch]:
            self.assertTrue(torch.equal(output["c2w"], reference))
            self.assertTrue(torch.equal(output["depth"], torch.ones(2, 2)))

    def test_terminal_summary_is_brief_but_file_keeps_all_statistics(self):
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(max_points=2, confidence_min=0.0, save_frames=False)
            reader = SimpleNamespace(source=SimpleNamespace(info={"type": "images"}))
            pipeline = _Pipeline(args, reader)
            pipeline.output, pipeline.config = Path(directory), {}
            pipeline.frames = {0: frame(), 1: frame(1.0)}
            pipeline.keyframes = dict.fromkeys([0, 1])
            pipeline.retrieval_buffer = RetrievalBuffer(300)
            for frame_id in pipeline.keyframes:
                pipeline.retrieval_buffer.add(frame_id)
            pipeline.image_cache = {
                i: torch.zeros(3, 1, 1, dtype=torch.uint8) for i in pipeline.frames
            }
            pipeline.initial_ids, pipeline.recorder = (0, 1), None
            pipeline.loop_corrections = pipeline.bootstrap_g2c_corrections = 0
            pipeline.loop_refine_nonkeyframes_frames = 0
            pipeline.focal_sum, pipeline.focal_count = torch.ones(2) * 2, 2
            pipeline.timing = dict(init=0.1, retrieval=0.2, register=0.3)
            pipeline.device, pipeline.start = torch.device("cpu"), time.perf_counter()
            terminal = io.StringIO()
            with (
                patch("torch.cuda.max_memory_allocated", return_value=2**30),
                contextlib.redirect_stdout(terminal),
            ):
                pipeline.finish()
            brief, end = json.JSONDecoder().raw_decode(terminal.getvalue())
            self.assertEqual(
                set(brief),
                {
                    "frames",
                    "keyframes",
                    "points",
                    "inference_seconds",
                    "total_wall_seconds",
                    "peak_allocated_gb",
                },
            )
            full = json.loads((pipeline.output / "summary.json").read_text())
            self.assertEqual(full["retrieval_seconds"], 0.2)
            self.assertIn("predicted_focal_mean_px", full)
            self.assertEqual(full["points"], brief["points"])
            self.assertIn(
                str(pipeline.output / "summary.json"), terminal.getvalue()[end:]
            )

    def test_salad_startup_filter_preserves_other_warnings_and_errors(self):
        def load(*args, **kwargs):
            for component in ("SwiGLU", "Attention", "Block"):
                warnings.warn(f"xFormers is not available ({component})")
            warnings.warn("A real diagnostic")
            raise RuntimeError("An actual load error")

        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            with patch("torch.hub.load", side_effect=load):
                with self.assertRaisesRegex(RuntimeError, "An actual load error"):
                    SaladRetriever("unused.ckpt", 224, "cpu")
            warnings.warn("xFormers is not available (Attention)")
        self.assertEqual(
            [str(item.message) for item in captured],
            [
                "A real diagnostic",
                "xFormers is not available (Attention)",
            ],
        )


class TerminalProgressTests(unittest.TestCase):
    def test_progress_reports_elapsed_time_and_average_wall_fps(self):
        for total in [2452, None]:
            pipeline = _Pipeline(SimpleNamespace(), SimpleNamespace(frame_count=total))
            pipeline.start = 100
            pipeline.keyframes = dict.fromkeys(range(35))
            with patch("slam3r.pipeline.slam.time.perf_counter", return_value=170):
                with contextlib.redirect_stdout(io.StringIO()) as output:
                    pipeline.report_progress(700)
            expected = total if total is not None else "?"
            self.assertEqual(
                output.getvalue(),
                f"701/{expected} frames | 35 keyframes | "
                "elapsed 00:01:10 | avg 10.0 FPS\n",
            )

    def test_correction_reports_full_scope_not_reference_to_current(self):
        pipeline = _Pipeline(SimpleNamespace(), None)
        for kind, interval, count in [("bootstrap", [0, 54], 5),
                                      ("loop", [19, 285], 23)]:
            correction = dict(pending_nonmemory_interval=interval, memory_count=count)
            with contextlib.redirect_stdout(io.StringIO()) as output:
                pipeline.report_correction(kind, correction)
            first, last = interval
            self.assertEqual(
                output.getvalue(),
                f"{kind} G2C {first}->{last}: {count} keyframes, "
                f"{last - first + 1 - count} non-keyframes\n",
            )
            self.assertNotIn("deferred", output.getvalue())
            self.assertNotIn("seconds", output.getvalue())

    def test_progress_only_fires_when_five_more_keyframes_are_admitted(self):
        args = SimpleNamespace(
            bootstrap_keyframe_count=1000, loop_cooldown_keyframe=5,
            keyframe_add_relative_translation_threshold=.2,
            keyframe_add_rotation_threshold_deg=20,
        )
        pipeline = _Pipeline(args, SimpleNamespace(frame_count=17))
        pipeline.keyframes = {0: object()}
        pipeline.frames = {0: object()}
        pipeline.retrieval_buffer = RetrievalBuffer(-1)
        pipeline.model, pipeline.device = object(), torch.device("cpu")
        pipeline.recorder = None
        pipeline.events = io.StringIO()
        pipeline.timing = dict(loop_retrieval=0., loop_verify=0.)
        pipeline.last_loop_correction_keyframe_count = None
        pipeline.record_focal = Mock()
        pipeline.report_progress = Mock()
        admitted = {1, 2, 4, 6, 8, 9, 11, 13, 15}
        batch = [
            dict(frame_id=i, image=None, token=None, scores={}) for i in range(1, 17)
        ]

        def add(entries, frame_id, *_args):
            entries[frame_id] = object()
        with (
            patch("slam3r.pipeline.slam.batch_pose_keyframe_decisions",
                  return_value=[i in admitted for i in range(1, 17)]),
            patch("slam3r.pipeline.slam.add_keyframe", side_effect=add),
            patch("slam3r.pipeline.slam.detect_loop", return_value=(None, 0., 0.)),
        ):
            last, correction, discarded = pipeline.commit_batch(batch, [None] * 16)
        self.assertEqual(last, 16)
        self.assertIsNone(correction)
        self.assertEqual(discarded, [])
        self.assertEqual([c.args for c in pipeline.report_progress.call_args_list],
                         [(6,), (15,)])


class NonkeyframeProgressTests(unittest.TestCase):
    def test_refinement_progress_counts_completed_frames_without_changing_outputs(self):
        from slam3r.pipeline.loop import refine_nonkeyframes

        model = Mock()
        keyframes = {0: object(), 4: object()}
        images = {i: torch.zeros(3, 1, 1, dtype=torch.uint8) for i in range(1, 4)}
        progress = Mock()
        with (
            patch("slam3r.pipeline.loop.build_anchor_views",
                  return_value=([], torch.eye(4), 1.0)),
            patch("slam3r.pipeline.loop.upload_anchor_views", return_value=[]),
            patch("slam3r.pipeline.loop.encode_tokens_batch", return_value=[]),
            patch("slam3r.pipeline.loop.register_batch_cached",
                  side_effect=lambda _model, _cache, batch, *_args:
                  [frame() for _ in batch]),
            patch("torch.cuda.synchronize"),
        ):
            expected, count = refine_nonkeyframes(
                model, keyframes, images, [0, 4], 1.5, 2, "cpu",
            )
            actual, reported_count = refine_nonkeyframes(
                model, keyframes, images, [0, 4], 1.5, 2, "cpu", progress=progress,
            )
        self.assertEqual(count, reported_count)
        self.assertEqual(count, 2)
        self.assertEqual(list(actual), [1, 2, 3])
        for i in expected:
            for key in expected[i]:
                self.assertTrue(torch.equal(expected[i][key], actual[i][key]))
        self.assertEqual([c.args for c in progress.update.call_args_list], [(2,), (1,)])

    def test_spike_check_preserves_smooth_frames(self):
        from slam3r.pipeline.loop import repair_nonkeyframe_spikes

        frames = {i: frame(i * 0.1) for i in range(7)}
        updated = {i: frames[i] for i in [1, 2, 4, 5]}
        model = Mock()
        repair_nonkeyframe_spikes(
            model, {}, frames, updated, {}, [0, 3, 6], 1.5, 2, 8.0, "cpu",
        )
        model.prepare_anchor.assert_not_called()
        for i in updated:
            for key in frames[i]:
                self.assertTrue(torch.equal(updated[i][key], frames[i][key]))

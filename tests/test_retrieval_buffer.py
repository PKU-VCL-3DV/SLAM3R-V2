import contextlib
import random
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch
import yaml

import infer
from slam3r.pipeline.loop import (
    deferred_nonkeyframe_ids,
    detect_loop,
    loop_candidate_ids,
    loop_correction_ready,
    refine_loop_keyframes,
)
from slam3r.pipeline.memory import RetrievalBuffer, select_direct_anchor


class RetrievalBufferTests(unittest.TestCase):
    def test_unlimited_and_not_full_do_not_draw_random_numbers(self):
        for capacity in [-1, 100]:
            buffer = RetrievalBuffer(capacity)
            buffer._rng = Mock()
            buffer._rng.randrange.side_effect = AssertionError("unexpected RNG draw")
            for frame_id in range(100):
                self.assertIsNone(buffer.add(frame_id))
            self.assertEqual(buffer.ids, tuple(range(100)))
            self.assertEqual(buffer.seen, 100)
            self.assertEqual(buffer.evictions, 0)
            self.assertEqual(buffer.rejections, 0)

    def test_capacity_and_repeatability(self):
        for capacity in [1, 2, 10]:
            a, b = RetrievalBuffer(capacity), RetrievalBuffer(capacity)
            for frame_id in range(300):
                self.assertEqual(a.add(frame_id), b.add(frame_id))
                self.assertEqual(a.ids, b.ids)
                self.assertEqual(len(a), min(capacity, frame_id + 1))
            self.assertEqual(a.seen, 300)
            self.assertEqual(a.evictions + a.rejections, 300 - capacity)

    def test_sampling_is_uniform_over_the_entire_history(self):
        counts = Counter()
        for seed in range(5000):
            buffer = RetrievalBuffer(3, seed=seed)
            for frame_id in range(12):
                buffer.add(frame_id)
            counts.update(buffer.ids)
        for frame_id in range(12):
            self.assertLess(abs(counts[frame_id] - 1250), 150)

    def test_reservoir_does_not_change_global_random_states(self):
        python_state = random.getstate()
        numpy_state = np.random.get_state()
        torch_state = torch.get_rng_state().clone()
        buffer = RetrievalBuffer(3)
        for frame_id in range(100):
            buffer.add(frame_id)
        self.assertEqual(random.getstate(), python_state)
        after = np.random.get_state()
        self.assertEqual(after[0], numpy_state[0])
        np.testing.assert_array_equal(after[1], numpy_state[1])
        self.assertEqual(after[2:], numpy_state[2:])
        self.assertTrue(torch.equal(torch.get_rng_state(), torch_state))

    def test_eviction_retains_map_objects_and_feature_caches(self):
        keyframes = {
            i: SimpleNamespace(frame={}, token=object()) for i in [0, 10, 20, 30]
        }
        originals = {i: (entry, entry.token) for i, entry in keyframes.items()}
        buffer = RetrievalBuffer(1)
        for frame_id in keyframes:
            buffer.add(frame_id)
        self.assertGreater(buffer.evictions, 0)
        self.assertFalse(buffer.contains_all(keyframes))
        self.assertEqual(set(keyframes), {0, 10, 20, 30})
        for frame_id, (entry, token) in originals.items():
            self.assertIs(keyframes[frame_id], entry)
            self.assertIs(keyframes[frame_id].token, token)
        for frame_id, entry in buffer.entries(keyframes).items():
            self.assertIs(entry, keyframes[frame_id])
            entry.frame["updated"] = True
            self.assertTrue(keyframes[frame_id].frame["updated"])

    def test_cache_membership_detects_evicted_retrieval_anchors(self):
        buffer = RetrievalBuffer(1)
        buffer.add(0)
        self.assertTrue(buffer.contains_all([0]))
        buffer.add(10)
        buffer.add(20)
        buffer.add(30)
        self.assertNotIn(0, buffer)
        self.assertFalse(buffer.contains_all([0]))
        self.assertTrue(buffer.contains_all(buffer.ids))

    def test_temporal_supplementation_uses_all_keyframes(self):
        selected, selected_from_overlap = select_direct_anchor(
            {0: {"rank_error": -1}},
            [0],
            3,
            35,
            [0, 10, 20, 30],
        )
        self.assertEqual(selected, [0, 20, 30])
        self.assertEqual(selected_from_overlap, [0])

    def test_score_callback_uses_three_arguments_but_model_keeps_token(self):
        image, token = object(), object()
        keyframes = {
            0: SimpleNamespace(frame="reference"),
            1: SimpleNamespace(frame="current"),
        }
        args = SimpleNamespace(
            loop_min_keyframe_gap=1,
            loop_candidates=1,
            anchor_conf_threshold=1.5,
            loop_depth_relative=0.15,
            loop_overlap_min=0.3,
            loop_pose_rotation_max_deg=45.0,
            loop_pose_translation_max_scales=1.0,
        )

        def score(candidates, query_id, query_image):
            self.assertEqual(list(candidates), [0])
            self.assertEqual(query_id, 1)
            self.assertIs(query_image, image)
            return {0: {"rank_error": -1.0}}

        with (
            patch(
                "slam3r.pipeline.loop.build_anchor_views",
                return_value=([], torch.eye(4), 1.0),
            ),
            patch(
                "slam3r.pipeline.loop.register_one", return_value={}
            ) as register,
            patch("slam3r.pipeline.loop.overlap_reference", return_value={}),
            patch(
                "slam3r.pipeline.loop.loop_pair_overlap", return_value={"overlap": 1.0}
            ),
            patch(
                "slam3r.pipeline.loop.loop_pose_residual",
                return_value={
                    "rotation_deg": 0.0,
                    "translation_in_current_frame_scales": 0.0,
                },
            ),
        ):
            result = detect_loop(
                Mock(),
                keyframes,
                [0, 1],
                1,
                image,
                token,
                {},
                args,
                torch.device("cpu"),
                score_fn=score,
            )
        self.assertEqual(result[0], 0)
        self.assertIs(register.call_args.args[3], token)

    def test_loop_gap_and_cooldown_use_global_keyframe_counts(self):
        keyframes = dict.fromkeys([0, 10, 1000, 1001, 2000])
        self.assertEqual(loop_candidate_ids(keyframes, [0, 1001], 2), [0])
        self.assertEqual(loop_candidate_ids(keyframes, keyframes, 2), [0, 10, 1000])
        self.assertFalse(loop_correction_ready(10, 5, 5))
        self.assertTrue(loop_correction_ready(11, 5, 5))

    def test_evicted_keyframes_are_not_classified_as_nonkeyframes(self):
        keyframes = dict.fromkeys([0, 3, 6])
        buffer = RetrievalBuffer(1)
        for frame_id in keyframes:
            buffer.add(frame_id)
        self.assertEqual(deferred_nonkeyframe_ids(keyframes, [(0, 6)]), {1, 2, 4, 5})

    def test_g2c_includes_evicted_keyframes(self):
        keyframes = {}
        buffer = RetrievalBuffer(1)
        for frame_id in [0, 10, 20, 30]:
            frame = dict(
                c2w=torch.eye(4),
                intrinsics=torch.eye(3),
                depth=torch.ones(2, 2),
                depth_conf=torch.ones(2, 2),
                valid_mask=torch.ones(2, 2, dtype=torch.bool),
            )
            keyframes[frame_id] = SimpleNamespace(frame=frame)
            buffer.add(frame_id)
        self.assertNotIn(0, buffer)
        predicted = [entry.frame for entry in keyframes.values()]
        with (
            patch(
                "slam3r.pipeline.loop.build_anchor_views",
                return_value=([], torch.eye(4), 1.0),
            ) as build,
            patch("slam3r.pipeline.loop.upload_anchor_views", return_value=[]),
            patch("slam3r.pipeline.loop.prediction_frames", return_value=predicted),
            patch("torch.cuda.synchronize"),
            patch("torch.autocast", return_value=contextlib.nullcontext()),
        ):
            ids, _, details = refine_loop_keyframes(
                Mock(),
                keyframes,
                0,
                30,
                1.5,
                torch.device("cpu"),
            )
        self.assertEqual(ids, [0, 10, 20, 30])
        self.assertEqual(details["memory_count"], 4)
        self.assertEqual(build.call_args.args[0], list(keyframes.values()))

    def test_invalid_capacity_is_rejected(self):
        for capacity in [0, -2, 1.5, True]:
            with self.subTest(capacity=capacity), self.assertRaises(ValueError):
                RetrievalBuffer(capacity)

    def test_capacity_config_validation(self):
        root = Path(__file__).resolve().parents[1]
        settings = yaml.safe_load((root / "configs/pipeline.yaml").read_text())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pipeline.yaml"
            argv = [
                "--model",
                str(root / "configs/da3_giant.yaml"),
                "--config",
                str(path),
                "--input",
                directory,
                "--output",
                str(Path(directory) / "new"),
            ]
            for capacity in [-1, 1, 200, 0, -2, 1.5, True]:
                path.write_text(yaml.safe_dump(dict(settings, buffer_size=capacity)))
                with self.subTest(capacity=capacity):
                    if capacity in [-1, 1, 200] and type(capacity) is int:
                        self.assertEqual(infer.parse_args(argv).buffer_size, capacity)
                    else:
                        with patch("sys.stderr"), self.assertRaises(SystemExit):
                            infer.parse_args(argv)

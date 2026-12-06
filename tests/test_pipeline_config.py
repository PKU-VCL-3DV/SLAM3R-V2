import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

import infer


class PipelineConfigTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.root = Path(__file__).resolve().parents[1]
        self.settings = yaml.safe_load((self.root / "configs/pipeline.yaml").read_text())
        self.path = self.directory / "pipeline settings.yaml"

    def parse(self, settings, model="da3_giant", extra=()):
        self.path.write_text(yaml.safe_dump(settings))
        return infer.parse_args(
            [
                "--model",
                str(self.root / "configs" / f"{model}.yaml"),
                "--config",
                str(self.path),
                "--input",
                str(self.directory),
                "--output",
                str(self.directory / "new"),
                *extra,
            ]
        )

    def test_shared_defaults_and_model_settings(self):
        for model in ["da3_giant", "vggt_omega"]:
            with self.subTest(model=model):
                args = self.parse(self.settings, model)
                self.assertEqual(args.model, model)
                self.assertEqual(args.num_anchors, 5)
                self.assertEqual(args.bootstrap_keyframe_count, 5)
                self.assertEqual(args.keyframe_add_relative_translation_threshold, 0.2)
                self.assertEqual(args.keyframe_add_rotation_threshold_deg, 20.0)
                self.assertEqual(args.pipeline_config, str(self.path.resolve()))
                self.assertTrue(args.resolutions)
                self.assertEqual(args.pattern, "*.png")
                self.assertFalse(args.save_frames)
                self.assertEqual(args.max_points, 500000)
                self.assertEqual(
                    args.salad_checkpoint,
                    str(self.root / "checkpoints/dino_salad.ckpt"),
                )
                self.assertFalse(hasattr(args, "salad_assets"))

    def test_da3_memory_settings_can_be_changed(self):
        args = self.parse(self.settings)
        self.assertTrue(args.da3_ffn_chunk)
        self.assertTrue(args.da3_query_fusion)
        self.assertEqual(args.da3_g2c_offload_threshold, 128)
        args = self.parse(dict(self.settings, da3_ffn_chunk=False,
                               da3_query_fusion=False, da3_g2c_offload_threshold=256))
        self.assertFalse(args.da3_ffn_chunk)
        self.assertFalse(args.da3_query_fusion)
        self.assertEqual(args.da3_g2c_offload_threshold, 256)
        for key, value in [("da3_ffn_chunk", "false"),
                           ("da3_query_fusion", "false"),
                           ("da3_query_fusion", 0),
                           ("da3_g2c_offload_threshold", -1),
                           ("da3_g2c_offload_threshold", 128.5)]:
            with self.subTest(key=key), patch("sys.stderr"):
                with self.assertRaises(SystemExit):
                    self.parse(dict(self.settings, **{key: value}))

    def test_selected_pipeline_overrides_and_runtime_options(self):
        settings = dict(
            num_anchors=3,
            bootstrap_keyframe_count=2,
            keyframe_add_rotation_threshold_deg=12.0,
        )
        args = self.parse(
            settings,
            extra=[
                "--max-frames",
                "24",
                "--video-fps",
                "10",
                "--pattern",
                "*.jpg",
                "--save-frames",
                "--max-points",
                "12345",
            ],
        )
        self.assertEqual(args.num_anchors, 3)
        self.assertEqual(args.bootstrap_keyframe_count, 2)
        self.assertEqual(args.keyframe_add_rotation_threshold_deg, 12.0)
        self.assertEqual(args.buffer_size, self.settings["buffer_size"])
        self.assertEqual(args.max_frames, 24)
        self.assertEqual(args.video_fps, 10)
        self.assertEqual(args.pattern, "*.jpg")
        self.assertTrue(args.save_frames)
        self.assertEqual(args.max_points, 12345)

    def test_unknown_and_non_mapping_configs_are_rejected(self):
        for settings in [None, [], {"typo": 5}]:
            with self.subTest(settings=settings), patch("sys.stderr"):
                with self.assertRaises(SystemExit):
                    self.parse(settings)

    def test_invalid_pipeline_values_are_rejected(self):
        invalid = [
            ("bootstrap_keyframe_count", 1),
            ("bootstrap_keyframe_count", 2.5),
            ("num_anchors", 0),
            ("loop_cooldown_keyframe", -1),
            ("keyframe_add_rotation_threshold_deg", -1),
            ("keyframe_add_relative_translation_threshold", float("nan")),
            ("loop_overlap_min", 1.1),
            ("nonkeyframe_batch_size", 0),
        ]
        for key, value in invalid:
            with self.subTest(key=key, value=value), patch("sys.stderr"):
                with self.assertRaises(SystemExit):
                    self.parse(dict(self.settings, **{key: value}))

    def test_zero_motion_thresholds_and_cooldown_are_allowed(self):
        args = self.parse(
            dict(
                self.settings,
                keyframe_add_relative_translation_threshold=0,
                keyframe_add_rotation_threshold_deg=0,
                loop_cooldown_keyframe=0,
            )
        )
        self.assertEqual(args.keyframe_add_relative_translation_threshold, 0)
        self.assertEqual(args.keyframe_add_rotation_threshold_deg, 0)
        self.assertEqual(args.loop_cooldown_keyframe, 0)

    def test_internal_settings_are_not_exposed_in_pipeline_yaml(self):
        fixed = {
            "anchor_reuse_max_age": 60,
            "salad_resolution": 224,
            "group_query_depth_relative": 0.15,
            "batch_start_motion_max_scales": 0.8,
            "loop_depth_relative": 0.15,
            "nonkeyframe_spike_factor": 8.0,
        }
        args = self.parse(self.settings)
        for key, value in fixed.items():
            with self.subTest(key=key):
                self.assertNotIn(key, self.settings)
                self.assertEqual(getattr(args, key), value)
                with patch("sys.stderr"), self.assertRaises(SystemExit):
                    self.parse(dict(self.settings, **{key: value}))

    def test_salad_checkpoint_path_can_be_overridden(self):
        checkpoint = self.directory / "salad custom.ckpt"
        args = self.parse(self.settings, extra=["--salad-checkpoint", str(checkpoint)])
        self.assertEqual(args.salad_checkpoint, str(checkpoint.resolve()))

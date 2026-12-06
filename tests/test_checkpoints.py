import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from slam3r.models import load_model
from tools.pack_weights import rename_state


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "model.pth"
        self.config = dict(name="vggt_omega", lora_rank=64, lora_alpha=64.0)
        self.source = torch.nn.Linear(3, 2)
        self.args = SimpleNamespace(model="vggt_omega", checkpoint=self.path)

    def save(self, state=None):
        torch.save(
            dict(
                model_config=self.config,
                state_dict=self.source.state_dict() if state is None else state,
            ),
            self.path,
        )

    def test_complete_checkpoint_load_preserves_parameters(self):
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                self.source.to(dtype=dtype)
                self.save()
                with patch(
                    "slam3r.models.create_model", return_value=torch.nn.Linear(3, 2)
                ):
                    model, metadata = load_model(self.args, "cpu")
                self.assertEqual(metadata, self.config)
                self.assertFalse(model.training)
                for key, value in model.state_dict().items():
                    self.assertEqual(value.dtype, dtype)
                    self.assertTrue(torch.equal(value, self.source.state_dict()[key]))
                self.assertTrue(
                    all(not value.requires_grad for value in model.parameters())
                )

    def test_wrong_model_is_rejected_before_construction(self):
        self.save()
        self.args.model = "da3_giant"
        with patch("slam3r.models.create_model") as create:
            with self.assertRaisesRegex(ValueError, "does not match"):
                load_model(self.args, "cpu")
            create.assert_not_called()

    def test_incomplete_unexpected_and_wrong_shape_states_are_rejected(self):
        for kind in ("missing", "extra", "shape"):
            with self.subTest(kind=kind):
                state = dict(self.source.state_dict())
                if kind == "missing":
                    del state["bias"]
                elif kind == "extra":
                    state["unknown"] = torch.zeros(1)
                else:
                    state["weight"] = torch.zeros(1, 1)
                self.save(state)
                with patch(
                    "slam3r.models.create_model", return_value=torch.nn.Linear(3, 2)
                ):
                    with self.assertRaises(RuntimeError):
                        load_model(self.args, "cpu")

    def test_da3_fusion_is_built_after_loading(self):
        self.config["name"] = self.args.model = "da3_giant"
        self.args.da3_ffn_chunk = False
        self.args.da3_g2c_offload_threshold = 256
        self.save()
        expected_fusion = {"dtype": "torch.float32"}
        for enabled in [True, False]:
            with self.subTest(query_fusion=enabled):
                self.args.da3_query_fusion = enabled
                target = torch.nn.Linear(3, 2)
                target.fuse_anchor_ffn_input = Mock(return_value=expected_fusion)
                target.fuse_query_projections = Mock()
                with patch("slam3r.models.create_model", return_value=target):
                    _, metadata = load_model(self.args, "cpu")
                target.fuse_anchor_ffn_input.assert_called_once_with()
                self.assertEqual(target.fuse_query_projections.call_count, int(enabled))
                self.assertFalse(target.chunk_ffn)
                self.assertEqual(target.g2c_offload_threshold, 256)
                self.assertEqual(metadata["anchor_w12_fusion"], expected_fusion)

    def test_role_key_migration_preserves_tensor_objects(self):
        state = {
            "native.layer.weight": torch.ones(2),
            "scene_lora.13_attn_qkv.a.weight": torch.ones(3, dtype=torch.float16),
            "keyframe_lora.13_attn_qkv.a.weight": torch.zeros(3),
            "keyframe_camera_token": torch.ones(1),
        }
        renamed = rename_state(state)
        for old, new in zip(
            state,
            [
                "base_model.layer.weight",
                "anchor_lora.13_attn_qkv.a.weight",
                "query_lora.13_attn_qkv.a.weight",
                "query_camera_token",
            ],
        ):
            self.assertIs(renamed[new], state[old])
        omega = rename_state(
            {
                "model.layer.weight": state["native.layer.weight"],
                "lora.block.a.weight": state["native.layer.weight"],
                "keyframe_register_token": state["keyframe_camera_token"],
                "_extra_state": {},
            }
        )
        self.assertEqual(
            set(omega),
            {
                "base_model.layer.weight",
                "anchor_lora.block.a.weight",
                "query_register_tokens",
            },
        )

    def test_role_key_collision_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "collision"):
            rename_state({"lora.x": torch.ones(1), "anchor_lora.x": torch.zeros(1)})

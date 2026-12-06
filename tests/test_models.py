import unittest
from contextlib import contextmanager
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from slam3r.models.da3 import SLAM3RDA3Giant
from slam3r.models.layers import (
    LoRAUpdate,
    apply_omega_role_linear,
    apply_role_linear,
    bind_omega_projection,
    capture_anchor_kv,
    compute_da3_attention,
    compute_da3_ffn,
    run_anchor_attention_block,
    run_cached_query_block,
    run_omega_frame_block,
)
from slam3r.models.omega import SLAM3RVGGTOmega


def fixture():
    torch.manual_seed(33)
    model = SLAM3RDA3Giant.__new__(SLAM3RDA3Giant)
    nn.Module.__init__(model)
    block = nn.Module()
    block.mlp = nn.Module()
    block.mlp.w12, block.mlp.w3 = (nn.Linear(8, 24), nn.Linear(12, 8))
    model.base_model = nn.Module()
    model.base_model.backbone = nn.Module()
    model.base_model.backbone.pretrained = nn.Module()
    model.backbone.blocks = nn.ModuleList([block])
    model.anchor_lora, model.query_lora = (nn.ModuleDict(), nn.ModuleDict())
    model.lora_paths = {0: ()}
    for path, linear in [("mlp.w12", block.mlp.w12), ("mlp.w3", block.mlp.w3)]:
        for adapters in [model.anchor_lora, model.query_lora]:
            adapter = LoRAUpdate(linear, 2, 2)
            nn.init.normal_(adapter.b.weight, std=0.1)
            adapters[model.build_lora_key(0, path)] = adapter
    model.fused_anchor_w12 = {}
    model.eval().requires_grad_(False)
    return model


def project(model, path, tokens, num_anchors):
    key = model.build_lora_key(0, path)
    weight = model.fused_anchor_w12.get(0) if path == "mlp.w12" else None
    return apply_role_linear(
        model.backbone.blocks[0].get_submodule(path),
        model.anchor_lora[key],
        model.query_lora[key],
        tokens,
        num_anchors,
        fused_weight=weight,
    )


class DA3DepthHeadTest(unittest.TestCase):
    @torch.no_grad()
    def test_skipping_ray_preserves_depth_for_batched_and_chunked_inputs(self):
        from depth_anything_3.model.dualdpt import DualDPT

        torch.manual_seed(33)
        head = DualDPT(8, features=16, out_channels=(16, 16, 16, 16), pos_embed=False)
        head.eval()
        features = [(torch.randn(2, 3, 16, 8), None) for _ in range(4)]
        keys = set(head.state_dict())
        for chunk_size in [None, 2]:
            head.predict_aux = True
            expected = head(features, 56, 56, 0, chunk_size=chunk_size)
            self.assertIn("ray", expected)
            self.assertIn("ray_conf", expected)

            def reject_ray(_module, _inputs):
                self.fail("Ray branch executed despite predict_aux=False")

            hooks = [
                module.register_forward_pre_hook(reject_ray)
                for name, module in head.named_modules()
                if "_aux" in name
            ]
            head.predict_aux = False
            try:
                actual = head(features, 56, 56, 0, chunk_size=chunk_size)
            finally:
                for hook in hooks:
                    hook.remove()
            self.assertEqual(set(actual), {"depth", "depth_conf"})
            for key in actual:
                self.assertTrue(torch.equal(actual[key], expected[key]), key)
        self.assertEqual(keys, set(head.state_dict()))


class GiantInferenceTest(unittest.TestCase):
    @torch.no_grad()
    def test_lora_matches_explicit_role_sum(self):
        model = fixture()
        x = torch.randn(1, 5, 3, 8)
        for anchor_count in [0, 2, 5]:
            base = model.backbone.blocks[0].mlp.w12(x)
            key = model.build_lora_key(0, "mlp.w12")
            parts = []
            if anchor_count:
                parts.append(model.anchor_lora[key](x[:, :anchor_count]))
            if anchor_count < 5:
                parts.append(model.query_lora[key](x[:, anchor_count:]))
            expected = base + torch.cat(parts, 1)
            torch.testing.assert_close(
                project(model, "mlp.w12", x, anchor_count), expected
            )

    @torch.no_grad()
    def test_fusion_changes_only_pure_anchor_w12(self):
        model = fixture()
        x = torch.randn(1, 5, 3, 8)
        mixed = project(model, "mlp.w12", x, 2)
        meta = model.fuse_anchor_ffn_input(dtype=torch.float32)
        self.assertEqual(meta["layers"], 1)
        torch.testing.assert_close(project(model, "mlp.w12", x, 2), mixed, rtol=0, atol=0)
        linear = model.backbone.blocks[0].mlp.w12
        key = model.build_lora_key(0, "mlp.w12")
        expected = linear(x) + model.anchor_lora[key](x)
        torch.testing.assert_close(project(model, "mlp.w12", x, 5), expected)

    @torch.no_grad()
    def test_query_fusion_preserves_weights_and_skips_query_adapter(self):
        model = fixture()
        model.lora_paths = {0: ("mlp.w12", "mlp.w3")}
        before = {key: value.clone() for key, value in model.state_dict().items()}
        model.fuse_query_projections(dtype=torch.float32)
        self.assertEqual(set(model.fused_query_weights[0]), set(model.lora_paths[0]))
        for path in model.lora_paths[0]:
            linear = model.backbone.blocks[0].get_submodule(path)
            key = model.build_lora_key(0, path)
            query = model.query_lora[key]
            anchor = model.anchor_lora[key]
            fused = model.fused_query_weights[0][path]
            x = torch.randn(1, 5, 3, linear.in_features)
            expected = F.linear(x, fused, linear.bias)
            mixed = project(model, path, x, 2)
            with patch.object(
                query, "forward", side_effect=AssertionError("Query LoRA executed")
            ):
                with patch.object(
                    linear, "forward",
                    side_effect=AssertionError("Base projection executed"),
                ):
                    actual = apply_role_linear(
                        linear, anchor, query, x, 0, fused_query_weight=fused
                    )
                self.assertTrue(torch.equal(actual, expected))
                actual = apply_role_linear(
                    linear, anchor, query, x, 2, fused_query_weight=fused
                )
                self.assertTrue(torch.equal(actual[:, :2], mixed[:, :2]))
                self.assertTrue(torch.equal(
                    actual[:, 2:], F.linear(x[:, 2:], fused, linear.bias)
                ))
        self.assertEqual(set(before), set(model.state_dict()))
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, before[key]), key)

    @torch.no_grad()
    def test_anchor_ffn_chunking_matches_full_projection(self):
        model = fixture()
        model.fuse_anchor_ffn_input(dtype=torch.float32)
        for views in [5, 16, 17, 127, 128, 129]:
            x = torch.randn(1, views, 3, 8)
            a, gate = project(model, "mlp.w12", x, views).chunk(2, -1)
            expected = project(model, "mlp.w3", F.silu(a) * gate, views)
            torch.testing.assert_close(
                compute_da3_ffn(
                    x,
                    views,
                    lambda path, value, count: project(model, path, value, count),
                ),
                expected,
            )

    @torch.no_grad()
    def test_ffn_chunks_preserve_mixed_anchor_query_roles(self):
        model = fixture()
        values = torch.randn(1, 33, 3, 8)
        for anchors in [0, 1, 17, 33]:
            a, gate = project(model, "mlp.w12", values, anchors).chunk(2, -1)
            expected = project(model, "mlp.w3", F.silu(a) * gate, anchors)
            calls = []

            def project_chunk(path, chunk, count):
                if path == "mlp.w12":
                    calls.append((chunk.shape[1], count))
                return project(model, path, chunk, count)

            actual = compute_da3_ffn(values, anchors, project_chunk)
            torch.testing.assert_close(actual, expected)
            self.assertEqual([size for size, _ in calls], [16, 16, 1])
            self.assertEqual(sum(count for _, count in calls), anchors)
            calls.clear()
            actual = compute_da3_ffn(values, anchors, project_chunk, chunk_ffn=False)
            self.assertTrue(torch.equal(actual, expected))
            self.assertEqual(calls, [(33, anchors)])

    @torch.no_grad()
    def test_da3_cached_query_matches_joint_attention(self):
        model = fixture()
        block = model.backbone.blocks[0]
        block.norm1 = nn.LayerNorm(8)
        block.attn = nn.Module()
        block.attn.qkv, block.attn.proj = nn.Linear(8, 24), nn.Linear(8, 8)
        block.attn.num_heads = 2
        block.attn.q_norm, block.attn.k_norm = nn.Identity(), nn.Identity()
        block.attn.rope = None
        for path in ["attn.qkv", "attn.proj"]:
            for bank in [model.anchor_lora, model.query_lora]:
                adapter = LoRAUpdate(block.get_submodule(path), 2, 2)
                nn.init.normal_(adapter.b.weight, std=0.1)
                bank[model.build_lora_key(0, path)] = adapter

        def projection(path, values, count):
            return project(model, path, values, count)

        anchors = torch.randn(1, 2, 3, 8)
        captured = {}
        compute_da3_attention(
            block, 0, anchors, 2, None, True, projection,
            capture=captured,
        )
        for batch in [1, 3]:
            query = torch.randn(batch, 1, 3, 8)
            cached = compute_da3_attention(
                block,
                0,
                query,
                0,
                None,
                True,
                projection,
                anchor_kv=captured[0],
            )
            views = torch.cat([anchors.expand(batch, -1, -1, -1), query], dim=1)
            joint = compute_da3_attention(block, 0, views, 2, None, True, projection)
            torch.testing.assert_close(cached[:, 0], joint[:, -1], rtol=1e-5, atol=1e-6)

    def test_giant_inference_cannot_train(self):
        with self.assertRaisesRegex(ValueError, "evaluation only"):
            fixture().train()


@contextmanager
def legacy_role_hooks(block, adapters, batch, views, count, role):
    handles = []
    try:
        for path, (anchor, query) in adapters.items():

            def hook(_module, inputs, output, anchor=anchor, query=query):
                if role == "joint":
                    values = inputs[0].reshape(batch, views, -1, inputs[0].shape[-1])
                    delta = torch.cat(
                        [
                            anchor(values[:, :count]),
                            query(values[:, count:]),
                        ],
                        dim=1,
                    ).reshape_as(output)
                else:
                    delta = (anchor if role == "anchor" else query)(inputs[0])
                return output + delta.to(output.dtype)

            handles.append(block.get_submodule(path).register_forward_hook(hook))
        yield
    finally:
        for handle in handles:
            handle.remove()


def omega_block(qk_norm=False):
    from vggt_omega.models.layers import SelfAttentionBlock

    block = SelfAttentionBlock(
        dim=8, num_heads=2, use_qk_norm=qk_norm, init_values=0.1
    ).eval()
    with torch.no_grad():
        block.ls1.gamma.fill_(0.1)
        block.ls2.gamma.fill_(0.1)
    adapters = {}
    for path in ["attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2"]:
        pair = [LoRAUpdate(block.get_submodule(path), 2, 2) for _ in range(2)]
        for adapter in pair:
            nn.init.normal_(adapter.b.weight, std=0.1)
        adapters[path] = pair
    return block, adapters


class OmegaCacheTests(unittest.TestCase):
    @torch.no_grad()
    def test_cached_query_matches_joint_isolated_attention(self):
        from vggt_omega.models.layers import SelfAttentionBlock

        torch.manual_seed(19)
        for qk_norm in [False, True]:
            block = SelfAttentionBlock(dim=8, num_heads=2, use_qk_norm=qk_norm).eval()
            anchor = torch.randn(1, 2, 4, 8)
            key, value = capture_anchor_kv(block, anchor.flatten(1, 2))
            for batch in [1, 3]:
                query = torch.randn(batch, 1, 4, 8)
                views = torch.cat([anchor.expand(batch, -1, -1, -1), query], dim=1)
                cached = run_cached_query_block(block, query[:, 0], key, value)
                joint = run_anchor_attention_block(block, views, 2)[:, -1]
                torch.testing.assert_close(cached, joint, rtol=1e-5, atol=1e-6)

    @torch.no_grad()
    def test_all_anchor_attention_matches_native_dense_block(self):
        from vggt_omega.models.layers import SelfAttentionBlock

        torch.manual_seed(37)
        for qk_norm in [False, True]:
            block = SelfAttentionBlock(dim=8, num_heads=2, use_qk_norm=qk_norm).eval()
            tokens = torch.randn(2, 3, 4, 8)
            expected = block(tokens.flatten(1, 2)).reshape_as(tokens)
            actual = run_anchor_attention_block(block, tokens, 3)
            torch.testing.assert_close(actual, expected)

    @torch.no_grad()
    def test_frame_block_matches_previous_hooks(self):
        torch.manual_seed(41)
        for qk_norm in [False, True]:
            block, adapters = omega_block(qk_norm)
            for batch in [1, 2]:
                tokens = torch.randn(batch, 3, 4, 8)
                for count, role in [
                    (1, "joint"),
                    (2, "joint"),
                    (3, "anchor"),
                    (0, "query"),
                ]:
                    with legacy_role_hooks(block, adapters, batch, 3, count, role):
                        expected = block(tokens.flatten(0, 1)).reshape_as(tokens)
                    actual = run_omega_frame_block(
                        block, tokens, count, None, adapters, role
                    )
                    self.assertTrue(torch.isfinite(expected).all())
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    self.assertFalse(
                        any(module._forward_hooks for module in block.modules())
                    )

    @torch.no_grad()
    def test_interframe_block_matches_previous_hooks(self):
        torch.manual_seed(43)
        for qk_norm in [False, True]:
            block, adapters = omega_block(qk_norm)
            for batch in [1, 2]:
                tokens = torch.randn(batch, 3, 4, 8)
                for count, role in [(1, "joint"), (2, "joint"), (3, "anchor")]:
                    with legacy_role_hooks(block, adapters, batch, 3, count, role):
                        expected = run_anchor_attention_block(block, tokens, count)
                    project = bind_omega_projection(
                        block, adapters, batch, 3, count, role
                    )
                    actual = run_anchor_attention_block(block, tokens, count, project)
                    self.assertTrue(torch.isfinite(expected).all())
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    @torch.no_grad()
    def test_cached_lora_projection_matches_previous_hooks(self):
        torch.manual_seed(47)
        block, adapters = omega_block(True)
        anchors = torch.randn(1, 2, 4, 8)
        with legacy_role_hooks(block, adapters, 1, 2, 2, "anchor"):
            expected_kv = capture_anchor_kv(block, anchors.flatten(1, 2))
        project = bind_omega_projection(block, adapters, 1, 2, 2, "anchor")
        actual_kv = capture_anchor_kv(block, anchors.flatten(1, 2), project)
        for actual, expected in zip(actual_kv, expected_kv):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for batch in [1, 3]:
            query = torch.randn(batch, 4, 8)
            with legacy_role_hooks(block, adapters, batch, 1, 0, "query"):
                expected = run_cached_query_block(block, query, *expected_kv)
            project = bind_omega_projection(block, adapters, batch, 1, 0, "query")
            actual = run_cached_query_block(block, query, *actual_kv, project)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    @torch.no_grad()
    def test_linear_projection_preserves_flattened_hook_layout(self):
        torch.manual_seed(51)
        block, adapters = omega_block()
        for shape in [(6, 4, 8), (2, 3, 4, 8)]:
            values = torch.randn(*shape)
            for count, role in [(1, "joint"), (2, "joint"), (3, "anchor"), (0, "query")]:
                with legacy_role_hooks(block, adapters, 2, 3, count, role):
                    expected = block.attn.proj(values)
                actual = apply_omega_role_linear(
                    block.attn.proj, adapters["attn.proj"], values, 2, 3, count, role
                )
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_omega_inference_cannot_train(self):
        model = SLAM3RVGGTOmega.__new__(SLAM3RVGGTOmega)
        nn.Module.__init__(model)
        with self.assertRaisesRegex(ValueError, "evaluation only"):
            model.train()
        self.assertFalse(model.eval().training)


if __name__ == "__main__":
    unittest.main()

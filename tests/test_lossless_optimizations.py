import unittest

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

from slam3r.models.layers import (
    LoRAUpdate,
    apply_omega_role_linear,
    bind_omega_projection,
    capture_anchor_kv,
    compute_da3_attention,
    fuse_lora_weight,
    run_anchor_attention_block,
    split_kv_sdpa,
)
from slam3r.pipeline.memory import make_keyframe
from slam3r.utils.geometry import batch_direct_overlap, overlap_reference, query_overlap
from slam3r.utils.image import preprocess_image, preprocess_image_uint8
from slam3r.utils.source import Frame, FrameReader, FrameSource


class _MemSource(FrameSource):
    kind = "memory"
    path = "memory"
    fps = 20.0

    def __init__(self, frames):
        self.frames = frames
        self.frame_count = len(frames)

    def __iter__(self):
        for i, rgb in enumerate(self.frames):
            yield Frame(i, rgb, f"{i:06d}.png", i / self.fps)


class LosslessOptimizationTests(unittest.TestCase):
    @torch.no_grad()
    def test_da3_cached_2d_rope_matches_reference(self):
        from depth_anything_3.model.dinov2.layers.rope import (
            PositionGetter,
            RotaryPositionEmbedding2D,
        )

        devices = [torch.device("cpu")]
        if torch.cuda.is_available():
            devices.append(torch.device("cuda"))
        for device in devices:
            dtypes = [torch.float32]
            if device.type == "cuda":
                dtypes.append(torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
            for dtype in dtypes:
                with self.subTest(device=str(device), dtype=str(dtype)):
                    torch.manual_seed(0)
                    rope = RotaryPositionEmbedding2D(frequency=100.0)
                    getter = PositionGetter()
                    b, h, gh, gw, d = 3, 4, 6, 5, 64
                    n = 1 + gh * gw
                    q = torch.randn(b, h, n, d, device=device, dtype=dtype)
                    k = torch.randn(b, h, n, d, device=device, dtype=dtype)
                    pos = getter(b, gh, gw, device=device) + 1
                    pos_special = torch.zeros(b, 1, 2, device=device, dtype=pos.dtype)
                    pos_local = torch.cat([pos_special, pos], dim=1)
                    pos_global = torch.cat(
                        [pos_special, torch.ones_like(pos)], dim=1
                    )
                    (lc, ls), (gc, gs) = rope.get_cached_2d_sincos(
                        gh, gw, d, 1, device, dtype
                    )
                    tol = dict(rtol=1e-5, atol=1e-5) if dtype == torch.float32 else dict(rtol=2e-2, atol=2e-2)
                    for ref_pos, (c, s) in ((pos_local, (lc, ls)), (pos_global, (gc, gs))):
                        ref_q, ref_k = rope(q, ref_pos), rope(k, ref_pos)
                        act_q, act_k = rope.apply_cached_qk(q, k, c, s)
                        torch.testing.assert_close(act_q, ref_q, **tol)
                        torch.testing.assert_close(act_k, ref_k, **tol)

    @torch.no_grad()
    def test_split_kv_sdpa_matches_concat_sdpa(self):
        devices = [torch.device("cpu")]
        if torch.cuda.is_available():
            devices.append(torch.device("cuda"))
        for device in devices:
            dtype = (
                torch.bfloat16
                if device.type == "cuda" and torch.cuda.is_bf16_supported()
                else (torch.float16 if device.type == "cuda" else torch.float32)
            )
            with self.subTest(device=str(device), dtype=str(dtype)):
                torch.manual_seed(7)
                b, h, n_q, n_a, d = 5, 8, 33, 129, 64
                q = torch.randn(b, h, n_q, d, device=device, dtype=dtype)
                ka = torch.randn(1, h, n_a, d, device=device, dtype=dtype)
                va = torch.randn(1, h, n_a, d, device=device, dtype=dtype)
                ko = torch.randn(b, h, n_q, d, device=device, dtype=dtype)
                vo = torch.randn(b, h, n_q, d, device=device, dtype=dtype)
                ref = F.scaled_dot_product_attention(
                    q,
                    torch.cat([ka.expand(b, -1, -1, -1), ko], dim=2),
                    torch.cat([va.expand(b, -1, -1, -1), vo], dim=2),
                )
                actual = split_kv_sdpa(q, ka, va, ko, vo)
                tol = dict(rtol=1e-5, atol=1e-5) if dtype == torch.float32 else dict(rtol=2e-2, atol=2e-2)
                torch.testing.assert_close(actual, ref, **tol)

    @torch.no_grad()
    def test_omega_single_pass_capture_and_token_limit(self):
        from vggt_omega.models.layers import SelfAttentionBlock

        torch.manual_seed(11)
        for qk_norm in (False, True):
            block = SelfAttentionBlock(dim=16, num_heads=4, use_qk_norm=qk_norm).eval()
            tokens = torch.randn(1, 3, 25, 16)
            ref_kv = capture_anchor_kv(block, tokens.flatten(1, 2))
            ref_out = run_anchor_attention_block(block, tokens, 3)

            act_out, act_kv = run_anchor_attention_block(
                block, tokens, 3, capture_kv=True
            )
            torch.testing.assert_close(act_out, ref_out, rtol=0, atol=0)
            for a, r in zip(act_kv, ref_kv):
                torch.testing.assert_close(a, r, rtol=0, atol=0)

            lim_out, lim_kv = run_anchor_attention_block(
                block, tokens, 3, capture_kv=True, output_token_limit=5
            )
            torch.testing.assert_close(lim_out, ref_out[:, :, :5], rtol=1e-5, atol=1e-6)
            for a, r in zip(lim_kv, ref_kv):
                torch.testing.assert_close(a, r, rtol=0, atol=0)

    @torch.no_grad()
    def test_omega_fused_projection_matches_role_linear(self):
        from vggt_omega.models.layers import SelfAttentionBlock

        torch.manual_seed(13)
        block = SelfAttentionBlock(
            dim=16, num_heads=4, qkv_bias=True, mask_k_bias=True
        ).eval()
        block.attn.qkv.bias_mask.fill_(1.0)
        block.attn.qkv.bias_mask[16:32].fill_(0.0)
        adapters = {}
        fused_a, fused_q, biases = {}, {}, {}
        for path in ("attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2"):
            linear = block.get_submodule(path)
            a_ad = LoRAUpdate(linear, 4, 4.0)
            q_ad = LoRAUpdate(linear, 4, 4.0)
            nn.init.normal_(a_ad.b.weight, std=0.1)
            nn.init.normal_(q_ad.b.weight, std=0.1)
            adapters[path] = (a_ad, q_ad)
            fused_a[path] = fuse_lora_weight(linear, a_ad, torch.float32)
            fused_q[path] = fuse_lora_weight(linear, q_ad, torch.float32)
            biases[path] = (
                linear.effective_bias(torch.float32)
                if hasattr(linear, "effective_bias")
                else linear.bias
            )

        for role, num_anchors in (("anchor", 3), ("query", 0), ("joint", 2)):
            x = torch.randn(2, 3, 5, 16)
            proj_fused = bind_omega_projection(
                block,
                adapters,
                2,
                3,
                num_anchors,
                role,
                fused_anchor=fused_a,
                fused_query=fused_q,
                fused_biases=biases,
            )
            for path in ("attn.qkv", "attn.proj"):
                ref = apply_omega_role_linear(
                    block.get_submodule(path), adapters[path], x, 2, 3, num_anchors, role
                )
                act = proj_fused(path, x)
                torch.testing.assert_close(act, ref, rtol=1e-5, atol=1e-5)

    @torch.no_grad()
    def test_da3_capture_only_matches_full_attention_kv(self):
        torch.manual_seed(17)
        block = nn.Module()
        block.norm1 = nn.LayerNorm(16)
        block.attn = nn.Module()
        block.attn.qkv = nn.Linear(16, 48)
        block.attn.proj = nn.Linear(16, 16)
        block.attn.num_heads = 4
        block.attn.q_norm = nn.LayerNorm(4)
        block.attn.k_norm = nn.LayerNorm(4)
        block.attn.rope = None
        anchors = torch.randn(1, 3, 5, 16)
        full_cap, fast_cap = {}, {}

        def proj(path, val, _count):
            return block.get_submodule(path)(val)

        compute_da3_attention(
            block, 39, anchors, 3, None, True, proj, capture=full_cap
        )
        out = compute_da3_attention(
            block,
            39,
            anchors,
            3,
            None,
            True,
            proj,
            capture=fast_cap,
            capture_only=True,
            fused_qkv_anchor=block.attn.qkv.weight,
            fused_qkv_bias=block.attn.qkv.bias,
        )
        self.assertIsNone(out)
        for a, r in zip(fast_cap[39], full_cap[39]):
            torch.testing.assert_close(a, r, rtol=1e-5, atol=1e-6)

    @torch.no_grad()
    def test_batch_direct_overlap_matches_pairwise_query_overlap(self):
        torch.manual_seed(23)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        h, w = 16, 20
        k = torch.tensor([[15.0, 0.0, 10.0], [0.0, 15.0, 8.0], [0.0, 0.0, 1.0]])

        def make_frame(tx, ty, tz, depth_val=2.0):
            c2w = torch.eye(4)
            c2w[0, 3], c2w[1, 3], c2w[2, 3] = tx, ty, tz
            return dict(
                c2w=c2w,
                intrinsics=k.clone(),
                depth=torch.full((h, w), depth_val),
                depth_conf=torch.full((h, w), 3.0),
                valid_mask=torch.ones((h, w), dtype=torch.bool),
            )

        img = torch.zeros(3, h, w)
        tok = torch.zeros(1, 4)
        kfs = {
            0: make_keyframe(0, img, tok, make_frame(0.0, 0.0, 0.0, 2.0), device),
            1: make_keyframe(1, img, tok, make_frame(0.1, 0.0, 0.0, 2.0), device),
            2: make_keyframe(2, img, tok, make_frame(20.0, 0.0, 0.0, 2.0), device),
            3: make_keyframe(3, img, tok, make_frame(0.0, 0.0, 10.0, 2.0), device),
            4: make_keyframe(4, img, tok, make_frame(0.0, 0.0, -0.1, 5.0), device),
        }
        ref = overlap_reference(make_frame(0.05, 0.0, 0.0, 2.0), device)
        eligible, cached = batch_direct_overlap(kfs, ref, device, 0.15, 0.10)
        expected = []
        for idx, kf in kfs.items():
            ov = query_overlap(kf, ref, device, 0.15)["overlap"]
            if ov >= 0.10:
                expected.append(idx)
            if idx in cached:
                self.assertAlmostEqual(cached[idx], ov, places=6)
        self.assertEqual(eligible, expected)

    def test_uint8_preprocess_and_prefetch_are_bit_exact(self):
        rng = np.random.default_rng(99)
        frames = [rng.integers(0, 256, (30, 42, 3), dtype=np.uint8) for _ in range(6)]
        for rgb in frames:
            pil = Image.fromarray(rgb)
            legacy = ((preprocess_image(pil, (28, 28)) + 1.0) * 127.5).round().to(torch.uint8)
            direct = preprocess_image_uint8(pil, (28, 28))
            self.assertTrue(torch.equal(direct, legacy))

        with FrameReader(_MemSource(frames), [[28, 28]], prefetch=0) as lazy:
            with FrameReader(
                _MemSource(frames), [[28, 28]], prefetch=4, salad_resolution=28
            ) as prefetched:
                for i in range(len(frames)):
                    self.assertTrue(torch.equal(lazy.image(i), prefetched.image(i)))
                    self.assertTrue(torch.equal(lazy.cache[i], prefetched.cache[i]))
                    expected_salad = np.array(
                        Image.fromarray(
                            lazy.cache[i].permute(1, 2, 0).numpy()
                        ).resize((28, 28), Image.Resampling.BILINEAR)
                    )
                    actual_salad = prefetched.salad_cache[i].permute(1, 2, 0).numpy()
                    np.testing.assert_array_equal(actual_salad, expected_salad)

    def test_parallel_image_source_prefetch_is_bit_exact(self):
        import tempfile
        from pathlib import Path
        from slam3r.utils.source import ImageSource

        rng = np.random.default_rng(123)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            for i in range(10):
                rgb = rng.integers(0, 256, (36, 48, 3), dtype=np.uint8)
                Image.fromarray(rgb).save(tmp_path / f"frame_{i:03d}.png")
            with FrameReader(
                ImageSource(tmp_path, pattern="*.png"), [[28, 28]], prefetch=0
            ) as lazy:
                with FrameReader(
                    ImageSource(tmp_path, pattern="*.png"),
                    [[28, 28]],
                    prefetch=6,
                    salad_resolution=28,
                ) as par:
                    for i in range(10):
                        self.assertTrue(par.has_frame(i))
                        self.assertTrue(torch.equal(lazy.image(i), par.image(i)))
                        self.assertTrue(torch.equal(lazy.cache[i], par.cache[i]))
                        self.assertEqual(lazy.names[i], par.names[i])
                    self.assertFalse(par.has_frame(10))

    @torch.no_grad()
    def test_triton_layernorm_residual_and_swiglu_match_pytorch(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        from slam3r.models.triton_ops import (
            fused_swiglu,
            layernorm_cast,
            residual_ls_add,
            residual_ls_layernorm_cast,
        )

        class _LS(nn.Module):
            def __init__(self, c):
                super().__init__()
                self.gamma = nn.Parameter(torch.randn(c, device="cuda"))

            def forward(self, x):
                return x * self.gamma

        torch.manual_seed(31)
        for cols in (1024, 1536):
            x = torch.randn(2, 19, cols, device="cuda", dtype=torch.float32)
            delta = torch.randn(2, 19, cols, device="cuda", dtype=torch.bfloat16)
            ln = nn.LayerNorm(cols, eps=1e-6).to("cuda")
            ls = _LS(cols)

            ref_ln = ln(x).to(torch.bfloat16)
            act_ln = layernorm_cast(x, ln, torch.bfloat16)
            torch.testing.assert_close(act_ln.float(), ref_ln.float(), rtol=1e-2, atol=2e-2)

            ref_x = x + ls(delta)
            ref_y = ln(ref_x).to(torch.bfloat16)
            act_x, act_y = residual_ls_layernorm_cast(x, delta, ls, ln, torch.bfloat16)
            torch.testing.assert_close(act_x, ref_x, rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(act_y.float(), ref_y.float(), rtol=1e-2, atol=2e-2)

            act_add = residual_ls_add(x, delta, ls)
            torch.testing.assert_close(act_add, ref_x, rtol=1e-5, atol=1e-5)

            w12 = torch.randn(2, 19, cols * 2, device="cuda", dtype=torch.bfloat16)
            a, g = w12.chunk(2, dim=-1)
            ref_sw = torch.nn.functional.silu(a) * g
            act_sw = fused_swiglu(w12)
            torch.testing.assert_close(act_sw.float(), ref_sw.float(), rtol=1e-2, atol=2e-2)

    @torch.no_grad()
    def test_triton_da3_and_omega_qknorm_rope_match_pytorch(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        from depth_anything_3.model.dinov2.layers.rope import RotaryPositionEmbedding2D
        from vggt_omega.models.layers.rope_position_encoding import RopePositionEmbedding
        from slam3r.models.triton_ops import (
            da3_knorm_rope_2d_kv,
            da3_qknorm_rope_2d_qkv,
            omega_qknorm_rope_qkv,
        )

        torch.manual_seed(41)
        # 1. DA3 QK-norm + 2D RoPE (local and global) + capture-only KV
        m, h_grid, w_grid, heads, d = 3, 4, 5, 24, 64
        n = 1 + h_grid * w_grid
        qkv = torch.randn(m, n, 3 * heads * d, device="cuda", dtype=torch.bfloat16)
        qn = nn.LayerNorm(d, eps=1e-6).to("cuda")
        kn = nn.LayerNorm(d, eps=1e-6).to("cuda")
        rope2d = RotaryPositionEmbedding2D(frequency=100.0).to("cuda")
        local_sc, global_sc = rope2d.get_cached_2d_sincos(
            h_grid, w_grid, d, 1, qkv.device, torch.float32
        )
        for cos, sin in (local_sc, global_sc):
            q_ref, k_ref, v_ref = qkv.reshape(m, n, 3, heads, d).permute(2, 0, 3, 1, 4)
            q_ref = rope2d.apply_cached(qn(q_ref.float()), cos, sin).to(torch.bfloat16)
            k_ref = rope2d.apply_cached(kn(k_ref.float()), cos, sin).to(torch.bfloat16)
            q_act, k_act, v_act = da3_qknorm_rope_2d_qkv(
                qkv, heads, qn, kn, cos, sin, torch.bfloat16
            )
            torch.testing.assert_close(q_act.float(), q_ref.float(), rtol=2e-2, atol=3e-2)
            torch.testing.assert_close(k_act.float(), k_ref.float(), rtol=2e-2, atol=3e-2)
            torch.testing.assert_close(v_act, v_ref)

            kv = qkv[:, :, heads * d :].contiguous()
            k_cap, v_cap = da3_knorm_rope_2d_kv(kv, heads, kn, cos, sin, torch.bfloat16)
            torch.testing.assert_close(k_cap.float(), k_ref.float(), rtol=2e-2, atol=3e-2)
            torch.testing.assert_close(v_cap, v_ref)

        # 2. VGGT-Omega QK-norm + RoPE (with prefix=17) and without RoPE
        heads_o, d_o = 16, 64
        prefix = 17
        n_o = prefix + h_grid * w_grid
        qkv_o = torch.randn(m, n_o, 3 * heads_o * d_o, device="cuda", dtype=torch.bfloat16)
        qn_o = nn.LayerNorm(d_o, eps=1e-5).to("cuda")
        kn_o = nn.LayerNorm(d_o, eps=1e-5).to("cuda")
        rope_o = RopePositionEmbedding(embed_dim=heads_o * d_o, num_heads=heads_o).to("cuda").eval()
        sin_o, cos_o = rope_o(H=h_grid, W=w_grid)
        from vggt_omega.models.layers.fused_rope import apply_rope

        for rope_arg in ((sin_o, cos_o), None):
            q_r, k_r, v_r = [
                t.transpose(1, 2)
                for t in qkv_o.reshape(m, n_o, 3, heads_o, d_o).unbind(2)
            ]
            q_r = qn_o(q_r.float())
            k_r = kn_o(k_r.float())
            if rope_arg is not None:
                q_r, k_r = apply_rope(q_r, k_r, rope_arg)
            q_r, k_r = q_r.to(torch.bfloat16), k_r.to(torch.bfloat16)
            q_a, k_a, v_a = omega_qknorm_rope_qkv(
                qkv_o, heads_o, qn_o, kn_o, rope_arg, torch.bfloat16
            )
            torch.testing.assert_close(q_a.float(), q_r.float(), rtol=2e-2, atol=3e-2)
            torch.testing.assert_close(k_a.float(), k_r.float(), rtol=2e-2, atol=3e-2)
            torch.testing.assert_close(v_a, v_r)

    @torch.no_grad()
    def test_triton_overlap_matches_pytorch_exact(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        import slam3r.utils.geometry as geom

        torch.manual_seed(53)
        device = torch.device("cuda")
        h, w = 40, 56
        k = torch.tensor([[42.0, 0.0, 28.0], [0.0, 42.0, 20.0], [0.0, 0.0, 1.0]])

        def make_frame(tx, ty, tz):
            c2w = torch.eye(4)
            c2w[0, 3], c2w[1, 3], c2w[2, 3] = tx, ty, tz
            depth = 1.5 + torch.rand(h, w) * 2.0
            valid = torch.rand(h, w) > 0.1
            return dict(
                c2w=c2w,
                intrinsics=k.clone(),
                depth=depth,
                depth_conf=torch.full((h, w), 3.0),
                valid_mask=valid,
            )

        img = torch.zeros(3, h, w)
        tok = torch.zeros(1, 4)
        kfs = {i: make_keyframe(i, img, tok, make_frame(i * 0.08, 0.0, 0.0), device) for i in range(6)}
        ref = overlap_reference(make_frame(0.12, 0.01, -0.02), device)

        # Compare Triton vs PyTorch fallback for both unique=True, unique=False, and batch_direct_overlap
        triton_el, triton_ov = batch_direct_overlap(kfs, ref, device, 0.15, 0.10)
        triton_loop = geom.loop_pair_overlap(kfs[0], ref, device, 0.15)
        saved = geom._TRITON_AVAILABLE
        try:
            geom._TRITON_AVAILABLE = False
            pt_el, pt_ov = batch_direct_overlap(kfs, ref, device, 0.15, 0.10)
            pt_loop = geom.loop_pair_overlap(kfs[0], ref, device, 0.15)
        finally:
            geom._TRITON_AVAILABLE = saved
        self.assertEqual(triton_el, pt_el)
        self.assertEqual(triton_ov.keys(), pt_ov.keys())
        for idx in triton_ov:
            self.assertAlmostEqual(triton_ov[idx], pt_ov[idx], places=6)
        self.assertEqual(triton_loop["matches"], pt_loop["matches"])


if __name__ == "__main__":
    unittest.main()

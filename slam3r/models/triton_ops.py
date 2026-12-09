"""Lossless fused Triton inference kernels for DA3-Giant and VGGT-Omega.

Every kernel computes statistics/rotations/residuals in FP32 registers and writes
contiguous target-dtype (BF16/FP16/FP32) outputs, matching PyTorch autocast
numerics while eliminating LayerNorm/RoPE/cast/transpose/copy kernel overhead.
All entry points fall back to exact PyTorch implementations on CPU or under
torch.compile.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:
    triton = None
    tl = None
    _TRITON_AVAILABLE = False


def _use_triton(tensor: torch.Tensor) -> bool:
    if not _TRITON_AVAILABLE or not tensor.is_cuda:
        return False
    if hasattr(torch, "compiler") and torch.compiler.is_compiling():
        return False
    return True


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


if _TRITON_AVAILABLE:

    @triton.jit
    def _layernorm_cast_kernel(
        X,
        W,
        B,
        Y,
        N_COLS,
        EPS,
        HAS_W: tl.constexpr,
        HAS_B: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < N_COLS
        off = row * N_COLS + cols
        x = tl.load(X + off, mask=mask, other=0.0).to(tl.float32)
        mean = tl.sum(x, axis=0) / N_COLS
        diff = tl.where(mask, x - mean, 0.0)
        var = tl.sum(diff * diff, axis=0) / N_COLS
        rstd = tl.math.rsqrt(var + EPS)
        y = diff * rstd
        if HAS_W:
            w = tl.load(W + cols, mask=mask, other=1.0).to(tl.float32)
            y = y * w
        if HAS_B:
            b = tl.load(B + cols, mask=mask, other=0.0).to(tl.float32)
            y = y + b
        tl.store(Y + off, y, mask=mask)

    @triton.jit
    def _residual_ls_layernorm_cast_kernel(
        X,
        DELTA,
        GAMMA,
        W,
        B,
        X_OUT,
        Y_OUT,
        N_COLS,
        EPS,
        HAS_GAMMA: tl.constexpr,
        HAS_W: tl.constexpr,
        HAS_B: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < N_COLS
        off = row * N_COLS + cols
        x = tl.load(X + off, mask=mask, other=0.0).to(tl.float32)
        d = tl.load(DELTA + off, mask=mask, other=0.0).to(tl.float32)
        if HAS_GAMMA:
            g = tl.load(GAMMA + cols, mask=mask, other=1.0).to(tl.float32)
            x_new = x + d * g
        else:
            x_new = x + d
        tl.store(X_OUT + off, x_new, mask=mask)
        mean = tl.sum(x_new, axis=0) / N_COLS
        diff = tl.where(mask, x_new - mean, 0.0)
        var = tl.sum(diff * diff, axis=0) / N_COLS
        rstd = tl.math.rsqrt(var + EPS)
        y = diff * rstd
        if HAS_W:
            w = tl.load(W + cols, mask=mask, other=1.0).to(tl.float32)
            y = y * w
        if HAS_B:
            b = tl.load(B + cols, mask=mask, other=0.0).to(tl.float32)
            y = y + b
        tl.store(Y_OUT + off, y, mask=mask)

    @triton.jit
    def _residual_ls_add_kernel(
        X,
        DELTA,
        GAMMA,
        X_OUT,
        N_COLS,
        HAS_GAMMA: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < N_COLS
        off = row * N_COLS + cols
        x = tl.load(X + off, mask=mask, other=0.0).to(tl.float32)
        d = tl.load(DELTA + off, mask=mask, other=0.0).to(tl.float32)
        if HAS_GAMMA:
            g = tl.load(GAMMA + cols, mask=mask, other=1.0).to(tl.float32)
            x_new = x + d * g
        else:
            x_new = x + d
        tl.store(X_OUT + off, x_new, mask=mask)

    @triton.jit
    def _swiglu_kernel(
        INP,
        OUT,
        H_DIM,
        N_ROWS,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        idx = pid * BLOCK + tl.arange(0, BLOCK)
        total = N_ROWS * H_DIM
        mask = idx < total
        row = idx // H_DIM
        col = idx % H_DIM
        in_base = row * (2 * H_DIM) + col
        a = tl.load(INP + in_base, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(INP + in_base + H_DIM, mask=mask, other=0.0).to(tl.float32)
        out = (a * tl.sigmoid(a)) * g
        tl.store(OUT + idx, out, mask=mask)

    @triton.jit
    def _da3_qknorm_rope_2d_qkv_kernel(
        QKV,
        QW,
        QB,
        KW,
        KB,
        COS,
        SIN,
        QO,
        KO,
        VO,
        N,
        EPS,
        H: tl.constexpr,
        D: tl.constexpr,
        HALF: tl.constexpr,
        QUARTER: tl.constexpr,
        HAS_ROPE: tl.constexpr,
        HAS_QKNORM: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        # Grid: (M * N, cdiv(H, BLOCK_H))
        mn = tl.program_id(0)
        hb = tl.program_id(1)
        m = mn // N
        tok = mn % N

        h_ids = hb * BLOCK_H + tl.arange(0, BLOCK_H)  # [BLOCK_H]
        h_mask = h_ids < H
        p = tl.arange(0, HALF)  # [HALF]
        a_ch = tl.where(p < QUARTER, p, p + QUARTER)  # [HALF]: [0..15, 32..47]
        b_ch = a_ch + QUARTER  # [HALF]: [16..31, 48..63]

        c_dim = H * D
        row_base = mn * (3 * c_dim)
        q_off = row_base + h_ids[:, None] * D
        k_off = row_base + c_dim + h_ids[:, None] * D
        v_off = row_base + 2 * c_dim + h_ids[:, None] * D
        mask2d = h_mask[:, None]

        qa = tl.load(QKV + q_off + a_ch[None, :], mask=mask2d, other=0.0).to(tl.float32)
        qb = tl.load(QKV + q_off + b_ch[None, :], mask=mask2d, other=0.0).to(tl.float32)
        ka = tl.load(QKV + k_off + a_ch[None, :], mask=mask2d, other=0.0).to(tl.float32)
        kb = tl.load(QKV + k_off + b_ch[None, :], mask=mask2d, other=0.0).to(tl.float32)
        va = tl.load(QKV + v_off + a_ch[None, :], mask=mask2d, other=0.0)
        vb = tl.load(QKV + v_off + b_ch[None, :], mask=mask2d, other=0.0)

        if HAS_QKNORM:
            q_mean = (tl.sum(qa, axis=1) + tl.sum(qb, axis=1)) / D
            qa_d = qa - q_mean[:, None]
            qb_d = qb - q_mean[:, None]
            q_var = (tl.sum(qa_d * qa_d, axis=1) + tl.sum(qb_d * qb_d, axis=1)) / D
            q_rstd = tl.math.rsqrt(q_var + EPS)[:, None]
            qwa = tl.load(QW + a_ch).to(tl.float32)[None, :]
            qwb = tl.load(QW + b_ch).to(tl.float32)[None, :]
            qba = tl.load(QB + a_ch).to(tl.float32)[None, :]
            qbb = tl.load(QB + b_ch).to(tl.float32)[None, :]
            qa = qa_d * q_rstd * qwa + qba
            qb = qb_d * q_rstd * qwb + qbb

            k_mean = (tl.sum(ka, axis=1) + tl.sum(kb, axis=1)) / D
            ka_d = ka - k_mean[:, None]
            kb_d = kb - k_mean[:, None]
            k_var = (tl.sum(ka_d * ka_d, axis=1) + tl.sum(kb_d * kb_d, axis=1)) / D
            k_rstd = tl.math.rsqrt(k_var + EPS)[:, None]
            kwa = tl.load(KW + a_ch).to(tl.float32)[None, :]
            kwb = tl.load(KW + b_ch).to(tl.float32)[None, :]
            kba = tl.load(KB + a_ch).to(tl.float32)[None, :]
            kbb = tl.load(KB + b_ch).to(tl.float32)[None, :]
            ka = ka_d * k_rstd * kwa + kba
            kb = kb_d * k_rstd * kwb + kbb

        if HAS_ROPE:
            ang_base = tok * D + a_ch
            c = tl.load(COS + ang_base).to(tl.float32)[None, :]
            s = tl.load(SIN + ang_base).to(tl.float32)[None, :]
            qa_r = qa * c - qb * s
            qb_r = qb * c + qa * s
            ka_r = ka * c - kb * s
            kb_r = kb * c + ka * s
            qa, qb, ka, kb = qa_r, qb_r, ka_r, kb_r

        # Store contiguous [M, H, N, D]
        out_off = (m * H + h_ids[:, None]) * (N * D) + tok * D
        tl.store(QO + out_off + a_ch[None, :], qa, mask=mask2d)
        tl.store(QO + out_off + b_ch[None, :], qb, mask=mask2d)
        tl.store(KO + out_off + a_ch[None, :], ka, mask=mask2d)
        tl.store(KO + out_off + b_ch[None, :], kb, mask=mask2d)
        tl.store(VO + out_off + a_ch[None, :], va, mask=mask2d)
        tl.store(VO + out_off + b_ch[None, :], vb, mask=mask2d)

    @triton.jit
    def _da3_knorm_rope_2d_kv_kernel(
        KV,
        KW,
        KB,
        COS,
        SIN,
        KO,
        VO,
        N,
        EPS,
        H: tl.constexpr,
        D: tl.constexpr,
        HALF: tl.constexpr,
        QUARTER: tl.constexpr,
        HAS_ROPE: tl.constexpr,
        HAS_KNORM: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        mn = tl.program_id(0)
        hb = tl.program_id(1)
        m = mn // N
        tok = mn % N

        h_ids = hb * BLOCK_H + tl.arange(0, BLOCK_H)
        h_mask = h_ids < H
        p = tl.arange(0, HALF)
        a_ch = tl.where(p < QUARTER, p, p + QUARTER)
        b_ch = a_ch + QUARTER

        c_dim = H * D
        row_base = mn * (2 * c_dim)
        k_off = row_base + h_ids[:, None] * D
        v_off = row_base + c_dim + h_ids[:, None] * D
        mask2d = h_mask[:, None]

        ka = tl.load(KV + k_off + a_ch[None, :], mask=mask2d, other=0.0).to(tl.float32)
        kb = tl.load(KV + k_off + b_ch[None, :], mask=mask2d, other=0.0).to(tl.float32)
        va = tl.load(KV + v_off + a_ch[None, :], mask=mask2d, other=0.0)
        vb = tl.load(KV + v_off + b_ch[None, :], mask=mask2d, other=0.0)

        if HAS_KNORM:
            k_mean = (tl.sum(ka, axis=1) + tl.sum(kb, axis=1)) / D
            ka_d = ka - k_mean[:, None]
            kb_d = kb - k_mean[:, None]
            k_var = (tl.sum(ka_d * ka_d, axis=1) + tl.sum(kb_d * kb_d, axis=1)) / D
            k_rstd = tl.math.rsqrt(k_var + EPS)[:, None]
            kwa = tl.load(KW + a_ch).to(tl.float32)[None, :]
            kwb = tl.load(KW + b_ch).to(tl.float32)[None, :]
            kba = tl.load(KB + a_ch).to(tl.float32)[None, :]
            kbb = tl.load(KB + b_ch).to(tl.float32)[None, :]
            ka = ka_d * k_rstd * kwa + kba
            kb = kb_d * k_rstd * kwb + kbb

        if HAS_ROPE:
            ang_base = tok * D + a_ch
            c = tl.load(COS + ang_base).to(tl.float32)[None, :]
            s = tl.load(SIN + ang_base).to(tl.float32)[None, :]
            ka_r = ka * c - kb * s
            kb_r = kb * c + ka * s
            ka, kb = ka_r, kb_r

        out_off = (m * H + h_ids[:, None]) * (N * D) + tok * D
        tl.store(KO + out_off + a_ch[None, :], ka, mask=mask2d)
        tl.store(KO + out_off + b_ch[None, :], kb, mask=mask2d)
        tl.store(VO + out_off + a_ch[None, :], va, mask=mask2d)
        tl.store(VO + out_off + b_ch[None, :], vb, mask=mask2d)

    @triton.jit
    def _omega_qknorm_rope_qkv_kernel(
        QKV,
        QW,
        QB,
        KW,
        KB,
        SIN,
        COS,
        QO,
        KO,
        VO,
        N,
        PREFIX,
        EPS,
        H: tl.constexpr,
        D: tl.constexpr,
        HALF: tl.constexpr,
        HAS_ROPE: tl.constexpr,
        HAS_QKNORM: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        # Grid: (M * N, cdiv(H, BLOCK_H))
        mn = tl.program_id(0)
        hb = tl.program_id(1)
        m = mn // N
        tok = mn % N

        h_ids = hb * BLOCK_H + tl.arange(0, BLOCK_H)
        h_mask = h_ids < H
        a_ch = tl.arange(0, HALF)
        b_ch = a_ch + HALF

        c_dim = H * D
        row_base = mn * (3 * c_dim)
        q_off = row_base + h_ids[:, None] * D
        k_off = row_base + c_dim + h_ids[:, None] * D
        v_off = row_base + 2 * c_dim + h_ids[:, None] * D
        mask2d = h_mask[:, None]

        qa = tl.load(QKV + q_off + a_ch[None, :], mask=mask2d, other=0.0).to(tl.float32)
        qb = tl.load(QKV + q_off + b_ch[None, :], mask=mask2d, other=0.0).to(tl.float32)
        ka = tl.load(QKV + k_off + a_ch[None, :], mask=mask2d, other=0.0).to(tl.float32)
        kb = tl.load(QKV + k_off + b_ch[None, :], mask=mask2d, other=0.0).to(tl.float32)
        va = tl.load(QKV + v_off + a_ch[None, :], mask=mask2d, other=0.0)
        vb = tl.load(QKV + v_off + b_ch[None, :], mask=mask2d, other=0.0)

        if HAS_QKNORM:
            q_mean = (tl.sum(qa, axis=1) + tl.sum(qb, axis=1)) / D
            qa_d = qa - q_mean[:, None]
            qb_d = qb - q_mean[:, None]
            q_var = (tl.sum(qa_d * qa_d, axis=1) + tl.sum(qb_d * qb_d, axis=1)) / D
            q_rstd = tl.math.rsqrt(q_var + EPS)[:, None]
            qwa = tl.load(QW + a_ch).to(tl.float32)[None, :]
            qwb = tl.load(QW + b_ch).to(tl.float32)[None, :]
            qba = tl.load(QB + a_ch).to(tl.float32)[None, :]
            qbb = tl.load(QB + b_ch).to(tl.float32)[None, :]
            qa = qa_d * q_rstd * qwa + qba
            qb = qb_d * q_rstd * qwb + qbb

            k_mean = (tl.sum(ka, axis=1) + tl.sum(kb, axis=1)) / D
            ka_d = ka - k_mean[:, None]
            kb_d = kb - k_mean[:, None]
            k_var = (tl.sum(ka_d * ka_d, axis=1) + tl.sum(kb_d * kb_d, axis=1)) / D
            k_rstd = tl.math.rsqrt(k_var + EPS)[:, None]
            kwa = tl.load(KW + a_ch).to(tl.float32)[None, :]
            kwb = tl.load(KW + b_ch).to(tl.float32)[None, :]
            kba = tl.load(KB + a_ch).to(tl.float32)[None, :]
            kbb = tl.load(KB + b_ch).to(tl.float32)[None, :]
            ka = ka_d * k_rstd * kwa + kba
            kb = kb_d * k_rstd * kwb + kbb

        if HAS_ROPE:
            patch = tok - PREFIX
            if patch >= 0:
                ang_base = patch * D
                s0 = tl.load(SIN + ang_base + a_ch).to(tl.float32)[None, :]
                c0 = tl.load(COS + ang_base + a_ch).to(tl.float32)[None, :]
                s1 = tl.load(SIN + ang_base + b_ch).to(tl.float32)[None, :]
                c1 = tl.load(COS + ang_base + b_ch).to(tl.float32)[None, :]
                qa_r = qa * c0 - qb * s0
                qb_r = qb * c1 + qa * s1
                ka_r = ka * c0 - kb * s0
                kb_r = kb * c1 + ka * s1
                qa, qb, ka, kb = qa_r, qb_r, ka_r, kb_r

        out_off = (m * H + h_ids[:, None]) * (N * D) + tok * D
        tl.store(QO + out_off + a_ch[None, :], qa, mask=mask2d)
        tl.store(QO + out_off + b_ch[None, :], qb, mask=mask2d)
        tl.store(KO + out_off + a_ch[None, :], ka, mask=mask2d)
        tl.store(KO + out_off + b_ch[None, :], kb, mask=mask2d)
        tl.store(VO + out_off + a_ch[None, :], va, mask=mask2d)
        tl.store(VO + out_off + b_ch[None, :], vb, mask=mask2d)


def layernorm_cast(
    x: torch.Tensor,
    ln_module: torch.nn.LayerNorm,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Compute exact FP32 LayerNorm and write directly in out_dtype."""
    target_dtype = x.dtype if out_dtype is None else out_dtype
    if not _use_triton(x) or not x.is_contiguous():
        out = ln_module(x)
        return out if out.dtype == target_dtype else out.to(target_dtype)
    cols = x.shape[-1]
    block = _next_pow2(cols)
    if block > 4096:
        out = ln_module(x)
        return out if out.dtype == target_dtype else out.to(target_dtype)
    rows = x.numel() // cols
    y = torch.empty(x.shape, device=x.device, dtype=target_dtype)
    w = ln_module.weight
    b = ln_module.bias
    _layernorm_cast_kernel[(rows,)](
        x,
        w if w is not None else x,
        b if b is not None else x,
        y,
        cols,
        float(ln_module.eps),
        HAS_W=w is not None,
        HAS_B=b is not None,
        BLOCK=block,
        num_warps=4 if block <= 1024 else 8,
    )
    return y


def _extract_layerscale_gamma(ls_module) -> torch.Tensor | None:
    if ls_module is None or isinstance(ls_module, torch.nn.Identity):
        return None
    gamma = getattr(ls_module, "gamma", None)
    if gamma is not None and isinstance(gamma, torch.Tensor):
        return gamma
    return None


def residual_ls_layernorm_cast(
    x: torch.Tensor,
    delta: torch.Tensor,
    ls_module,
    ln_module: torch.nn.LayerNorm,
    out_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused (x_new = x + ls(delta), normed = ln(x_new).to(out_dtype)) in one Triton kernel."""
    gamma = _extract_layerscale_gamma(ls_module)
    if (
        not _use_triton(x)
        or not x.is_contiguous()
        or not delta.is_contiguous()
        or (ls_module is not None and not isinstance(ls_module, torch.nn.Identity) and gamma is None)
    ):
        x_new = x + (ls_module(delta) if ls_module is not None else delta)
        normed = ln_module(x_new)
        return x_new, normed if normed.dtype == out_dtype else normed.to(out_dtype)
    cols = x.shape[-1]
    block = _next_pow2(cols)
    if block > 4096:
        x_new = x + (ls_module(delta) if ls_module is not None else delta)
        normed = ln_module(x_new)
        return x_new, normed if normed.dtype == out_dtype else normed.to(out_dtype)
    rows = x.numel() // cols
    # Preserve exact FP32 residual precision matching PyTorch autocast LayerScale promotion.
    x_dtype = (
        torch.float32
        if (
            x.dtype == torch.float32
            or delta.dtype == torch.float32
            or (gamma is not None and gamma.dtype == torch.float32)
        )
        else x.dtype
    )
    x_out = torch.empty(x.shape, device=x.device, dtype=x_dtype)
    y_out = torch.empty(x.shape, device=x.device, dtype=out_dtype)
    w = ln_module.weight
    b = ln_module.bias
    _residual_ls_layernorm_cast_kernel[(rows,)](
        x,
        delta,
        gamma if gamma is not None else x,
        w if w is not None else x,
        b if b is not None else x,
        x_out,
        y_out,
        cols,
        float(ln_module.eps),
        HAS_GAMMA=gamma is not None,
        HAS_W=w is not None,
        HAS_B=b is not None,
        BLOCK=block,
        num_warps=4 if block <= 1024 else 8,
    )
    return x_out, y_out


def residual_ls_add(x: torch.Tensor, delta: torch.Tensor, ls_module) -> torch.Tensor:
    """Fused x_new = x + ls(delta) preserving exact FP32 residual precision."""
    gamma = _extract_layerscale_gamma(ls_module)
    if (
        not _use_triton(x)
        or not x.is_contiguous()
        or not delta.is_contiguous()
        or (ls_module is not None and not isinstance(ls_module, torch.nn.Identity) and gamma is None)
    ):
        return x + (ls_module(delta) if ls_module is not None else delta)
    cols = x.shape[-1]
    block = _next_pow2(cols)
    if block > 4096:
        return x + (ls_module(delta) if ls_module is not None else delta)
    rows = x.numel() // cols
    x_dtype = (
        torch.float32
        if (
            x.dtype == torch.float32
            or delta.dtype == torch.float32
            or (gamma is not None and gamma.dtype == torch.float32)
        )
        else x.dtype
    )
    x_out = torch.empty(x.shape, device=x.device, dtype=x_dtype)
    _residual_ls_add_kernel[(rows,)](
        x,
        delta,
        gamma if gamma is not None else x,
        x_out,
        cols,
        HAS_GAMMA=gamma is not None,
        BLOCK=block,
        num_warps=4 if block <= 1024 else 8,
    )
    return x_out


def fused_swiglu(w12_out: torch.Tensor) -> torch.Tensor:
    """Fused silu(a) * gate for SwiGLU output [..., 2 * H]."""
    if not _use_triton(w12_out) or not w12_out.is_contiguous():
        a, gate = w12_out.chunk(2, dim=-1)
        return F.silu(a) * gate
    h_dim = w12_out.shape[-1] // 2
    n_rows = w12_out.numel() // (2 * h_dim)
    out = torch.empty((*w12_out.shape[:-1], h_dim), device=w12_out.device, dtype=w12_out.dtype)
    total = n_rows * h_dim
    _swiglu_kernel[(triton.cdiv(total, 512),)](
        w12_out,
        out,
        h_dim,
        n_rows,
        BLOCK=512,
        num_warps=4,
    )
    return out


def da3_qknorm_rope_2d_qkv(
    qkv: torch.Tensor,
    num_heads: int,
    q_norm,
    k_norm,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    out_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused QKV unpack + QK LayerNorm (FP32) + DA3 2D RoPE (FP32) -> contiguous [M, H, N, D]."""
    # qkv shape: [M, N, 3 * H * D]
    m, n, c3 = qkv.shape
    c = c3 // 3
    d = c // num_heads
    has_qknorm = (
        isinstance(q_norm, torch.nn.LayerNorm)
        and isinstance(k_norm, torch.nn.LayerNorm)
        and q_norm.weight is not None
        and q_norm.bias is not None
        and k_norm.weight is not None
        and k_norm.bias is not None
        and q_norm.eps == k_norm.eps
    )
    can_triton = (
        _use_triton(qkv)
        and qkv.is_contiguous()
        and (d & (d - 1)) == 0
        and d >= 16
        and d <= 128
        and (has_qknorm or (isinstance(q_norm, torch.nn.Identity) and isinstance(k_norm, torch.nn.Identity)))
        and (cos is None or (cos.is_contiguous() and sin.is_contiguous()))
    )
    if can_triton:
        qo = torch.empty((m, num_heads, n, d), device=qkv.device, dtype=out_dtype)
        ko = torch.empty((m, num_heads, n, d), device=qkv.device, dtype=out_dtype)
        vo = torch.empty((m, num_heads, n, d), device=qkv.device, dtype=out_dtype)
        block_h = 8 if num_heads >= 8 else _next_pow2(num_heads)
        grid = (m * n, triton.cdiv(num_heads, block_h))
        _da3_qknorm_rope_2d_qkv_kernel[grid](
            qkv,
            q_norm.weight if has_qknorm else qkv,
            q_norm.bias if has_qknorm else qkv,
            k_norm.weight if has_qknorm else qkv,
            k_norm.bias if has_qknorm else qkv,
            cos if cos is not None else qkv,
            sin if sin is not None else qkv,
            qo,
            ko,
            vo,
            n,
            float(q_norm.eps) if has_qknorm else 1e-6,
            H=num_heads,
            D=d,
            HALF=d // 2,
            QUARTER=d // 4,
            HAS_ROPE=cos is not None,
            HAS_QKNORM=has_qknorm,
            BLOCK_H=block_h,
            num_warps=4,
            enable_fp_fusion=False,
        )
        return qo, ko, vo

    # Exact PyTorch fallback
    q, k, v = qkv.reshape(m, n, 3, num_heads, d).permute(2, 0, 3, 1, 4)
    q = q_norm(q)
    k = k_norm(k)
    if cos is not None:
        c_ = cos[None, None].to(q.dtype)
        s_ = sin[None, None].to(q.dtype)
        q1, q2 = q.chunk(2, dim=-1)
        q1a, q1b = q1.chunk(2, dim=-1)
        q2a, q2b = q2.chunk(2, dim=-1)
        q_rot = torch.cat((-q1b, q1a, -q2b, q2a), dim=-1)
        q = q * c_ + q_rot * s_
        k1, k2 = k.chunk(2, dim=-1)
        k1a, k1b = k1.chunk(2, dim=-1)
        k2a, k2b = k2.chunk(2, dim=-1)
        k_rot = torch.cat((-k1b, k1a, -k2b, k2a), dim=-1)
        k = k * c_ + k_rot * s_
    return q.to(out_dtype), k.to(out_dtype), v.to(out_dtype)


def da3_knorm_rope_2d_kv(
    kv: torch.Tensor,
    num_heads: int,
    k_norm,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    out_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused KV unpack + K LayerNorm (FP32) + DA3 2D RoPE (FP32) -> contiguous [M, H, N, D]."""
    m, n, c2 = kv.shape
    c = c2 // 2
    d = c // num_heads
    has_knorm = (
        isinstance(k_norm, torch.nn.LayerNorm)
        and k_norm.weight is not None
        and k_norm.bias is not None
    )
    can_triton = (
        _use_triton(kv)
        and kv.is_contiguous()
        and (d & (d - 1)) == 0
        and d >= 16
        and d <= 128
        and (has_knorm or isinstance(k_norm, torch.nn.Identity))
        and (cos is None or (cos.is_contiguous() and sin.is_contiguous()))
    )
    if can_triton:
        ko = torch.empty((m, num_heads, n, d), device=kv.device, dtype=out_dtype)
        vo = torch.empty((m, num_heads, n, d), device=kv.device, dtype=out_dtype)
        block_h = 8 if num_heads >= 8 else _next_pow2(num_heads)
        grid = (m * n, triton.cdiv(num_heads, block_h))
        _da3_knorm_rope_2d_kv_kernel[grid](
            kv,
            k_norm.weight if has_knorm else kv,
            k_norm.bias if has_knorm else kv,
            cos if cos is not None else kv,
            sin if sin is not None else kv,
            ko,
            vo,
            n,
            float(k_norm.eps) if has_knorm else 1e-6,
            H=num_heads,
            D=d,
            HALF=d // 2,
            QUARTER=d // 4,
            HAS_ROPE=cos is not None,
            HAS_KNORM=has_knorm,
            BLOCK_H=block_h,
            num_warps=4,
            enable_fp_fusion=False,
        )
        return ko, vo

    k, v = kv.reshape(m, n, 2, num_heads, d).permute(2, 0, 3, 1, 4)
    k = k_norm(k)
    if cos is not None:
        c_ = cos[None, None].to(k.dtype)
        s_ = sin[None, None].to(k.dtype)
        k1, k2 = k.chunk(2, dim=-1)
        k1a, k1b = k1.chunk(2, dim=-1)
        k2a, k2b = k2.chunk(2, dim=-1)
        k_rot = torch.cat((-k1b, k1a, -k2b, k2a), dim=-1)
        k = k * c_ + k_rot * s_
    return k.to(out_dtype), v.to(out_dtype)


def omega_qknorm_rope_qkv(
    qkv: torch.Tensor,
    num_heads: int,
    q_norm,
    k_norm,
    rope: tuple[torch.Tensor, torch.Tensor] | None,
    out_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused QKV unpack + QK LayerNorm (FP32) + Omega RoPE (FP32) -> contiguous [M, H, N, D]."""
    m, n, c3 = qkv.shape
    c = c3 // 3
    d = c // num_heads
    has_qknorm = (
        isinstance(q_norm, torch.nn.LayerNorm)
        and isinstance(k_norm, torch.nn.LayerNorm)
        and q_norm.weight is not None
        and q_norm.bias is not None
        and k_norm.weight is not None
        and k_norm.bias is not None
        and q_norm.eps == k_norm.eps
    )
    has_rope = rope is not None
    sin, cos = rope if has_rope else (None, None)
    prefix = (n - sin.shape[0]) if has_rope else 0
    can_triton = (
        _use_triton(qkv)
        and qkv.is_contiguous()
        and (d & (d - 1)) == 0
        and d >= 16
        and d <= 128
        and (has_qknorm or (q_norm is None and k_norm is None))
        and (not has_rope or (sin.is_contiguous() and cos.is_contiguous() and prefix >= 0))
    )
    if can_triton:
        qo = torch.empty((m, num_heads, n, d), device=qkv.device, dtype=out_dtype)
        ko = torch.empty((m, num_heads, n, d), device=qkv.device, dtype=out_dtype)
        vo = torch.empty((m, num_heads, n, d), device=qkv.device, dtype=out_dtype)
        block_h = 8 if num_heads >= 8 else _next_pow2(num_heads)
        grid = (m * n, triton.cdiv(num_heads, block_h))
        _omega_qknorm_rope_qkv_kernel[grid](
            qkv,
            q_norm.weight if has_qknorm else qkv,
            q_norm.bias if has_qknorm else qkv,
            k_norm.weight if has_qknorm else qkv,
            k_norm.bias if has_qknorm else qkv,
            sin if has_rope else qkv,
            cos if has_rope else qkv,
            qo,
            ko,
            vo,
            n,
            prefix,
            float(q_norm.eps) if has_qknorm else 1e-5,
            H=num_heads,
            D=d,
            HALF=d // 2,
            HAS_ROPE=has_rope,
            HAS_QKNORM=has_qknorm,
            BLOCK_H=block_h,
            num_warps=4,
            enable_fp_fusion=False,
        )
        return qo, ko, vo

    q, k, v = [t.transpose(1, 2) for t in qkv.reshape(m, n, 3, num_heads, d).unbind(2)]
    if has_qknorm:
        q = q_norm(q)
        k = k_norm(k)
    if has_rope:
        s0, s1 = sin.chunk(2, dim=-1)
        c0, c1 = cos.chunk(2, dim=-1)
        s0, s1 = s0[None, None], s1[None, None]
        c0, c1 = c0[None, None], c1[None, None]
        qp, kp = q[:, :, prefix:], k[:, :, prefix:]
        qa, qb = qp.float().chunk(2, dim=-1)
        ka, kb = kp.float().chunk(2, dim=-1)
        q_rot = torch.cat((qa * c0 - qb * s0, qb * c1 + qa * s1), dim=-1).to(q.dtype)
        k_rot = torch.cat((ka * c0 - kb * s0, kb * c1 + ka * s1), dim=-1).to(k.dtype)
        if prefix > 0:
            q = torch.cat((q[:, :, :prefix], q_rot), dim=2)
            k = torch.cat((k[:, :, :prefix], k_rot), dim=2)
        else:
            q, k = q_rot, k_rot
    return q.to(out_dtype), k.to(out_dtype), v.to(out_dtype)

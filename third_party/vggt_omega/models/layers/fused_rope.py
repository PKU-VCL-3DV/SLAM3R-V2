import torch
from torch.autograd.function import once_differentiable
import triton
import triton.language as tl


@triton.jit
def _rotate_pair(A, B, S0, C0, S1, C1, BACKWARD: tl.constexpr):
    if BACKWARD:
        return A * C0 + B * S1, B * C1 - A * S0
    return A * C0 - B * S0, B * C1 + A * S1


@triton.jit
def _rope_qk(Q, K, S, C, OQ, OK,
             H: tl.constexpr, N: tl.constexpr, D: tl.constexpr, PREFIX: tl.constexpr,
             QS0: tl.constexpr, QS1: tl.constexpr, QS2: tl.constexpr,
             KS0: tl.constexpr, KS1: tl.constexpr, KS2: tl.constexpr,
             PAIRS: tl.constexpr, BACKWARD: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = idx < PAIRS
    channel = idx % (D // 2)
    row = idx // (D // 2)
    token = row % N
    head = row // N % H
    batch = row // (N * H)
    patch = token - PREFIX
    angle = patch * D + channel
    s0 = tl.load(S + angle, live & (patch >= 0), other=0)
    c0 = tl.load(C + angle, live & (patch >= 0), other=1)
    s1 = tl.load(S + angle + D // 2, live & (patch >= 0), other=0)
    c1 = tl.load(C + angle + D // 2, live & (patch >= 0), other=1)
    q_offset = batch * QS0 + head * QS1 + token * QS2 + channel
    k_offset = batch * KS0 + head * KS1 + token * KS2 + channel
    qa = tl.load(Q + q_offset, live, other=0).to(tl.float32)
    qb = tl.load(Q + q_offset + D // 2, live, other=0).to(tl.float32)
    ka = tl.load(K + k_offset, live, other=0).to(tl.float32)
    kb = tl.load(K + k_offset + D // 2, live, other=0).to(tl.float32)
    qa_out, qb_out = _rotate_pair(qa, qb, s0, c0, s1, c1, BACKWARD)
    ka_out, kb_out = _rotate_pair(ka, kb, s0, c0, s1, c1, BACKWARD)
    output = row * D + channel
    tl.store(OQ + output, tl.where(patch >= 0, qa_out, qa), live)
    tl.store(OQ + output + D // 2, tl.where(patch >= 0, qb_out, qb), live)
    tl.store(OK + output, tl.where(patch >= 0, ka_out, ka), live)
    tl.store(OK + output + D // 2, tl.where(patch >= 0, kb_out, kb), live)


def _launch(q, k, sin, cos, backward=False):
    b, h, n, d = q.shape
    assert q.shape == k.shape and q.dtype == k.dtype
    assert q.is_cuda and q.device == k.device == sin.device == cos.device
    assert q.dtype in (torch.float16, torch.bfloat16, torch.float32)
    assert q.stride(-1) == k.stride(-1) == 1 and d % 2 == 0
    assert sin.ndim == cos.ndim == 2 and sin.shape == cos.shape
    assert sin.dtype == cos.dtype == torch.float32
    assert sin.is_contiguous() and cos.is_contiguous() and sin.shape[1] == d
    prefix = n - sin.shape[0]
    assert prefix >= 0
    oq = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    ok = torch.empty(k.shape, device=k.device, dtype=k.dtype)
    pairs = b * h * n * (d // 2)
    _rope_qk[(triton.cdiv(pairs, 256),)](
        q, k, sin, cos, oq, ok, h, n, d, prefix,
        *q.stride()[:3], *k.stride()[:3], pairs, backward, 256,
        num_warps=4, enable_fp_fusion=False)
    return oq, ok


class _RoPE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, sin, cos):
        ctx.save_for_backward(sin, cos)
        return _launch(q, k, sin, cos)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_q, grad_k):
        sin, cos = ctx.saved_tensors
        dq, dk = _launch(grad_q.contiguous(), grad_k.contiguous(), sin, cos, backward=True)
        return dq, dk, None, None


def apply_rope(q, k, rope):
    """Apply 2D RoPE to patch tokens in B,H,N,D layout with first-order gradients."""
    sin, cos = rope
    assert not sin.requires_grad and not cos.requires_grad
    if torch.is_grad_enabled() and (q.requires_grad or k.requires_grad):
        return _RoPE.apply(q, k, sin, cos)
    return _launch(q, k, sin, cos)

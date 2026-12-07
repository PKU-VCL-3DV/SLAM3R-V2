import torch
from torch import nn
from torch.nn import functional as F

from .triton_ops import (
    da3_knorm_rope_2d_kv,
    da3_qknorm_rope_2d_qkv,
    fused_swiglu,
    layernorm_cast,
    omega_qknorm_rope_qkv,
    residual_ls_add,
    residual_ls_layernorm_cast,
)


def _active_amp_dtype(tensor: torch.Tensor) -> torch.dtype:
    if tensor.is_cuda and torch.is_autocast_enabled("cuda"):
        return torch.get_autocast_dtype("cuda")
    return tensor.dtype

# ---------------------------------------------------------------------------
# Self-verifying Split-KV / Cascade Attention (mathematically exact merge)
# ---------------------------------------------------------------------------

_SPLIT_KV_BACKENDS = {}


def _run_lse_backend(backend_name, q, k, v):
    if backend_name == "flash":
        out, lse = torch.ops.aten._scaled_dot_product_flash_attention(
            q, k, v, dropout_p=0.0, is_causal=False, return_debug_mask=False
        )[:2]
    elif backend_name == "cudnn":
        out, lse = torch.ops.aten._scaled_dot_product_cudnn_attention(
            q,
            k,
            v,
            attn_bias=None,
            compute_log_sumexp=True,
            dropout_p=0.0,
            is_causal=False,
            return_debug_mask=False,
        )[:2]
    else:
        raise ValueError(f"Unknown LSE attention backend: {backend_name}")
    if lse.ndim == 4:
        lse = lse.squeeze(-1)
    if lse.shape[-1] != q.shape[2]:
        lse = lse[..., : q.shape[2]]
    return out, lse


def _merge_split_kv(out_anchor, lse_anchor, out_own, lse_own, out_dtype):
    w_own = torch.sigmoid(lse_own.float() - lse_anchor.float()).unsqueeze(-1)
    merged = (1.0 - w_own) * out_anchor.float() + w_own * out_own.float()
    return merged.to(out_dtype)


def _split_kv_with_backend(backend_name, query, anchor_k, anchor_v, own_k, own_v):
    b, h, n_q, d = query.shape
    q_flat = query.transpose(0, 1).reshape(1, h, b * n_q, d).contiguous()
    if anchor_k.stride(-1) != 1:
        anchor_k = anchor_k.contiguous()
    if anchor_v.stride(-1) != 1:
        anchor_v = anchor_v.contiguous()
    if query.stride(-1) != 1:
        query = query.contiguous()
    if own_k.stride(-1) != 1:
        own_k = own_k.contiguous()
    if own_v.stride(-1) != 1:
        own_v = own_v.contiguous()

    out_a, lse_a = _run_lse_backend(backend_name, q_flat, anchor_k, anchor_v)
    out_a = out_a.reshape(h, b, n_q, d).transpose(0, 1)
    lse_a = lse_a.reshape(h, b, n_q).transpose(0, 1)

    out_o, lse_o = _run_lse_backend(backend_name, query, own_k, own_v)
    lse_o = lse_o.reshape(b, h, n_q)

    return _merge_split_kv(out_a, lse_a, out_o, lse_o, query.dtype)


def probe_split_kv_backend(device, dtype):
    """Probe and verify an exact LSE-returning Flash/cuDNN SDPA backend once per (device, dtype)."""
    device = torch.device(device)
    if device.type != "cuda" or dtype not in (torch.bfloat16, torch.float16):
        return None
    key = (device, dtype)
    if key in _SPLIT_KV_BACKENDS:
        return _SPLIT_KV_BACKENDS[key]

    tol = 3e-2 if dtype == torch.bfloat16 else 5e-3
    selected = None
    with torch.no_grad():
        gen = torch.Generator(device=device)
        gen.manual_seed(0)
        q = torch.randn((3, 2, 17, 64), device=device, dtype=dtype, generator=gen)
        ka = torch.randn((1, 2, 35, 64), device=device, dtype=dtype, generator=gen)
        va = torch.randn((1, 2, 35, 64), device=device, dtype=dtype, generator=gen)
        ko = torch.randn((3, 2, 17, 64), device=device, dtype=dtype, generator=gen)
        vo = torch.randn((3, 2, 17, 64), device=device, dtype=dtype, generator=gen)
        ref = F.scaled_dot_product_attention(
            q,
            torch.cat((ka.expand(3, -1, -1, -1), ko), dim=2),
            torch.cat((va.expand(3, -1, -1, -1), vo), dim=2),
        )
        for candidate in ("flash", "cudnn"):
            try:
                actual = _split_kv_with_backend(candidate, q, ka, va, ko, vo)
                if (
                    actual.shape == ref.shape
                    and torch.isfinite(actual).all()
                    and float((actual.float() - ref.float()).abs().max()) < tol
                ):
                    selected = candidate
                    break
            except Exception:
                continue
    _SPLIT_KV_BACKENDS[key] = selected
    return selected


def split_kv_sdpa(query, anchor_k, anchor_v, own_k, own_v):
    """Exact SDPA(query, [anchor_k, own_k], [anchor_v, own_v]) avoiding B-way anchor KV copies."""
    b = query.shape[0]
    compiling = hasattr(torch, "compiler") and torch.compiler.is_compiling()
    if (
        b > 1
        and anchor_k.shape[0] == 1
        and query.is_cuda
        and query.shape[-1] in (64, 128)
        and anchor_k.shape[2] >= 64
    ):
        target_dtype = (
            torch.get_autocast_dtype("cuda")
            if torch.is_autocast_enabled("cuda")
            else query.dtype
        )
        if target_dtype in (torch.bfloat16, torch.float16):
            backend = (
                _SPLIT_KV_BACKENDS.get((query.device, target_dtype))
                if compiling
                else probe_split_kv_backend(query.device, target_dtype)
            )
            if backend is not None:
                return _split_kv_with_backend(
                    backend,
                    query.to(target_dtype),
                    anchor_k.to(target_dtype),
                    anchor_v.to(target_dtype),
                    own_k.to(target_dtype),
                    own_v.to(target_dtype),
                )
    return F.scaled_dot_product_attention(
        query,
        torch.cat((anchor_k.expand(b, -1, -1, -1), own_k), dim=2),
        torch.cat((anchor_v.expand(b, -1, -1, -1), own_v), dim=2),
    )


# ---------------------------------------------------------------------------
# Shared LoRA / Condition Modules
# ---------------------------------------------------------------------------


class LoRAUpdate(nn.Module):
    """Low-rank update applied alongside a frozen linear layer."""

    def __init__(self, linear, rank, alpha):
        super().__init__()
        self.a = nn.Linear(
            linear.in_features,
            rank,
            bias=False,
            device=linear.weight.device,
            dtype=linear.weight.dtype,
        )
        self.b = nn.Linear(
            rank,
            linear.out_features,
            bias=False,
            device=linear.weight.device,
            dtype=linear.weight.dtype,
        )
        nn.init.zeros_(self.b.weight)
        self.scale = alpha / rank

    def forward(self, x):
        update = self.b(self.a(x))
        return update if self.scale == 1.0 else update * self.scale


class DepthCondition(nn.Module):
    def __init__(self, dim, hidden=256):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(2, hidden, 14, stride=14), nn.GELU(), nn.Conv2d(hidden, dim, 1)
        )
        self.adapter = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim)
        )

    def forward(self, depth, valid):
        b, v, h, w = depth.shape
        value = torch.stack((torch.where(valid, depth, 0), valid.to(depth.dtype)), 2)
        features = self.encoder(value.reshape(b * v, 2, h, w)).flatten(2).transpose(1, 2)
        delta = self.adapter(features)
        gate = (
            F.max_pool2d(valid.reshape(b * v, 1, h, w).float(), 14, 14)
            .flatten(2)
            .transpose(1, 2)
        )
        return (delta * gate).reshape(b, v, -1, delta.shape[-1])


# ---------------------------------------------------------------------------
# VGGT-Omega Attention / Caching / Role Projections
# ---------------------------------------------------------------------------


def run_anchor_attention_block(
    block,
    tokens,
    num_anchors,
    project_linear=None,
    *,
    capture_kv=False,
    output_token_limit=None,
):
    b, v, n, c = tokens.shape
    x = tokens.reshape(b, v * n, c)
    attn = block.attn
    head_dim = c // attn.num_heads
    amp_dtype = _active_amp_dtype(x)
    normed = layernorm_cast(x, block.norm1, amp_dtype)
    qkv = project_block_linear(block, "attn.qkv", normed, project_linear)
    q, k, value = omega_qknorm_rope_qkv(
        qkv,
        attn.num_heads,
        attn.q_norm if attn.use_qk_norm else None,
        attn.k_norm if attn.use_qk_norm else None,
        None,
        amp_dtype,
    )
    split = num_anchors * n
    captured = None
    if capture_kv:
        captured = (k[:, :, :split].contiguous(), value[:, :, :split].contiguous())

    if output_token_limit is not None and num_anchors == v:
        lim = output_token_limit
        q_lim = q.reshape(b, attn.num_heads, v, n, head_dim)[:, :, :, :lim].reshape(
            b, attn.num_heads, v * lim, head_dim
        )
        mixed = F.scaled_dot_product_attention(q_lim, k[:, :, :split], value[:, :, :split])
        mixed = mixed.transpose(1, 2).reshape(b, v * lim, c)
        x_lim = tokens[:, :, :lim].reshape(b, v * lim, c)
        attn_out = attn.proj_drop(
            project_block_linear(block, "attn.proj", mixed, project_linear)
        )
        x_lim, hidden = residual_ls_layernorm_cast(
            x_lim, attn_out, block.ls1, block.norm2, amp_dtype
        )
        ffn_out = (
            block.mlp(hidden)
            if project_linear is None
            else compute_omega_ffn(block.mlp, hidden, project_linear)
        )
        x_lim = residual_ls_add(x_lim, ffn_out, block.ls2)
        out = x_lim.reshape(b, v, lim, c)
        return (out, captured) if capture_kv else out

    if num_anchors < v:
        anchor = F.scaled_dot_product_attention(
            q[:, :, :split], k[:, :, :split], value[:, :, :split]
        )
        queries = q[:, :, split:].reshape(b, attn.num_heads, v - num_anchors, n, -1)
        queries = queries.transpose(1, 2).flatten(0, 1)
        keys, values = [
            torch.stack(
                [
                    torch.cat([t[:, :, :split], t[:, :, i * n : (i + 1) * n]], dim=2)
                    for i in range(num_anchors, v)
                ],
                dim=1,
            ).flatten(0, 1)
            for t in (k, value)
        ]
        query_output = F.scaled_dot_product_attention(queries, keys, values)
        query_output = query_output.reshape(b, v - num_anchors, attn.num_heads, n, -1)
        mixed = torch.cat([anchor, query_output.transpose(1, 2).flatten(2, 3)], dim=2)
    else:
        mixed = F.scaled_dot_product_attention(q, k[:, :, :split], value[:, :, :split])
    mixed = mixed.transpose(1, 2).reshape(b, v * n, c)
    attn_out = attn.proj_drop(
        project_block_linear(block, "attn.proj", mixed, project_linear)
    )
    x, hidden = residual_ls_layernorm_cast(x, attn_out, block.ls1, block.norm2, amp_dtype)
    ffn_out = (
        block.mlp(hidden)
        if project_linear is None
        else compute_omega_ffn(block.mlp, hidden, project_linear)
    )
    x = residual_ls_add(x, ffn_out, block.ls2)
    out = x.reshape(b, v, n, c)
    return (out, captured) if capture_kv else out


def capture_anchor_kv(block, tokens, project_linear=None):
    attn = block.attn
    amp_dtype = _active_amp_dtype(tokens)
    normed = layernorm_cast(tokens, block.norm1, amp_dtype)
    qkv = project_block_linear(block, "attn.qkv", normed, project_linear)
    _, key, value = omega_qknorm_rope_qkv(
        qkv,
        attn.num_heads,
        attn.q_norm if attn.use_qk_norm else None,
        attn.k_norm if attn.use_qk_norm else None,
        None,
        amp_dtype,
    )
    return (key.contiguous(), value.contiguous())


def run_cached_query_block(block, tokens, anchor_key, anchor_value, project_linear=None):
    attn = block.attn
    batch, length, dim = tokens.shape
    amp_dtype = _active_amp_dtype(tokens)
    normed = layernorm_cast(tokens, block.norm1, amp_dtype)
    qkv = project_block_linear(block, "attn.qkv", normed, project_linear)
    query, key, value = omega_qknorm_rope_qkv(
        qkv,
        attn.num_heads,
        attn.q_norm if attn.use_qk_norm else None,
        attn.k_norm if attn.use_qk_norm else None,
        None,
        amp_dtype,
    )
    mixed = split_kv_sdpa(query, anchor_key, anchor_value, key, value)
    mixed = mixed.transpose(1, 2).reshape(batch, length, dim)
    attn_out = attn.proj_drop(
        project_block_linear(block, "attn.proj", mixed, project_linear)
    )
    tokens, hidden = residual_ls_layernorm_cast(
        tokens, attn_out, block.ls1, block.norm2, amp_dtype
    )
    ffn_out = (
        block.mlp(hidden)
        if project_linear is None
        else compute_omega_ffn(block.mlp, hidden, project_linear)
    )
    return residual_ls_add(tokens, ffn_out, block.ls2)


# ---------------------------------------------------------------------------
# DA3-Giant Decoder Block / Role Projections
# ---------------------------------------------------------------------------

DA3_FFN_CHUNK_VIEWS = 16


def add_lora_update(adapter, output, x):
    delta = adapter.b(adapter.a(x))
    output.add_(delta.mul_(adapter.scale).to(output.dtype))


def apply_role_linear(
    linear,
    anchor_adapter,
    query_adapter,
    x,
    num_anchors,
    fused_weight=None,
    fused_query_weight=None,
    bias=None,
):
    if bias is None:
        bias = linear.bias
    if num_anchors == 0 and fused_query_weight is not None:
        return F.linear(x, fused_query_weight, bias)
    if fused_weight is not None and num_anchors == x.shape[1]:
        return F.linear(x, fused_weight, bias)
    if fused_weight is not None and fused_query_weight is not None:
        return torch.cat(
            (
                F.linear(x[:, :num_anchors], fused_weight, bias),
                F.linear(x[:, num_anchors:], fused_query_weight, bias),
            ),
            dim=1,
        )
    output = linear(x)
    if num_anchors:
        add_lora_update(anchor_adapter, output[:, :num_anchors], x[:, :num_anchors])
    if num_anchors < x.shape[1]:
        if fused_query_weight is None:
            add_lora_update(query_adapter, output[:, num_anchors:], x[:, num_anchors:])
        else:
            output[:, num_anchors:] = F.linear(
                x[:, num_anchors:], fused_query_weight, bias
            )
    return output


def compute_da3_attention(
    block,
    layer_index,
    x,
    num_anchors,
    pos,
    global_attention,
    project_linear,
    anchor_kv=None,
    capture=None,
    *,
    rope_grid=None,
    capture_only=False,
    fused_qkv_anchor=None,
    fused_qkv_bias=None,
):
    b, v, n, c = x.shape
    attn = block.attn
    head_dim = c // attn.num_heads
    amp_dtype = _active_amp_dtype(x)

    if capture_only and global_attention and capture is not None and num_anchors == v:
        normed = layernorm_cast(x, block.norm1, amp_dtype)
        cos_g, sin_g = (None, None)
        if attn.rope is not None and rope_grid is not None:
            grid_h, grid_w, patch_start_idx = rope_grid
            _, (cos_g, sin_g) = attn.rope.get_cached_2d_sincos(
                grid_h, grid_w, head_dim, patch_start_idx, x.device, torch.float32
            )
        if fused_qkv_anchor is not None and (attn.rope is None or rope_grid is not None):
            bias_kv = fused_qkv_bias[c:] if fused_qkv_bias is not None else None
            kv = F.linear(normed, fused_qkv_anchor[c:], bias_kv).reshape(
                b * v, n, 2 * c
            )
            k, value = da3_knorm_rope_2d_kv(
                kv, attn.num_heads, attn.k_norm, cos_g, sin_g, amp_dtype
            )
        else:
            if fused_qkv_anchor is not None:
                bias_kv = fused_qkv_bias[c:] if fused_qkv_bias is not None else None
                kv = F.linear(normed, fused_qkv_anchor[c:], bias_kv)
                k, value = kv.reshape(b * v, n, 2, attn.num_heads, head_dim).permute(
                    2, 0, 3, 1, 4
                )
            else:
                qkv = project_linear("attn.qkv", normed, num_anchors)
                _, k, value = qkv.reshape(b * v, n, 3, attn.num_heads, head_dim).permute(
                    2, 0, 3, 1, 4
                )
            k = attn.k_norm(k)
            if attn.rope is not None:
                if rope_grid is not None:
                    k = attn.rope.apply_cached(k, cos_g.to(k.dtype), sin_g.to(k.dtype))
                else:
                    k = attn.rope(k, pos.reshape(b * v, n, 2))
            k = k.to(amp_dtype)
            value = value.to(amp_dtype)
        sk = k.reshape(b, v, attn.num_heads, n, head_dim).transpose(1, 2).flatten(2, 3)
        sv = (
            value.reshape(b, v, attn.num_heads, n, head_dim)
            .transpose(1, 2)
            .flatten(2, 3)
        )
        capture[layer_index] = (sk.contiguous(), sv.contiguous())
        return None

    normed = layernorm_cast(x, block.norm1, amp_dtype)
    qkv = project_linear("attn.qkv", normed, num_anchors)
    if attn.rope is None or rope_grid is not None:
        cos, sin = (None, None)
        if attn.rope is not None:
            grid_h, grid_w, patch_start_idx = rope_grid
            local_sc, global_sc = attn.rope.get_cached_2d_sincos(
                grid_h, grid_w, head_dim, patch_start_idx, qkv.device, torch.float32
            )
            cos, sin = global_sc if global_attention else local_sc
        q, k, value = da3_qknorm_rope_2d_qkv(
            qkv.reshape(b * v, n, 3 * c),
            attn.num_heads,
            attn.q_norm,
            attn.k_norm,
            cos,
            sin,
            amp_dtype,
        )
    else:
        q, k, value = qkv.reshape(b * v, n, 3, attn.num_heads, head_dim).permute(
            2, 0, 3, 1, 4
        )
        q, k = (attn.q_norm(q), attn.k_norm(k))
        positions = pos.reshape(b * v, n, 2)
        q, k = (attn.rope(q, positions).to(amp_dtype), attn.rope(k, positions).to(amp_dtype))
        value = value.to(amp_dtype)

    if not global_attention:
        mixed = F.scaled_dot_product_attention(q, k, value)
    else:
        q, k, value = [
            t.reshape(b, v, attn.num_heads, n, head_dim).transpose(1, 2)
            for t in (q, k, value)
        ]
        if anchor_kv is not None:
            sk, sv = anchor_kv
        else:
            sk, sv = (
                k[:, :, :num_anchors].flatten(2, 3),
                value[:, :, :num_anchors].flatten(2, 3),
            )
            if capture is not None:
                capture[layer_index] = (sk.contiguous(), sv.contiguous())
        pieces = []
        if num_anchors:
            sk_anchor = sk.expand(b, -1, -1, -1) if sk.shape[0] != b else sk
            sv_anchor = sv.expand(b, -1, -1, -1) if sv.shape[0] != b else sv
            anchor = F.scaled_dot_product_attention(
                q[:, :, :num_anchors].flatten(2, 3), sk_anchor, sv_anchor
            )
            pieces.append(anchor.reshape(b, attn.num_heads, num_anchors, n, head_dim))
        num_queries = v - num_anchors
        if num_queries:
            if num_queries == 1 and sk.shape[0] == 1:
                result = split_kv_sdpa(
                    q[:, :, num_anchors],
                    sk,
                    sv,
                    k[:, :, num_anchors],
                    value[:, :, num_anchors],
                )
                pieces.append(result.unsqueeze(2))
            else:
                sk_b = sk.expand(b, -1, -1, -1) if sk.shape[0] != b else sk
                sv_b = sv.expand(b, -1, -1, -1) if sv.shape[0] != b else sv
                query = q[:, :, num_anchors:].transpose(1, 2).flatten(0, 1)
                kv = []
                for shared_kv, full_kv in ((sk_b, k), (sv_b, value)):
                    shared = shared_kv[:, None].expand(-1, num_queries, -1, -1, -1)
                    own = full_kv[:, :, num_anchors:].transpose(1, 2)
                    kv.append(torch.cat((shared, own), 3).flatten(0, 1))
                result = F.scaled_dot_product_attention(query, kv[0], kv[1])
                pieces.append(
                    result.reshape(b, num_queries, attn.num_heads, n, head_dim).transpose(
                        1, 2
                    )
                )
        combined = pieces[0] if len(pieces) == 1 else torch.cat(pieces, 2)
        mixed = combined.transpose(1, 2).reshape(b * v, attn.num_heads, n, head_dim)
    mixed = mixed.transpose(1, 2).reshape(b, v, n, c)
    return project_linear("attn.proj", mixed, num_anchors)


def compute_da3_ffn(x, num_anchors, project_linear, chunk_ffn=True):
    total_views = x.shape[1]
    if not chunk_ffn or total_views <= DA3_FFN_CHUNK_VIEWS:
        return project_linear(
            "mlp.w3", fused_swiglu(project_linear("mlp.w12", x, num_anchors)), num_anchors
        )
    output = []
    for start in range(0, total_views, DA3_FFN_CHUNK_VIEWS):
        views = x[:, start : start + DA3_FFN_CHUNK_VIEWS]
        anchors = min(max(num_anchors - start, 0), views.shape[1])
        output.append(
            project_linear(
                "mlp.w3",
                fused_swiglu(project_linear("mlp.w12", views, anchors)),
                anchors,
            )
        )
    return torch.cat(output, dim=1)


def run_da3_decoder_block(
    block,
    layer_index,
    x,
    num_anchors,
    pos,
    global_attention,
    adapters,
    fused_weight=None,
    anchor_kv=None,
    capture=None,
    chunk_ffn=True,
    fused_query_weights=None,
    *,
    fused_anchor_weights=None,
    fused_biases=None,
    linears=None,
    rope_grid=None,
    capture_only=False,
):
    fused_query_weights = fused_query_weights or {}
    fused_anchor_weights = fused_anchor_weights or {}
    fused_biases = fused_biases or {}
    if num_anchors != x.shape[1] and not fused_query_weights:
        fused_weight = None
        fused_anchor_weights = {}

    def project_linear(path, tokens, anchor_count):
        anchor_adapter, query_adapter = adapters[path] if adapters else (None, None)
        linear = linears[path] if linears is not None else block.get_submodule(path)
        weight = fused_anchor_weights.get(path)
        if weight is None and path == "mlp.w12":
            weight = fused_weight
        return apply_role_linear(
            linear,
            anchor_adapter,
            query_adapter,
            tokens,
            anchor_count,
            fused_weight=weight,
            fused_query_weight=fused_query_weights.get(path),
            bias=fused_biases.get(path),
        )

    attn_out = compute_da3_attention(
        block,
        layer_index,
        x,
        num_anchors,
        pos,
        global_attention,
        project_linear,
        anchor_kv=anchor_kv,
        capture=capture,
        rope_grid=rope_grid,
        capture_only=capture_only,
        fused_qkv_anchor=fused_anchor_weights.get("attn.qkv"),
        fused_qkv_bias=(
            fused_biases.get("attn.qkv")
            if "attn.qkv" in fused_biases
            else (linears["attn.qkv"].bias if linears is not None else block.attn.qkv.bias)
        ),
    )
    if capture_only:
        return x
    amp_dtype = _active_amp_dtype(x)
    x, hidden = residual_ls_layernorm_cast(x, attn_out, block.ls1, block.norm2, amp_dtype)
    hidden = compute_da3_ffn(hidden, num_anchors, project_linear, chunk_ffn)
    return residual_ls_add(x, hidden, block.ls2)


def fuse_lora_weight(linear, adapter, dtype):
    weight = linear.weight.detach().float().clone()
    weight.addmm_(adapter.b.weight.float(), adapter.a.weight.float(), alpha=adapter.scale)
    return weight.to(dtype)


class GeometryCondition(nn.Module):
    def __init__(self, dim=1024, hidden=256, patch_size=16):
        super().__init__()
        self.camera_encoder = nn.Sequential(
            nn.Linear(12, hidden), nn.GELU(), nn.Linear(hidden, dim)
        )
        self.depth_encoder = nn.Sequential(
            nn.Conv2d(2, hidden, patch_size, stride=patch_size),
            nn.GELU(),
            nn.Conv2d(hidden, dim, 1),
        )
        self.camera_adapter = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim)
        )
        self.depth_adapter = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim)
        )
        for adapter in (self.camera_adapter, self.depth_adapter):
            nn.init.zeros_(adapter[-1].weight)
            nn.init.zeros_(adapter[-1].bias)

    def forward(self, camera, depth, valid):
        flags = camera[..., 9:].bool()
        mask = torch.cat(
            [
                flags[..., :1].expand(*flags.shape[:-1], 3),
                flags[..., 1:2].expand(*flags.shape[:-1], 4),
                flags[..., 2:3].expand(*flags.shape[:-1], 2),
            ],
            dim=-1,
        )
        camera = torch.cat(
            [torch.where(mask, camera[..., :9], 0), flags.to(camera.dtype)], dim=-1
        )
        camera_delta = self.camera_adapter(self.camera_encoder(camera))
        depth_input = torch.stack(
            [torch.where(valid, depth, 0), valid.to(depth.dtype)], dim=2
        )
        b, v, _, h, w = depth_input.shape
        depth_feature = self.depth_encoder(depth_input.reshape(b * v, 2, h, w))
        depth_feature = (
            depth_feature.flatten(2)
            .transpose(1, 2)
            .reshape(b, v, -1, camera_delta.shape[-1])
        )
        return (camera_delta, self.depth_adapter(depth_feature))


def project_block_linear(block, path, tokens, project_linear=None):
    if project_linear is None:
        return block.get_submodule(path)(tokens)
    return project_linear(path, tokens)


def apply_omega_role_linear(
    linear, adapters, tokens, batch_size, num_views, num_anchors, role
):
    output = linear(tokens)
    anchor_adapter, query_adapter = adapters
    if role == "joint":
        views = tokens.reshape(batch_size, num_views, -1, tokens.shape[-1])
        anchor = anchor_adapter(views[:, :num_anchors])
        query = query_adapter(views[:, num_anchors:])
        update = torch.cat([anchor, query], dim=1).reshape_as(output)
    elif role == "anchor":
        update = anchor_adapter(tokens)
    else:
        update = query_adapter(tokens)
    return output + update.to(output.dtype)


def bind_omega_projection(
    block,
    adapters,
    batch_size,
    num_views,
    num_anchors,
    role,
    *,
    fused_anchor=None,
    fused_query=None,
    fused_biases=None,
):
    if role == "anchor" and fused_anchor is not None:

        def project_anchor(path, tokens):
            return F.linear(tokens, fused_anchor[path], fused_biases[path])

        return project_anchor

    if role == "query" and fused_query is not None:

        def project_query(path, tokens):
            return F.linear(tokens, fused_query[path], fused_biases[path])

        return project_query

    if role == "joint" and fused_anchor is not None and fused_query is not None:

        def project_joint(path, tokens):
            bias = fused_biases[path]
            views = tokens.reshape(batch_size, num_views, -1, tokens.shape[-1])
            anchor_out = F.linear(views[:, :num_anchors], fused_anchor[path], bias)
            query_out = F.linear(views[:, num_anchors:], fused_query[path], bias)
            out = torch.cat((anchor_out, query_out), dim=1)
            return out.reshape(*tokens.shape[:-1], out.shape[-1])

        return project_joint

    def project_linear(path, tokens):
        return apply_omega_role_linear(
            block.get_submodule(path),
            adapters[path],
            tokens,
            batch_size,
            num_views,
            num_anchors,
            role,
        )

    return project_linear


def compute_omega_ffn(mlp, tokens, project_linear):
    tokens = project_linear("mlp.fc1", tokens)
    tokens = mlp.act(tokens)
    tokens = mlp.drop(tokens)
    tokens = project_linear("mlp.fc2", tokens)
    return mlp.drop(tokens)


def compute_omega_frame_attention(attn, tokens, rope, project_linear):
    amp_dtype = _active_amp_dtype(tokens)
    qkv = project_linear("attn.qkv", tokens)
    m, n, _ = qkv.shape
    c = attn.qkv.in_features
    q, k, v = omega_qknorm_rope_qkv(
        qkv,
        attn.num_heads,
        attn.q_norm if attn.use_qk_norm else None,
        attn.k_norm if attn.use_qk_norm else None,
        rope,
        amp_dtype,
    )
    attended = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(m, n, c)
    return attn.proj_drop(project_linear("attn.proj", attended))


def run_omega_frame_block(
    block,
    tokens,
    num_anchors,
    rope,
    adapters,
    role,
    *,
    fused_anchor=None,
    fused_query=None,
    fused_biases=None,
):
    batch, views, length, dim = tokens.shape
    project_linear = bind_omega_projection(
        block,
        adapters,
        batch,
        views,
        num_anchors,
        role,
        fused_anchor=fused_anchor,
        fused_query=fused_query,
        fused_biases=fused_biases,
    )
    tokens = tokens.reshape(batch * views, length, dim)
    amp_dtype = _active_amp_dtype(tokens)
    normed = layernorm_cast(tokens, block.norm1, amp_dtype)
    attn_out = compute_omega_frame_attention(block.attn, normed, rope, project_linear)
    tokens, hidden = residual_ls_layernorm_cast(
        tokens, attn_out, block.ls1, block.norm2, amp_dtype
    )
    ffn_out = compute_omega_ffn(block.mlp, hidden, project_linear)
    tokens = residual_ls_add(tokens, ffn_out, block.ls2)
    return tokens.reshape(batch, views, length, dim)


def run_omega_interframe_block(
    block,
    tokens,
    num_anchors,
    adapters,
    role,
    *,
    fused_anchor=None,
    fused_query=None,
    fused_biases=None,
    capture_kv=False,
    output_token_limit=None,
):
    project_linear = bind_omega_projection(
        block,
        adapters,
        tokens.shape[0],
        tokens.shape[1],
        num_anchors,
        role,
        fused_anchor=fused_anchor,
        fused_query=fused_query,
        fused_biases=fused_biases,
    )
    return run_anchor_attention_block(
        block,
        tokens,
        num_anchors,
        project_linear,
        capture_kv=capture_kv,
        output_token_limit=output_token_limit,
    )

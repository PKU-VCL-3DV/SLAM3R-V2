import torch
from torch import nn
from torch.nn import functional as F


class LoRAUpdate(nn.Module):
    """Low-rank update applied alongside a frozen linear layer."""

    def __init__(self, linear, rank, alpha):
        super().__init__()
        self.a = nn.Linear(
            linear.in_features, rank,
            bias=False, device=linear.weight.device, dtype=linear.weight.dtype,
        )
        self.b = nn.Linear(
            rank, linear.out_features,
            bias=False, device=linear.weight.device, dtype=linear.weight.dtype,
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


def run_anchor_attention_block(block, tokens, num_anchors, project_linear=None):
    b, v, n, c = tokens.shape
    x = tokens.reshape(b, v * n, c)
    attn = block.attn
    qkv = project_block_linear(block, "attn.qkv", block.norm1(x), project_linear).reshape(
        b, v * n, 3, attn.num_heads, c // attn.num_heads
    )
    q, k, value = [t.transpose(1, 2) for t in qkv.unbind(2)]
    if attn.use_qk_norm:
        q, k = (attn.q_norm(q), attn.k_norm(k))
    split = num_anchors * n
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
    x = x + block.ls1(
        attn.proj_drop(project_block_linear(block, "attn.proj", mixed, project_linear))
    )
    x = x + block.ls2(
        block.mlp(block.norm2(x))
        if project_linear is None
        else compute_omega_ffn(block.mlp, block.norm2(x), project_linear)
    )
    return x.reshape(b, v, n, c)


def capture_anchor_kv(block, tokens, project_linear=None):
    attn = block.attn
    batch, length, dim = tokens.shape
    qkv = project_block_linear(
        block, "attn.qkv", block.norm1(tokens), project_linear
    ).reshape(batch, length, 3, attn.num_heads, dim // attn.num_heads)
    _, key, value = [part.transpose(1, 2) for part in qkv.unbind(2)]
    if attn.use_qk_norm:
        key = attn.k_norm(key)
    return (key.contiguous(), value.contiguous())


def run_cached_query_block(block, tokens, anchor_key, anchor_value, project_linear=None):
    attn = block.attn
    batch, length, dim = tokens.shape
    qkv = project_block_linear(
        block, "attn.qkv", block.norm1(tokens), project_linear
    ).reshape(batch, length, 3, attn.num_heads, dim // attn.num_heads)
    query, key, value = [part.transpose(1, 2) for part in qkv.unbind(2)]
    if attn.use_qk_norm:
        query, key = (attn.q_norm(query), attn.k_norm(key))
    mixed = F.scaled_dot_product_attention(
        query,
        torch.cat([anchor_key.expand(batch, -1, -1, -1), key], dim=2),
        torch.cat([anchor_value.expand(batch, -1, -1, -1), value], dim=2),
    )
    mixed = mixed.transpose(1, 2).reshape(batch, length, dim)
    tokens = tokens + block.ls1(
        attn.proj_drop(project_block_linear(block, "attn.proj", mixed, project_linear))
    )
    return tokens + block.ls2(
        block.mlp(block.norm2(tokens))
        if project_linear is None
        else compute_omega_ffn(block.mlp, block.norm2(tokens), project_linear)
    )


DA3_FFN_CHUNK_VIEWS = 16


def add_lora_update(adapter, output, x):
    delta = adapter.b(adapter.a(x))
    output.add_(delta.mul_(adapter.scale).to(output.dtype))


def apply_role_linear(
    linear, anchor_adapter, query_adapter, x, num_anchors, fused_weight=None,
    fused_query_weight=None,
):
    if num_anchors == 0 and fused_query_weight is not None:
        return F.linear(x, fused_query_weight, linear.bias)
    if fused_weight is not None and num_anchors == x.shape[1]:
        return F.linear(x, fused_weight, linear.bias)
    output = linear(x)
    if num_anchors:
        add_lora_update(anchor_adapter, output[:, :num_anchors], x[:, :num_anchors])
    if num_anchors < x.shape[1]:
        if fused_query_weight is None:
            add_lora_update(query_adapter, output[:, num_anchors:], x[:, num_anchors:])
        else:
            output[:, num_anchors:] = F.linear(
                x[:, num_anchors:], fused_query_weight, linear.bias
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
):
    b, v, n, c = x.shape
    attn = block.attn
    qkv = project_linear("attn.qkv", block.norm1(x), num_anchors)
    q, k, value = qkv.reshape(b * v, n, 3, attn.num_heads, c // attn.num_heads).permute(
        2, 0, 3, 1, 4
    )
    q, k = (attn.q_norm(q), attn.k_norm(k))
    if attn.rope is not None:
        positions = pos.reshape(b * v, n, 2)
        q, k = (attn.rope(q, positions), attn.rope(k, positions))
    if not global_attention:
        mixed = F.scaled_dot_product_attention(q, k, value)
    else:
        q, k, value = [
            t.reshape(b, v, attn.num_heads, n, -1).transpose(1, 2) for t in (q, k, value)
        ]
        sk, sv = (
            k[:, :, :num_anchors].flatten(2, 3),
            value[:, :, :num_anchors].flatten(2, 3),
        )
        if capture is not None:
            capture[layer_index] = (sk.contiguous(), sv.contiguous())
        if anchor_kv is not None:
            sk, sv = [tensor.expand(b, -1, -1, -1) for tensor in anchor_kv]
        pieces = []
        if num_anchors:
            anchor = F.scaled_dot_product_attention(
                q[:, :, :num_anchors].flatten(2, 3), sk, sv
            )
            pieces.append(anchor.reshape(b, attn.num_heads, num_anchors, n, -1))
        num_queries = v - num_anchors
        if num_queries:
            query = q[:, :, num_anchors:].transpose(1, 2).flatten(0, 1)
            kv = []
            for anchor_kv, full_kv in ((sk, k), (sv, value)):
                shared = anchor_kv[:, None].expand(-1, num_queries, -1, -1, -1)
                own = full_kv[:, :, num_anchors:].transpose(1, 2)
                kv.append(torch.cat((shared, own), 3).flatten(0, 1))
            result = F.scaled_dot_product_attention(query, kv[0], kv[1])
            pieces.append(
                result.reshape(b, num_queries, attn.num_heads, n, -1).transpose(1, 2)
            )
        mixed = torch.cat(pieces, 2).transpose(1, 2).reshape(b * v, attn.num_heads, n, -1)
    mixed = mixed.transpose(1, 2).reshape(b, v, n, c)
    return project_linear("attn.proj", mixed, num_anchors)


def compute_da3_ffn(x, num_anchors, project_linear, chunk_ffn=True):
    output = []
    size = DA3_FFN_CHUNK_VIEWS if chunk_ffn else x.shape[1]
    for start in range(0, x.shape[1], size):
        views = x[:, start : start + size]
        anchors = min(max(num_anchors - start, 0), views.shape[1])
        a, gate = project_linear("mlp.w12", views, anchors).chunk(2, -1)
        output.append(project_linear("mlp.w3", F.silu(a) * gate, anchors))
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
):
    if num_anchors != x.shape[1]:
        fused_weight = None
    fused_query_weights = fused_query_weights or {}

    def project_linear(path, tokens, anchor_count):
        anchor_adapter, query_adapter = adapters[path]
        weight = fused_weight if path == "mlp.w12" else None
        return apply_role_linear(
            block.get_submodule(path),
            anchor_adapter,
            query_adapter,
            tokens,
            anchor_count,
            fused_weight=weight,
            fused_query_weight=fused_query_weights.get(path),
        )

    x = x + block.ls1(
        compute_da3_attention(
            block, layer_index, x, num_anchors, pos, global_attention, project_linear,
            anchor_kv=anchor_kv, capture=capture,
        )
    )
    hidden = block.norm2(x)
    hidden = compute_da3_ffn(hidden, num_anchors, project_linear, chunk_ffn)
    return x + block.ls2(hidden)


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


def bind_omega_projection(block, adapters, batch_size, num_views, num_anchors, role):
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
    qkv = project_linear("attn.qkv", tokens)
    attended = attn.compute_attention(qkv=qkv, rope=rope)
    return attn.proj_drop(project_linear("attn.proj", attended))


def run_omega_frame_block(block, tokens, num_anchors, rope, adapters, role):
    batch, views, length, dim = tokens.shape
    project_linear = bind_omega_projection(
        block, adapters, batch, views, num_anchors, role
    )
    tokens = tokens.reshape(batch * views, length, dim)
    tokens = tokens + block.ls1(
        compute_omega_frame_attention(
            block.attn, block.norm1(tokens), rope, project_linear
        )
    )
    tokens = tokens + block.ls2(
        compute_omega_ffn(block.mlp, block.norm2(tokens), project_linear)
    )
    return tokens.reshape(batch, views, length, dim)


def run_omega_interframe_block(block, tokens, num_anchors, adapters, role):
    project_linear = bind_omega_projection(
        block,
        adapters,
        tokens.shape[0],
        tokens.shape[1],
        num_anchors,
        role,
    )
    return run_anchor_attention_block(block, tokens, num_anchors, project_linear)

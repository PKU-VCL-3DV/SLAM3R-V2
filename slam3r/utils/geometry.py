# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# Modified from PyTorch3D, https://github.com/facebookresearch/pytorch3d


from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:
    triton = None
    tl = None
    _TRITON_AVAILABLE = False

_PIXEL_GRID_CACHE = {}
_OCCUPANCY_BUF_CACHE = {}
_BATCH_OCCUPANCY_BUF_CACHE = {}

if _TRITON_AVAILABLE:

    @triton.jit
    def _projected_overlap_mark_kernel(
        SRC_PTS,
        SRC_VALID,
        W2C,
        K,
        TGT_VALID,
        TGT_DEPTH,
        HIT_BUF,
        N_SRC,
        H,
        W,
        DEPTH_REL,
        BLOCK: tl.constexpr,
    ):
        idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        live = idx < N_SRC
        sv = tl.load(SRC_VALID + idx, mask=live, other=0) != 0
        active = live & sv

        # Load w2c (4x4 row-major) and intrinsics K (3x3 row-major) from L1 cache
        r00 = tl.load(W2C + 0)
        r01 = tl.load(W2C + 1)
        r02 = tl.load(W2C + 2)
        t0 = tl.load(W2C + 3)
        r10 = tl.load(W2C + 4)
        r11 = tl.load(W2C + 5)
        r12 = tl.load(W2C + 6)
        t1 = tl.load(W2C + 7)
        r20 = tl.load(W2C + 8)
        r21 = tl.load(W2C + 9)
        r22 = tl.load(W2C + 10)
        t2 = tl.load(W2C + 11)

        fx = tl.load(K + 0)
        cx = tl.load(K + 2)
        fy = tl.load(K + 4)
        cy = tl.load(K + 5)

        p_base = idx * 3
        px = tl.load(SRC_PTS + p_base + 0, mask=active, other=0.0)
        py = tl.load(SRC_PTS + p_base + 1, mask=active, other=0.0)
        pz = tl.load(SRC_PTS + p_base + 2, mask=active, other=0.0)

        cam_x = px * r00 + py * r01 + pz * r02 + t0
        cam_y = px * r10 + py * r11 + pz * r12 + t1
        cam_z = px * r20 + py * r21 + pz * r22 + t2

        z_safe = tl.maximum(cam_z, 1e-8)
        u = tl.extra.cuda.libdevice.rint(cam_x * fx / z_safe + cx).to(tl.int32)
        v = tl.extra.cuda.libdevice.rint(cam_y * fy / z_safe + cy).to(tl.int32)

        inside = active & (cam_z > 0.0) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        pix_id = tl.where(inside, v * W + u, 0)

        tv = tl.load(TGT_VALID + pix_id, mask=inside, other=0) != 0
        td = tl.load(TGT_DEPTH + pix_id, mask=inside, other=0.0)
        agree = inside & tv & (
            tl.abs(cam_z - td) < DEPTH_REL * tl.maximum(td, 1e-8)
        )
        tl.store(HIT_BUF + pix_id, tl.full((BLOCK,), 1, dtype=tl.uint8), mask=agree)

    @triton.jit
    def _projected_overlap_count_kernel(
        SRC_PTS,
        SRC_VALID,
        W2C,
        K,
        TGT_VALID,
        TGT_DEPTH,
        OUT_COUNT,
        N_SRC,
        H,
        W,
        DEPTH_REL,
        BLOCK: tl.constexpr,
    ):
        idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        live = idx < N_SRC
        sv = tl.load(SRC_VALID + idx, mask=live, other=0) != 0
        active = live & sv

        r00 = tl.load(W2C + 0)
        r01 = tl.load(W2C + 1)
        r02 = tl.load(W2C + 2)
        t0 = tl.load(W2C + 3)
        r10 = tl.load(W2C + 4)
        r11 = tl.load(W2C + 5)
        r12 = tl.load(W2C + 6)
        t1 = tl.load(W2C + 7)
        r20 = tl.load(W2C + 8)
        r21 = tl.load(W2C + 9)
        r22 = tl.load(W2C + 10)
        t2 = tl.load(W2C + 11)

        fx = tl.load(K + 0)
        cx = tl.load(K + 2)
        fy = tl.load(K + 4)
        cy = tl.load(K + 5)

        p_base = idx * 3
        px = tl.load(SRC_PTS + p_base + 0, mask=active, other=0.0)
        py = tl.load(SRC_PTS + p_base + 1, mask=active, other=0.0)
        pz = tl.load(SRC_PTS + p_base + 2, mask=active, other=0.0)

        cam_x = px * r00 + py * r01 + pz * r02 + t0
        cam_y = px * r10 + py * r11 + pz * r12 + t1
        cam_z = px * r20 + py * r21 + pz * r22 + t2

        z_safe = tl.maximum(cam_z, 1e-8)
        u = tl.extra.cuda.libdevice.rint(cam_x * fx / z_safe + cx).to(tl.int32)
        v = tl.extra.cuda.libdevice.rint(cam_y * fy / z_safe + cy).to(tl.int32)

        inside = active & (cam_z > 0.0) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        pix_id = tl.where(inside, v * W + u, 0)

        tv = tl.load(TGT_VALID + pix_id, mask=inside, other=0) != 0
        td = tl.load(TGT_DEPTH + pix_id, mask=inside, other=0.0)
        agree = inside & tv & (
            tl.abs(cam_z - td) < DEPTH_REL * tl.maximum(td, 1e-8)
        )
        cnt = tl.sum(agree.to(tl.int32), axis=0)
        if cnt > 0:
            tl.atomic_add(OUT_COUNT, cnt)


def _get_batch_occupancy_buffer(rows, hw, device):
    key = (hw, device)
    buf = _BATCH_OCCUPANCY_BUF_CACHE.get(key)
    if buf is None or buf.shape[0] < rows:
        cap = max(rows, 64)
        buf = torch.empty((cap, hw), dtype=torch.uint8, device=device)
        _BATCH_OCCUPANCY_BUF_CACHE[key] = buf
    return buf[:rows]


def _can_use_triton_overlap(src_meta, tgt_meta):
    return (
        _TRITON_AVAILABLE
        and src_meta["points_flat"].is_cuda
        and src_meta["points_flat"].dtype == torch.float32
        and tgt_meta["depth_flat"].dtype == torch.float32
        and tgt_meta["w2c"].dtype == torch.float32
        and tgt_meta["intrinsics"].dtype == torch.float32
        and src_meta["points_flat"].is_contiguous()
        and src_meta["valid_flat"].is_contiguous()
        and tgt_meta["valid_flat"].is_contiguous()
        and tgt_meta["depth_flat"].is_contiguous()
        and tgt_meta["w2c"].is_contiguous()
        and tgt_meta["intrinsics"].is_contiguous()
    )


def _get_pixel_grid(h, w, device, dtype):
    key = (h, w, device, dtype)
    cached = _PIXEL_GRID_CACHE.get(key)
    if cached is None:
        y, x = torch.meshgrid(
            torch.arange(h, device=device, dtype=dtype),
            torch.arange(w, device=device, dtype=dtype),
            indexing="ij",
        )
        pixels = torch.stack((x, y, torch.ones_like(x)), -1)
        cached = (x, y, pixels)
        _PIXEL_GRID_CACHE[key] = cached
    return cached


def _get_occupancy_buffer(hw, device):
    key = (hw, device)
    buf = _OCCUPANCY_BUF_CACHE.get(key)
    if buf is None:
        buf = torch.empty(hw + 1, dtype=torch.bool, device=device)
        _OCCUPANCY_BUF_CACHE[key] = buf
    return buf


def _compute_aabb_corners_zero_sync(points_flat, valid_flat):
    mask = ~valid_flat[:, None]
    mins = points_flat.masked_fill(mask, float("inf")).amin(dim=0)
    maxs = points_flat.masked_fill(mask, float("-inf")).amax(dim=0)
    xs = torch.stack((mins[0], maxs[0]))
    ys = torch.stack((mins[1], maxs[1]))
    zs = torch.stack((mins[2], maxs[2]))
    gx, gy, gz = torch.meshgrid(xs, ys, zs, indexing="ij")
    return torch.stack((gx.reshape(-1), gy.reshape(-1), gz.reshape(-1)), dim=-1)


def compute_overlap_meta(frame_gpu, points_world_gpu):
    """Precompute reusable GPU geometry metadata for fast lossless overlap queries."""
    valid_flat = frame_gpu["valid_mask"].reshape(-1).contiguous()
    depth_flat = frame_gpu["depth"].reshape(-1).contiguous()
    points_flat = points_world_gpu.reshape(-1, 3).contiguous()
    w2c = torch.linalg.inv(frame_gpu["c2w"]).contiguous()
    intrinsics = frame_gpu["intrinsics"].contiguous()
    # Combine valid_count + max_depth into a single 2-element GPU->CPU read (no nonzero sync).
    stats = torch.stack(
        (
            valid_flat.sum().to(torch.float32),
            depth_flat.masked_fill(~valid_flat, 0.0).amax().to(torch.float32),
        )
    )
    aabb_raw = _compute_aabb_corners_zero_sync(points_flat, valid_flat)
    valid_count_f, max_depth = stats.cpu().tolist()
    valid_count = int(valid_count_f)
    if valid_count:
        aabb_corners = aabb_raw
    else:
        aabb_corners = None
        max_depth = 0.0
    h, w = frame_gpu["depth"].shape
    return dict(
        w2c=w2c,
        intrinsics=intrinsics,
        valid_flat=valid_flat,
        depth_flat=depth_flat,
        points_flat=points_flat,
        valid_count=valid_count,
        aabb_corners=aabb_corners,
        max_depth=float(max_depth),
        hw=(h, w),
    )


def _get_overlap_meta(obj, device):
    meta = getattr(obj, "_overlap_meta", None)
    if meta is not None and meta["w2c"].device == device:
        return meta
    frame_gpu = {
        key: obj.frame_gpu[key].to(device)
        for key in ("valid_mask", "c2w", "intrinsics", "depth")
    }
    pts_gpu = obj.points_world_gpu.to(device)
    meta = compute_overlap_meta(frame_gpu, pts_gpu)
    try:
        obj._overlap_meta = meta
    except Exception:
        pass
    return meta


def depth_to_world(depth, intrinsics, c2w):
    h, w = depth.shape[-2:]
    _, _, pixels = _get_pixel_grid(h, w, depth.device, depth.dtype)
    rays = torch.einsum("bvij,hwj->bvhwi", torch.linalg.inv(intrinsics), pixels)
    return (
        torch.einsum("bvij,bvhwj->bvhwi", c2w[..., :3, :3], rays * depth[..., None])
        + c2w[..., :3, 3][:, :, None, None]
    )


def world_points(frame):
    return depth_to_world(
        frame["depth"][None, None],
        frame["intrinsics"][None, None],
        frame["c2w"][None, None],
    )[0, 0]


def transform_frames(frames, transform, scale):
    """Scale depth and translation, then apply a rigid transform without modifying inputs."""
    result = []
    for frame in frames:
        pose = frame["c2w"].clone()
        pose[:3, 3] *= scale
        result.append(dict(frame, c2w=transform @ pose, depth=frame["depth"] * scale))
    return result


def geometry_scale(frames):
    """Return the mean distance of valid points from the coordinate origin."""
    total, count = (0.0, 0)
    for frame in frames:
        distances = world_points(frame).norm(dim=-1)[frame["valid_mask"]]
        total += distances.sum().item()
        count += distances.numel()
    scale = total / count if count else 0.0
    if not np.isfinite(scale) or scale <= 1e-08:
        raise ValueError("No valid geometry is available for normalization")
    return scale


def mat_to_quat(matrix: torch.Tensor) -> torch.Tensor:
    """
    Convert rotations given as rotation matrices to quaternions.

    Args:
        matrix: Rotation matrices as tensor of shape (..., 3, 3).

    Returns:
        quaternions with real part last, as tensor of shape (..., 4).
        Quaternion Order: XYZW or say ijkr, scalar-last
    """
    if matrix.size(-1) != 3 or matrix.size(-2) != 3:
        raise ValueError(f"Invalid rotation matrix shape {matrix.shape}.")
    batch_dim = matrix.shape[:-2]
    m00, m01, m02, m10, m11, m12, m20, m21, m22 = torch.unbind(
        matrix.reshape(batch_dim + (9,)), dim=-1
    )
    q_abs = _sqrt_positive_part(
        torch.stack(
            [
                1.0 + m00 + m11 + m22,
                1.0 + m00 - m11 - m22,
                1.0 - m00 + m11 - m22,
                1.0 - m00 - m11 + m22,
            ],
            dim=-1,
        )
    )
    quat_by_rijk = torch.stack(
        [
            torch.stack([q_abs[..., 0] ** 2, m21 - m12, m02 - m20, m10 - m01], dim=-1),
            torch.stack([m21 - m12, q_abs[..., 1] ** 2, m10 + m01, m02 + m20], dim=-1),
            torch.stack([m02 - m20, m10 + m01, q_abs[..., 2] ** 2, m12 + m21], dim=-1),
            torch.stack([m10 - m01, m20 + m02, m21 + m12, q_abs[..., 3] ** 2], dim=-1),
        ],
        dim=-2,
    )
    flr = torch.tensor(0.1).to(dtype=q_abs.dtype, device=q_abs.device)
    quat_candidates = quat_by_rijk / (2.0 * q_abs[..., None].max(flr))
    out = quat_candidates[
        F.one_hot(q_abs.argmax(dim=-1), num_classes=4) > 0.5, :
    ].reshape(batch_dim + (4,))
    out = out[..., [1, 2, 3, 0]]
    out = standardize_quaternion(out)
    return out


def _sqrt_positive_part(x: torch.Tensor) -> torch.Tensor:
    """
    Returns torch.sqrt(torch.max(0, x))
    but with a zero subgradient where x is 0.
    """
    ret = torch.zeros_like(x)
    positive_mask = x > 0
    if torch.is_grad_enabled():
        ret[positive_mask] = torch.sqrt(x[positive_mask])
    else:
        ret = torch.where(positive_mask, torch.sqrt(x), ret)
    return ret


def standardize_quaternion(quaternions: torch.Tensor) -> torch.Tensor:
    """
    Convert a unit quaternion to a standard form: one in which the real
    part is non negative.

    Args:
        quaternions: Quaternions with real part last,
            as tensor of shape (..., 4).

    Returns:
        Standardized quaternions as tensor of shape (..., 4).
    """
    return torch.where(quaternions[..., 3:4] < 0, -quaternions, quaternions)


@dataclass
class OverlapFrame:
    frame: dict
    frame_gpu: dict
    points_world_gpu: torch.Tensor
    _overlap_meta: dict | None = None


def camera_point_scale(frame):
    """Single-scene teacher scale, using this frame's own camera coordinates."""
    depth = frame["depth"]
    valid = frame["valid_mask"]
    if not valid.any():
        return 1.0
    height, width = depth.shape
    x, y, _ = _get_pixel_grid(height, width, depth.device, depth.dtype)
    k = frame["intrinsics"]
    ray_length = torch.sqrt(
        ((x - k[0, 2]) / k[0, 0]) ** 2 + ((y - k[1, 2]) / k[1, 1]) ** 2 + 1.0
    )
    return float((depth * ray_length)[valid].mean())


def batch_start_motion_ratio(frame, previous):
    distance = torch.linalg.norm(frame["c2w"][:3, 3] - previous["c2w"][:3, 3])
    return float(distance) / camera_point_scale(previous)


def _frustum_cull_batch(corners_batch, tgt_meta, depth_relative):
    """Return bool tensor [K]: True if source AABB may project onto valid pixels of target."""
    w2c = tgt_meta["w2c"]
    k = tgt_meta["intrinsics"]
    h, w = tgt_meta["hw"]
    cam = torch.matmul(corners_batch, w2c[:3, :3].T) + w2c[:3, 3]
    cx, cy, cz = cam[..., 0], cam[..., 1], cam[..., 2]
    fx, fy, u0, v0 = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
    z_max = (1.0 + depth_relative) * tgt_meta["max_depth"] + 1e-3

    out_behind = (cz <= 0.0).all(dim=1)
    out_far = (cz >= z_max).all(dim=1)
    out_left = (cx * fx + (u0 + 0.501) * cz < 0.0).all(dim=1)
    out_right = (cx * fx + (u0 - (w - 0.499)) * cz > 0.0).all(dim=1)
    out_top = (cy * fy + (v0 + 0.501) * cz < 0.0).all(dim=1)
    out_bottom = (cy * fy + (v0 - (h - 0.499)) * cz > 0.0).all(dim=1)
    return ~(out_behind | out_far | out_left | out_right | out_top | out_bottom)


def _frustum_cull_multi_target(src_corners, tgt_metas, depth_relative):
    """Return bool tensor [K]: True if single source AABB may project onto each target in tgt_metas."""
    w2cs = torch.stack([m["w2c"] for m in tgt_metas], dim=0)  # [K, 4, 4]
    ks = torch.stack([m["intrinsics"] for m in tgt_metas], dim=0)  # [K, 3, 3]
    device = w2cs.device
    dtype = w2cs.dtype
    hs = torch.tensor([m["hw"][0] for m in tgt_metas], device=device, dtype=dtype)[:, None]
    ws = torch.tensor([m["hw"][1] for m in tgt_metas], device=device, dtype=dtype)[:, None]
    z_max = (
        (1.0 + depth_relative)
        * torch.tensor([m["max_depth"] for m in tgt_metas], device=device, dtype=dtype)[:, None]
        + 1e-3
    )
    cam = torch.matmul(src_corners[None], w2cs[:, :3, :3].transpose(1, 2)) + w2cs[:, :3, 3][:, None, :]
    cx, cy, cz = cam[..., 0], cam[..., 1], cam[..., 2]
    fx = ks[:, 0, 0:1]
    fy = ks[:, 1, 1:2]
    u0 = ks[:, 0, 2:3]
    v0 = ks[:, 1, 2:3]
    out_behind = (cz <= 0.0).all(dim=1)
    out_far = (cz >= z_max).all(dim=1)
    out_left = (cx * fx + (u0 + 0.501) * cz < 0.0).all(dim=1)
    out_right = (cx * fx + (u0 - (ws - 0.499)) * cz > 0.0).all(dim=1)
    out_top = (cy * fy + (v0 + 0.501) * cz < 0.0).all(dim=1)
    out_bottom = (cy * fy + (v0 - (hs - 0.499)) * cz > 0.0).all(dim=1)
    return ~(out_behind | out_far | out_left | out_right | out_top | out_bottom)


def _frustum_cull_single(src_meta, tgt_meta, depth_relative):
    if src_meta["aabb_corners"] is None or tgt_meta["valid_count"] == 0:
        return False
    return bool(
        _frustum_cull_batch(
            src_meta["aabb_corners"][None], tgt_meta, depth_relative
        )[0].item()
    )


def _projected_overlap_count_tensor(
    src_meta, tgt_meta, device, depth_relative, *, unique=True
):
    """Zero-sync GPU count of projected agreeing matches (unique target pixels or total matches)."""
    if src_meta["valid_count"] == 0 or tgt_meta["valid_count"] == 0:
        return torch.zeros((), dtype=torch.long, device=device)
    h, w = tgt_meta["hw"]
    hw = h * w
    if _can_use_triton_overlap(src_meta, tgt_meta):
        n_src = src_meta["points_flat"].shape[0]
        grid = (triton.cdiv(n_src, 512),)
        if unique:
            hit_buf = _get_batch_occupancy_buffer(1, hw, device)[0]
            hit_buf.zero_()
            _projected_overlap_mark_kernel[grid](
                src_meta["points_flat"],
                src_meta["valid_flat"],
                tgt_meta["w2c"],
                tgt_meta["intrinsics"],
                tgt_meta["valid_flat"],
                tgt_meta["depth_flat"],
                hit_buf,
                n_src,
                h,
                w,
                float(depth_relative),
                BLOCK=512,
                num_warps=4,
            )
            return hit_buf.sum(dtype=torch.long)
        cnt_buf = torch.zeros(1, dtype=torch.int32, device=device)
        _projected_overlap_count_kernel[grid](
            src_meta["points_flat"],
            src_meta["valid_flat"],
            tgt_meta["w2c"],
            tgt_meta["intrinsics"],
            tgt_meta["valid_flat"],
            tgt_meta["depth_flat"],
            cnt_buf,
            n_src,
            h,
            w,
            float(depth_relative),
            BLOCK=512,
            num_warps=4,
        )
        return cnt_buf[0].to(torch.long)
    w2c = tgt_meta["w2c"]
    k = tgt_meta["intrinsics"]
    camera = src_meta["points_flat"] @ w2c[:3, :3].T + w2c[:3, 3]
    z = camera[:, 2]
    z_safe = z.clamp_min(1e-08)
    x = torch.round(camera[:, 0] * k[0, 0] / z_safe + k[0, 2]).long()
    y = torch.round(camera[:, 1] * k[1, 1] / z_safe + k[1, 2]).long()
    inside = (
        src_meta["valid_flat"]
        & (z > 0)
        & (x >= 0)
        & (x < w)
        & (y >= 0)
        & (y < h)
    )
    safe_ids = torch.where(inside, y * w + x, 0)
    target_valid = tgt_meta["valid_flat"][safe_ids]
    target_depth = tgt_meta["depth_flat"][safe_ids]
    agree = inside & target_valid & (
        (z - target_depth).abs() < depth_relative * target_depth.clamp_min(1e-08)
    )
    if not unique:
        return agree.sum()
    hit_buf = _get_occupancy_buffer(hw, device)
    hit_buf.zero_()
    hit_ids = torch.where(agree, safe_ids, hw)
    hit_buf.index_fill_(0, hit_ids, True)
    return hit_buf[:hw].sum()


def _projected_matches(source, target, device, depth_relative):
    """Target pixel IDs supported by source geometry and target depth."""
    src_meta = _get_overlap_meta(source, device)
    tgt_meta = _get_overlap_meta(target, device)
    if src_meta["valid_count"] == 0 or tgt_meta["valid_count"] == 0:
        return torch.empty(0, dtype=torch.long, device=device)
    h, w = tgt_meta["hw"]
    w2c = tgt_meta["w2c"]
    k = tgt_meta["intrinsics"]
    camera = src_meta["points_flat"] @ w2c[:3, :3].T + w2c[:3, 3]
    z = camera[:, 2]
    z_safe = z.clamp_min(1e-08)
    x = torch.round(camera[:, 0] * k[0, 0] / z_safe + k[0, 2]).long()
    y = torch.round(camera[:, 1] * k[1, 1] / z_safe + k[1, 2]).long()
    inside = (
        src_meta["valid_flat"]
        & (z > 0)
        & (x >= 0)
        & (x < w)
        & (y >= 0)
        & (y < h)
    )
    safe_ids = torch.where(inside, y * w + x, 0)
    target_valid = tgt_meta["valid_flat"][safe_ids]
    target_depth = tgt_meta["depth_flat"][safe_ids]
    agree = inside & target_valid & (
        (z - target_depth).abs() < depth_relative * target_depth.clamp_min(1e-08)
    )
    return safe_ids[agree]


def _projected_overlap(source, target, device, depth_relative):
    src_meta = _get_overlap_meta(source, device)
    tgt_meta = _get_overlap_meta(target, device)
    if not _frustum_cull_single(src_meta, tgt_meta, depth_relative):
        return 0
    return int(
        _projected_overlap_count_tensor(
            src_meta, tgt_meta, device, depth_relative, unique=True
        ).item()
    )


def overlap_reference(frame, device):
    device = torch.device(device)
    frame_gpu = {
        key: frame[key].to(device)
        for key in ("valid_mask", "c2w", "intrinsics", "depth")
    }
    pts_gpu = world_points(frame_gpu)
    meta = compute_overlap_meta(frame_gpu, pts_gpu)
    return OverlapFrame(frame, frame_gpu, pts_gpu, meta)


def query_overlap(keyframe_frame, reference, device, depth_relative):
    """Bidirectional overlap measured by unique target pixel coverage."""
    device = torch.device(device)
    kf_meta = _get_overlap_meta(keyframe_frame, device)
    ref_meta = _get_overlap_meta(reference, device)

    def coverage(src_meta, tgt_meta):
        denom = tgt_meta["valid_count"]
        if not denom or not _frustum_cull_single(src_meta, tgt_meta, depth_relative):
            return dict(overlap=0.0, matches=0, denominator=denom)
        matches = int(
            _projected_overlap_count_tensor(
                src_meta, tgt_meta, device, depth_relative, unique=True
            ).item()
        )
        return dict(overlap=matches / denom, matches=matches, denominator=denom)

    forward = coverage(kf_meta, ref_meta)
    reverse = coverage(ref_meta, kf_meta)
    limiting = forward if forward["overlap"] <= reverse["overlap"] else reverse
    return dict(limiting, directional=[forward["overlap"], reverse["overlap"]])


def batch_direct_overlap(keyframes, reference, device, depth_relative, minimum):
    """Lossless batched overlap screening with AABB frustum culling and reverse short-circuit."""
    device = torch.device(device)
    ref_meta = _get_overlap_meta(reference, device)
    ref_denom = ref_meta["valid_count"]
    if not keyframes or not ref_denom:
        return [], {}

    ids = list(keyframes)
    kf_metas = {index: _get_overlap_meta(keyframes[index], device) for index in ids}
    nonempty_ids = [
        index for index in ids if kf_metas[index]["aabb_corners"] is not None
    ]
    if not nonempty_ids:
        return [], {index: 0.0 for index in ids}

    corners = torch.stack([kf_metas[index]["aabb_corners"] for index in nonempty_ids], 0)
    survive_mask = _frustum_cull_batch(corners, ref_meta, depth_relative).cpu().tolist()
    fwd_candidates = [
        index for index, keep in zip(nonempty_ids, survive_mask) if keep
    ]
    overlaps = {}
    for index in ids:
        if kf_metas[index]["aabb_corners"] is None:
            overlaps[index] = 0.0
    for index, keep in zip(nonempty_ids, survive_mask):
        if not keep:
            overlaps[index] = 0.0
    if not fwd_candidates:
        return [], overlaps

    ref_h, ref_w = ref_meta["hw"]
    ref_hw = ref_h * ref_w
    use_triton_fwd = all(
        _can_use_triton_overlap(kf_metas[index], ref_meta) for index in fwd_candidates
    )
    if use_triton_fwd:
        fwd_buf = _get_batch_occupancy_buffer(len(fwd_candidates), ref_hw, device)
        fwd_buf.zero_()
        for row, index in enumerate(fwd_candidates):
            src_meta = kf_metas[index]
            n_src = src_meta["points_flat"].shape[0]
            _projected_overlap_mark_kernel[(triton.cdiv(n_src, 512),)](
                src_meta["points_flat"],
                src_meta["valid_flat"],
                ref_meta["w2c"],
                ref_meta["intrinsics"],
                ref_meta["valid_flat"],
                ref_meta["depth_flat"],
                fwd_buf[row],
                n_src,
                ref_h,
                ref_w,
                float(depth_relative),
                BLOCK=512,
                num_warps=4,
            )
        fwd_counts = fwd_buf.sum(dim=1, dtype=torch.long).cpu().tolist()
    else:
        fwd_tensors = [
            _projected_overlap_count_tensor(
                kf_metas[index], ref_meta, device, depth_relative, unique=True
            )
            for index in fwd_candidates
        ]
        fwd_counts = torch.stack(fwd_tensors).cpu().tolist()

    rev_candidates = []
    fwd_ratios = {}
    for index, count in zip(fwd_candidates, fwd_counts):
        ratio = count / ref_denom
        fwd_ratios[index] = ratio
        if ratio >= minimum:
            rev_candidates.append(index)
        elif count == 0:
            overlaps[index] = 0.0

    if not rev_candidates:
        return [], overlaps

    # Batched reverse frustum culling (1 GPU call instead of per-candidate .item() syncs).
    rev_nonempty = [
        index for index in rev_candidates if kf_metas[index]["valid_count"]
    ]
    for index in rev_candidates:
        if not kf_metas[index]["valid_count"]:
            overlaps[index] = 0.0
    rev_active = []
    if rev_nonempty and ref_meta["aabb_corners"] is not None:
        rev_survive = (
            _frustum_cull_multi_target(
                ref_meta["aabb_corners"],
                [kf_metas[index] for index in rev_nonempty],
                depth_relative,
            )
            .cpu()
            .tolist()
        )
        for index, keep in zip(rev_nonempty, rev_survive):
            if keep:
                rev_active.append(index)
            else:
                overlaps[index] = 0.0
    else:
        for index in rev_nonempty:
            overlaps[index] = 0.0

    eligible = []
    if rev_active:
        same_hw = all(kf_metas[index]["hw"] == (ref_h, ref_w) for index in rev_active)
        use_triton_rev = same_hw and all(
            _can_use_triton_overlap(ref_meta, kf_metas[index]) for index in rev_active
        )
        if use_triton_rev:
            rev_buf = _get_batch_occupancy_buffer(len(rev_active), ref_hw, device)
            rev_buf.zero_()
            n_ref = ref_meta["points_flat"].shape[0]
            grid_ref = (triton.cdiv(n_ref, 512),)
            for row, index in enumerate(rev_active):
                tgt_meta = kf_metas[index]
                _projected_overlap_mark_kernel[grid_ref](
                    ref_meta["points_flat"],
                    ref_meta["valid_flat"],
                    tgt_meta["w2c"],
                    tgt_meta["intrinsics"],
                    tgt_meta["valid_flat"],
                    tgt_meta["depth_flat"],
                    rev_buf[row],
                    n_ref,
                    ref_h,
                    ref_w,
                    float(depth_relative),
                    BLOCK=512,
                    num_warps=4,
                )
            rev_counts = rev_buf.sum(dim=1, dtype=torch.long).cpu().tolist()
        else:
            rev_tensors = [
                _projected_overlap_count_tensor(
                    ref_meta, kf_metas[index], device, depth_relative, unique=True
                )
                for index in rev_active
            ]
            rev_counts = torch.stack(rev_tensors).cpu().tolist()
        for index, count in zip(rev_active, rev_counts):
            rev_ratio = count / kf_metas[index]["valid_count"]
            val = min(fwd_ratios[index], rev_ratio)
            overlaps[index] = val
            if val >= minimum:
                eligible.append(index)

    eligible_set = set(eligible)
    ordered_eligible = [index for index in ids if index in eligible_set]
    return ordered_eligible, overlaps


def loop_pair_overlap(reference, query, device, depth_relative):
    """Require each view to explain a fraction of its own valid pixels."""
    device = torch.device(device)
    ref_meta = _get_overlap_meta(reference, device)
    qry_meta = _get_overlap_meta(query, device)
    reference_valid = ref_meta["valid_count"]
    query_valid = qry_meta["valid_count"]
    if not reference_valid or not query_valid:
        return dict(
            overlap=0.0,
            directional=[0.0, 0.0],
            matches=[0, 0],
            valid_pixels=[reference_valid, query_valid],
        )
    fwd_t = (
        _projected_overlap_count_tensor(
            ref_meta, qry_meta, device, depth_relative, unique=False
        )
        if _frustum_cull_single(ref_meta, qry_meta, depth_relative)
        else torch.zeros((), dtype=torch.long, device=device)
    )
    bwd_t = (
        _projected_overlap_count_tensor(
            qry_meta, ref_meta, device, depth_relative, unique=False
        )
        if _frustum_cull_single(qry_meta, ref_meta, depth_relative)
        else torch.zeros((), dtype=torch.long, device=device)
    )
    forward, backward = torch.stack((fwd_t, bwd_t)).cpu().tolist()
    directional = [forward / reference_valid, backward / query_valid]
    return dict(
        overlap=min(directional),
        directional=directional,
        matches=[forward, backward],
        valid_pixels=[reference_valid, query_valid],
    )


def loop_pose_residual(reference, pair_frame, map_frame):
    """Compare old-mem-to-query poses from pair L2W and the current map."""
    old_pose = reference.frame["c2w"].double()
    pair_relative = torch.linalg.solve(old_pose, pair_frame["c2w"].double())
    map_relative = torch.linalg.solve(old_pose, map_frame["c2w"].double())
    delta = torch.linalg.solve(pair_relative, map_relative)
    translation = float(torch.linalg.norm(delta[:3, 3]))
    cosine = np.clip((float(torch.trace(delta[:3, :3])) - 1.0) * 0.5, -1.0, 1.0)
    return dict(
        translation_map_units=translation,
        translation_in_current_frame_scales=translation / camera_point_scale(map_frame),
        rotation_deg=float(np.degrees(np.arccos(cosine))),
    )

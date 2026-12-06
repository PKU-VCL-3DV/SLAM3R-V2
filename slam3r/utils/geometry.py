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


def depth_to_world(depth, intrinsics, c2w):
    h, w = depth.shape[-2:]
    y, x = torch.meshgrid(
        torch.arange(h, device=depth.device, dtype=depth.dtype),
        torch.arange(w, device=depth.device, dtype=depth.dtype),
        indexing="ij",
    )
    pixels = torch.stack((x, y, torch.ones_like(x)), -1)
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


def camera_point_scale(frame):
    """Single-scene teacher scale, using this frame's own camera coordinates."""
    depth = frame["depth"]
    valid = frame["valid_mask"]
    if not valid.any():
        return 1.0
    height, width = depth.shape
    y, x = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    k = frame["intrinsics"]
    ray_length = torch.sqrt(
        ((x - k[0, 2]) / k[0, 0]) ** 2 + ((y - k[1, 2]) / k[1, 1]) ** 2 + 1.0
    )
    return float((depth * ray_length)[valid].mean())


def batch_start_motion_ratio(frame, previous):
    distance = torch.linalg.norm(frame["c2w"][:3, 3] - previous["c2w"][:3, 3])
    return float(distance) / camera_point_scale(previous)


def _projected_matches(source, target, device, depth_relative):
    """Target pixel IDs supported by source geometry and target depth."""
    valid = source.frame_gpu["valid_mask"]
    points = source.points_world_gpu[valid].to(device)
    if not len(points):
        return torch.empty(0, dtype=torch.long, device=device)
    w2c = torch.linalg.inv(target.frame_gpu["c2w"].to(device))
    camera = points @ w2c[:3, :3].T + w2c[:3, 3]
    z = camera[:, 2]
    k = target.frame_gpu["intrinsics"].to(device)
    x = torch.round(camera[:, 0] * k[0, 0] / z.clamp_min(1e-08) + k[0, 2]).long()
    y = torch.round(camera[:, 1] * k[1, 1] / z.clamp_min(1e-08) + k[1, 2]).long()
    height, width = target.frame["depth"].shape
    inside = (z > 0) & (x >= 0) & (x < width) & (y >= 0) & (y < height)
    ids = (y[inside] * width + x[inside]).long()
    if not len(ids):
        return ids
    predicted_z = z[inside]
    target_valid = target.frame_gpu["valid_mask"].to(device).flatten()[ids]
    target_depth = target.frame_gpu["depth"].to(device).flatten()[ids]
    agree = target_valid & (
        (predicted_z - target_depth).abs()
        < depth_relative * target_depth.clamp_min(1e-08)
    )
    return ids[agree]


def _projected_overlap(source, target, device, depth_relative):
    return int(
        torch.unique(_projected_matches(source, target, device, depth_relative)).numel()
    )


def overlap_reference(frame, device):
    return OverlapFrame(
        frame,
        {
            key: frame[key].to(device)
            for key in ("valid_mask", "c2w", "intrinsics", "depth")
        },
        world_points(frame).to(device),
    )


def query_overlap(keyframe_frame, reference, device, depth_relative):
    """Bidirectional overlap measured by unique target pixel coverage."""

    def coverage(source, target):
        matches = _projected_overlap(source, target, device, depth_relative)
        denominator = int(target.frame["valid_mask"].sum())
        return dict(
            overlap=matches / denominator if denominator else 0.0,
            matches=matches,
            denominator=denominator,
        )

    forward = coverage(keyframe_frame, reference)
    reverse = coverage(reference, keyframe_frame)
    limiting = forward if forward["overlap"] <= reverse["overlap"] else reverse
    return dict(limiting, directional=[forward["overlap"], reverse["overlap"]])


def loop_pair_overlap(reference, query, device, depth_relative):
    """Require each view to explain a fraction of its own valid pixels."""
    reference_valid = int(reference.frame["valid_mask"].sum())
    query_valid = int(query.frame["valid_mask"].sum())
    if not reference_valid or not query_valid:
        return dict(
            overlap=0.0,
            directional=[0.0, 0.0],
            matches=[0, 0],
            valid_pixels=[reference_valid, query_valid],
        )
    forward = len(_projected_matches(reference, query, device, depth_relative))
    backward = len(_projected_matches(query, reference, device, depth_relative))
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

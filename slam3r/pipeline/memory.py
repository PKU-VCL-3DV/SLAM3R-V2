import random
from dataclasses import dataclass

import numpy as np
import torch

from slam3r.utils.frames import empty_conditions
from slam3r.utils.geometry import (
    camera_point_scale,
    geometry_scale,
    mat_to_quat,
    query_overlap,
    transform_frames,
    world_points,
)

MIN_ANCHOR_VALID_RATIO = 0.25


class RetrievalBuffer:
    """Reservoir-sampled keyframe IDs; geometry and feature caches stay in the map."""

    def __init__(self, size, seed=0):
        if type(size) is not int or (size != -1 and size < 1):
            raise ValueError("buffer_size must be -1 or a positive integer")
        self.size = size
        self.seen = 0
        self.evictions = 0
        self.rejections = 0
        self._slots = []
        self._members = set()
        self._rng = random.Random(seed)

    def add(self, frame_id):
        self.seen += 1
        if self.size == -1 or len(self._slots) < self.size:
            self._slots.append(frame_id)
            self._members.add(frame_id)
            return None
        slot = self._rng.randrange(self.seen)
        if slot >= self.size:
            self.rejections += 1
            return None
        evicted = self._slots[slot]
        self._slots[slot] = frame_id
        self._members.remove(evicted)
        self._members.add(frame_id)
        self.evictions += 1
        return evicted

    @property
    def ids(self):
        return tuple(sorted(self._members))

    def entries(self, keyframes):
        return {index: keyframes[index] for index in self.ids}

    def contains_all(self, frame_ids):
        return self._members.issuperset(frame_ids)

    def __contains__(self, frame_id):
        return frame_id in self._members

    def __len__(self):
        return len(self._members)


@dataclass
class Keyframe:
    frame_id: int
    image: torch.Tensor
    token: torch.Tensor
    frame: dict
    scale: float
    points_world: torch.Tensor
    image_gpu: torch.Tensor
    token_gpu: torch.Tensor
    frame_gpu: dict
    points_world_gpu: torch.Tensor


def make_keyframe(frame_id, image, token, frame, device):
    points_world = world_points(frame)
    token_gpu = token.to(device)
    return Keyframe(
        frame_id,
        image,
        token,
        frame,
        camera_point_scale(frame),
        points_world,
        image.to(device),
        token_gpu,
        {key: value.to(device) for key, value in frame.items()},
        points_world.to(device),
    )


def salad_anchor_similarity_ratio(first_scores, current_scores, frame_ids):
    """Compare the fixed anchors against their first registered query, without framewise drift."""
    first = np.mean([first_scores[i] for i in frame_ids])
    current = np.mean([current_scores[i]["salad_similarity"] for i in frame_ids])
    return float(current / first)


def anchor_masks(frames, threshold):
    masks = []
    for frame in frames:
        valid = frame["valid_mask"]
        confidence = frame["depth_conf"]
        mask = valid & (confidence >= threshold)
        required = int(np.ceil(MIN_ANCHOR_VALID_RATIO * int(valid.sum())))
        if required and int(mask.sum()) < required:
            cutoff = torch.topk(confidence[valid], required).values[-1]
            mask = valid & (confidence >= cutoff)
        masks.append(mask)
    return masks


def build_anchor_views(entries, threshold, *, reference_index=0):
    """Return anchor inputs and inverse local gauge for a fixed or dynamic window."""
    frames = [entry.frame for entry in entries]
    masks = anchor_masks(frames, threshold)
    reference = frames[reference_index]["c2w"]
    local = transform_frames(
        [dict(frame, valid_mask=mask) for frame, mask in zip(frames, masks)],
        torch.linalg.inv(reference),
        1.0,
    )
    local[reference_index]["c2w"] = torch.eye(4)
    scale = geometry_scale(local)
    local = transform_frames(local, torch.eye(4), 1.0 / scale)
    views = empty_conditions([entry.image for entry in entries])
    for entry, frame, view in zip(entries, local, views):
        camera = view["camera_condition"]
        w2c = torch.linalg.inv(frame["c2w"])
        camera[0, :3] = w2c[:3, 3]
        camera[0, 3:7] = mat_to_quat(w2c[:3, :3])
        anchor_focal = frame["intrinsics"][[0, 1], [0, 1]]
        camera[0, 7:9] = anchor_focal / entry.image.shape[-1]
        camera[:, 9:] = 1.0
        view["depth_condition"] = torch.where(frame["valid_mask"], frame["depth"], 0)[
            None
        ]
        view["depth_condition_valid"] = frame["valid_mask"][None]
        view["img_tokens"] = entry.token[None]
    return (views, reference, scale)


def upload_anchor_views(views, entries, device):
    """Keep anchor inputs on GPU; reuse the resident image and DINO token."""
    uploaded = []
    for view, entry in zip(views, entries):
        item = {
            key: value.to(device)
            for key, value in view.items()
            if key not in ("img", "img_tokens")
        }
        item["img"] = entry.image_gpu[None]
        item["img_tokens"] = entry.token_gpu[None]
        uploaded.append(item)
    return uploaded


def direct_overlap_candidates(keyframes, reference, device, depth_relative, minimum):
    overlaps = {
        index: query_overlap(item, reference, device, depth_relative)
        for index, item in keyframes.items()
    }
    eligible = [index for index in keyframes if overlaps[index]["overlap"] >= minimum]
    return eligible


def select_direct_anchor(scores, eligible, num_anchors, frame_id, all_keyframe_ids):
    ranked = sorted(eligible, key=lambda index: (scores[index]["rank_error"], index))
    selected = ranked[:num_anchors]
    selected_from_overlap = list(selected)
    supplements = sorted(
        (index for index in all_keyframe_ids if index not in selected),
        key=lambda index: (abs(frame_id - index), index),
    )[: num_anchors - len(selected)]
    return (sorted(selected + supplements), selected_from_overlap)


def add_keyframe(keyframes, frame_id, image, token, frame, device):
    keyframes[frame_id] = make_keyframe(frame_id, image, token, frame, device)


def update_keyframe_geometry(keyframes, frames, frame_id, frame, device):
    item = keyframes[frame_id]
    previous = item.frame
    item.frame = frame
    item.scale = camera_point_scale(frame)
    item.points_world = world_points(frame)
    item.frame_gpu = {key: value.to(device) for key, value in frame.items()}
    item.points_world_gpu = item.points_world.to(device)
    frames[frame_id] = frame
    old_focal = previous["intrinsics"][[0, 1], [0, 1]].double()
    new_focal = frame["intrinsics"][[0, 1], [0, 1]].double()
    return new_focal - old_focal


def frame_pose_motion(reference_frame, reference_scale, frame):
    previous = reference_frame["c2w"]
    current = frame["c2w"]
    translation = (
        float(torch.linalg.norm(current[:3, 3] - previous[:3, 3])) / reference_scale
    )
    relative_rotation = previous[:3, :3].T @ current[:3, :3]
    cosine = np.clip((float(torch.trace(relative_rotation)) - 1.0) * 0.5, -1.0, 1.0)
    rotation_deg = float(np.degrees(np.arccos(cosine)))
    return (translation, rotation_deg)


def keyframe_pose_motion(reference, frame):
    return frame_pose_motion(reference.frame, reference.scale, frame)


def batch_pose_keyframe_decisions(
    reference, batch_frames, translation_threshold, rotation_threshold
):
    """Evaluate frames chronologically against the last admitted keyframe."""
    reference_frame, reference_scale = (reference.frame, reference.scale)
    decisions = []
    for frame in batch_frames:
        motion_rel, motion_rot = frame_pose_motion(
            reference_frame, reference_scale, frame
        )
        add = motion_rel >= translation_threshold or motion_rot >= rotation_threshold
        decisions.append(add)
        if add:
            reference_frame = frame
            reference_scale = camera_point_scale(frame)
    return decisions

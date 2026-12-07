import time

import torch
from torch import nn

from slam3r.models import inference_dtype
from slam3r.pipeline.memory import (
    build_anchor_views,
    update_keyframe_geometry,
    upload_anchor_views,
)
from slam3r.utils.frames import (
    encode_tokens_batch,
    encode_tokens_batch_uint8,
    prediction_frames,
    register_batch_cached,
    register_loop_candidates_batch,
    register_one,
)
from slam3r.utils.geometry import (
    loop_pair_overlap,
    loop_pose_residual,
    overlap_reference,
    transform_frames,
)
from slam3r.utils.image import image_from_cache


def loop_candidate_ids(keyframes, retrieval_ids, minimum_gap):
    historical = sorted(keyframes)[:-minimum_gap]
    members = set(retrieval_ids)
    return [index for index in historical if index in members]


def detect_loop(
    model,
    keyframes,
    retrieval_ids,
    frame_id,
    image,
    token,
    scores,
    args,
    device,
    *,
    score_fn,
):
    """Detect and verify one historical keyframe candidate without changing the map."""
    started = time.perf_counter()
    eligible = loop_candidate_ids(keyframes, retrieval_ids, args.loop_min_keyframe_gap)
    if not eligible:
        return (None, 0.0, 0.0)
    missing = {i: keyframes[i] for i in eligible if i not in scores}
    if missing:
        scores.update(score_fn(missing, frame_id, image))
    retrieval_seconds = time.perf_counter() - started
    ranked = sorted(eligible, key=lambda i: (scores[i]["rank_error"], i))
    top_candidates = ranked[: args.loop_candidates]
    if not top_candidates:
        return (None, retrieval_seconds, 0.0)

    verify_seconds = 0.0
    accepted = None
    if isinstance(model, nn.Module):
        started = time.perf_counter()
        anchor_views_list = []
        references_list = []
        scales_list = []
        for candidate_id in top_candidates:
            views, reference, scale = build_anchor_views(
                [keyframes[candidate_id]], args.anchor_conf_threshold
            )
            anchor_views_list.append(views)
            references_list.append(reference)
            scales_list.append(scale)
        predicted_list = register_loop_candidates_batch(
            model,
            anchor_views_list,
            image,
            token,
            references_list,
            scales_list,
            device,
        )
        for candidate_id, predicted in zip(top_candidates, predicted_list):
            candidate_keyframe = keyframes[candidate_id]
            overlap = loop_pair_overlap(
                candidate_keyframe,
                overlap_reference(predicted, device),
                device,
                args.loop_depth_relative,
            )
            residual = loop_pose_residual(
                candidate_keyframe, predicted, keyframes[frame_id].frame
            )
            overlap_pass = overlap["overlap"] >= args.loop_overlap_min
            rotation_pass = residual["rotation_deg"] <= args.loop_pose_rotation_max_deg
            translation_pass = (
                residual["translation_in_current_frame_scales"]
                <= args.loop_pose_translation_max_scales
            )
            if overlap_pass and rotation_pass and translation_pass:
                accepted = candidate_id
                break
        verify_seconds = time.perf_counter() - started
        return (accepted, retrieval_seconds, verify_seconds)

    for candidate_id in top_candidates:
        started = time.perf_counter()
        candidate_keyframe = keyframes[candidate_id]
        views, reference, scale = build_anchor_views(
            [candidate_keyframe], args.anchor_conf_threshold
        )
        predicted = register_one(
            model, views, image, token, reference, scale, 0, device
        )
        overlap = loop_pair_overlap(
            candidate_keyframe,
            overlap_reference(predicted, device),
            device,
            args.loop_depth_relative,
        )
        residual = loop_pose_residual(
            candidate_keyframe, predicted, keyframes[frame_id].frame
        )
        verify_seconds += time.perf_counter() - started
        overlap_pass = overlap["overlap"] >= args.loop_overlap_min
        rotation_pass = residual["rotation_deg"] <= args.loop_pose_rotation_max_deg
        translation_pass = (
            residual["translation_in_current_frame_scales"]
            <= args.loop_pose_translation_max_scales
        )
        passed = overlap_pass and rotation_pass and translation_pass
        if passed:
            accepted = candidate_id
            break
    return (accepted, retrieval_seconds, verify_seconds)


def loop_correction_ready(keyframe_count, last_correction_count, cooldown):
    return (
        last_correction_count is None or keyframe_count - last_correction_count > cooldown
    )


def refine_loop_keyframes(
    model, keyframes, reference_id, current_id, threshold, device, *, first_id=None
):
    """Run one full G2C pass over the loop keyframe skeleton, anchored to old map."""
    ids = [
        i
        for i in sorted(keyframes)
        if (reference_id if first_id is None else first_id) <= i <= current_id
    ]
    reference_index = ids.index(reference_id)
    entries = [keyframes[i] for i in ids]
    old_reference = entries[reference_index].frame
    views, reference, scale = build_anchor_views(
        entries, threshold, reference_index=reference_index
    )
    inputs = upload_anchor_views(views, entries, device)
    references = torch.zeros(1, len(ids), dtype=torch.bool, device=device)
    references[:, reference_index] = True
    with torch.autocast(device_type="cuda", dtype=inference_dtype(device)):
        output = model(inputs, mode="g2c", reference_mask=references)
    predicted = prediction_frames(output)
    original_reference_depth = old_reference["depth"]
    predicted_reference_depth = predicted[reference_index]["depth"] * scale
    matching = old_reference["valid_mask"] & predicted[reference_index]["valid_mask"]
    if not matching.any():
        raise ValueError("G2C reference has no valid depth for scale alignment")
    scale_ratio = float(
        torch.median(
            original_reference_depth[matching] / predicted_reference_depth[matching]
        )
    )
    local = transform_frames(
        predicted, torch.linalg.inv(predicted[reference_index]["c2w"]), 1.0
    )
    corrected = transform_frames(local, reference, scale * scale_ratio)
    corrected[reference_index] = old_reference
    return (
        ids,
        corrected,
        dict(
            anchor_id=reference_id,
            current_id=current_id,
            memory_ids=ids,
            memory_count=len(ids),
        ),
    )


def _fetch_or_encode_tokens(model, ids, image_cache, device, token_cache=None):
    """Reuse CPU-cached online tokens when available; batch-encode only missing frames."""
    device = torch.device(device)
    if token_cache:
        missing_pos = [pos for pos, fid in enumerate(ids) if fid not in token_cache]
        if not missing_pos:
            return [
                token_cache[fid].to(device, non_blocking=device.type == "cuda")
                for fid in ids
            ]
        tokens = [None] * len(ids)
        for pos, fid in enumerate(ids):
            if fid in token_cache:
                tokens[pos] = token_cache[fid].to(
                    device, non_blocking=device.type == "cuda"
                )
        missing_u8 = [image_cache[ids[pos]] for pos in missing_pos]
        encoded = encode_tokens_batch_uint8(model, missing_u8, device)
        for pos, tok in zip(missing_pos, encoded):
            tokens[pos] = tok
        return tokens
    if isinstance(model, nn.Module) and hasattr(model, "encode_uint8_batch"):
        return encode_tokens_batch_uint8(
            model, [image_cache[i] for i in ids], device
        )
    images = [image_from_cache(image_cache, i) for i in ids]
    return encode_tokens_batch(model, images, device)


def refine_nonkeyframes(
    model,
    keyframes,
    image_cache,
    keyframe_ids,
    threshold,
    batch_size,
    device,
    query_filter=None,
    progress=None,
    *,
    token_cache=None,
):
    """Re-register each corrected interval using its two bordering keyframes."""
    updated, batches = ({}, 0)
    fast_cached_queries = (
        isinstance(model, nn.Module)
        and getattr(model, "_tracking_finalized", False) is True
    )
    for left_id, right_id in zip(keyframe_ids, keyframe_ids[1:]):
        query_ids = [
            i
            for i in range(left_id + 1, right_id)
            if i not in keyframes and (query_filter is None or i in query_filter)
        ]
        if not query_ids:
            continue
        entries = [keyframes[left_id], keyframes[right_id]]
        views, reference, scale = build_anchor_views(entries, threshold)
        anchor_cache = model.prepare_anchor(
            upload_anchor_views(views, entries, device), 0
        )
        for offset in range(0, len(query_ids), batch_size):
            ids = query_ids[offset : offset + batch_size]
            tokens = _fetch_or_encode_tokens(
                model, ids, image_cache, device, token_cache=token_cache
            )
            images = (
                [None] * len(ids)
                if fast_cached_queries
                else [image_from_cache(image_cache, i) for i in ids]
            )
            output = register_batch_cached(
                model, anchor_cache, images, tokens, reference, scale, device
            )
            updated.update(zip(ids, output))
            batches += 1
            if progress is not None:
                progress.update(len(ids))
    return (updated, batches)


def repair_nonkeyframe_spikes(
    model,
    keyframes,
    frames,
    updated,
    image_cache,
    keyframe_ids,
    threshold,
    batch_size,
    spike_factor,
    device,
    *,
    token_cache=None,
):
    """Switch the interval suffix to its right keyframe on a motion spike."""
    fast_cached_queries = (
        isinstance(model, nn.Module)
        and getattr(model, "_tracking_finalized", False) is True
    )

    def pose(frame_id):
        return (updated[frame_id] if frame_id in updated else frames[frame_id])["c2w"][
            :3, 3
        ]

    for left_id, right_id in zip(keyframe_ids, keyframe_ids[1:]):
        group_ids = [i for i in range(left_id + 1, right_id) if i in updated]
        right_outputs = None
        for frame_id in group_ids:
            if frame_id < 2:
                continue
            previous_motion = float(
                torch.linalg.norm(pose(frame_id - 1) - pose(frame_id - 2))
            )
            left_motion = float(torch.linalg.norm(pose(frame_id) - pose(frame_id - 1)))
            if left_motion <= spike_factor * previous_motion:
                continue
            if right_outputs is None:
                entries = [keyframes[left_id], keyframes[right_id]]
                views, reference, scale = build_anchor_views(
                    entries, threshold, reference_index=1
                )
                anchor_kv = model.prepare_anchor(
                    upload_anchor_views(views, entries, device), 1
                )
                right_outputs = {}
                for offset in range(0, len(group_ids), batch_size):
                    ids = group_ids[offset : offset + batch_size]
                    if ids[-1] < frame_id:
                        continue
                    ids = [i for i in ids if i >= frame_id]
                    tokens = _fetch_or_encode_tokens(
                        model, ids, image_cache, device, token_cache=token_cache
                    )
                    images = (
                        [None] * len(ids)
                        if fast_cached_queries
                        else [image_from_cache(image_cache, i) for i in ids]
                    )
                    output = register_batch_cached(
                        model, anchor_kv, images, tokens, reference, scale, device
                    )
                    right_outputs.update(zip(ids, output))
            right_motion = float(
                torch.linalg.norm(
                    right_outputs[frame_id]["c2w"][:3, 3] - pose(frame_id - 1)
                )
            )
            switched = right_motion < left_motion
            if switched:
                updated.update(
                    ((i, right_outputs[i]) for i in group_ids if i >= frame_id)
                )
                break


def deferred_nonkeyframe_ids(keyframes, intervals):
    return {
        i
        for left, right in intervals
        for i in range(left + 1, right)
        if i not in keyframes
    }


def apply_loop_correction(
    model, keyframes, frames, reference_id, current_id, args, device, *, first_id=None
):
    started = time.perf_counter()
    ids, corrected, details = refine_loop_keyframes(
        model, keyframes, reference_id, current_id, args.anchor_conf_threshold, device,
        first_id=first_id,
    )
    details["g2c_total_seconds"] = time.perf_counter() - started
    focal_delta = torch.zeros(2, dtype=torch.float64)
    for frame_id, frame in zip(ids, corrected):
        if frame_id == reference_id:
            continue
        delta = update_keyframe_geometry(keyframes, frames, frame_id, frame, device)
        focal_delta += delta
    details["pending_nonmemory_interval"] = [ids[0], current_id]
    details["updated_frame_ids"] = [i for i in ids if i != reference_id]
    return (details, focal_delta)

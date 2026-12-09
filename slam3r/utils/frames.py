import time

import torch
from torch import nn

from slam3r.models import inference_dtype

from .geometry import transform_frames


def empty_conditions(images):
    return [
        dict(
            img=image[None],
            camera_condition=torch.zeros(1, 12),
            depth_condition=torch.zeros(1, *image.shape[-2:]),
            depth_condition_valid=torch.zeros(1, *image.shape[-2:], dtype=torch.bool),
        )
        for image in images
    ]


def predict_i2p(model, images, device, *, reference_id):
    views = empty_conditions(images)
    inputs = [{key: value.to(device) for key, value in view.items()} for view in views]
    torch.cuda.synchronize(device)
    start = time.perf_counter()
    with torch.autocast("cuda", dtype=inference_dtype(device)):
        predictions = model(inputs, mode="i2p", reference_id=reference_id)
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    return prediction_frames(predictions), elapsed


def prediction_frames(predictions):
    """Convert model predictions to CPU frames for geometry and export."""
    frames = []
    for prediction in predictions:
        frame = dict(
            c2w=prediction["pose"][0].float().cpu(),
            intrinsics=prediction["camera_intrinsics"][0].float().cpu(),
            depth=prediction["depthmap"][0, ..., 0].float().cpu(),
            depth_conf=prediction["depth_conf"][0].float().cpu(),
        )
        if not all((torch.isfinite(value).all() for value in frame.values())):
            raise FloatingPointError("Model predictions contain non-finite values")
        if not (frame["intrinsics"][[0, 1], [0, 1]] > 0).all():
            raise ValueError("Predicted focal lengths must be positive")
        frame["valid_mask"] = frame["depth"] > 0
        frames.append(frame)
    return frames


def _batched_output_to_frames(output, reference=None, scale=None):
    """Validate, optionally transform on GPU, and copy a batched query prediction to CPU."""
    c2w = output["pose"].float()
    intrinsics = output["camera_intrinsics"].float()
    depth = output["depthmap"][..., 0].float()
    depth_conf = output["depth_conf"].float()
    ok_finite = (
        torch.isfinite(c2w).all()
        & torch.isfinite(intrinsics).all()
        & torch.isfinite(depth).all()
        & torch.isfinite(depth_conf).all()
    )
    ok_focal = (intrinsics[:, [0, 1], [0, 1]] > 0).all()
    if not bool((ok_finite & ok_focal).item()):
        if not bool(ok_finite.item()):
            raise FloatingPointError("Model predictions contain non-finite values")
        raise ValueError("Predicted focal lengths must be positive")
    if reference is not None:
        ref = reference.to(device=c2w.device, dtype=c2w.dtype)
        scaled_c2w = c2w.clone()
        scaled_c2w[:, :3, 3] *= scale
        c2w = ref @ scaled_c2w
        depth = depth * scale
    valid_mask = depth > 0
    c2w_cpu = c2w.cpu()
    intrinsics_cpu = intrinsics.cpu()
    depth_cpu = depth.cpu()
    depth_conf_cpu = depth_conf.cpu()
    valid_cpu = valid_mask.cpu()
    return [
        dict(
            c2w=c2w_cpu[i],
            intrinsics=intrinsics_cpu[i],
            depth=depth_cpu[i],
            depth_conf=depth_conf_cpu[i],
            valid_mask=valid_cpu[i],
        )
        for i in range(c2w_cpu.shape[0])
    ]


def encode_token(model, image, device):
    with torch.autocast(device_type="cuda", dtype=inference_dtype(device)):
        token = model.encode_views([dict(img=image[None].to(device))])[0]
    return token[0].cpu().contiguous()


def encode_tokens_batch(model, images, device):
    with torch.autocast(device_type="cuda", dtype=inference_dtype(device)):
        tokens = model.encode_views([dict(img=torch.stack(images).to(device))])[0]
    return tokens.unbind(0)


def encode_tokens_batch_uint8(model, images_uint8, device):
    """Upload uint8 images (4x less PCIe) and return GPU tokens directly without CPU round-trip."""
    device = torch.device(device)
    if isinstance(model, nn.Module) and hasattr(model, "encode_uint8_batch"):
        batch_u8 = torch.stack(images_uint8, dim=0).to(
            device, non_blocking=device.type == "cuda"
        )
        tokens = model.encode_uint8_batch(batch_u8)
        return tokens.unbind(0)
    images_float = [img.float() / 127.5 - 1.0 for img in images_uint8]
    return encode_tokens_batch(model, images_float, device)


def register_one(
    model,
    anchor_views,
    query_image,
    query_token,
    reference,
    scale,
    reference_index,
    device,
):
    device = torch.device(device)
    query = empty_conditions([query_image])[0]
    query["img_tokens"] = query_token[None]
    inputs = [
        {
            key: (value if value.device == device else value.to(device))
            for key, value in view.items()
        }
        for view in [*anchor_views, query]
    ]
    references = torch.zeros(1, len(inputs), dtype=torch.bool, device=device)
    references[:, reference_index] = True
    is_real_model = isinstance(model, nn.Module)
    with torch.autocast(
        device_type=device.type,
        dtype=inference_dtype(device),
        enabled=device.type == "cuda",
    ):
        if is_real_model:
            output = model(
                inputs,
                mode="l2w",
                anchor_indices=tuple(range(len(anchor_views))),
                reference_mask=references,
                query_only=True,
            )
            return _batched_output_to_frames(output[-1], reference, scale)[0]
        output = model(
            inputs,
            mode="l2w",
            anchor_indices=tuple(range(len(anchor_views))),
            reference_mask=references,
        )
    frame = prediction_frames([output[-1]])[0]
    return transform_frames([frame], reference, scale)[0]


def register_loop_candidates_batch(
    model,
    anchor_views_list,
    query_image,
    query_token,
    references_list,
    scales_list,
    device,
):
    """Verify multiple single-anchor loop candidates in one batched query_only L2W forward pass."""
    device = torch.device(device)
    batch_size = len(anchor_views_list)
    h, w = query_image.shape[-2:]
    tok_gpu = query_token if query_token.device == device else query_token.to(device)
    anchor_batched = {
        key: (
            torch.empty((1,), device=device, dtype=query_image.dtype).expand(
                batch_size, 3, h, w
            )
            if key == "img"
            else torch.cat(
                [
                    (
                        views[0][key]
                        if views[0][key].device == device
                        else views[0][key].to(device)
                    )
                    for views in anchor_views_list
                ],
                dim=0,
            )
        )
        for key in anchor_views_list[0][0]
    }
    query_batched = dict(
        img=torch.empty((1,), device=device, dtype=query_image.dtype).expand(
            batch_size, 3, h, w
        ),
        camera_condition=torch.zeros(batch_size, 12, device=device),
        depth_condition=torch.zeros(batch_size, h, w, device=device),
        depth_condition_valid=torch.zeros(batch_size, h, w, dtype=torch.bool, device=device),
        img_tokens=tok_gpu[None].expand(batch_size, -1, -1).contiguous(),
    )
    ref_mask = torch.zeros(batch_size, 2, dtype=torch.bool, device=device)
    ref_mask[:, 0] = True
    with torch.autocast(
        device_type=device.type,
        dtype=inference_dtype(device),
        enabled=device.type == "cuda",
    ):
        output = model(
            [anchor_batched, query_batched],
            mode="l2w",
            anchor_indices=(0,),
            reference_mask=ref_mask,
            query_only=True,
        )
    raw_frames = _batched_output_to_frames(output[0])
    return [
        transform_frames([frame], ref, scale)[0]
        for frame, ref, scale in zip(raw_frames, references_list, scales_list)
    ]


def register_one_cached(
    model, anchor_cache, query_image, query_token, reference, scale, device
):
    device = torch.device(device)
    if isinstance(model, nn.Module) and getattr(model, "_tracking_finalized", False) is True:
        tok_gpu = (
            query_token if query_token.device == device else query_token.to(device)
        )
        output = model.register_queries(
            anchor_cache, dict(img_tokens=tok_gpu[None]), empty_query_conditions=True
        )
        return _batched_output_to_frames(output, reference, scale)[0]
    query = empty_conditions([query_image])[0]
    query["img_tokens"] = query_token[None]
    query = {
        key: (value if value.device == device else value.to(device))
        for key, value in query.items()
    }
    output = model.register_queries(anchor_cache, query)
    frame = prediction_frames([output])[0]
    return transform_frames([frame], reference, scale)[0]


def register_batch_cached(model, anchor_cache, images, tokens, reference, scale, device):
    device = torch.device(device)
    if isinstance(model, nn.Module) and getattr(model, "_tracking_finalized", False) is True:
        tok_gpu = torch.stack(
            [
                tok if tok.device == device else tok.to(device, non_blocking=device.type == "cuda")
                for tok in tokens
            ],
            dim=0,
        )
        output = model.register_queries(
            anchor_cache, dict(img_tokens=tok_gpu), empty_query_conditions=True
        )
        return _batched_output_to_frames(output, reference, scale)
    queries = []
    for image, token in zip(images, tokens):
        query = empty_conditions([image])[0]
        query["img_tokens"] = token[None]
        queries.append(query)
    batched = {
        key: torch.cat(
            [
                (
                    query[key]
                    if query[key].device == device
                    else query[key].to(device)
                )
                for query in queries
            ],
            dim=0,
        )
        for key in queries[0]
    }
    output = model.register_queries(anchor_cache, batched)
    return _batched_output_to_frames(output, reference, scale)

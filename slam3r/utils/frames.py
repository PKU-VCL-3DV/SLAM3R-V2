import time

import torch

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


def encode_token(model, image, device):
    with torch.autocast(device_type="cuda", dtype=inference_dtype(device)):
        token = model.encode_views([dict(img=image[None].to(device))])[0]
    return token[0].cpu().contiguous()


def encode_tokens_batch(model, images, device):
    with torch.autocast(device_type="cuda", dtype=inference_dtype(device)):
        tokens = model.encode_views([dict(img=torch.stack(images).to(device))])[0]
    return tokens.unbind(0)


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
    query = empty_conditions([query_image])[0]
    query["img_tokens"] = query_token[None]
    inputs = [
        {key: value.to(device) for key, value in view.items()}
        for view in [*anchor_views, query]
    ]
    references = torch.zeros(1, len(inputs), dtype=torch.bool, device=device)
    references[:, reference_index] = True
    torch.cuda.synchronize(device)
    with torch.autocast(device_type="cuda", dtype=inference_dtype(device)):
        output = model(
            inputs,
            mode="l2w",
            anchor_indices=tuple(range(len(anchor_views))),
            reference_mask=references,
        )
    torch.cuda.synchronize(device)
    frame = prediction_frames([output[-1]])[0]
    return transform_frames([frame], reference, scale)[0]


def register_one_cached(
    model, anchor_cache, query_image, query_token, reference, scale, device
):
    query = empty_conditions([query_image])[0]
    query["img_tokens"] = query_token[None]
    query = {key: value.to(device) for key, value in query.items()}
    torch.cuda.synchronize(device)
    output = model.register_queries(anchor_cache, query)
    torch.cuda.synchronize(device)
    frame = prediction_frames([output])[0]
    return transform_frames([frame], reference, scale)[0]


def register_batch_cached(model, anchor_cache, images, tokens, reference, scale, device):
    queries = []
    for image, token in zip(images, tokens):
        query = empty_conditions([image])[0]
        query["img_tokens"] = token[None]
        queries.append(query)
    batched = {
        key: torch.cat([query[key] for query in queries], dim=0).to(device)
        for key in queries[0]
    }
    torch.cuda.synchronize(device)
    output = model.register_queries(anchor_cache, batched)
    torch.cuda.synchronize(device)
    predictions = [
        dict(((key, value[i : i + 1]) for key, value in output.items()))
        for i in range(len(images))
    ]
    return transform_frames(prediction_frames(predictions), reference, scale)

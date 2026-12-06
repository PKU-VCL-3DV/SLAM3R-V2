import random
import time

import numpy as np
import torch

from slam3r.pipeline.loop import refine_nonkeyframes


@torch.inference_mode()
def refine_nonkeyframes_for_replay(
    model, keyframes, frames, image_cache, detail, args, device
):
    first, last = detail["memory_ids"][0], detail["current_id"]
    dirty = {i for i in range(first + 1, last) if i in frames and i not in keyframes}
    if not dirty:
        return {}, 0.0
    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    devices = [torch.cuda.current_device()] if device.type == "cuda" else []
    started = time.perf_counter()
    try:
        with torch.random.fork_rng(devices=devices):
            updated, _ = refine_nonkeyframes(
                model,
                keyframes,
                image_cache,
                sorted(keyframes),
                args.anchor_conf_threshold,
                args.nonkeyframe_batch_size,
                device,
                query_filter=dirty,
            )
    finally:
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
    if set(updated) != dirty:
        raise RuntimeError(
            "Replay refill did not cover all committed non-memory frames affected by G2C"
        )
    return updated, time.perf_counter() - started

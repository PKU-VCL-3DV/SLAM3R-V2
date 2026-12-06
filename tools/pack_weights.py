"""Convert training checkpoints into complete inference checkpoints."""

import argparse
import hashlib
from pathlib import Path

import torch
from safetensors.torch import load_model as load_native

from slam3r.models import create_model


def rename_state(state):
    names = {
        "native": "base_model",
        "model": "base_model",
        "scene_lora": "anchor_lora",
        "lora": "anchor_lora",
        "keyframe_lora": "query_lora",
        "keyframe_camera_token": "query_camera_token",
        "keyframe_register_token": "query_register_tokens",
    }
    renamed = {}
    for key, value in state.items():
        if key == "_extra_state":
            continue
        prefix, separator, suffix = key.partition(".")
        key = names.get(prefix, prefix) + separator + suffix
        if key in renamed:
            raise ValueError(f"Checkpoint key collision: {key}")
        renamed[key] = value
    return renamed


def pack(args):
    source = torch.load(
        args.checkpoint, map_location="cpu", weights_only=False, mmap=True
    )
    if args.model == "da3_giant":
        if source["protocol"]["variant"] != "giant":
            raise ValueError("Expected a DA3 Giant training checkpoint")
        config = dict(name=args.model, lora_rank=64, lora_alpha=64.0)
    else:
        extra = source["model"]["_extra_state"]
        expected = dict(
            use_lora=True,
            l2w_lora_mode="split",
            full_attention_self=True,
            keyframe_isolated=True,
        )
        if any(extra[key] != value for key, value in expected.items()):
            raise ValueError("Omega training checkpoint uses a different architecture")
        config = dict(
            name=args.model, lora_rank=extra["lora_rank"], lora_alpha=extra["lora_alpha"]
        )
    model = create_model(config)
    if args.model == "da3_giant":
        holder = torch.nn.Module()
        holder.model = model.base_model
        load_native(holder, str(args.native_weights), strict=True)
        trained = rename_state(source["trainable"])
        expected = {key for key, value in model.named_parameters() if value.requires_grad}
        if set(trained) != expected:
            raise ValueError("DA3 trained parameters do not match the model")
        model.load_state_dict(trained, strict=False)
    else:
        model.load_state_dict(rename_state(source["model"]), strict=True, assign=True)
    state = model.state_dict()
    for key, value in state.items():
        if isinstance(value, torch.Tensor) and not torch.isfinite(value).all():
            raise ValueError(f"Non-finite checkpoint tensor: {key}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        torch.save(dict(model_config=config, state_dict=state), stream)
    saved = torch.load(args.output, map_location="cpu", weights_only=True, mmap=True)
    assert saved["model_config"] == config
    assert saved["state_dict"].keys() == state.keys()
    for key, value in state.items():
        restored = saved["state_dict"][key]
        if isinstance(value, torch.Tensor):
            assert value.dtype == restored.dtype and torch.equal(value, restored), key
        else:
            assert value == restored, key
    with args.output.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    args.output.with_suffix(".pth.sha256").write_text(f"{checksum}  {args.output.name}\n")
    print(f"Saved {args.output}: {len(state)} entries; SHA256 {checksum}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("da3_giant", "vggt_omega"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--native-weights", type=Path, help="DA3 Giant safetensors")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.model == "da3_giant" and args.native_weights is None:
        parser.error("DA3 conversion requires --native-weights")
    pack(args)


if __name__ == "__main__":
    main()

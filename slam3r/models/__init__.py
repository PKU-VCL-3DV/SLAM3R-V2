import sys
from pathlib import Path

import torch

# Preserve upstream package names used by imports and model configs.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "third_party"))


def inference_dtype(device):
    if torch.device(device).type != "cuda":
        return torch.float32
    major, _ = torch.cuda.get_device_capability(device)
    return torch.bfloat16 if major >= 8 else torch.float16


def create_model(config):
    if config["name"] == "da3_giant":
        from .da3 import SLAM3RDA3Giant

        return SLAM3RDA3Giant(config["lora_rank"], config["lora_alpha"])
    if config["name"] == "vggt_omega":
        from .omega import SLAM3RVGGTOmega

        return SLAM3RVGGTOmega(config["lora_rank"], config["lora_alpha"])
    raise ValueError(f"Unknown model: {config['name']}")


def load_model(args, device):
    checkpoint = torch.load(
        args.checkpoint, map_location="cpu", weights_only=True, mmap=True
    )
    config = checkpoint["model_config"]
    if config["name"] != args.model:
        raise ValueError("Checkpoint model does not match the selected model config")
    model = create_model(config)
    model.load_state_dict(checkpoint["state_dict"], strict=True, assign=True)
    model.to(device).eval().requires_grad_(False)
    metadata = dict(config)
    if args.model == "da3_giant":
        model.chunk_ffn = args.da3_ffn_chunk
        model.g2c_offload_threshold = args.da3_g2c_offload_threshold
        metadata["anchor_w12_fusion"] = model.fuse_anchor_ffn_input()
        if args.da3_query_fusion:
            model.fuse_query_projections()
    return model, metadata

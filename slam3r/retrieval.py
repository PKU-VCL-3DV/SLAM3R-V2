import importlib.util
import warnings
from pathlib import Path

import numpy as np
import torch
from PIL import Image


class SaladRetriever:
    def __init__(self, checkpoint, resolution, device):
        assets = Path(__file__).resolve().parents[1] / "third_party/salad_assets"
        self.resolution = int(resolution)
        self.device = torch.device(device)
        if self.resolution <= 0 or self.resolution % 14:
            raise ValueError("SALAD resolution must be a positive multiple of 14")
        source = assets / "salad/models/aggregators/salad.py"
        spec = importlib.util.spec_from_file_location("official_salad_aggregator", source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=(
                    r"^xFormers is (available|disabled|not available) "
                    r"\((SwiGLU|Attention|Block)\)$"
                ),
            )
            backbone = torch.hub.load(
                str(assets / "facebookresearch_dinov2_main"),
                "dinov2_vitb14",
                source="local",
                pretrained=False,
            )
        aggregator = module.SALAD(
            num_channels=768, num_clusters=64, cluster_dim=128, token_dim=256
        )
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        backbone.load_state_dict(
            {
                k.removeprefix("backbone.model."): v
                for k, v in state.items()
                if k.startswith("backbone.model.")
            },
            strict=True,
        )
        aggregator.load_state_dict(
            {
                k.removeprefix("aggregator."): v
                for k, v in state.items()
                if k.startswith("aggregator.")
            },
            strict=True,
        )
        self.backbone = backbone.to(self.device).eval().requires_grad_(False)
        self.aggregator = aggregator.to(self.device).eval().requires_grad_(False)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device)[
            None, :, None, None
        ]
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device)[
            None, :, None, None
        ]
        self.descriptors = {}

    @torch.inference_mode()
    def encode(self, frame_id, image):
        if frame_id not in self.descriptors:
            pixels = (
                ((image.permute(1, 2, 0).numpy() + 1) * 127.5).round().astype(np.uint8)
            )
            pixels = np.array(
                Image.fromarray(pixels).resize(
                    (self.resolution, self.resolution), Image.Resampling.BILINEAR
                )
            )
            tensor = (
                torch.from_numpy(pixels.copy())
                .permute(2, 0, 1)[None]
                .to(self.device)
                .float()
            )
            features = self.backbone.forward_features(
                (tensor / 255 - self.mean) / self.std
            )
            side = self.resolution // 14
            patches = (
                features["x_norm_patchtokens"].transpose(1, 2).reshape(1, 768, side, side)
            )
            descriptor = self.aggregator((patches, features["x_norm_clstoken"]))[
                0
            ].float()
            self.descriptors[frame_id] = descriptor
        return self.descriptors[frame_id]

    @torch.inference_mode()
    def score_keyframe(self, keyframes, frame_id, image):
        if not keyframes:
            return {}
        query = self.encode(frame_id, image)
        ids = list(keyframes)
        references = torch.stack([self.encode(i, keyframes[i].image) for i in ids])
        similarities = (references @ query).float().cpu().tolist()
        return {
            i: dict(salad_similarity=float(value), rank_error=-float(value))
            for i, value in zip(ids, similarities)
        }

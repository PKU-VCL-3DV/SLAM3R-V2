import importlib.util
import warnings
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from slam3r.models import inference_dtype


class SaladRetriever:
    def __init__(self, checkpoint, resolution, device, *, use_amp=False):
        assets = Path(__file__).resolve().parents[1] / "third_party/salad_assets"
        self.resolution = int(resolution)
        self.device = torch.device(device)
        self.use_amp = bool(use_amp) and self.device.type == "cuda"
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
        self._bank = None
        self._slot = {}
        self._bank_size = 0

    def _store_descriptor(self, frame_id, descriptor):
        self.descriptors[frame_id] = descriptor
        dim = descriptor.shape[-1]
        if self._bank is None:
            self._bank = torch.empty((256, dim), device=self.device, dtype=descriptor.dtype)
        elif self._bank_size >= self._bank.shape[0]:
            grown = torch.empty(
                (self._bank.shape[0] * 2, dim),
                device=self.device,
                dtype=descriptor.dtype,
            )
            grown[: self._bank_size].copy_(self._bank[: self._bank_size])
            self._bank = grown
        slot = self._bank_size
        self._bank[slot].copy_(descriptor)
        self._slot[frame_id] = slot
        self._bank_size += 1

    def _to_salad_chw_uint8(self, image, salad_chw=None):
        if salad_chw is not None:
            return salad_chw
        pixels = (
            ((image.permute(1, 2, 0).numpy() + 1) * 127.5).round().astype(np.uint8)
        )
        pixels = np.array(
            Image.fromarray(pixels).resize(
                (self.resolution, self.resolution), Image.Resampling.BILINEAR
            )
        )
        return torch.from_numpy(pixels.copy()).permute(2, 0, 1).contiguous()

    @torch.inference_mode()
    def encode_batch(self, frame_ids, images=None, salad_chws=None):
        """Encode any uncached frames in one batched forward pass."""
        missing_ids = []
        missing_tensors = []
        seen = set()
        for idx, frame_id in enumerate(frame_ids):
            if frame_id in self.descriptors or frame_id in seen:
                continue
            seen.add(frame_id)
            img = images[idx] if images is not None else None
            sch = salad_chws[idx] if salad_chws is not None else None
            missing_ids.append(frame_id)
            missing_tensors.append(self._to_salad_chw_uint8(img, sch))
        if missing_ids:
            batch = torch.stack(missing_tensors, dim=0).to(
                self.device, non_blocking=self.device.type == "cuda"
            ).float()
            inp = (batch / 255.0 - self.mean) / self.std
            side = self.resolution // 14
            with torch.autocast(
                device_type=self.device.type,
                dtype=inference_dtype(self.device),
                enabled=self.use_amp,
            ):
                features = self.backbone.forward_features(inp)
                patches = (
                    features["x_norm_patchtokens"]
                    .transpose(1, 2)
                    .reshape(len(missing_ids), 768, side, side)
                )
                descriptors = self.aggregator(
                    (patches, features["x_norm_clstoken"])
                ).float()
            for idx, frame_id in enumerate(missing_ids):
                self._store_descriptor(frame_id, descriptors[idx])
        return [self.descriptors[frame_id] for frame_id in frame_ids]

    @torch.inference_mode()
    def encode(self, frame_id, image, *, salad_chw=None):
        if frame_id not in self.descriptors:
            self.encode_batch([frame_id], [image], [salad_chw])
        return self.descriptors[frame_id]

    def _gather_references(self, keyframes, ids):
        missing = [i for i in ids if i not in self.descriptors]
        if missing:
            self.encode_batch(missing, [keyframes[i].image for i in missing])
        if all(i in self._slot for i in ids):
            slots = torch.tensor(
                [self._slot[i] for i in ids], dtype=torch.long, device=self.device
            )
            return self._bank.index_select(0, slots)
        return torch.stack([self.descriptors[i] for i in ids], dim=0)

    @torch.inference_mode()
    def score_keyframe(self, keyframes, frame_id, image, *, salad_chw=None):
        if not keyframes:
            return {}
        query = self.encode(frame_id, image, salad_chw=salad_chw)
        ids = list(keyframes)
        references = self._gather_references(keyframes, ids)
        similarities = (references @ query).float().cpu().tolist()
        return {
            i: dict(salad_similarity=float(value), rank_error=-float(value))
            for i, value in zip(ids, similarities)
        }

    @torch.inference_mode()
    def score_keyframes_batch(self, keyframes, frame_ids, images, salad_chws=None):
        """Score multiple query frames against the same keyframe subset in one batched GEMM."""
        if not frame_ids:
            return []
        if not keyframes:
            return [{} for _ in frame_ids]
        queries = torch.stack(self.encode_batch(frame_ids, images, salad_chws), dim=0)
        ids = list(keyframes)
        references = self._gather_references(keyframes, ids)
        sim_matrix = (queries @ references.T).float().cpu().tolist()
        return [
            {
                i: dict(salad_similarity=float(value), rank_error=-float(value))
                for i, value in zip(ids, row)
            }
            for row in sim_matrix
        ]

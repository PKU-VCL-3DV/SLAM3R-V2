import copy
from dataclasses import dataclass
from pathlib import Path

import torch
from addict import Dict
from depth_anything_3.cfg import create_object, load_config
from depth_anything_3.model.utils.transform import (
    pose_encoding_to_extri_intri,
    quat_to_mat,
)
from torch import nn

from slam3r.models import inference_dtype

from .layers import (
    DepthCondition,
    LoRAUpdate,
    fuse_lora_weight,
    run_da3_decoder_block,
)


class SLAM3RDA3Giant(nn.Module):
    G2C_HEAD_CHUNK_VIEWS = 8

    def __init__(self, lora_rank, lora_alpha):
        super().__init__()
        root = Path(__file__).resolve().parents[2]
        config = load_config(
            str(root / "third_party/depth_anything_3/configs" / "da3-giant.yaml")
        )
        self.base_model = create_object(config)
        self.base_model.head.predict_aux = False
        self.base_model.requires_grad_(False).eval()
        self.alt_start = self.backbone.alt_start
        self.global_layers = tuple(
            (i for i in range(self.alt_start, len(self.backbone.blocks)) if i % 2 == 1)
        )
        self.depth_layers = tuple(
            (max(self.alt_start, i - 1) for i in self.global_layers)
        )
        self.out_layers = tuple(config.net.out_layers)
        self.conditions = nn.ModuleDict(
            {str(i): DepthCondition(self.backbone.embed_dim) for i in self.depth_layers}
        )
        self.anchor_lora = nn.ModuleDict()
        self.lora_paths = {}
        for i in range(self.alt_start, len(self.backbone.blocks)):
            block = self.backbone.blocks[i]
            paths = ["attn.qkv", "attn.proj"]
            paths += ["mlp.w12", "mlp.w3"]
            self.lora_paths[i] = paths
            for path in paths:
                self.anchor_lora[self.build_lora_key(i, path)] = LoRAUpdate(
                    block.get_submodule(path), lora_rank, lora_alpha
                )
        self.query_lora = copy.deepcopy(self.anchor_lora)
        self.query_camera_token = nn.Parameter(
            self.backbone.camera_token[:, 1:2].detach().clone()
        )
        self.register_buffer(
            "rgb_mean",
            torch.tensor([0.485, 0.456, 0.406]).reshape(1, 1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "rgb_std",
            torch.tensor([0.229, 0.224, 0.225]).reshape(1, 1, 3, 1, 1),
            persistent=False,
        )
        self.fused_anchor_w12 = {}
        self.fused_query_weights = {}
        self.chunk_ffn = True
        self.g2c_offload_threshold = 128

    @property
    def backbone(self):
        return self.base_model.backbone.pretrained

    @staticmethod
    def build_lora_key(i, path):
        return f"{i}_{path.replace('.', '_')}"

    def normalize_images(self, images):
        if images.shape[-1] % 14 or images.shape[-2] % 14:
            raise ValueError("DA3 image dimensions must be multiples of 14")
        return ((images + 1) / 2 - self.rgb_mean) / self.rgb_std

    @torch.no_grad()
    def encode_views(self, views):
        """Encode image-only prefix tokens in input view order, including CLS."""
        images = self.normalize_images(torch.stack([v["img"] for v in views], 1))
        with torch.autocast(
            images.device.type,
            dtype=inference_dtype(images.device),
            enabled=images.is_cuda,
        ):
            x = self.backbone.prepare_tokens_with_masks(images)
            for block in self.backbone.blocks[: self.alt_start]:
                x = self.backbone.process_attention(x, block, "local", pos=None)
        return list(x.unbind(1))

    def build_camera_tokens(self, camera, num_anchors, image_hw):
        b, v = camera.shape[:2]
        h, w = image_hw
        if not camera[:, :num_anchors, 9:].bool().all():
            raise ValueError("Anchor views require complete camera conditions")
        ext = torch.eye(4, device=camera.device).expand(b, v, 4, 4).clone()
        ext[:, :num_anchors, :3, :3] = quat_to_mat(camera[:, :num_anchors, 3:7])
        ext[:, :num_anchors, :3, 3] = camera[:, :num_anchors, :3]
        intrinsic = torch.eye(3, device=camera.device).expand(b, v, 3, 3).clone()
        intrinsic[..., 0, 0] = camera[..., 7] * w
        intrinsic[..., 1, 1] = camera[..., 8] * w
        intrinsic[..., 0, 2], intrinsic[..., 1, 2] = (w / 2, h / 2)
        anchor = (
            self.base_model.cam_enc(
                ext[:, :num_anchors], intrinsic[:, :num_anchors], image_hw
            )
            if num_anchors
            else camera.new_empty(b, 0, self.backbone.embed_dim)
        )
        if num_anchors == v:
            return anchor
        key = self.query_camera_token.expand(b, v - num_anchors, -1).clone()
        supplied = camera[:, num_anchors:, 11].bool()
        if supplied.any():
            ke = ext[:, num_anchors:][supplied][:, None]
            ki = intrinsic[:, num_anchors:][supplied][:, None]
            key[supplied] = self.base_model.cam_enc(ke, ki, image_hw)[:, 0]
        return torch.cat((anchor, key), 1)

    def decode_predictions(self, features, h, w):
        device = next(self.base_model.head.parameters()).device
        with torch.autocast(device.type, enabled=False):
            if features[0][0].device != device:
                pieces = []
                for start in range(0, features[0][0].shape[1], self.G2C_HEAD_CHUNK_VIEWS):
                    stop = start + self.G2C_HEAD_CHUNK_VIEWS
                    chunk = [
                        (
                            p[:, start:stop].to(device).float(),
                            c[:, start:stop].to(device).float(),
                        )
                        for p, c in features
                    ]
                    pieces.append(self.base_model.head(chunk, h, w, patch_start_idx=0))
                    del chunk
                raw = Dict(
                    {
                        key: torch.cat([part[key] for part in pieces], 1)
                        for key in pieces[0]
                    }
                )
            else:
                features = [(p.float(), c.float()) for p, c in features]
                raw = self.base_model.head(features, h, w, patch_start_idx=0)
            raw.pose_enc = self.base_model.cam_dec(features[-1][1].to(device).float())
            pose, raw.intrinsics = pose_encoding_to_extri_intri(raw.pose_enc, (h, w))
            raw.c2w = torch.cat(
                (pose, pose.new_tensor([0, 0, 0, 1]).expand(*pose.shape[:2], 1, 4)), -2
            )
        return raw

    def predict_i2p_from_cache(self, images, prefix):
        """Run native I2P from cached prefix tokens without adapters."""
        backbone = self.backbone
        b, v, _, h, w = images.shape
        x, local = (prefix.clone(), prefix)
        tokens = torch.cat(
            (
                backbone.camera_token[:, :1].expand(b, 1, -1),
                backbone.camera_token[:, 1:].expand(b, v - 1, -1),
            ),
            1,
        )
        x[:, :, 0] = tokens
        pos, pos_global = backbone._prepare_rope(b, v, h, w, images.device)
        feats = []
        for i in range(self.alt_start, len(backbone.blocks)):
            glob = i in self.global_layers
            x = backbone.process_attention(
                x,
                backbone.blocks[i],
                "global" if glob else "local",
                pos=pos_global if glob else pos,
            )
            if not glob:
                local = x
            if i in self.out_layers:
                combined = torch.cat((local, x), -1)
                patch = torch.cat((local, backbone.norm(x)), -1)[:, :, 1:]
                feats.append((patch, combined[:, :, 0]))
        return self.decode_predictions(feats, h, w)

    def format_predictions(self, raw, restore):
        depth = raw["depth"].float()[:, restore]
        confidence = raw["depth_conf"].float()[:, restore]
        intrinsics = raw["intrinsics"].float()[:, restore]
        c2w = (
            raw["c2w"]
            if "c2w" in raw
            else torch.linalg.inv(
                torch.cat(
                    (
                        raw["extrinsics"].float(),
                        depth.new_tensor([0, 0, 0, 1]).expand(*depth.shape[:2], 1, 4),
                    ),
                    -2,
                )
            )
        )[:, restore]
        predictions = []
        for i in range(depth.shape[1]):
            p = dict(
                pose=c2w[:, i],
                camera_intrinsics=intrinsics[:, i],
                depthmap=depth[:, i, ..., None],
                depth_conf=confidence[:, i],
            )
            predictions.append(p)
        return predictions

    @torch.inference_mode()
    def forward(
        self, views, *, mode, reference_id=None, anchor_indices=None, reference_mask=None
    ):
        if mode == "i2p":
            order = [reference_id] + [i for i in range(len(views)) if i != reference_id]
        else:
            anchor = list(range(len(views))) if mode == "g2c" else list(anchor_indices)
            reference_ids = reference_mask.long().argmax(1)
            if not (reference_ids == reference_ids[0]).all():
                raise ValueError("All batch elements must use the same reference index")
            reference = int(reference_ids[0])
            if reference not in anchor:
                raise ValueError("Reference must belong to the anchors")
            order = (
                [reference]
                + [i for i in anchor if i != reference]
                + [i for i in range(len(views)) if i not in anchor]
            )
        images = self.normalize_images(torch.stack([views[i]["img"] for i in order], 1))
        restore = torch.argsort(torch.tensor(order, device=images.device))
        with torch.autocast(
            images.device.type,
            dtype=inference_dtype(images.device),
            enabled=images.is_cuda,
        ):
            if mode == "i2p":
                with torch.no_grad():
                    if "img_tokens" in views[0]:
                        prefix = torch.stack([views[i]["img_tokens"] for i in order], 1)
                        raw = self.predict_i2p_from_cache(images, prefix)
                    else:
                        raw = self.base_model(images, ref_view_strategy="first")
            else:
                camera = torch.stack([views[i]["camera_condition"] for i in order], 1)
                depth = torch.stack([views[i]["depth_condition"] for i in order], 1)
                valid = torch.stack([views[i]["depth_condition_valid"] for i in order], 1)
                prefix = (
                    torch.stack([views[i]["img_tokens"] for i in order], 1)
                    if "img_tokens" in views[0]
                    else None
                )
                offload = (
                    mode == "g2c"
                    and images.is_cuda
                    and images.shape[1] > self.g2c_offload_threshold
                )
                if offload and prefix is None:
                    prefix = torch.stack(self.encode_views([views[i] for i in order]), 1)
                prefix_blocks = self.backbone.blocks[: self.alt_start] if offload else []
                try:
                    for block in prefix_blocks:
                        block.cpu()
                    if offload:
                        torch.cuda.empty_cache()
                    features = self.extract_conditioned_features(
                        images, camera, depth, valid, len(anchor), prefix,
                        offload_features=offload,
                    )
                    raw = self.decode_predictions(features, *images.shape[-2:])
                finally:
                    for block in prefix_blocks:
                        block.to(images.device)
        return self.format_predictions(raw, restore)

    def train(self, mode=True):
        if mode:
            raise ValueError("SLAM3RDA3Giant supports evaluation only now")
        return super().train(False)

    @torch.no_grad()
    def fuse_anchor_ffn_input(self, dtype=None):
        """Cache fused anchor FFN weights without modifying native parameters."""
        if self.training:
            raise ValueError(
                "Anchor w12 fusion requires a Giant model in evaluation mode"
            )
        if dtype is None:
            dtype = inference_dtype(next(self.parameters()).device)
        self.fused_anchor_w12 = {}
        for i in self.lora_paths:
            linear = self.backbone.blocks[i].mlp.w12
            adapter = self.anchor_lora[self.build_lora_key(i, "mlp.w12")]
            self.fused_anchor_w12[i] = fuse_lora_weight(linear, adapter, dtype)
        return dict(
            layers=len(self.fused_anchor_w12),
            dtype=str(dtype),
            bytes=sum(
                (w.numel() * w.element_size() for w in self.fused_anchor_w12.values())
            ),
        )

    @torch.no_grad()
    def fuse_query_projections(self, dtype=None):
        """Prepare merged query weights; keep native parameters intact."""
        if self.training:
            raise ValueError("Query projection fusion requires evaluation mode")
        if dtype is None:
            dtype = inference_dtype(next(self.parameters()).device)
        self.fused_query_weights = {}
        for i, paths in self.lora_paths.items():
            block = self.backbone.blocks[i]
            weights = {}
            for path in paths:
                linear = block.get_submodule(path)
                adapter = self.query_lora[self.build_lora_key(i, path)]
                weights[path] = fuse_lora_weight(linear, adapter, dtype)
            self.fused_query_weights[i] = weights

    def extract_conditioned_features(
        self,
        images,
        camera,
        depth,
        valid,
        num_anchors,
        prefix=None,
        anchor_cache=None,
        capture=None,
        offload_features=False,
    ):
        backbone = self.backbone
        b, v, _, h, w = images.shape
        if prefix is None:
            with torch.no_grad():
                x = backbone.prepare_tokens_with_masks(images)
                for block in backbone.blocks[: self.alt_start]:
                    x = backbone.process_attention(x, block, "local", pos=None)
        else:
            x = prefix
        local = x
        with torch.autocast(images.device.type, enabled=False):
            camera_tokens = self.build_camera_tokens(camera.float(), num_anchors, (h, w))
        x = torch.cat((camera_tokens.to(x.dtype)[:, :, None], x[:, :, 1:]), 2)
        pos, pos_global = backbone._prepare_rope(b, v, h, w, images.device)
        features = []
        for i in range(self.alt_start, len(backbone.blocks)):
            if i in self.depth_layers:
                delta = self.conditions[str(i)](depth, valid)
                x = torch.cat((x[:, :, :1], x[:, :, 1:] + delta.to(x.dtype)), 2)
            global_attention = i in self.global_layers
            positions = pos_global if global_attention else pos
            adapters = {
                path: (
                    self.anchor_lora[self.build_lora_key(i, path)],
                    self.query_lora[self.build_lora_key(i, path)],
                )
                for path in self.lora_paths[i]
            }
            x = run_da3_decoder_block(
                self.backbone.blocks[i],
                i,
                x,
                num_anchors,
                positions,
                global_attention,
                adapters,
                fused_weight=self.fused_anchor_w12.get(i),
                fused_query_weights=self.fused_query_weights.get(i),
                anchor_kv=anchor_cache.get(i) if anchor_cache is not None else None,
                capture=capture,
                chunk_ffn=self.chunk_ffn,
            )
            if not global_attention:
                local = x
            if capture is None and i in self.out_layers:
                combined = torch.cat((local, x), -1)
                patches = torch.cat(
                    (
                        combined[..., : backbone.embed_dim],
                        backbone.norm(combined[..., backbone.embed_dim :]),
                    ),
                    -1,
                )[:, :, 1:]
                cls = combined[:, :, 0]
                if offload_features:
                    features.append((patches.cpu(), cls.cpu()))
                    del patches, cls, combined
                else:
                    features.append((patches, cls.clone()))
        return features

    def extract_view_features(self, views, num_anchors, *, layers=None, capture=None):
        images = self.normalize_images(torch.stack([v["img"] for v in views], 1))
        camera = torch.stack([v["camera_condition"] for v in views], 1)
        depth = torch.stack([v["depth_condition"] for v in views], 1)
        valid = torch.stack([v["depth_condition_valid"] for v in views], 1)
        prefix = (
            torch.stack([v["img_tokens"] for v in views], 1)
            if "img_tokens" in views[0]
            else None
        )
        return self.extract_conditioned_features(
            images, camera, depth, valid, num_anchors, prefix,
            anchor_cache=layers, capture=capture,
        )

    @torch.inference_mode()
    def prepare_anchor(self, anchor_views, reference_index):
        if self.training or anchor_views[0]["img"].shape[0] != 1:
            raise ValueError(
                "DA3 anchor caching requires evaluation mode and batch size 1"
            )
        order = [reference_index] + [
            i for i in range(len(anchor_views)) if i != reference_index
        ]
        ordered = [anchor_views[i] for i in order]
        h, w = ordered[0]["img"].shape[-2:]
        layers = {}
        with torch.autocast("cuda", dtype=inference_dtype(ordered[0]["img"].device)):
            self.extract_view_features(ordered, len(ordered), capture=layers)
        if set(layers) != set(self.global_layers):
            raise ValueError("DA3 global key/value cache is incomplete")
        return DA3AnchorKV(layers, h, w)

    @torch.inference_mode()
    def register_queries(self, cache, query):
        if self.training or query["img"].shape[-2:] != (cache.height, cache.width):
            raise ValueError(
                "DA3 queries require evaluation mode and the anchor cache resolution"
            )
        with torch.autocast("cuda", dtype=inference_dtype(query["img"].device)):
            features = self.extract_view_features([query], 0, layers=cache.layers)
            raw = self.decode_predictions(features, cache.height, cache.width)
        restore = torch.arange(1, device=query["img"].device)
        return self.format_predictions(raw, restore)[0]


@dataclass
class DA3AnchorKV:
    layers: dict
    height: int
    width: int

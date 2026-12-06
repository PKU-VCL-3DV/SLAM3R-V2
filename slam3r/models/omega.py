import copy
import math
from dataclasses import dataclass

import torch
from torch import nn
from vggt_omega.models.heads.camera_head import _apply_camera_activation
from vggt_omega.models.vggt_omega import VGGTOmega
from vggt_omega.utils.geometry import closed_form_inverse_se3
from vggt_omega.utils.pose_enc import encoding_to_camera

from slam3r.models import inference_dtype

from .layers import (
    GeometryCondition,
    LoRAUpdate,
    bind_omega_projection,
    capture_anchor_kv,
    run_anchor_attention_block,
    run_cached_query_block,
    run_omega_frame_block,
    run_omega_interframe_block,
)


def collect_patch_tokens(views):
    """Cached tokens must match image order and be provided for every view."""
    present = ["img_tokens" in view for view in views]
    if not any(present):
        return None
    if not all(present):
        raise ValueError("img_tokens must be provided for every view or none")
    return torch.stack([view["img_tokens"] for view in views], dim=1)


class SLAM3RVGGTOmega(nn.Module):
    def __init__(self, lora_rank, lora_alpha):
        super().__init__()
        if type(lora_rank) is not int or lora_rank <= 0:
            raise ValueError("lora_rank must be a positive integer")
        if not math.isfinite(lora_alpha) or lora_alpha <= 0:
            raise ValueError("lora_alpha must be finite and positive")
        self.base_model = VGGTOmega(enable_camera=True, enable_depth=True)
        self.base_model.requires_grad_(False)
        self.conditions = nn.ModuleList([GeometryCondition() for _ in range(24)])
        agg = self.base_model.aggregator
        self.query_camera_token = nn.Parameter(
            agg.camera_token[:, 1:2].detach().clone()
        )
        self.query_register_tokens = nn.Parameter(
            agg.register_token[:, 1:2].detach().clone()
        )
        self.anchor_lora = nn.ModuleDict()
        for group in ("frame_blocks", "inter_frame_blocks"):
            for index, block in enumerate(getattr(agg, group)):
                for path in ("attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2"):
                    linear = block.get_submodule(path)
                    key = self.build_lora_key(group, index, path)
                    self.anchor_lora[key] = LoRAUpdate(linear, lora_rank, lora_alpha)
        self.query_lora = copy.deepcopy(self.anchor_lora)

    @staticmethod
    def build_lora_key(group, index, path):
        return f"{group}_{index}_{path.replace('.', '_')}"

    def collect_lora_adapters(self, group, index):
        return {
            path: (
                self.anchor_lora[self.build_lora_key(group, index, path)],
                self.query_lora[self.build_lora_key(group, index, path)],
            )
            for path in ["attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2"]
        }

    def train(self, mode=True):
        if mode:
            raise ValueError("SLAM3RVGGTOmega supports evaluation only now")
        return super().train(False)

    @torch.no_grad()
    def encode_views(self, views):
        """Return normalized DINO patch tokens for each input view."""
        agg = self.base_model.aggregator
        if agg.patch_embed.training or any(
            (p.requires_grad for p in agg.patch_embed.parameters())
        ):
            raise ValueError("Token reuse requires a frozen encoder in eval mode")
        images = (torch.stack([view["img"] for view in views], dim=1) + 1) / 2
        b, v, _, h, w = images.shape
        if h % 16 or w % 16:
            raise ValueError("Image dimensions must be divisible by patch size 16")
        images = ((images - agg._resnet_mean) / agg._resnet_std).reshape(b * v, 3, h, w)
        with torch.autocast(
            device_type=images.device.type,
            dtype=inference_dtype(images.device),
            enabled=images.is_cuda,
        ):
            patches = agg.patch_embed(images)["x_norm_patchtokens"]
        return list(patches.reshape(b, v, *patches.shape[1:]).unbind(1))

    def predict_i2p(self, views, reference_id):
        if len(views) < 2 or not 0 <= reference_id < len(views):
            raise ValueError("I2P requires at least two views and a valid reference_id")
        order = [reference_id] + [i for i in range(len(views)) if i != reference_id]
        images = torch.stack([views[i]["img"] for i in order], dim=1)
        height, width = images.shape[-2:]
        if height % 16 or width % 16:
            raise ValueError(
                "VGGT-Omega image dimensions must be divisible by patch size 16"
            )
        patches = collect_patch_tokens([views[i] for i in order])
        raw = self.base_model(
            (images + 1) / 2, **{} if patches is None else {"patch_tokens": patches}
        )
        with torch.autocast(device_type=images.device.type, enabled=False):
            restore = torch.argsort(torch.tensor(order, device=images.device))
            pose_enc = raw["pose_enc"][:, restore].float()
            depth = raw["depth"][:, restore].float()
            depth_conf = raw["depth_conf"][:, restore].float()
            w2c, intrinsics = encoding_to_camera(pose_enc, (height, width))
            batch_size, num_views = pose_enc.shape[:2]
            c2w = closed_form_inverse_se3(w2c.reshape(-1, 3, 4)).reshape(
                batch_size, num_views, 4, 4
            )
        raw = dict(
            pose=c2w, camera_intrinsics=intrinsics, depthmap=depth, depth_conf=depth_conf
        )
        return self.format_predictions(raw, list(range(num_views)))

    def build_camera_tokens(self, reference_mask, num_anchors):
        agg = self.base_model.aggregator
        roles = (~reference_mask).long()
        camera, registers = (agg.camera_token[0, roles], agg.register_token[0, roles])
        if num_anchors < reference_mask.shape[1]:
            query_mask = ~reference_mask
            query_mask[:, :num_anchors] = False
            mask = query_mask[:, :, None, None]
            camera = torch.where(mask, self.query_camera_token, camera)
            registers = torch.where(mask, self.query_register_tokens, registers)
        return (camera, registers)

    def extract_conditioned_features(
        self,
        images,
        camera,
        depth,
        valid,
        num_anchors,
        reference_mask,
        patch_tokens=None,
    ):
        agg = self.base_model.aggregator
        b, v, _, h, w = images.shape
        images = ((images - agg._resnet_mean) / agg._resnet_std).reshape(b * v, 3, h, w)
        with torch.no_grad():
            patches = (
                agg.patch_embed(images)["x_norm_patchtokens"]
                if patch_tokens is None
                else patch_tokens
            )
            rope = agg.rope_embed(H=h // 16, W=w // 16)
        if patch_tokens is not None and patch_tokens.shape != (
            b,
            v,
            h // 16 * (w // 16),
            1024,
        ):
            raise ValueError("Cached patch token shape does not match images")
        patches = patches.reshape(b, v, -1, 1024)
        camera_tokens, registers = self.build_camera_tokens(reference_mask, num_anchors)
        tokens = torch.cat([camera_tokens, registers, patches], dim=2)
        outputs = []
        for layer, condition in enumerate(self.conditions):
            camera_delta, depth_delta = condition(camera, depth, valid)
            tokens = torch.cat(
                [
                    tokens[:, :, :1] + camera_delta[:, :, None],
                    tokens[:, :, 1:17],
                    tokens[:, :, 17:] + depth_delta,
                ],
                dim=2,
            )
            role = "anchor" if num_anchors == v else "joint"
            frame_tokens = run_omega_frame_block(
                agg.frame_blocks[layer],
                tokens,
                num_anchors,
                rope,
                self.collect_lora_adapters("frame_blocks", layer),
                role,
            )
            block = agg.inter_frame_blocks[layer]
            adapters = self.collect_lora_adapters("inter_frame_blocks", layer)
            if agg.inter_frame_attention_types[layer] == "register":
                special = run_omega_interframe_block(
                    block,
                    frame_tokens[:, :, :17],
                    num_anchors,
                    adapters,
                    role,
                )
                tokens = torch.cat([special, frame_tokens[:, :, 17:]], dim=2)
            else:
                tokens = run_omega_interframe_block(
                    block, frame_tokens, num_anchors, adapters, role
                )
            outputs.append(
                torch.cat([frame_tokens, tokens], dim=-1)
                if layer in agg.cached_layer_indices
                else None
            )
        return outputs

    def extract_view_features(self, views, anchor_indices, reference_mask):
        order = list(anchor_indices) + [
            i for i in range(len(views)) if i not in anchor_indices
        ]
        num_anchors = len(anchor_indices)
        if sorted(order) != list(range(len(views))) or not 0 < num_anchors <= len(views):
            raise ValueError(
                "anchor_indices must contain distinct valid indices and at least one anchor"
            )
        ordered = [views[i] for i in order]
        images = (torch.stack([v["img"] for v in ordered], dim=1) + 1) / 2
        b, v, _, h, w = images.shape
        if h % 16 or w % 16:
            raise ValueError("Image dimensions must be divisible by 16")
        camera = torch.stack([v["camera_condition"] for v in ordered], dim=1)
        depth = torch.stack([v["depth_condition"] for v in ordered], dim=1)
        valid = torch.stack([v["depth_condition_valid"] for v in ordered], dim=1)
        if reference_mask.dtype != torch.bool or reference_mask.shape != (b, v):
            raise ValueError("reference_mask must be a BoolTensor of shape [B, V]")
        reference_mask = reference_mask.to(images.device)[:, order]
        if not reference_mask.any(dim=1).all():
            raise ValueError("Each sample requires at least one anchor")
        if not camera[..., 9:11][reference_mask].bool().all():
            raise ValueError("Anchors require valid translation and rotation conditions")
        features = self.extract_conditioned_features(
            images,
            camera,
            depth,
            valid,
            num_anchors,
            reference_mask,
            patch_tokens=collect_patch_tokens(ordered),
        )
        return features, images, order

    def decode_predictions(self, features, images, num_anchors, camera_cache=None):
        batch, views, _, height, width = images.shape
        with torch.autocast(device_type=images.device.type, enabled=False):
            head = self.base_model.camera_head
            if camera_cache is None:
                special = head.token_norm(features[-1][:, :, :17].float())
                for block in head.trunk:
                    special = run_anchor_attention_block(block, special, num_anchors)
                pose_enc = _apply_camera_activation(
                    head.camera_branch(head.trunk_norm(special[:, :, 0]))
                )
            else:
                special = head.token_norm(features[-1][:, :, :17].float())[:, 0]
                for block, (anchor_key, anchor_value) in zip(head.trunk, camera_cache):
                    special = run_cached_query_block(
                        block, special, anchor_key, anchor_value
                    )
                pose_enc = _apply_camera_activation(
                    head.camera_branch(head.trunk_norm(special[:, 0]))
                )[:, None]
            w2c, intrinsics = encoding_to_camera(pose_enc, (height, width))
            c2w = closed_form_inverse_se3(w2c.reshape(-1, 3, 4)).reshape(
                batch, views, 4, 4
            )
            predicted_depth, confidence = self.base_model.dense_head(features, images, 17)
        return dict(
            pose=c2w,
            camera_intrinsics=intrinsics,
            depthmap=predicted_depth,
            depth_conf=confidence,
        )

    def format_predictions(self, raw, order):
        predictions = [None] * len(order)
        for index, original_id in enumerate(order):
            predictions[original_id] = {
                key: value[:, index] for key, value in raw.items()
            }
        return predictions

    def predict_conditioned(self, views, anchor_indices, reference_mask):
        features, images, order = self.extract_view_features(
            views, anchor_indices, reference_mask
        )
        raw = self.decode_predictions(features, images, len(anchor_indices))
        return self.format_predictions(raw, order)

    @torch.inference_mode()
    def forward(
        self, views, *, mode, reference_id=None, anchor_indices=None, reference_mask=None
    ):
        if mode == "i2p":
            if (
                reference_id is None
                or reference_mask is not None
                or anchor_indices is not None
            ):
                raise ValueError(
                    "I2P requires reference_id, without anchor_indices or reference_mask"
                )
            with torch.no_grad():
                return self.predict_i2p(views, reference_id)
        if mode == "g2c":
            if (
                not views
                or reference_mask is None
                or reference_id is not None
                or (anchor_indices is not None)
            ):
                raise ValueError(
                    "G2C requires nonempty views and reference_mask, without reference_id/anchor_indices"
                )
            return self.predict_conditioned(
                views,
                anchor_indices=tuple(range(len(views))),
                reference_mask=reference_mask,
            )
        if mode == "l2w":
            if (
                not views
                or reference_mask is None
                or reference_id is not None
                or (anchor_indices is None)
            ):
                raise ValueError(
                    "L2W requires views, anchor_indices and reference_mask, without reference_id"
                )
            anchor_ids = tuple(anchor_indices)
            if (
                not 0 < len(anchor_ids) < len(views)
                or any(
                    (type(i) is not int or not 0 <= i < len(views) for i in anchor_ids)
                )
                or len(set(anchor_ids)) != len(anchor_ids)
            ):
                raise ValueError(
                    "L2W anchor_indices must be distinct valid indices with anchors and queries present"
                )
            if reference_mask.dtype != torch.bool or reference_mask.shape != (
                len(views[0]["img"]),
                len(views),
            ):
                raise ValueError(
                    "L2W reference_mask must be a BoolTensor of shape [B, V]"
                )
            query_ids = [i for i in range(len(views)) if i not in anchor_ids]
            if reference_mask[:, query_ids].any():
                raise ValueError("L2W references must belong to anchor frames")
            return self.predict_conditioned(
                views, anchor_indices=anchor_ids, reference_mask=reference_mask
            )
        raise ValueError(f"Unsupported mode={mode!r}; expected i2p, g2c or l2w")

    @torch.inference_mode()
    def prepare_anchor(self, anchor_views, reference_index):
        """Cache fixed anchors for subsequent query registration."""
        agg = self.base_model.aggregator
        num_anchors = len(anchor_views)
        height, width = anchor_views[0]["img"].shape[-2:]
        grid = (height // 16, width // 16)
        batch = anchor_views[0]["img"].shape[0]
        device = anchor_views[0]["img"].device
        references = torch.zeros(batch, num_anchors, dtype=torch.bool, device=device)
        references[:, reference_index] = True
        camera_tokens, registers = self.build_camera_tokens(references, num_anchors)
        patches = torch.stack([view["img_tokens"] for view in anchor_views], dim=1)
        tokens = torch.cat([camera_tokens, registers, patches], dim=2)
        camera = torch.stack([view["camera_condition"] for view in anchor_views], dim=1)
        depth = torch.stack([view["depth_condition"] for view in anchor_views], dim=1)
        valid = torch.stack(
            [view["depth_condition_valid"] for view in anchor_views], dim=1
        )
        rope = agg.rope_embed(H=grid[0], W=grid[1])
        layer_cache = []
        with torch.autocast(device_type=device.type, dtype=inference_dtype(device)):
            for layer, condition in enumerate(self.conditions):
                camera_delta, depth_delta = condition(camera, depth, valid)
                tokens = torch.cat(
                    [
                        tokens[:, :, :1] + camera_delta[:, :, None],
                        tokens[:, :, 1:17],
                        tokens[:, :, 17:] + depth_delta,
                    ],
                    dim=2,
                )
                frame_tokens = run_omega_frame_block(
                    agg.frame_blocks[layer],
                    tokens,
                    num_anchors,
                    rope,
                    self.collect_lora_adapters("frame_blocks", layer),
                    "anchor",
                )
                block = agg.inter_frame_blocks[layer]
                register = agg.inter_frame_attention_types[layer] == "register"
                attention_tokens = frame_tokens[:, :, :17] if register else frame_tokens
                project_linear = bind_omega_projection(
                    block,
                    self.collect_lora_adapters("inter_frame_blocks", layer),
                    batch,
                    num_anchors,
                    num_anchors,
                    "anchor",
                )
                layer_cache.append(
                    capture_anchor_kv(
                        block,
                        attention_tokens.flatten(1, 2),
                        project_linear,
                    )
                )
                attended = run_anchor_attention_block(
                    block, attention_tokens, num_anchors, project_linear,
                )
                tokens = (
                    torch.cat([attended, frame_tokens[:, :, 17:]], dim=2)
                    if register
                    else attended
                )
                if layer == len(agg.frame_blocks) - 1:
                    final_special = torch.cat([frame_tokens, tokens], dim=-1)[:, :, :17]
        head = self.base_model.camera_head
        head_cache = []
        with torch.autocast(device_type=device.type, enabled=False):
            special = head.token_norm(final_special.float())
            for index, block in enumerate(head.trunk):
                head_cache.append(capture_anchor_kv(block, special.flatten(1, 2)))
                if index + 1 < len(head.trunk):
                    special = run_anchor_attention_block(block, special, num_anchors)
        return OmegaAnchorKV(
            tuple(layer_cache),
            tuple(head_cache),
            num_anchors,
            height,
            width,
        )

    @torch.inference_mode()
    def register_queries(self, cache, query):
        """Register queries against cached anchor features."""
        agg = self.base_model.aggregator
        image = query["img"]
        batch = image.shape[0]
        references = torch.zeros(
            batch, cache.num_anchors + 1, dtype=torch.bool, device=image.device
        )
        references[:, 0] = True
        camera_tokens, registers = self.build_camera_tokens(references, cache.num_anchors)
        tokens = torch.cat(
            [camera_tokens[:, -1], registers[:, -1], query["img_tokens"]], dim=1
        )
        camera = query["camera_condition"][:, None]
        depth = query["depth_condition"][:, None]
        valid = query["depth_condition_valid"][:, None]
        rope = agg.rope_embed(H=cache.height // 16, W=cache.width // 16)
        features = [None] * len(agg.frame_blocks)
        with torch.autocast(
            device_type=image.device.type, dtype=inference_dtype(image.device)
        ):
            for layer, condition in enumerate(self.conditions):
                camera_delta, depth_delta = condition(camera, depth, valid)
                tokens = torch.cat(
                    [
                        tokens[:, :1] + camera_delta[:, 0, None],
                        tokens[:, 1:17],
                        tokens[:, 17:] + depth_delta[:, 0],
                    ],
                    dim=1,
                )
                frame_tokens = run_omega_frame_block(
                    agg.frame_blocks[layer],
                    tokens[:, None],
                    0,
                    rope,
                    self.collect_lora_adapters("frame_blocks", layer),
                    "query",
                )[:, 0]
                block = agg.inter_frame_blocks[layer]
                project_linear = bind_omega_projection(
                    block,
                    self.collect_lora_adapters("inter_frame_blocks", layer),
                    batch,
                    1,
                    0,
                    "query",
                )
                anchor_key, anchor_value = cache.layers[layer]
                if agg.inter_frame_attention_types[layer] == "register":
                    special = run_cached_query_block(
                        block,
                        frame_tokens[:, :17],
                        anchor_key,
                        anchor_value,
                        project_linear,
                    )
                    tokens = torch.cat([special, frame_tokens[:, 17:]], dim=1)
                else:
                    tokens = run_cached_query_block(
                        block, frame_tokens, anchor_key, anchor_value, project_linear,
                    )
                if layer in agg.cached_layer_indices:
                    features[layer] = torch.cat([frame_tokens, tokens], dim=-1)[:, None]
        images = (image[:, None] + 1) / 2
        raw = self.decode_predictions(
            features, images, cache.num_anchors,
            camera_cache=cache.camera_head,
        )
        return self.format_predictions(raw, [0])[0]


@dataclass
class OmegaAnchorKV:
    layers: tuple
    camera_head: tuple
    num_anchors: int
    height: int
    width: int

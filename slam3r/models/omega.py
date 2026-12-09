import copy
import math
from dataclasses import dataclass

import torch
from torch import nn
from vggt_omega.models.heads.camera_head import _apply_camera_activation
from vggt_omega.models.layers.attention import LinearKMaskedBias
from vggt_omega.models.vggt_omega import VGGTOmega
from vggt_omega.utils.geometry import closed_form_inverse_se3
from vggt_omega.utils.pose_enc import encoding_to_camera

from slam3r.models import inference_dtype

from .layers import (
    GeometryCondition,
    LoRAUpdate,
    bind_omega_projection,
    capture_anchor_kv,
    fuse_lora_weight,
    probe_split_kv_backend,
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


def _linear_effective_bias(linear, dtype):
    if linear.bias is None:
        return None
    if isinstance(linear, LinearKMaskedBias):
        return linear.effective_bias(dtype)
    return linear.bias.detach().to(dtype)


def _cast_omega_linear_conv_weights(module, dtype):
    """Pre-cast Linear/Conv2d weights and biases inside autocast-only blocks to inference dtype."""
    for submodule in module.modules():
        if isinstance(submodule, LinearKMaskedBias):
            masked = submodule.effective_bias(dtype)
            submodule.weight.data = submodule.weight.data.to(dtype)
            if masked is not None:
                submodule.bias.data = masked
                submodule.bias_mask.data = torch.ones_like(masked)
                submodule._cached_bias_key = None
                submodule._cached_masked_bias = None
        elif isinstance(submodule, (nn.Linear, nn.Conv2d)):
            submodule.weight.data = submodule.weight.data.to(dtype)
            if submodule.bias is not None:
                submodule.bias.data = submodule.bias.data.to(dtype)


class SLAM3RVGGTOmega(nn.Module):
    _LORA_PATHS = ("attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2")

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
                for path in self._LORA_PATHS:
                    linear = block.get_submodule(path)
                    key = self.build_lora_key(group, index, path)
                    self.anchor_lora[key] = LoRAUpdate(linear, lora_rank, lora_alpha)
        self.query_lora = copy.deepcopy(self.anchor_lora)
        self._adapters_cache = {
            (group, index): {
                path: (
                    self.anchor_lora[self.build_lora_key(group, index, path)],
                    self.query_lora[self.build_lora_key(group, index, path)],
                )
                for path in self._LORA_PATHS
            }
            for group in ("frame_blocks", "inter_frame_blocks")
            for index in range(len(getattr(agg, group)))
        }
        self.fused_anchor_weights = {}
        self.fused_query_weights = {}
        self.fused_biases = {}
        self._empty_query_deltas = None
        self._tracking_finalized = False

    @staticmethod
    def build_lora_key(group, index, path):
        return f"{group}_{index}_{path.replace('.', '_')}"

    def collect_lora_adapters(self, group, index):
        cache = getattr(self, "_adapters_cache", None)
        if cache is not None and (group, index) in cache:
            return cache[(group, index)]
        return {
            path: (
                self.anchor_lora[self.build_lora_key(group, index, path)],
                self.query_lora[self.build_lora_key(group, index, path)],
            )
            for path in self._LORA_PATHS
        }

    def train(self, mode=True):
        if mode:
            raise ValueError("SLAM3RVGGTOmega supports evaluation only now")
        return super().train(False)

    @torch.no_grad()
    def fuse_projections(self, dtype=None):
        """Fuse all 48x4 anchor and query LoRA projections into inference dtype without modifying base weights."""
        if self.training:
            raise ValueError("Projection fusion requires evaluation mode")
        device = next(self.parameters()).device
        if dtype is None:
            dtype = inference_dtype(device)
        agg = self.base_model.aggregator
        self.fused_anchor_weights = {}
        self.fused_query_weights = {}
        self.fused_biases = {}
        for group in ("frame_blocks", "inter_frame_blocks"):
            for index, block in enumerate(getattr(agg, group)):
                a_weights, q_weights, biases = {}, {}, {}
                for path in self._LORA_PATHS:
                    linear = block.get_submodule(path)
                    key = self.build_lora_key(group, index, path)
                    a_weights[path] = fuse_lora_weight(
                        linear, self.anchor_lora[key], dtype
                    )
                    q_weights[path] = fuse_lora_weight(
                        linear, self.query_lora[key], dtype
                    )
                    biases[path] = _linear_effective_bias(linear, dtype)
                self.fused_anchor_weights[(group, index)] = a_weights
                self.fused_query_weights[(group, index)] = q_weights
                self.fused_biases[(group, index)] = biases

    @torch.no_grad()
    def finalize_for_tracking(self, dtype=None, compile_mode="none"):
        """Finalize lossless inference optimizations after initial I2P: fuse all 192 LoRA projections,
        pre-cast autocast-only weights, precompute constant empty GeometryCondition deltas, and free
        dead FP32 base/LoRA copies (net ~0.8-2.6 GB VRAM reduction)."""
        if self._tracking_finalized:
            return
        device = next(self.parameters()).device
        if device.type != "cuda":
            self._tracking_finalized = True
            return
        if dtype is None:
            dtype = inference_dtype(device)

        # 1. Fuse all anchor & query projections in inference dtype.
        self.fuse_projections(dtype)

        # 2. Pre-cast patch_embed & GeometryCondition Linear/Conv2d weights (autocast-only).
        agg = self.base_model.aggregator
        _cast_omega_linear_conv_weights(agg.patch_embed, dtype)
        _cast_omega_linear_conv_weights(self.conditions, dtype)

        # 3. Precompute exact empty-condition query deltas (constant [1, 1, 1024] per layer).
        zero_cam = torch.zeros(1, 1, 12, device=device, dtype=torch.float32)
        zero_depth = torch.zeros(1, 1, 16, 16, device=device, dtype=torch.float32)
        zero_valid = torch.zeros(1, 1, 16, 16, device=device, dtype=torch.bool)
        deltas = []
        with torch.autocast(device_type=device.type, dtype=dtype):
            for condition in self.conditions:
                cam_d, dep_d = condition(zero_cam, zero_depth, zero_valid)
                deltas.append((cam_d[:, 0, None].contiguous(), dep_d[:, 0].contiguous()))
        self._empty_query_deltas = tuple(deltas)
        self._empty_query_delta_full_cache = {}

        # 4. Free dead FP32 base linear weights & LoRA adapters on frame/inter_frame blocks.
        empty_param = torch.empty(0, device=device, dtype=dtype)
        for group in ("frame_blocks", "inter_frame_blocks"):
            for index, block in enumerate(getattr(agg, group)):
                for path in self._LORA_PATHS:
                    linear = block.get_submodule(path)
                    linear.weight = nn.Parameter(
                        empty_param.clone(), requires_grad=False
                    )
                    key = self.build_lora_key(group, index, path)
                    for bank in (self.anchor_lora, self.query_lora):
                        adapter = bank[key]
                        adapter.a.weight = nn.Parameter(
                            empty_param.clone(), requires_grad=False
                        )
                        adapter.b.weight = nn.Parameter(
                            empty_param.clone(), requires_grad=False
                        )

        # 5. Probe verified Split-KV Flash/cuDNN backend before any torch.compile.
        probe_split_kv_backend(device, dtype)

        torch.cuda.empty_cache()
        self._tracking_finalized = True

        if compile_mode and compile_mode != "none":
            self._apply_compile(compile_mode)

    def _apply_compile(self, compile_mode):
        self.encode_uint8_batch = torch.compile(
            self.encode_uint8_batch, mode=compile_mode
        )
        self._run_cached_query_decoder = torch.compile(
            self._run_cached_query_decoder, mode=compile_mode
        )
        self.base_model.dense_head = torch.compile(
            self.base_model.dense_head, mode="default"
        )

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

    @torch.no_grad()
    def encode_uint8_batch(self, images_uint8):
        """Encode a batch [B, 3, H, W] of uint8 RGB images directly on GPU without CPU float round-trip."""
        agg = self.base_model.aggregator
        b, _, h, w = images_uint8.shape
        if h % 16 or w % 16:
            raise ValueError("Image dimensions must be divisible by patch size 16")
        images = images_uint8.float().div_(127.5).sub_(1.0).add_(1.0).mul_(0.5)
        images = (images - agg._resnet_mean[0]) / agg._resnet_std[0]
        with torch.autocast(
            device_type=images.device.type,
            dtype=inference_dtype(images.device),
            enabled=images.is_cuda,
        ):
            patches = agg.patch_embed(images)["x_norm_patchtokens"]
        return patches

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
        *,
        image_hw=None,
    ):
        agg = self.base_model.aggregator
        if patch_tokens is None:
            b, v, _, h, w = images.shape
            images_norm = ((images - agg._resnet_mean) / agg._resnet_std).reshape(
                b * v, 3, h, w
            )
            with torch.no_grad():
                patches = agg.patch_embed(images_norm)["x_norm_patchtokens"]
        else:
            b, v = patch_tokens.shape[:2]
            h, w = image_hw if image_hw is not None else images.shape[-2:]
            if patch_tokens.shape != (b, v, (h // 16) * (w // 16), 1024):
                raise ValueError("Cached patch token shape does not match images")
            patches = patch_tokens
        with torch.no_grad():
            rope = agg.rope_embed(H=h // 16, W=w // 16)
        patches = patches.reshape(b, v, -1, 1024)
        camera_tokens, registers = self.build_camera_tokens(reference_mask, num_anchors)
        tokens = torch.cat([camera_tokens, registers, patches], dim=2)
        outputs = []
        fused_anchor_all = getattr(self, "fused_anchor_weights", {})
        fused_query_all = getattr(self, "fused_query_weights", {})
        fused_biases_all = getattr(self, "fused_biases", {})
        role = "anchor" if num_anchors == v else "joint"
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
            f_key = ("frame_blocks", layer)
            frame_tokens = run_omega_frame_block(
                agg.frame_blocks[layer],
                tokens,
                num_anchors,
                rope,
                self.collect_lora_adapters("frame_blocks", layer),
                role,
                fused_anchor=fused_anchor_all.get(f_key),
                fused_query=fused_query_all.get(f_key),
                fused_biases=fused_biases_all.get(f_key),
            )
            i_key = ("inter_frame_blocks", layer)
            block = agg.inter_frame_blocks[layer]
            adapters = self.collect_lora_adapters("inter_frame_blocks", layer)
            if agg.inter_frame_attention_types[layer] == "register":
                special = run_omega_interframe_block(
                    block,
                    frame_tokens[:, :, :17],
                    num_anchors,
                    adapters,
                    role,
                    fused_anchor=fused_anchor_all.get(i_key),
                    fused_query=fused_query_all.get(i_key),
                    fused_biases=fused_biases_all.get(i_key),
                )
                tokens = torch.cat([special, frame_tokens[:, :, 17:]], dim=2)
            else:
                tokens = run_omega_interframe_block(
                    block,
                    frame_tokens,
                    num_anchors,
                    adapters,
                    role,
                    fused_anchor=fused_anchor_all.get(i_key),
                    fused_query=fused_query_all.get(i_key),
                    fused_biases=fused_biases_all.get(i_key),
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
        patches = collect_patch_tokens(ordered)
        if patches is not None:
            b, v = patches.shape[:2]
            h, w = ordered[0]["img"].shape[-2:]
            device = patches.device
            images = torch.empty((1,), device=device).expand(b, v, 3, h, w)
        else:
            images = (torch.stack([v["img"] for v in ordered], dim=1) + 1) / 2
            b, v, _, h, w = images.shape
            device = images.device
        if h % 16 or w % 16:
            raise ValueError("Image dimensions must be divisible by patch size 16")
        camera = torch.stack([v["camera_condition"] for v in ordered], dim=1)
        depth = torch.stack([v["depth_condition"] for v in ordered], dim=1)
        valid = torch.stack([v["depth_condition_valid"] for v in ordered], dim=1)
        if reference_mask.dtype != torch.bool or reference_mask.shape != (b, v):
            raise ValueError("reference_mask must be a BoolTensor of shape [B, V]")
        reference_mask = reference_mask.to(device)[:, order]
        if not reference_mask.any(dim=1).all():
            raise ValueError("Each sample requires at least one anchor")
        if not camera[..., 9:11][reference_mask].bool().all():
            raise ValueError("Anchors require valid translation and rotation conditions")
        features = self.extract_conditioned_features(
            images if patches is None else None,
            camera,
            depth,
            valid,
            num_anchors,
            reference_mask,
            patch_tokens=patches,
            image_hw=(h, w),
        )
        return features, images, order

    def decode_predictions(
        self, features, images, num_anchors, camera_cache=None, *, query_only=False
    ):
        batch, views, _, height, width = images.shape
        with torch.autocast(device_type=images.device.type, enabled=False):
            head = self.base_model.camera_head
            if camera_cache is None:
                special = head.token_norm(features[-1][:, :, :17].float())
                for block in head.trunk:
                    special = run_anchor_attention_block(block, special, num_anchors)
                cam_tokens = (
                    special[:, num_anchors:, 0] if query_only else special[:, :, 0]
                )
                pose_enc = _apply_camera_activation(
                    head.camera_branch(head.trunk_norm(cam_tokens))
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
            out_views = pose_enc.shape[1]
            w2c, intrinsics = encoding_to_camera(pose_enc, (height, width))
            c2w = closed_form_inverse_se3(w2c.reshape(-1, 3, 4)).reshape(
                batch, out_views, 4, 4
            )
            if query_only and camera_cache is None:
                dense_features = [
                    f[:, num_anchors:] if f is not None else None for f in features
                ]
                dense_images = images[:, num_anchors:]
            else:
                dense_features = features
                dense_images = images
            predicted_depth, confidence = self.base_model.dense_head(
                dense_features, dense_images, 17
            )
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

    def predict_conditioned(
        self, views, anchor_indices, reference_mask, *, query_only=False
    ):
        first = views[0]
        device = (
            first["img_tokens"].device
            if "img_tokens" in first
            else first["img"].device
        )
        with torch.autocast(
            device_type=device.type,
            dtype=inference_dtype(device),
            enabled=device.type == "cuda",
        ):
            features, images, order = self.extract_view_features(
                views, anchor_indices, reference_mask
            )
        raw = self.decode_predictions(
            features, images, len(anchor_indices), query_only=query_only
        )
        if query_only:
            num_queries = len(views) - len(anchor_indices)
            return self.format_predictions(raw, list(range(num_queries)))
        return self.format_predictions(raw, order)

    @torch.inference_mode()
    def forward(
        self,
        views,
        *,
        mode,
        reference_id=None,
        anchor_indices=None,
        reference_mask=None,
        query_only=False,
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
            batch_dim = (
                len(views[0]["img_tokens"])
                if "img_tokens" in views[0]
                else len(views[0]["img"])
            )
            if reference_mask.dtype != torch.bool or reference_mask.shape != (
                batch_dim,
                len(views),
            ):
                raise ValueError(
                    "L2W reference_mask must be a BoolTensor of shape [B, V]"
                )
            query_ids = [i for i in range(len(views)) if i not in anchor_ids]
            if reference_mask[:, query_ids].any():
                raise ValueError("L2W references must belong to anchor frames")
            return self.predict_conditioned(
                views,
                anchor_indices=anchor_ids,
                reference_mask=reference_mask,
                query_only=query_only,
            )
        raise ValueError(f"Unsupported mode={mode!r}; expected i2p, g2c or l2w")

    @torch.inference_mode()
    def prepare_anchor(self, anchor_views, reference_index):
        """Cache fixed anchors for subsequent query registration."""
        agg = self.base_model.aggregator
        num_anchors = len(anchor_views)
        first = anchor_views[0]
        height, width = (
            first["img"].shape[-2:]
            if "img" in first
            else first["depth_condition"].shape[-2:]
        )
        grid = (height // 16, width // 16)
        patches = torch.stack([view["img_tokens"] for view in anchor_views], dim=1)
        batch = patches.shape[0]
        device = patches.device
        references = torch.zeros(batch, num_anchors, dtype=torch.bool, device=device)
        references[:, reference_index] = True
        camera_tokens, registers = self.build_camera_tokens(references, num_anchors)
        tokens = torch.cat([camera_tokens, registers, patches], dim=2)
        camera = torch.stack([view["camera_condition"] for view in anchor_views], dim=1)
        depth = torch.stack([view["depth_condition"] for view in anchor_views], dim=1)
        valid = torch.stack(
            [view["depth_condition_valid"] for view in anchor_views], dim=1
        )
        rope = agg.rope_embed(H=grid[0], W=grid[1])
        layer_cache = []
        fused_anchor_all = getattr(self, "fused_anchor_weights", {})
        fused_biases_all = getattr(self, "fused_biases", {})
        last_layer = len(agg.frame_blocks) - 1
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
                f_key = ("frame_blocks", layer)
                f_fused = fused_anchor_all.get(f_key)
                frame_tokens = run_omega_frame_block(
                    agg.frame_blocks[layer],
                    tokens,
                    num_anchors,
                    rope,
                    None if f_fused is not None else self.collect_lora_adapters("frame_blocks", layer),
                    "anchor",
                    fused_anchor=f_fused,
                    fused_biases=fused_biases_all.get(f_key),
                )
                i_key = ("inter_frame_blocks", layer)
                i_fused = fused_anchor_all.get(i_key)
                block = agg.inter_frame_blocks[layer]
                register = agg.inter_frame_attention_types[layer] == "register"
                attention_tokens = frame_tokens[:, :, :17] if register else frame_tokens
                is_last = layer == last_layer
                attended, kv = run_omega_interframe_block(
                    block,
                    attention_tokens,
                    num_anchors,
                    None if i_fused is not None else self.collect_lora_adapters("inter_frame_blocks", layer),
                    "anchor",
                    fused_anchor=i_fused,
                    fused_biases=fused_biases_all.get(i_key),
                    capture_kv=True,
                    output_token_limit=17 if (is_last and not register) else None,
                )
                layer_cache.append(kv)
                if is_last:
                    final_special = torch.cat(
                        [frame_tokens[:, :, :17], attended], dim=-1
                    )
                else:
                    tokens = (
                        torch.cat([attended, frame_tokens[:, :, 17:]], dim=2)
                        if register
                        else attended
                    )
        head = self.base_model.camera_head
        head_cache = []
        with torch.autocast(device_type=device.type, enabled=False):
            special = head.token_norm(final_special.float())
            for index, block in enumerate(head.trunk):
                if index + 1 < len(head.trunk):
                    special, kv = run_anchor_attention_block(
                        block, special, num_anchors, capture_kv=True
                    )
                    head_cache.append(kv)
                else:
                    head_cache.append(capture_anchor_kv(block, special.flatten(1, 2)))
        return OmegaAnchorKV(
            tuple(layer_cache),
            tuple(head_cache),
            num_anchors,
            height,
            width,
        )

    def _run_cached_query_decoder(self, img_tokens, cache_layers, height, width):
        """Fast, torch.compile-friendly 24-layer query decoder for empty-condition queries."""
        agg = self.base_model.aggregator
        batch = img_tokens.shape[0]
        camera_tok = self.query_camera_token[:, 0].expand(batch, -1, -1)
        reg_tok = self.query_register_tokens[:, 0].expand(batch, -1, -1)
        tokens = torch.cat([camera_tok, reg_tok, img_tokens], dim=1)
        rope = agg.rope_embed(H=height // 16, W=width // 16)
        features = [None] * len(agg.frame_blocks)
        fused_query_all = getattr(self, "fused_query_weights", {})
        fused_biases_all = getattr(self, "fused_biases", {})
        empty_deltas = self._empty_query_deltas
        num_patches = img_tokens.shape[1]
        delta_cache = getattr(self, "_empty_query_delta_full_cache", None)
        full_deltas = None
        if delta_cache is not None:
            delta_dtype = empty_deltas[0][0].dtype
            cache_key = (num_patches, tokens.device, delta_dtype)
            full_deltas = delta_cache.get(cache_key)
            if full_deltas is None:
                zeros_reg = torch.zeros(
                    1, 16, tokens.shape[-1], device=tokens.device, dtype=delta_dtype
                )
                full_deltas = tuple(
                    torch.cat(
                        (
                            cam_d.to(delta_dtype),
                            zeros_reg,
                            dep_d.to(delta_dtype).expand(1, num_patches, -1),
                        ),
                        dim=1,
                    ).contiguous()
                    for cam_d, dep_d in empty_deltas
                )
                delta_cache[cache_key] = full_deltas
        for layer in range(len(agg.frame_blocks)):
            if full_deltas is not None:
                tokens = tokens + full_deltas[layer]
            else:
                cam_d, dep_d = empty_deltas[layer]
                tokens = torch.cat(
                    [
                        tokens[:, :1] + cam_d,
                        tokens[:, 1:17],
                        tokens[:, 17:] + dep_d,
                    ],
                    dim=1,
                )
            f_key = ("frame_blocks", layer)
            f_fused = fused_query_all.get(f_key)
            frame_tokens = run_omega_frame_block(
                agg.frame_blocks[layer],
                tokens[:, None],
                0,
                rope,
                None if f_fused is not None else self.collect_lora_adapters("frame_blocks", layer),
                "query",
                fused_query=f_fused,
                fused_biases=fused_biases_all.get(f_key),
            )[:, 0]
            i_key = ("inter_frame_blocks", layer)
            i_fused = fused_query_all.get(i_key)
            block = agg.inter_frame_blocks[layer]
            project_linear = bind_omega_projection(
                block,
                None if i_fused is not None else self.collect_lora_adapters("inter_frame_blocks", layer),
                batch,
                1,
                0,
                "query",
                fused_query=i_fused,
                fused_biases=fused_biases_all.get(i_key),
            )
            anchor_key, anchor_value = cache_layers[layer]
            if agg.inter_frame_attention_types[layer] == "register":
                special = run_cached_query_block(
                    block,
                    frame_tokens[:, :17].contiguous(),
                    anchor_key,
                    anchor_value,
                    project_linear,
                )
                tokens = torch.cat([special, frame_tokens[:, 17:]], dim=1)
            else:
                tokens = run_cached_query_block(
                    block, frame_tokens, anchor_key, anchor_value, project_linear
                )
            if layer in agg.cached_layer_indices:
                features[layer] = torch.cat([frame_tokens, tokens], dim=-1)[:, None]
        return features

    @torch.inference_mode()
    def register_queries(self, cache, query, *, empty_query_conditions=False):
        """Register queries against cached anchor features."""
        agg = self.base_model.aggregator
        img_tokens = query["img_tokens"]
        batch = img_tokens.shape[0]
        device = img_tokens.device
        if empty_query_conditions and self._empty_query_deltas is not None:
            agg.rope_embed(H=cache.height // 16, W=cache.width // 16)
        with torch.autocast(
            device_type=device.type, dtype=inference_dtype(device)
        ):
            if empty_query_conditions and self._empty_query_deltas is not None:
                features = self._run_cached_query_decoder(
                    img_tokens, cache.layers, cache.height, cache.width
                )
            else:
                references = torch.zeros(
                    batch, cache.num_anchors + 1, dtype=torch.bool, device=device
                )
                references[:, 0] = True
                camera_tokens, registers = self.build_camera_tokens(
                    references, cache.num_anchors
                )
                tokens = torch.cat(
                    [camera_tokens[:, -1], registers[:, -1], img_tokens], dim=1
                )
                camera = query["camera_condition"][:, None]
                depth = query["depth_condition"][:, None]
                valid = query["depth_condition_valid"][:, None]
                rope = agg.rope_embed(H=cache.height // 16, W=cache.width // 16)
                features = [None] * len(agg.frame_blocks)
                fused_query_all = getattr(self, "fused_query_weights", {})
                fused_biases_all = getattr(self, "fused_biases", {})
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
                    f_key = ("frame_blocks", layer)
                    frame_tokens = run_omega_frame_block(
                        agg.frame_blocks[layer],
                        tokens[:, None],
                        0,
                        rope,
                        self.collect_lora_adapters("frame_blocks", layer),
                        "query",
                        fused_query=fused_query_all.get(f_key),
                        fused_biases=fused_biases_all.get(f_key),
                    )[:, 0]
                    i_key = ("inter_frame_blocks", layer)
                    block = agg.inter_frame_blocks[layer]
                    project_linear = bind_omega_projection(
                        block,
                        self.collect_lora_adapters("inter_frame_blocks", layer),
                        batch,
                        1,
                        0,
                        "query",
                        fused_query=fused_query_all.get(i_key),
                        fused_biases=fused_biases_all.get(i_key),
                    )
                    anchor_key, anchor_value = cache.layers[layer]
                    if agg.inter_frame_attention_types[layer] == "register":
                        special = run_cached_query_block(
                            block,
                            frame_tokens[:, :17].contiguous(),
                            anchor_key,
                            anchor_value,
                            project_linear,
                        )
                        tokens = torch.cat([special, frame_tokens[:, 17:]], dim=1)
                    else:
                        tokens = run_cached_query_block(
                            block,
                            frame_tokens,
                            anchor_key,
                            anchor_value,
                            project_linear,
                        )
                    if layer in agg.cached_layer_indices:
                        features[layer] = torch.cat([frame_tokens, tokens], dim=-1)[
                            :, None
                        ]
        dummy_images = torch.empty((1,), device=device).expand(
            batch, 1, 3, cache.height, cache.width
        )
        raw = self.decode_predictions(
            features,
            dummy_images,
            cache.num_anchors,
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

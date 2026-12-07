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
    probe_split_kv_backend,
    run_da3_decoder_block,
)


def _cast_linear_conv_weights(module, dtype):
    """Pre-cast Linear/Conv2d weights and biases inside autocast-only blocks to inference dtype."""
    for submodule in module.modules():
        if isinstance(submodule, (nn.Linear, nn.Conv2d)):
            submodule.weight.data = submodule.weight.data.to(dtype)
            if submodule.bias is not None:
                submodule.bias.data = submodule.bias.data.to(dtype)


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
        self.global_layer_set = set(self.global_layers)
        self.depth_layers = tuple(
            (max(self.alt_start, i - 1) for i in self.global_layers)
        )
        self.depth_layer_set = set(self.depth_layers)
        self.out_layers = tuple(config.net.out_layers)
        self.out_layer_set = set(self.out_layers)
        self.conditions = nn.ModuleDict(
            {str(i): DepthCondition(self.backbone.embed_dim) for i in self.depth_layers}
        )
        self.anchor_lora = nn.ModuleDict()
        self.lora_paths = {}
        self._decoder_linears = {}
        self._decoder_adapters = {}
        for i in range(self.alt_start, len(self.backbone.blocks)):
            block = self.backbone.blocks[i]
            paths = ("attn.qkv", "attn.proj", "mlp.w12", "mlp.w3")
            self.lora_paths[i] = list(paths)
            self._decoder_linears[i] = {
                path: block.get_submodule(path) for path in paths
            }
            for path in paths:
                self.anchor_lora[self.build_lora_key(i, path)] = LoRAUpdate(
                    self._decoder_linears[i][path], lora_rank, lora_alpha
                )
        self.query_lora = copy.deepcopy(self.anchor_lora)
        for i, paths in self.lora_paths.items():
            self._decoder_adapters[i] = {
                path: (
                    self.anchor_lora[self.build_lora_key(i, path)],
                    self.query_lora[self.build_lora_key(i, path)],
                )
                for path in paths
            }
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
        self.fused_anchor_weights = {}
        self.fused_query_weights = {}
        self.fused_biases = {}
        self.chunk_ffn = True
        self.g2c_offload_threshold = 128
        self._tracking_finalized = False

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

    @torch.no_grad()
    def encode_uint8_batch(self, images_uint8):
        """Encode a batch [B, 3, H, W] of uint8 RGB images directly on GPU without CPU float round-trip."""
        images = images_uint8.float().div_(127.5).sub_(1.0)
        images = self.normalize_images(images[:, None])
        with torch.autocast(
            images.device.type,
            dtype=inference_dtype(images.device),
            enabled=images.is_cuda,
        ):
            x = self.backbone.prepare_tokens_with_masks(images)
            for block in self.backbone.blocks[: self.alt_start]:
                x = self.backbone.process_attention(x, block, "local", pos=None)
        return x[:, 0]

    def build_camera_tokens(self, camera, num_anchors, image_hw):
        b, v = camera.shape[:2]
        h, w = image_hw
        if num_anchors:
            if not camera[:, :num_anchors, 9:].bool().all():
                raise ValueError("Anchor views require complete camera conditions")
            ext = torch.eye(4, device=camera.device).expand(b, v, 4, 4).clone()
            ext[:, :num_anchors, :3, :3] = quat_to_mat(camera[:, :num_anchors, 3:7])
            ext[:, :num_anchors, :3, 3] = camera[:, :num_anchors, :3]
            intrinsic = torch.eye(3, device=camera.device).expand(b, v, 3, 3).clone()
            intrinsic[..., 0, 0] = camera[..., 7] * w
            intrinsic[..., 1, 1] = camera[..., 8] * w
            intrinsic[..., 0, 2], intrinsic[..., 1, 2] = (w / 2, h / 2)
            anchor = self.base_model.cam_enc(
                ext[:, :num_anchors], intrinsic[:, :num_anchors], image_hw
            )
            if num_anchors == v:
                return anchor
        else:
            anchor = camera.new_empty(b, 0, self.backbone.embed_dim)
            ext = None
            intrinsic = None

        key = self.query_camera_token.expand(b, v - num_anchors, -1).clone()
        supplied = camera[:, num_anchors:, 11].bool()
        if supplied.any():
            if ext is None:
                ext = torch.eye(4, device=camera.device).expand(b, v, 4, 4).clone()
                intrinsic = torch.eye(3, device=camera.device).expand(b, v, 3, 3).clone()
                intrinsic[..., 0, 0] = camera[..., 7] * w
                intrinsic[..., 1, 1] = camera[..., 8] * w
                intrinsic[..., 0, 2], intrinsic[..., 1, 2] = (w / 2, h / 2)
            ke = ext[:, num_anchors:][supplied][:, None]
            ki = intrinsic[:, num_anchors:][supplied][:, None]
            key[supplied] = self.base_model.cam_enc(ke, ki, image_hw)[:, 0]
        return key if num_anchors == 0 else torch.cat((anchor, key), 1)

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
                            c[:, start:stop].to(device).float() if c is not None else None,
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
                head_features = [(p.float(), None) for p, _ in features]
                raw = self.base_model.head(head_features, h, w, patch_start_idx=0)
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
            glob = i in self.global_layer_set
            x = backbone.process_attention(
                x,
                backbone.blocks[i],
                "global" if glob else "local",
                pos=pos_global if glob else pos,
            )
            if not glob:
                local = x
            if i in self.out_layer_set:
                patch = torch.cat((local[:, :, 1:], backbone.norm(x[:, :, 1:])), -1)
                cls = (
                    torch.cat((local[:, :, 0], x[:, :, 0]), -1)
                    if i == self.out_layers[-1]
                    else None
                )
                feats.append((patch, cls))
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
        has_prefix = "img_tokens" in views[0]
        image_hw = views[0]["img"].shape[-2:]
        device = (
            views[0]["img_tokens"].device if has_prefix else views[0]["img"].device
        )
        restore = torch.argsort(torch.tensor(order, device=device))
        with torch.autocast(
            device.type,
            dtype=inference_dtype(device),
            enabled=device.type == "cuda",
        ):
            if mode == "i2p":
                images = self.normalize_images(
                    torch.stack([views[i]["img"] for i in order], 1)
                )
                with torch.no_grad():
                    if has_prefix:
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
                    if has_prefix
                    else None
                )
                images = (
                    None
                    if prefix is not None
                    else self.normalize_images(
                        torch.stack([views[i]["img"] for i in order], 1)
                    )
                )
                num_views = len(order)
                offload = (
                    mode == "g2c"
                    and device.type == "cuda"
                    and num_views > self.g2c_offload_threshold
                )
                if offload and prefix is None:
                    prefix = torch.stack(self.encode_views([views[i] for i in order]), 1)
                    images = None
                prefix_blocks = self.backbone.blocks[: self.alt_start] if offload else []
                try:
                    for block in prefix_blocks:
                        block.cpu()
                    if offload:
                        torch.cuda.empty_cache()
                    features = self.extract_conditioned_features(
                        images,
                        camera,
                        depth,
                        valid,
                        len(anchor),
                        prefix,
                        offload_features=offload,
                        image_hw=image_hw,
                        query_only=query_only and mode == "l2w",
                    )
                    raw = self.decode_predictions(features, *image_hw)
                finally:
                    for block in prefix_blocks:
                        block.to(device)
        if query_only and mode == "l2w":
            q_restore = torch.arange(len(views) - len(anchor), device=device)
            return self.format_predictions(raw, q_restore)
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
    def fuse_anchor_projections(self, dtype=None):
        """Merge all anchor LoRA projections (qkv, proj, w12, w3) without modifying native parameters."""
        if self.training:
            raise ValueError("Anchor projection fusion requires evaluation mode")
        if dtype is None:
            dtype = inference_dtype(next(self.parameters()).device)
        fused_anchor_w12 = getattr(self, "fused_anchor_w12", {})
        self.fused_anchor_weights = {}
        for i, paths in self.lora_paths.items():
            block = self.backbone.blocks[i]
            weights = {}
            for path in paths:
                if path == "mlp.w12" and i in fused_anchor_w12 and fused_anchor_w12[i].dtype == dtype:
                    weights[path] = fused_anchor_w12[i]
                else:
                    linear = block.get_submodule(path)
                    adapter = self.anchor_lora[self.build_lora_key(i, path)]
                    weights[path] = fuse_lora_weight(linear, adapter, dtype)
            self.fused_anchor_weights[i] = weights
            if "mlp.w12" in weights:
                fused_anchor_w12[i] = weights["mlp.w12"]
        self.fused_anchor_w12 = fused_anchor_w12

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

    @torch.no_grad()
    def finalize_for_tracking(self, dtype=None, compile_mode="none"):
        """Finalize lossless inference optimizations after initial I2P: fuse all LoRAs, pre-cast
        autocast-only weights, free dead FP32 base/LoRA copies (net ~3 GB VRAM reduction)."""
        if self._tracking_finalized:
            return
        device = next(self.parameters()).device
        if device.type != "cuda":
            self._tracking_finalized = True
            return
        if dtype is None:
            dtype = inference_dtype(device)

        # 1. Fuse all anchor projections (reuses existing fused_anchor_w12 without duplicating).
        self.fuse_anchor_projections(dtype)

        # 2. Pre-cache decoder biases in inference dtype.
        self.fused_biases = {}
        for i, paths in self.lora_paths.items():
            linears = self._decoder_linears[i]
            self.fused_biases[i] = {
                path: (
                    linears[path].bias.detach().to(dtype)
                    if linears[path].bias is not None
                    else None
                )
                for path in paths
            }

        # 3. Release dead FP32 base weights & LoRA adapters on decoder blocks when both roles are fused.
        if self.fused_query_weights:
            empty_param = torch.empty(0, device=device, dtype=dtype)
            for i, paths in self.lora_paths.items():
                linears = self._decoder_linears[i]
                for path in paths:
                    linears[path].weight = nn.Parameter(
                        empty_param.clone(), requires_grad=False
                    )
                    key = self.build_lora_key(i, path)
                    for bank in (self.anchor_lora, self.query_lora):
                        adapter = bank[key]
                        adapter.a.weight = nn.Parameter(
                            empty_param.clone(), requires_grad=False
                        )
                        adapter.b.weight = nn.Parameter(
                            empty_param.clone(), requires_grad=False
                        )
        else:
            # Query fusion disabled: pre-cast base decoder weights and query LoRAs to inference dtype.
            for i, paths in self.lora_paths.items():
                linears = self._decoder_linears[i]
                for path in paths:
                    linears[path].weight.data = linears[path].weight.data.to(dtype)
                    if linears[path].bias is not None:
                        linears[path].bias.data = linears[path].bias.data.to(dtype)
                    key = self.build_lora_key(i, path)
                    for bank in (self.anchor_lora, self.query_lora):
                        adapter = bank[key]
                        adapter.a.weight.data = adapter.a.weight.data.to(dtype)
                        adapter.b.weight.data = adapter.b.weight.data.to(dtype)

        # 4. Pre-cast prefix encoder & DepthCondition Linear/Conv2d weights (autocast-only).
        _cast_linear_conv_weights(self.backbone.patch_embed, dtype)
        for block in self.backbone.blocks[: self.alt_start]:
            _cast_linear_conv_weights(block, dtype)
        _cast_linear_conv_weights(self.conditions, dtype)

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
        # Use mode="default" (Triton fusion without per-shape CUDA Graph pools) on DualDPT
        # because G2C/refinement/online tracking use different view counts.
        self.base_model.head = torch.compile(self.base_model.head, mode="default")

    def _run_cached_query_decoder(self, prefix_tokens, anchor_kv_tuple, h, w):
        """Fast, torch.compile-friendly 27-layer decoder path for cached-anchor empty-condition queries."""
        backbone = self.backbone
        b = prefix_tokens.shape[0]
        x = prefix_tokens[:, None]
        local = x
        camera_tokens = self.query_camera_token.expand(b, 1, -1)
        x = torch.cat((camera_tokens.to(x.dtype)[:, :, None], x[:, :, 1:]), 2)
        rope_grid = (
            (h // backbone.patch_size, w // backbone.patch_size, backbone.patch_start_idx)
            if backbone.rope is not None
            else None
        )
        pos, pos_global = (
            (None, None)
            if rope_grid is not None
            else backbone._prepare_rope(b, 1, h, w, x.device)
        )
        features = []
        last_out_layer = self.out_layers[-1]
        fused_query_all = getattr(self, "fused_query_weights", {})
        fused_biases_all = getattr(self, "fused_biases", {})
        decoder_linears = getattr(self, "_decoder_linears", {})
        decoder_adapters = getattr(self, "_decoder_adapters", {})
        kv_index = 0
        for i in range(self.alt_start, len(backbone.blocks)):
            global_attention = i in self.global_layer_set
            anchor_kv = None
            if global_attention:
                anchor_kv = anchor_kv_tuple[kv_index]
                kv_index += 1
            x = run_da3_decoder_block(
                backbone.blocks[i],
                i,
                x,
                0,
                pos_global if global_attention else pos,
                global_attention,
                decoder_adapters.get(i),
                fused_query_weights=fused_query_all.get(i),
                fused_biases=fused_biases_all.get(i),
                linears=decoder_linears.get(i),
                anchor_kv=anchor_kv,
                chunk_ffn=False,
                rope_grid=rope_grid,
            )
            if not global_attention:
                local = x
            if i in self.out_layer_set:
                patches = torch.cat((local[:, :, 1:], backbone.norm(x[:, :, 1:])), -1)
                cls = (
                    torch.cat((local[:, :, 0], x[:, :, 0]), -1)
                    if i == last_out_layer
                    else None
                )
                features.append((patches, cls))
        return features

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
        *,
        image_hw=None,
        empty_query_conditions=False,
        query_only=False,
    ):
        backbone = self.backbone
        if prefix is None:
            b, v, _, h, w = images.shape
            device = images.device
            with torch.no_grad():
                x = backbone.prepare_tokens_with_masks(images)
                for block in backbone.blocks[: self.alt_start]:
                    x = backbone.process_attention(x, block, "local", pos=None)
        else:
            x = prefix
            b, v = x.shape[:2]
            device = x.device
            h, w = image_hw if image_hw is not None else images.shape[-2:]

        local = x
        if empty_query_conditions and num_anchors == 0:
            camera_tokens = self.query_camera_token.expand(b, v, -1)
        else:
            with torch.autocast(device.type, enabled=False):
                camera_tokens = self.build_camera_tokens(
                    camera.float(), num_anchors, (h, w)
                )
        x = torch.cat((camera_tokens.to(x.dtype)[:, :, None], x[:, :, 1:]), 2)

        rope_grid = (
            (h // backbone.patch_size, w // backbone.patch_size, backbone.patch_start_idx)
            if backbone.rope is not None
            else None
        )
        pos, pos_global = (
            (None, None)
            if rope_grid is not None
            else backbone._prepare_rope(b, v, h, w, device)
        )

        features = []
        last_block_idx = len(backbone.blocks) - 1
        last_out_layer = self.out_layers[-1]
        fused_anchor_all = getattr(self, "fused_anchor_weights", {})
        fused_anchor_w12 = getattr(self, "fused_anchor_w12", {})
        fused_query_all = getattr(self, "fused_query_weights", {})
        fused_biases_all = getattr(self, "fused_biases", {})
        decoder_linears = getattr(self, "_decoder_linears", {})
        decoder_adapters = getattr(self, "_decoder_adapters", {})

        for i in range(self.alt_start, len(backbone.blocks)):
            if i in self.depth_layer_set and num_anchors > 0:
                if num_anchors == v:
                    delta = self.conditions[str(i)](depth, valid)
                    x = torch.cat((x[:, :, :1], x[:, :, 1:] + delta.to(x.dtype)), 2)
                else:
                    delta = self.conditions[str(i)](
                        depth[:, :num_anchors], valid[:, :num_anchors]
                    )
                    anchor_x = torch.cat(
                        (
                            x[:, :num_anchors, :1],
                            x[:, :num_anchors, 1:] + delta.to(x.dtype),
                        ),
                        2,
                    )
                    x = torch.cat((anchor_x, x[:, num_anchors:]), 1)

            global_attention = i in self.global_layer_set
            positions = pos_global if global_attention else pos
            capture_only = capture is not None and i == last_block_idx
            x = run_da3_decoder_block(
                backbone.blocks[i],
                i,
                x,
                num_anchors,
                positions,
                global_attention,
                decoder_adapters.get(i),
                fused_weight=fused_anchor_w12.get(i),
                fused_query_weights=fused_query_all.get(i),
                fused_anchor_weights=fused_anchor_all.get(i),
                fused_biases=fused_biases_all.get(i),
                linears=decoder_linears.get(i),
                anchor_kv=anchor_cache.get(i) if anchor_cache is not None else None,
                capture=capture,
                chunk_ffn=self.chunk_ffn,
                rope_grid=rope_grid,
                capture_only=capture_only,
            )
            if capture_only:
                break
            if not global_attention:
                local = x
            if capture is None and i in self.out_layer_set:
                loc_out = local[:, num_anchors:] if query_only else local
                x_out = x[:, num_anchors:] if query_only else x
                patches = torch.cat((loc_out[:, :, 1:], backbone.norm(x_out[:, :, 1:])), -1)
                cls = (
                    torch.cat((loc_out[:, :, 0], x_out[:, :, 0]), -1)
                    if i == last_out_layer
                    else None
                )
                if offload_features:
                    features.append(
                        (patches.cpu(), cls.cpu() if cls is not None else None)
                    )
                    del patches, cls
                else:
                    features.append((patches, cls))
        return features

    def extract_view_features(
        self,
        views,
        num_anchors,
        *,
        layers=None,
        capture=None,
        image_hw=None,
        empty_query_conditions=False,
    ):
        has_prefix = "img_tokens" in views[0]
        if image_hw is None:
            image_hw = views[0]["img"].shape[-2:]
        prefix = (
            torch.stack([v["img_tokens"] for v in views], 1) if has_prefix else None
        )
        images = (
            None
            if prefix is not None
            else self.normalize_images(torch.stack([v["img"] for v in views], 1))
        )
        if empty_query_conditions and num_anchors == 0:
            camera = depth = valid = None
        else:
            camera = torch.stack([v["camera_condition"] for v in views], 1)
            depth = torch.stack([v["depth_condition"] for v in views], 1)
            valid = torch.stack([v["depth_condition_valid"] for v in views], 1)
        return self.extract_conditioned_features(
            images,
            camera,
            depth,
            valid,
            num_anchors,
            prefix,
            anchor_cache=layers,
            capture=capture,
            image_hw=image_hw,
            empty_query_conditions=empty_query_conditions,
        )

    @torch.inference_mode()
    def prepare_anchor(self, anchor_views, reference_index):
        first = anchor_views[0]
        batch_dim = (
            first["img_tokens"].shape[0]
            if "img_tokens" in first
            else first["img"].shape[0]
        )
        if self.training or batch_dim != 1:
            raise ValueError(
                "DA3 anchor caching requires evaluation mode and batch size 1"
            )
        order = [reference_index] + [
            i for i in range(len(anchor_views)) if i != reference_index
        ]
        ordered = [anchor_views[i] for i in order]
        h, w = (
            ordered[0]["img"].shape[-2:]
            if "img" in ordered[0]
            else ordered[0]["depth_condition"].shape[-2:]
        )
        device = (
            ordered[0]["img_tokens"].device
            if "img_tokens" in ordered[0]
            else ordered[0]["img"].device
        )
        layers = {}
        with torch.autocast("cuda", dtype=inference_dtype(device)):
            self.extract_view_features(
                ordered, len(ordered), capture=layers, image_hw=(h, w)
            )
        if set(layers) != set(self.global_layers):
            raise ValueError("DA3 global key/value cache is incomplete")
        return DA3AnchorKV(layers, h, w)

    @torch.inference_mode()
    def register_queries(self, cache, query, *, empty_query_conditions=False):
        if self.training:
            raise ValueError(
                "DA3 queries require evaluation mode and the anchor cache resolution"
            )
        if "img" in query and query["img"].shape[-2:] != (cache.height, cache.width):
            raise ValueError(
                "DA3 queries require evaluation mode and the anchor cache resolution"
            )
        has_tokens = "img_tokens" in query
        device = query["img_tokens"].device if has_tokens else query["img"].device
        amp_dtype = inference_dtype(device)
        if empty_query_conditions and has_tokens and self.backbone.rope is not None:
            head_dim = self.backbone.embed_dim // self.backbone.num_heads
            grid_h = cache.height // self.backbone.patch_size
            grid_w = cache.width // self.backbone.patch_size
            for rope_dt in (torch.float32, amp_dtype):
                self.backbone.rope.get_cached_2d_sincos(
                    grid_h, grid_w, head_dim, self.backbone.patch_start_idx, device, rope_dt
                )
        with torch.autocast("cuda", dtype=amp_dtype):
            if empty_query_conditions and has_tokens:
                anchor_kv_tuple = tuple(cache.layers[i] for i in self.global_layers)
                features = self._run_cached_query_decoder(
                    query["img_tokens"], anchor_kv_tuple, cache.height, cache.width
                )
            else:
                features = self.extract_view_features(
                    [query],
                    0,
                    layers=cache.layers,
                    image_hw=(cache.height, cache.width),
                    empty_query_conditions=empty_query_conditions,
                )
            raw = self.decode_predictions(features, cache.height, cache.width)
        restore = torch.arange(1, device=device)
        return self.format_predictions(raw, restore)[0]


@dataclass
class DA3AnchorKV:
    layers: dict
    height: int
    width: int

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.


# Implementation of 2D Rotary Position Embeddings (RoPE).

# This module provides a clean implementation of 2D Rotary Position Embeddings,
# which extends the original RoPE concept to handle 2D spatial positions.

# Inspired by:
#         https://github.com/meta-llama/codellama/blob/main/llama/model.py
#         https://github.com/naver-ai/rope-vit


from typing import Dict, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:
    triton = None
    tl = None
    _TRITON_AVAILABLE = False


if _TRITON_AVAILABLE:

    @triton.jit
    def _da3_rope_2d_qk_kernel(
        Q,
        K,
        COS,
        SIN,
        OQ,
        OK,
        H: tl.constexpr,
        N: tl.constexpr,
        D: tl.constexpr,
        HALF: tl.constexpr,
        QUARTER: tl.constexpr,
        QS0,
        QS1,
        QS2,
        KS0,
        KS1,
        KS2,
        PAIRS,
        BLOCK: tl.constexpr,
    ):
        idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        live = idx < PAIRS
        p = idx % HALF
        row = idx // HALF
        token = row % N
        head = (row // N) % H
        batch = row // (N * H)

        a_ch = tl.where(p < QUARTER, p, p + QUARTER)
        b_ch = a_ch + QUARTER

        ang_off = token * D + a_ch
        c = tl.load(COS + ang_off, mask=live, other=1.0).to(tl.float32)
        s = tl.load(SIN + ang_off, mask=live, other=0.0).to(tl.float32)

        q_base = batch * QS0 + head * QS1 + token * QS2
        k_base = batch * KS0 + head * KS1 + token * KS2

        qa = tl.load(Q + q_base + a_ch, mask=live, other=0.0).to(tl.float32)
        qb = tl.load(Q + q_base + b_ch, mask=live, other=0.0).to(tl.float32)
        ka = tl.load(K + k_base + a_ch, mask=live, other=0.0).to(tl.float32)
        kb = tl.load(K + k_base + b_ch, mask=live, other=0.0).to(tl.float32)

        qa_out = qa * c - qb * s
        qb_out = qb * c + qa * s
        ka_out = ka * c - kb * s
        kb_out = kb * c + ka * s

        out_base = row * D
        tl.store(OQ + out_base + a_ch, qa_out, mask=live)
        tl.store(OQ + out_base + b_ch, qb_out, mask=live)
        tl.store(OK + out_base + a_ch, ka_out, mask=live)
        tl.store(OK + out_base + b_ch, kb_out, mask=live)


def _apply_2d_rope_triton_qk(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    b, h, n, d = q.shape
    oq = torch.empty((b, h, n, d), device=q.device, dtype=q.dtype)
    ok = torch.empty((b, h, n, d), device=k.device, dtype=k.dtype)
    half = d // 2
    quarter = d // 4
    pairs = b * h * n * half
    _da3_rope_2d_qk_kernel[(triton.cdiv(pairs, 256),)](
        q,
        k,
        cos,
        sin,
        oq,
        ok,
        h,
        n,
        d,
        half,
        quarter,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        pairs,
        256,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return oq, ok


class PositionGetter:
    """Generates and caches 2D spatial positions for patches in a grid.

    This class efficiently manages the generation of spatial coordinates for patches
    in a 2D grid, caching results to avoid redundant computations.

    Attributes:
        position_cache: Dictionary storing precomputed position tensors for different
            grid dimensions.
    """

    def __init__(self):
        """Initializes the position generator with an empty cache."""
        self.position_cache: Dict[Tuple[int, int], torch.Tensor] = {}

    def __call__(
        self, batch_size: int, height: int, width: int, device: torch.device
    ) -> torch.Tensor:
        """Generates spatial positions for a batch of patches.

        Args:
            batch_size: Number of samples in the batch.
            height: Height of the grid in patches.
            width: Width of the grid in patches.
            device: Target device for the position tensor.

        Returns:
            Tensor of shape (batch_size, height*width, 2) containing y,x coordinates
            for each position in the grid, repeated for each batch item.
        """
        if (height, width) not in self.position_cache:
            y_coords = torch.arange(height, device=device)
            x_coords = torch.arange(width, device=device)
            positions = torch.cartesian_prod(y_coords, x_coords)
            self.position_cache[height, width] = positions

        cached_positions = self.position_cache[height, width]
        return cached_positions.view(1, height * width, 2).expand(batch_size, -1, -1).clone()


class RotaryPositionEmbedding2D(nn.Module):
    """2D Rotary Position Embedding implementation.

    This module applies rotary position embeddings to input tokens based on their
    2D spatial positions. It handles the position-dependent rotation of features
    separately for vertical and horizontal dimensions.

    Args:
        frequency: Base frequency for the position embeddings. Default: 100.0
        scaling_factor: Scaling factor for frequency computation. Default: 1.0

    Attributes:
        base_frequency: Base frequency for computing position embeddings.
        scaling_factor: Factor to scale the computed frequencies.
        frequency_cache: Cache for storing precomputed frequency components.
    """

    def __init__(self, frequency: float = 100.0, scaling_factor: float = 1.0):
        """Initializes the 2D RoPE module."""
        super().__init__()
        self.base_frequency = frequency
        self.scaling_factor = scaling_factor
        self.frequency_cache: Dict[Tuple, Tuple[torch.Tensor, torch.Tensor]] = {}
        self._sincos_2d_cache: Dict[Tuple, Tuple[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]] = {}

    def _compute_frequency_components(
        self, dim: int, seq_len: int, device: torch.device, dtype: torch.dtype
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Computes frequency components for rotary embeddings.

        Args:
            dim: Feature dimension (must be even).
            seq_len: Maximum sequence length.
            device: Target device for computations.
            dtype: Data type for the computed tensors.

        Returns:
            Tuple of (cosine, sine) tensors for frequency components.
        """
        cache_key = (dim, seq_len, device, dtype)
        if cache_key not in self.frequency_cache:
            # Compute frequency bands
            exponents = torch.arange(0, dim, 2, device=device).float() / dim
            inv_freq = 1.0 / (self.base_frequency**exponents)

            # Generate position-dependent frequencies
            positions = torch.arange(seq_len, device=device, dtype=inv_freq.dtype)
            angles = torch.einsum("i,j->ij", positions, inv_freq)

            # Compute and cache frequency components
            angles = angles.to(dtype)
            angles = torch.cat((angles, angles), dim=-1)
            cos_components = angles.cos().to(dtype)
            sin_components = angles.sin().to(dtype)
            self.frequency_cache[cache_key] = (cos_components, sin_components)

        return self.frequency_cache[cache_key]

    @staticmethod
    def _rotate_features(x: torch.Tensor) -> torch.Tensor:
        """Performs feature rotation by splitting and recombining feature dimensions.

        Args:
            x: Input tensor to rotate.

        Returns:
            Rotated feature tensor.
        """
        feature_dim = x.shape[-1]
        x1, x2 = x[..., : feature_dim // 2], x[..., feature_dim // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    def _apply_1d_rope(
        self,
        tokens: torch.Tensor,
        positions: torch.Tensor,
        cos_comp: torch.Tensor,
        sin_comp: torch.Tensor,
    ) -> torch.Tensor:
        """Applies 1D rotary position embeddings along one dimension.

        Args:
            tokens: Input token features.
            positions: Position indices.
            cos_comp: Cosine components for rotation.
            sin_comp: Sine components for rotation.

        Returns:
            Tokens with applied rotary position embeddings.
        """
        # Embed positions with frequency components
        cos = F.embedding(positions, cos_comp)[:, None, :, :]
        sin = F.embedding(positions, sin_comp)[:, None, :, :]
        # Apply rotation
        return (tokens * cos) + (self._rotate_features(tokens) * sin)

    def forward(self, tokens: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Applies 2D rotary position embeddings to input tokens.

        Args:
            tokens: Input tensor of shape (batch_size, n_heads, n_tokens, dim).
                   The feature dimension (dim) must be divisible by 4.
            positions: Position tensor of shape (batch_size, n_tokens, 2) containing
                      the y and x coordinates for each token.

        Returns:
            Tensor of same shape as input with applied 2D rotary position embeddings.

        Raises:
            AssertionError: If input dimensions are invalid or positions are malformed.
        """
        # Validate inputs
        assert tokens.size(-1) % 2 == 0, "Feature dimension must be even"
        assert (
            positions.ndim == 3 and positions.shape[-1] == 2
        ), "Positions must have shape (batch_size, n_tokens, 2)"

        # Compute feature dimension for each spatial direction
        feature_dim = tokens.size(-1) // 2

        # Get frequency components
        max_position = int(positions.max()) + 1
        cos_comp, sin_comp = self._compute_frequency_components(
            feature_dim, max_position, tokens.device, tokens.dtype
        )

        # Split features for vertical and horizontal processing
        vertical_features, horizontal_features = tokens.chunk(2, dim=-1)

        # Apply RoPE separately for each dimension
        vertical_features = self._apply_1d_rope(
            vertical_features, positions[..., 0], cos_comp, sin_comp
        )
        horizontal_features = self._apply_1d_rope(
            horizontal_features, positions[..., 1], cos_comp, sin_comp
        )

        # Combine processed features
        return torch.cat((vertical_features, horizontal_features), dim=-1)

    def get_cached_2d_sincos(
        self,
        grid_h: int,
        grid_w: int,
        head_dim: int,
        patch_start_idx: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]:
        """Precompute and cache (cos, sin) tables of shape (N, head_dim) for local and global RoPE."""
        key = (grid_h, grid_w, head_dim, patch_start_idx, device, dtype)
        cached = self._sincos_2d_cache.get(key)
        if cached is not None:
            return cached

        feature_dim = head_dim // 2
        y_coords = torch.arange(grid_h, device=device)
        x_coords = torch.arange(grid_w, device=device)
        pos_grid = torch.cartesian_prod(y_coords, x_coords)  # (grid_h * grid_w, 2)
        if patch_start_idx > 0:
            pos_local = torch.cat(
                (
                    torch.zeros(patch_start_idx, 2, device=device, dtype=pos_grid.dtype),
                    pos_grid + 1,
                ),
                dim=0,
            )
            pos_global = torch.cat(
                (
                    torch.zeros(patch_start_idx, 2, device=device, dtype=pos_grid.dtype),
                    torch.ones(grid_h * grid_w, 2, device=device, dtype=pos_grid.dtype),
                ),
                dim=0,
            )
            max_local = max(grid_h, grid_w) + 1
            max_global = 2
        else:
            pos_local = pos_grid
            pos_global = torch.zeros_like(pos_grid)
            max_local = max(grid_h, grid_w)
            max_global = 1

        cos_l, sin_l = self._compute_frequency_components(feature_dim, max_local, device, dtype)
        local_cos = torch.cat(
            (F.embedding(pos_local[:, 0], cos_l), F.embedding(pos_local[:, 1], cos_l)),
            dim=-1,
        ).contiguous()
        local_sin = torch.cat(
            (F.embedding(pos_local[:, 0], sin_l), F.embedding(pos_local[:, 1], sin_l)),
            dim=-1,
        ).contiguous()

        cos_g, sin_g = self._compute_frequency_components(feature_dim, max_global, device, dtype)
        global_cos = torch.cat(
            (F.embedding(pos_global[:, 0], cos_g), F.embedding(pos_global[:, 1], cos_g)),
            dim=-1,
        ).contiguous()
        global_sin = torch.cat(
            (F.embedding(pos_global[:, 0], sin_g), F.embedding(pos_global[:, 1], sin_g)),
            dim=-1,
        ).contiguous()

        result = ((local_cos, local_sin), (global_cos, global_sin))
        self._sincos_2d_cache[key] = result
        return result

    def apply_cached(
        self, tokens: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        """Apply precomputed (N, D) 2D RoPE cos/sin to (B, H, N, D) tokens without syncs."""
        v, h = tokens.chunk(2, dim=-1)
        cy, cx = cos.chunk(2, dim=-1)
        sy, sx = sin.chunk(2, dim=-1)
        v_out = v * cy[None, None] + self._rotate_features(v) * sy[None, None]
        h_out = h * cx[None, None] + self._rotate_features(h) * sx[None, None]
        return torch.cat((v_out, h_out), dim=-1)

    def apply_cached_qk(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply precomputed (N, D) 2D RoPE cos/sin to q and k in one fused Triton launch on CUDA."""
        compiling = hasattr(torch, "compiler") and torch.compiler.is_compiling()
        if (
            _TRITON_AVAILABLE
            and not compiling
            and q.is_cuda
            and k.is_cuda
            and q.shape == k.shape
            and q.dtype == k.dtype
            and q.stride(-1) == 1
            and k.stride(-1) == 1
            and q.shape[-1] % 4 == 0
            and cos.dtype == q.dtype
            and sin.dtype == q.dtype
        ):
            return _apply_2d_rope_triton_qk(q, k, cos, sin)
        return self.apply_cached(q, cos, sin), self.apply_cached(k, cos, sin)

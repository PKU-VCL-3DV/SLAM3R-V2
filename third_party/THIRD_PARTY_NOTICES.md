# Third-party notices

Third-party files retain their original copyright and license notices. Model weights are distributed separately.

| Component | Source | Notices |
| --- | --- | --- |
| DA3 Giant backbone and heads | [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3) | `third_party/depth_anything_3/LICENSE` and source file headers |
| VGGT-Omega backbone and utilities | [VGGT-Omega](https://github.com/facebookresearch/vggt-omega) | `third_party/vggt_omega/LICENSE` (FAIR Noncommercial Research License v1) and source file headers |
| DINOv2 ViT-B/14 | [DINOv2](https://github.com/facebookresearch/dinov2) | `third_party/salad_assets/facebookresearch_dinov2_main/LICENSE` |
| SALAD aggregator | [SALAD](https://github.com/serizba/salad) | `third_party/salad_assets/salad/LICENSE` and OpenGlue notices in source files |
| Rotation conversions | Adapted from PyTorch3D through VGGT-Omega | Meta copyright headers in `third_party/vggt_omega/utils/rotation.py` and `slam3r/utils/geometry.py` |

## Source modifications

- DA3: the optional `evo` import is deferred until Gaussian-splat alignment is used; the standalone synthetic example was removed. Transformer local features are initialized before use. Network structure and optional SH dependency diagnostics use debug logging. DualDPT supports skipping its independent auxiliary ray branch; SLAM3R-V2 disables it during inference without changing checkpoint parameters.
- DINOv2: `hubconf.py` exposes only the `dinov2_vitb14` entry used by SALAD. Bundled source checksums are recorded in `third_party/salad_assets/sources.json`.
- VGGT-Omega: native I2P precision selection checks hardware BF16 support on the input device, excluding software emulation.
- SALAD: aggregator source and parameter loading are preserved.

Original package names are retained under `third_party/` for upstream imports and model configuration.

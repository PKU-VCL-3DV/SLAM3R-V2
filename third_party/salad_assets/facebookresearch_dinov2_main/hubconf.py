# Copyright (c) Meta Platforms, Inc. and affiliates.
# Licensed under the Apache License, Version 2.0; see LICENSE.
# Release trim: expose only the SALAD ViT-B/14 backbone; weights are loaded separately.
from dinov2.hub.backbones import dinov2_vitb14

dependencies = ["torch"]

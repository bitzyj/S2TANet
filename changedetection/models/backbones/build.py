# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Licensed under the Apache 2.0 license in licenses/SAM2_LICENSE.

from collections.abc import Mapping
from pathlib import Path
import torch
import yaml
from .hiera import Hiera


def build_sam2_image_encoder(config_file="sam2_hiera_l", ckpt_path=None, device="cuda"):
    """Build only the Hiera trunk, and load its weights from an official SAM2 checkpoint."""
    if config_file != "sam2_hiera_l":
        raise ValueError("The released method uses sam2_hiera_l only.")
    config_path = Path(__file__).resolve().parents[2] / "configs" / "sam2_hiera_l.yaml"
    with config_path.open(encoding="utf-8") as handle:
        encoder = Hiera(**yaml.safe_load(handle))
    if ckpt_path is not None:
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, Mapping):
            raise TypeError("Checkpoint must contain a state dictionary.")
        state = checkpoint.get("model", checkpoint.get("state_dict", checkpoint))
        prefix = "image_encoder.trunk."
        if any(key.startswith(prefix) for key in state):
            state = {key[len(prefix):]: value for key, value in state.items() if key.startswith(prefix)}
        encoder.load_state_dict(state, strict=True)
    return encoder.to(device).eval()

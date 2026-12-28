"""SegFormer-B0 with an explicit four-class, RGB [0,1] input contract.

Supports the pinned Hugging Face runtime and legacy checkpoints.
Encoder pretraining is ImageNet-1K only (nvidia/mit-b0); the segmentation
decoder is always initialized anew.
https://huggingface.co/docs/transformers/model_doc/segformer
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from importlib.metadata import version
from pathlib import Path
import re

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .normalization import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    resolve_normalization,
    validate_imagenet_buffers_after_load,
    validate_normalization_metadata,
)

BACKEND_VERSION = "5.25.0"
SUPPORTED_CHECKPOINT_VERSIONS = ("4.57.3", "5.10.1", BACKEND_VERSION)
PRETRAINED_MODEL_ID = "nvidia/mit-b0"
PRETRAINED_REVISION = "80983a413c30d36a39c20203974ae7807835e2b4"
PRETRAINED_SHA256 = "4af8348c2a802bf76115d34797ff5ce1d9f110bb8593c22d9b66d8bd7fa227fc"
SEGFORMER_METADATA = {
    "backend": "transformers",
    "backend_version": BACKEND_VERSION,
    "input_normalization": "imagenet_mean_std",
    "logit_resize": "bilinear_align_corners_false",
    "decoder_initialization": "random",
}


def _convert_state_dict(state_dict: dict) -> OrderedDict:
    """Rename the upstream v5 module paths without changing checkpoint tensors."""
    structural = (
        (r"encoder\.patch_embeddings\.(\d+)\.", r"stages.\1.patch_embeddings."),
        (r"encoder\.block\.(\d+)\.(\d+)\.", r"stages.\1.blocks.\2."),
        (r"encoder\.layer_norm\.(\d+)\.", r"stages.\1.layer_norm."),
    )
    names = (
        (".attention.self.query.", ".attention.q_proj."),
        (".attention.self.key.", ".attention.k_proj."),
        (".attention.self.value.", ".attention.v_proj."),
        (".attention.output.dense.", ".attention.o_proj."),
        (".attention.self.sr.", ".attention.sequence_reduction.sequence_reduction."),
        (".attention.self.layer_norm.", ".attention.sequence_reduction.layer_norm."),
        (".mlp.dense1.", ".mlp.fc1."), (".mlp.dense2.", ".mlp.fc2."),
        (".layer_norm_1.", ".layernorm_before."),
        (".layer_norm_2.", ".layernorm_after."),
        ("decode_head.linear_c.", "decode_head.linear_projections."),
    )
    converted = OrderedDict()
    for key, tensor in state_dict.items():
        for old, new in structural:
            key = re.sub(old, new, key)
        for old, new in names:
            key = key.replace(old, new)
        if key in converted:
            raise ValueError(f"Duplicate SegFormer checkpoint key after conversion: {key}")
        converted[key] = tensor
    if hasattr(state_dict, "_metadata"):
        converted._metadata = state_dict._metadata
    return converted


def validate_segformer_metadata(config: dict) -> None:
    """Reject incomplete or incompatible SegFormer checkpoint contracts."""
    validate_normalization_metadata(config, arch="segformer_b0")
    if config.get("initialization") not in ("scratch", "pretrained"):
        raise ValueError("SegFormer checkpoint requires explicit initialization")
    if config.get("backend_version") not in SUPPORTED_CHECKPOINT_VERSIONS:
        raise ValueError("SegFormer checkpoint backend_version differs from supported contract")
    for key, value in SEGFORMER_METADATA.items():
        if key == "backend_version":
            continue
        if config.get(key) != value:
            raise ValueError(f"SegFormer checkpoint {key} differs from supported contract")
    expected_scope = "encoder_only_imagenet_1k" if config["initialization"] == "pretrained" else "none"
    if config.get("pretrained_scope") != expected_scope:
        raise ValueError("SegFormer checkpoint pretrained_scope differs from initialization")
    if config["initialization"] == "scratch" and any(config.get(key) is not None for key in (
            "pretrained_model_id", "pretrained_revision", "pretrained_sha256")):
        raise ValueError("scratch checkpoint must not specify pretrained weights")
    if config["initialization"] == "pretrained":
        for key, value in {
            "pretrained_model_id": PRETRAINED_MODEL_ID,
            "pretrained_revision": PRETRAINED_REVISION,
            "pretrained_sha256": PRETRAINED_SHA256,
        }.items():
            if config.get(key) != value:
                raise ValueError(f"SegFormer checkpoint requires verified {key}")


class SegFormerB0(nn.Module):
    """Four MiT stages (two blocks each) and a 256-channel MLP decoder.

    Inputs are project RGB floats in [0,1]. Normalization is applied inside
    the model in both training and inference, without resizing or label shifts.
    Construction and checkpoint inference never download weights.
    """

    def __init__(self, num_classes: int = 4, normalization: str | None = None) -> None:
        super().__init__()
        resolve_normalization("segformer_b0", normalization)
        if version("transformers") != BACKEND_VERSION:
            raise RuntimeError(f"SegFormer requires transformers=={BACKEND_VERSION}")
        if not hasattr(torch, "float8_e8m0fnu"):
            raise RuntimeError("SegFormer requires PyTorch 2.8 or later")
        from transformers import SegformerConfig, SegformerForSemanticSegmentation

        config = SegformerConfig(
            num_labels=num_classes, num_channels=3,
            hidden_sizes=[32, 64, 160, 256], depths=[2, 2, 2, 2],
            decoder_hidden_size=256, semantic_loss_ignore_index=255,
            attn_implementation="eager",
        )
        self.network = SegformerForSemanticSegmentation(config)
        self.register_buffer("image_mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("image_std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))
        self.register_load_state_dict_post_hook(validate_imagenet_buffers_after_load)

    def load_state_dict(self, state_dict: dict, strict: bool = True, assign: bool = False):
        """Accept either verified HF naming scheme; retain strict shape/key checks."""
        return super().load_state_dict(
            _convert_state_dict(state_dict),
            strict=strict, assign=assign,
        )

    def initialize_pretrained(self) -> dict:
        """Load only the pinned ImageNet encoder, verifying the weight SHA first.

        The random decoder is retained, including its four-class head. This
        method is called once for a new pretrained training run, never resume.
        """
        from huggingface_hub import hf_hub_download
        weights = Path(hf_hub_download(PRETRAINED_MODEL_ID, "pytorch_model.bin",
                                      revision=PRETRAINED_REVISION))
        if hashlib.sha256(weights.read_bytes()).hexdigest() != PRETRAINED_SHA256:
            raise ValueError("pretrained encoder SHA-256 mismatch")
        state = torch.load(weights, map_location="cpu", weights_only=True)
        encoder = {key.removeprefix("segformer."): value for key, value in state.items()
                   if key.startswith("segformer.")}
        if not encoder:
            raise ValueError("pretrained artifact has no SegFormer encoder weights")
        self.network.segformer.load_state_dict(
            _convert_state_dict(encoder), strict=True)
        return {"pretrained_model_id": PRETRAINED_MODEL_ID,
                "pretrained_revision": PRETRAINED_REVISION,
                "pretrained_sha256": PRETRAINED_SHA256}

    def forward(self, inputs: Tensor) -> Tensor:
        """Return full-resolution class logits for the repository loss/evaluator."""
        logits = self.network(pixel_values=(inputs - self.image_mean) / self.image_std).logits
        return F.interpolate(logits, size=inputs.shape[-2:], mode="bilinear", align_corners=False)

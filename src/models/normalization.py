"""Explicit model input normalization with compatible legacy defaults.

The data pipeline supplies RGB NCHW floats in [0,1]. New comparison runs
request ImageNet normalization in the model; legacy CNN checkpoints keep
their original raw inputs and legacy SegFormer checkpoints keep ImageNet.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
_ARCHITECTURES = ("unet", "fast_scnn", "enet", "segformer_b0", "segformer_b0_hr",
                  "segformer_b1", "unet_mobilenetv2", "unet_resnet18")
_METADATA_KEYS = (
    "resolved_normalization", "input_normalization",
    "normalization_mean", "normalization_std",
)


def resolve_normalization(arch: str, normalization: str | None = None) -> str:
    """Resolve explicit ImageNet or the architecture's historical default.

    Args:
        arch: A supported project architecture name.
        normalization: ``imagenet`` for new runs, or ``None`` for legacy input.

    Returns:
        ``imagenet`` or ``none`` describing the actual tensor transformation.

    Raises:
        ValueError: If the architecture or requested normalization is invalid.
    """
    if arch not in _ARCHITECTURES:
        raise ValueError(f"unsupported architecture: {arch}; expected {_ARCHITECTURES}")
    if normalization is not None and normalization != "imagenet":
        raise ValueError("normalization must be imagenet or omitted for legacy behavior")
    return "imagenet" if normalization == "imagenet" or arch == "segformer_b0" else "none"


def normalization_metadata(arch: str, normalization: str | None = None) -> dict[str, Any]:
    """Describe the resolved transform and its exact RGB channel constants."""
    resolved = resolve_normalization(arch, normalization)
    return {
        "resolved_normalization": resolved,
        "input_normalization": "imagenet_mean_std" if resolved == "imagenet" else "rgb_0_1",
        "normalization_mean": list(IMAGENET_MEAN) if resolved == "imagenet" else None,
        "normalization_std": list(IMAGENET_STD) if resolved == "imagenet" else None,
    }


def validate_normalization_metadata(config: dict[str, Any], arch: str | None = None) -> None:
    """Validate explicit checkpoint contracts while accepting legacy metadata.

    Legacy SegFormer has only ``input_normalization``. It does not require the
    newer resolved metadata. An explicit normalization or resolved transform
    does require the complete contract, so inference cannot silently change it.
    """
    architecture = arch if arch is not None else config.get("arch", "unet")
    expected = normalization_metadata(architecture, config.get("normalization"))
    if "input_normalization" in config and config["input_normalization"] != expected["input_normalization"]:
        raise ValueError("checkpoint input_normalization differs from supported contract")
    explicit = "normalization" in config or "resolved_normalization" in config
    if not explicit:
        return
    for key in _METADATA_KEYS:
        if key not in config or config[key] != expected[key]:
            raise ValueError(f"checkpoint {key} differs from supported normalization contract")


def validate_imagenet_buffers_after_load(module: nn.Module, incompatible_keys: Any) -> None:
    """Reject loaded buffers that change the approved ImageNet transformation.

    Used as a ``load_state_dict`` post-hook so both training resume and inference
    check the actual persistent buffers, independently of checkpoint metadata.
    Constants are compared exactly in the model's current device and dtype.
    """
    for name, constants in (("image_mean", IMAGENET_MEAN), ("image_std", IMAGENET_STD)):
        buffer = getattr(module, name, None)
        valid = (isinstance(buffer, Tensor) and buffer.is_floating_point()
                 and tuple(buffer.shape) == (1, 3, 1, 1))
        if valid:
            expected = torch.tensor(constants, device=buffer.device, dtype=buffer.dtype).view(1, 3, 1, 1)
            valid = torch.equal(buffer, expected)
        if not valid:
            raise ValueError(
                f"checkpoint {name} differs from the ImageNet normalization constants; "
                "restore a compatible checkpoint with the original image_mean/image_std buffers"
            )


class ImageNetNormalizedModel(nn.Module):
    """Apply ImageNet mean/std once before a CNN with raw RGB input.

    The wrapper is used only for explicit new runs. Returning legacy CNNs
    directly from the factory preserves their historical state-dict keys.
    """

    def __init__(self, network: nn.Module) -> None:
        super().__init__()
        self.network = network
        self.register_buffer("image_mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("image_std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))
        self.register_load_state_dict_post_hook(validate_imagenet_buffers_after_load)

    def forward(self, inputs: Tensor) -> Tensor:
        """Return the wrapped network's logits for normalized RGB tensors."""
        return self.network((inputs - self.image_mean) / self.image_std)

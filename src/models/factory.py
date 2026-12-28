"""Construct segmentation models using explicit checkpoint architecture metadata.

Legacy checkpoints without architecture metadata are interpreted as U-Net by
their callers. No pretrained weights are loaded by this factory.
"""

from torch import nn

from .enet import ENet
from .fast_scnn import FastSCNN
from .normalization import ImageNetNormalizedModel, resolve_normalization
from .unet import UNet

ARCHITECTURES = ("unet", "fast_scnn", "enet", "segformer_b0")
EXPERIMENT_ARCHITECTURES = ("segformer_b0_hr", "segformer_b1", "unet_mobilenetv2", "unet_resnet18")
ARCHITECTURES += EXPERIMENT_ARCHITECTURES


def checkpoint_backend(config: dict, state_dict: dict) -> str:
    """Resolve historical X01 weights without bypassing Transformers metadata.

    Unmarked B0 checkpoints must contain the PyTorch encoder/head keys and no
    Transformers contract fields. Incomplete Transformers contracts stay errors.
    """
    arch = config.get("arch", "unet")
    backend = config.get("backend")
    hf_fields = ("initialization", "backend_version", "pretrained_scope", "normalization",
                 "input_normalization", "resolved_normalization", "normalization_mean",
                 "normalization_std", "pretrained_model_id", "pretrained_revision",
                 "pretrained_sha256", "decoder_initialization", "logit_resize")
    has_hf_contract = any(config.get(key) is not None for key in hf_fields)
    if backend is None:
        if arch == "segformer_b0":
            legacy_keys = ("stages.0.patch_embed.proj.weight", "linear_pred.weight")
            backend = ("pytorch" if not has_hf_contract and all(key in state_dict for key in legacy_keys)
                       else "transformers")
        else:
            backend = "pytorch"
    if backend not in ("pytorch", "transformers"):
        raise ValueError("backend must be pytorch or transformers")
    if arch == "segformer_b0" and backend == "pytorch" and has_hf_contract:
        raise ValueError("PyTorch SegFormer checkpoint conflicts with Transformers metadata")
    if backend == "transformers":
        if arch != "segformer_b0":
            raise ValueError("transformers backend only supports segformer_b0")
        from .segformer import validate_segformer_metadata
        validate_segformer_metadata(config)
        if config.get("input_norm") is not None:
            raise ValueError("Transformers normalization cannot be combined with input_norm")
    else:
        from .pretrained import INPUT_NORMS
        if config.get("input_norm") is not None and config["input_norm"] not in INPUT_NORMS:
            raise ValueError("input_norm must be one of " + ", ".join(INPUT_NORMS))
        if config.get("input_norm") is not None and config.get("normalization") is not None:
            raise ValueError("input_norm and normalization cannot be combined")
        if arch != "segformer_b0":
            from .normalization import validate_normalization_metadata
            validate_normalization_metadata(config, arch=arch)
    return backend


def build_model(arch: str = "unet", num_classes: int = 4,
                base_channels: int | None = None, normalization: str | None = None,
                *, backend: str | None = None, input_norm: str | None = None) -> nn.Module:
    """Construct a model with randomly initialized weights.

    Args:
        arch: Architecture name: unet, fast_scnn, enet, or segformer_b0.
        num_classes: Number of output logit channels.
        base_channels: U-Net encoder width; unused by the other architectures.
        normalization: Explicit ``imagenet`` for common input normalization;
            omitted values preserve each architecture's legacy behavior.
        backend: ``pytorch`` for historical X01 B0; omitted B0 uses Transformers.
        input_norm: Historical X01–X09 normalization, exclusive with normalization.

    Returns:
        Model mapping RGB NCHW tensors to logits at the input resolution.

    Raises:
        ValueError: If the architecture name is unsupported.

    Example:
        model = build_model("fast_scnn", num_classes=4)
    """
    if arch not in ARCHITECTURES:
        raise ValueError("unknown model architecture; unsupported architecture: " + str(arch))
    if backend is None:
        backend = "transformers" if arch == "segformer_b0" else "pytorch"
    if backend not in ("pytorch", "transformers"):
        raise ValueError("backend must be pytorch or transformers")
    if backend == "transformers" and arch != "segformer_b0":
        raise ValueError("transformers backend only supports segformer_b0")
    if input_norm is not None and (normalization is not None or backend == "transformers"):
        raise ValueError("input_norm cannot be combined with model normalization")
    if arch == "segformer_b0" and backend == "transformers":
        from .segformer import SegFormerB0
        return SegFormerB0(num_classes=num_classes, normalization=normalization)
    if arch == "segformer_b0" or arch in EXPERIMENT_ARCHITECTURES:
        if normalization is not None:
            raise ValueError("X01-X09 models use input_norm, not normalization")
        if base_channels is not None:
            raise ValueError(f"{arch} does not use base_channels")
        from .mobilenet_unet import MobileNetV2UNet
        from .resnet_unet import ResNet18UNet
        from .segformer_pytorch import SegFormerB0, SegFormerB0HR, SegFormerB1
        models = {"segformer_b0": SegFormerB0, "segformer_b0_hr": SegFormerB0HR,
                  "segformer_b1": SegFormerB1, "unet_mobilenetv2": MobileNetV2UNet,
                  "unet_resnet18": ResNet18UNet}
        model = models[arch](num_classes=num_classes)
    elif arch == "unet":
        model = UNet(in_channels=3, num_classes=num_classes,
                     base_channels=16 if base_channels is None else base_channels)
    elif arch == "fast_scnn":
        model = FastSCNN(in_channels=3, num_classes=num_classes)
    else:
        model = ENet(in_channels=3, num_classes=num_classes)
    if input_norm is not None or arch in EXPERIMENT_ARCHITECTURES or arch == "segformer_b0":
        from .pretrained import attach_input_normalization
        return attach_input_normalization(model, input_norm or "none")
    resolved = resolve_normalization(arch, normalization)
    return ImageNetNormalizedModel(model) if resolved == "imagenet" else model

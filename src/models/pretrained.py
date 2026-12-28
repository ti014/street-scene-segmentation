"""ImageNet input normalization and pinned ImageNet encoder weights (X06).

Weights are local files under ``checkpoints/pretrained/`` (not in Git). Each
file is checked against a pinned SHA-256 and read with ``weights_only=True``.
Only encoder tensors are loaded; classification heads are ignored, and every
encoder parameter must be covered exactly once.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch
from torch import Tensor, nn

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
INPUT_NORMS = ("none", "imagenet")

PRETRAINED_SOURCES = {
    "segformer": {
        "file": "checkpoints/pretrained/mit-b0/pytorch_model.bin",
        "sha256": "4af8348c2a802bf76115d34797ff5ce1d9f110bb8593c22d9b66d8bd7fa227fc",
        "url": "https://huggingface.co/nvidia/mit-b0/resolve/main/pytorch_model.bin",
        "license": "NVIDIA Source Code License for SegFormer (research, non-commercial)",
        "description": "MiT-B0 encoder, ImageNet-1k classification",
    },
    "mobilenet_v2": {
        "file": "checkpoints/pretrained/mobilenet_v2/mobilenet_v2-b0353104.pth",
        "sha256": "b03531047ffacf1e2488318dcd2aba1126cde36e3bfe1aa5cb07700aeeee9889",
        "url": "https://download.pytorch.org/models/mobilenet_v2-b0353104.pth",
        "license": "BSD-3-Clause (torchvision)",
        "description": "torchvision MobileNet_V2_Weights.IMAGENET1K_V1",
    },
    "segformer_b1": {
        "file": "checkpoints/pretrained/mit-b1/pytorch_model.bin",
        "sha256": "980b86b60db37b1b1528086f6c53d253d879e9e09ebe07397b40fd275738a3bf",
        "url": "https://huggingface.co/nvidia/mit-b1/resolve/main/pytorch_model.bin",
        "license": "NVIDIA Source Code License for SegFormer (research, non-commercial)",
        "description": "MiT-B1 encoder, ImageNet-1k classification",
    },
    "resnet18": {
        "file": "checkpoints/pretrained/resnet18/resnet18-f37072fd.pth",
        "sha256": "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec",
        "url": "https://download.pytorch.org/models/resnet18-f37072fd.pth",
        "license": "BSD-3-Clause (torchvision)",
        "description": "torchvision ResNet18_Weights.IMAGENET1K_V1",
    },
}
PRETRAINED_ARCHS = {"segformer_b0": "segformer", "segformer_b0_hr": "segformer",
                    "segformer_b1": "segformer_b1", "unet_mobilenetv2": "mobilenet_v2",
                    "unet_resnet18": "resnet18"}


def attach_input_normalization(model: nn.Module, input_norm: str) -> nn.Module:
    """Normalize ``[0, 1]`` RGB input inside ``model`` without changing its state_dict.

    The statistics are non-persistent buffers and the normalization runs as a
    forward pre-hook, so checkpoints keep the same keys and inference callers
    still pass ``[0, 1]`` images.
    """
    if input_norm not in INPUT_NORMS:
        raise ValueError("input_norm must be one of " + ", ".join(INPUT_NORMS))
    model.input_norm = input_norm
    if input_norm == "none":
        return model
    model.register_buffer("input_mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
    model.register_buffer("input_std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    def normalize(module: nn.Module, args: tuple[Tensor, ...]) -> tuple[Tensor, ...]:
        return ((args[0] - module.input_mean) / module.input_std, *args[1:])

    model.register_forward_pre_hook(normalize)
    return model


def _segformer_targets(key: str) -> str | None:
    """Map a Hugging Face ``nvidia/mit-b0`` key to this repository's name."""
    if key.startswith("classifier."):
        return None
    if not key.startswith("segformer.encoder."):
        raise ValueError(f"unexpected MiT-B0 key: {key}")
    parts = key.removeprefix("segformer.encoder.").split(".")
    if parts[0] == "patch_embeddings":
        name = {"proj": "proj", "layer_norm": "norm"}[parts[2]]
        return f"stages.{parts[1]}.patch_embed.{name}.{parts[3]}"
    if parts[0] == "layer_norm":
        return f"stages.{parts[1]}.norm.{parts[2]}"
    if parts[0] != "block":
        raise ValueError(f"unexpected MiT-B0 key: {key}")
    prefix = f"stages.{parts[1]}.blocks.{parts[2]}."
    rest = ".".join(parts[3:])
    names = {
        "layer_norm_1": "norm1", "layer_norm_2": "norm2",
        "attention.self.query": "attn.q", "attention.self.sr": "attn.sr",
        "attention.self.layer_norm": "attn.norm", "attention.output.dense": "attn.proj",
        "attention.self.key": "attn.kv#k", "attention.self.value": "attn.kv#v",
        "mlp.dense1": "mlp.fc1", "mlp.dwconv.dwconv": "mlp.dwconv", "mlp.dense2": "mlp.fc2",
    }
    module, _, tensor = rest.rpartition(".")
    if module not in names:
        raise ValueError(f"unexpected MiT-B0 key: {key}")
    return prefix + names[module] + "." + tensor


def _convert_segformer(source: dict[str, Tensor]) -> dict[str, Tensor]:
    converted: dict[str, Tensor] = {}
    halves: dict[str, dict[str, Tensor]] = {}
    for key, value in source.items():
        target = _segformer_targets(key)
        if target is None:
            continue
        if "#" in target:
            # Hugging Face splits key/value; this model stores them as one
            # Linear whose output is reshaped to (k, v) in that order.
            base, rest = target.split("#")
            part, tensor = rest.split(".")
            halves.setdefault(f"{base}.{tensor}", {})[part] = value
        else:
            converted[target] = value
    for target, parts in halves.items():
        if set(parts) != {"k", "v"}:
            raise ValueError(f"incomplete key/value pair for {target}")
        converted[target] = torch.cat((parts["k"], parts["v"]), dim=0)
    return converted


def _convert_mobilenet(source: dict[str, Tensor]) -> dict[str, Tensor]:
    converted = {}
    for key, value in source.items():
        parts = key.split(".")
        if parts[0] == "classifier" or (parts[0] == "features" and int(parts[1]) >= 18):
            continue
        if parts[0] != "features":
            raise ValueError(f"unexpected MobileNetV2 key: {key}")
        converted["encoder." + ".".join(parts[1:])] = value
    return converted


def _convert_resnet(source: dict[str, Tensor]) -> dict[str, Tensor]:
    converted = {}
    for key, value in source.items():
        if key.startswith("fc."):
            continue
        if not key.startswith(("conv1.", "bn1.", "layer1.", "layer2.", "layer3.", "layer4.")):
            raise ValueError(f"unexpected ResNet key: {key}")
        converted["encoder." + key] = value
    return converted


# Converter and the model-side prefix that marks encoder tensors, per source.
_FAMILIES = {"segformer": (_convert_segformer, "stages."), "segformer_b1": (_convert_segformer, "stages."),
             "mobilenet_v2": (_convert_mobilenet, "encoder."), "resnet18": (_convert_resnet, "encoder.")}


def load_imagenet_encoder(model: nn.Module, arch: str, project_root: str | Path = ".",
                          path: str | Path | None = None,
                          expected_sha256: str | None = None) -> dict:
    """Copy pinned ImageNet encoder weights into ``model`` and return provenance.

    ``path`` and ``expected_sha256`` override the pinned file for tests.
    Raises if the hash differs or if any encoder tensor is missing, duplicated,
    unexpected or has the wrong shape. Decoder parameters are left untouched.
    """
    if arch not in PRETRAINED_ARCHS:
        raise ValueError(f"no ImageNet encoder is defined for arch {arch!r}")
    source = PRETRAINED_SOURCES[PRETRAINED_ARCHS[arch]]
    file = Path(path) if path is not None else Path(project_root) / source["file"]
    expected = expected_sha256 or source["sha256"]
    if not file.is_file():
        raise FileNotFoundError(f"pretrained weights not found: {file} (download {source['url']})")
    digest = hashlib.sha256(file.read_bytes()).hexdigest()
    if digest != expected:
        raise ValueError(f"pretrained weights SHA-256 {digest} differs from pinned {expected}")
    raw = torch.load(file, map_location="cpu", weights_only=True)
    convert, encoder_prefix = _FAMILIES[PRETRAINED_ARCHS[arch]]
    converted = convert(raw)

    own = model.state_dict()
    encoder_keys = {key for key in own if key.startswith(encoder_prefix)}
    # Older torchvision files (e.g. ResNet-18 IMAGENET1K_V1) predate BatchNorm's
    # num_batches_tracked counter; it is bookkeeping, not a learned value.
    missing = sorted(key for key in encoder_keys - set(converted)
                     if not key.endswith(".num_batches_tracked"))
    unexpected = sorted(set(converted) - encoder_keys)
    if missing or unexpected:
        raise ValueError(f"encoder mismatch; missing={missing[:5]} unexpected={unexpected[:5]}")
    wrong = [key for key, value in converted.items() if value.shape != own[key].shape]
    if wrong:
        raise ValueError(f"encoder shape mismatch: {wrong[:5]}")
    with torch.no_grad():
        for key, value in converted.items():
            own[key].copy_(value.to(own[key].dtype))
    return {"source": source["url"], "file": source["file"], "sha256": digest,
            "license": source["license"], "description": source["description"],
            "encoder_tensors": len(converted)}

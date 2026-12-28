"""Model components for street-scene semantic segmentation."""

from .blocks import ConvBlock
from .enet import ENet
from .factory import ARCHITECTURES, build_model
from .fast_scnn import FastSCNN
from .unet import UNet, UpBlock
from .pretrained import INPUT_NORMS, PRETRAINED_ARCHS, load_imagenet_encoder

__all__ = ["ARCHITECTURES", "build_model", "ConvBlock", "ENet", "FastSCNN", "SegFormerB0", "UNet", "UpBlock",
           "INPUT_NORMS", "PRETRAINED_ARCHS", "load_imagenet_encoder", "MobileNetV2UNet",
           "ResNet18UNet", "SegFormerB0HR", "SegFormerB1"]


def __getattr__(name: str):
    """Load the optional Transformers-backed model only when requested."""
    if name == "SegFormerB0":
        from .segformer import SegFormerB0
        return SegFormerB0
    if name in ("SegFormerB0HR", "SegFormerB1"):
        from . import segformer_pytorch
        return getattr(segformer_pytorch, name)
    if name == "MobileNetV2UNet":
        from .mobilenet_unet import MobileNetV2UNet
        return MobileNetV2UNet
    if name == "ResNet18UNet":
        from .resnet_unet import ResNet18UNet
        return ResNet18UNet
    raise AttributeError(name)

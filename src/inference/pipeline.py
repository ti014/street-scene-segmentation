"""Image inference using the training checkpoint's preprocessing contract."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import io
import json
import warnings
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageOps
import torch

from src.data.inspection import colorize_mask, overlay_mask
from src.models import build_model
from src.models.factory import checkpoint_backend

CLASS_NAMES = {0: "road", 1: "vehicle", 2: "pedestrian", 3: "background"}
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = PROJECT_ROOT / "configs/demo.json"


def decode_image(payload: bytes) -> Image.Image:
    """Decode an uploaded image, apply EXIF orientation, and return detached RGB."""
    with Image.open(io.BytesIO(payload)) as source:
        source.load()
        return ImageOps.exif_transpose(source).convert("RGB")


def prepare_image(image: Image.Image, image_size: tuple[int, int]) -> torch.Tensor:
    """Match validation: RGB, Pillow bilinear, float32 CHW divided by 255."""
    resized = image.convert("RGB").resize(image_size[::-1], Image.Resampling.BILINEAR)
    array = np.array(resized, dtype=np.uint8)
    return torch.from_numpy(array).permute(2, 0, 1).float().div(255).unsqueeze(0)


def png_bytes(array: np.ndarray) -> bytes:
    """Encode an RGB image or a uint8 class-ID mask without remapping labels."""
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return buffer.getvalue()


@dataclass
class Prediction:
    """A prediction at model resolution and restored to the input image size."""

    image: np.ndarray
    model_mask: np.ndarray
    mask: np.ndarray
    elapsed_seconds: float = 0.0

    @property
    def fps(self) -> float:
        """Reciprocal prediction time, excluding model loading and rendering."""
        return 1 / self.elapsed_seconds if self.elapsed_seconds > 0 else 0.0

    def color_mask(self) -> np.ndarray:
        """Use the same class colours as the repository data inspection tools."""
        return colorize_mask(self.mask)

    def overlay(self, alpha: float = 0.45) -> np.ndarray:
        """Blend at original image size; alpha controls mask opacity."""
        if not 0 <= alpha <= 1:
            raise ValueError("alpha must lie in [0, 1]")
        return overlay_mask(self.image, self.mask, alpha)


class Segmenter:
    """Validate weights on CPU, then predict on the selected device in eval mode."""

    def __init__(self, checkpoint: Path, expected_sha256: str, device: str = "cpu") -> None:
        payload = Path(checkpoint).read_bytes()
        self.sha256 = hashlib.sha256(payload).hexdigest()
        if self.sha256 != expected_sha256:
            raise ValueError("Checkpoint SHA-256 differs from the selected demo manifest")
        state = torch.load(io.BytesIO(payload), weights_only=True, map_location="cpu")
        config = state["config"]
        classes = {int(k): v for k, v in config["classes"].items()}
        if config["num_classes"] != 4 or classes != CLASS_NAMES or config["ignore_index"] != 255:
            raise ValueError("Checkpoint class mapping differs from the four-class data contract")
        size = config["image_size"]
        if len(size) != 2 or any(type(v) is not int or v < 16 for v in size):
            raise ValueError("Checkpoint image_size must contain height and width >= 16")
        self.image_size = tuple(size)
        self.epoch = state["epoch"]
        self.loss = config.get("loss", "cross_entropy")
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was selected but PyTorch cannot access the Jetson GPU")
        self.arch = config.get("arch", "unet")
        self.backend = checkpoint_backend(config, state["model_state_dict"])
        self.model = build_model(self.arch, num_classes=4,
                                 base_channels=config.get("base_channels", 16 if self.arch == "unet" else None),
                                 normalization=config.get("normalization"), backend=self.backend,
                                 input_norm=config.get("input_norm"))
        self.model.load_state_dict(state["model_state_dict"], strict=True)
        if any(not torch.isfinite(value).all() for value in self.model.state_dict().values()):
            raise ValueError("Checkpoint model contains non-finite values")
        with warnings.catch_warnings():
            if (self.device.type == "cuda" and torch.__version__ == "2.14.0+cu130"
                    and "sm_80" in torch.cuda.get_arch_list()):
                # NVIDIA confirms sm_80 runs on Orin: https://forums.developer.nvidia.com/t/378368/6
                warnings.filterwarnings(
                    "ignore", category=UserWarning, module=r"^torch\.cuda$",
                    message=(r"(?s)^Found GPU\d+ Orin which is of compute capability \(CC\) 8\.7\.\n"
                             r".*No published PyTorch CUDA builds for release 2\.14\.0\+cu130 support this GPU\."),
                )
            self.model.to(self.device).eval()

    @torch.inference_mode()
    def predict(self, image: Image.Image) -> Prediction:
        """Predict all pixels; without ground truth there is no ignore region or metric."""
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        started = perf_counter()
        image = image.convert("RGB")
        logits = self.model(prepare_image(image, self.image_size).to(self.device))
        if not torch.isfinite(logits).all():
            raise ValueError("Model produced non-finite logits")
        model_mask = logits.argmax(1)[0].to("cpu").numpy().astype(np.uint8)
        restored = Image.fromarray(model_mask).resize(image.size, Image.Resampling.NEAREST)
        result = Prediction(np.array(image), model_mask, np.array(restored))
        result.elapsed_seconds = perf_counter() - started
        return result


def load_demo_spec(manifest: Path = DEFAULT_MANIFEST) -> dict:
    """Resolve repository-relative artifact paths independently of the shell cwd."""
    spec = json.loads(Path(manifest).read_text(encoding="utf-8"))
    spec["checkpoint"] = (PROJECT_ROOT / spec["checkpoint"]).resolve()
    for model in spec.get("models", []):
        model["checkpoint"] = (PROJECT_ROOT / model["checkpoint"]).resolve()
    for sample in spec.get("samples", []):
        sample["path"] = (PROJECT_ROOT / sample["path"]).resolve()
    return spec


def load_demo_segmenter(spec: dict, device: str = "cpu") -> Segmenter:
    """Check both checkpoint content identity and the selected epoch/recipe."""
    model = Segmenter(spec["checkpoint"], spec["sha256"], device=device)
    if (model.epoch != spec["epoch"] or model.loss != spec["loss"]
            or list(model.image_size) != spec["image_size"]):
        raise ValueError("Checkpoint epoch/loss/image_size differs from the selected demo manifest")
    return model

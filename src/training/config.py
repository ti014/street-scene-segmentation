"""Configuration objects for reproducible segmentation training runs."""

from __future__ import annotations

import math
from dataclasses import InitVar, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .early_stopping import EarlyStoppingConfig
from src.models.factory import ARCHITECTURES
from src.models.pretrained import INPUT_NORMS, PRETRAINED_ARCHS


_CONFIG_KEYS = {
    "seed",
    "num_classes",
    "image_size",
    "batch_size",
    "num_epochs",
    "learning_rate",
    "ignore_index",
    "classes",
    "class_weights",
    "loss",
    "arch",
    "normalization",
    "early_stopping",
    "initialization",
    "pretrained_model_id",
    "pretrained_revision",
    "pretrained_sha256",
    "backend", "optimizer", "weight_decay", "random_scale", "input_norm", "pretrained",
}

CANONICAL_CLASSES = {
    0: "road",
    1: "vehicle",
    2: "pedestrian",
    3: "background",
}

NATIVE_RESOLUTION_SMOKE = "native-resolution-smoke"
NATIVE_RESOLUTION_CONVERGENCE = "native-resolution-convergence"
NATIVE_RESOLUTION_PROTOCOLS = (NATIVE_RESOLUTION_SMOKE, NATIVE_RESOLUTION_CONVERGENCE)

# Historical checkpoints predate these options and used the baseline recipe.
LEGACY_CONFIG_DEFAULTS = {"optimizer": "adam", "weight_decay": 0.0, "random_scale": None,
                          "input_norm": None, "pretrained": None, "backend": None}


def validate_class_weights(values: object, num_classes: int | None = None) -> tuple[float, ...] | None:
    """Validate optional, strictly positive class weights in class-index order."""
    if values is None:
        return None
    if not isinstance(values, (list, tuple)) or not values:
        raise ValueError("class_weights must be a non-empty sequence")
    if num_classes is not None and len(values) != num_classes:
        raise ValueError("class_weights must contain one weight per class")
    if any(isinstance(value, bool) or not isinstance(value, (int, float))
           or not math.isfinite(float(value)) or value <= 0 for value in values):
        raise ValueError("class_weights must contain finite positive numbers")
    return tuple(float(value) for value in values)


@dataclass(frozen=True)
class TrainingConfig:
    """Validated training configuration loaded from ``configs/unet.yaml``.

    The image size follows the project contract as ``(height, width)``. Class
    names are retained in the configuration so that a checkpoint can be
    interpreted without depending on a mutable YAML file.
    """

    seed: int = 42
    num_classes: int = 4
    image_size: tuple[int, int] = (256, 512)
    batch_size: int = 4
    num_epochs: int = 30
    learning_rate: float = 1e-4
    ignore_index: int = 255
    class_weights: tuple[float, ...] | None = None
    loss: str = "cross_entropy"
    arch: str = "unet"
    normalization: str | None = None
    early_stopping: EarlyStoppingConfig | None = None
    initialization: str | None = None
    pretrained_model_id: str | None = None
    pretrained_revision: str | None = None
    pretrained_sha256: str | None = None
    backend: str | None = None
    optimizer: str = "adam"
    weight_decay: float = 0.0
    random_scale: tuple[float, float] | None = None
    input_norm: str | None = None
    pretrained: str | None = None
    classes: dict[int, str] = field(
        default_factory=lambda: dict(CANONICAL_CLASSES)
    )
    # An explicit caller opt-in, excluded from asdict and historical schemas.
    protocol: InitVar[str | None] = None

    def __post_init__(self, protocol: str | None) -> None:
        if protocol is not None and protocol not in NATIVE_RESOLUTION_PROTOCOLS:
            raise ValueError("unsupported training protocol")
        if self.early_stopping is not None and not isinstance(self.early_stopping, EarlyStoppingConfig):
            raise ValueError("early_stopping must be an EarlyStoppingConfig or None")
        if self.arch not in ARCHITECTURES:
            raise ValueError("unsupported arch; arch must be one of " + ", ".join(ARCHITECTURES))
        if self.backend not in (None, "pytorch", "transformers"):
            raise ValueError("backend must be pytorch or transformers")
        if self.backend == "transformers" and self.arch != "segformer_b0":
            raise ValueError("transformers backend only supports segformer_b0")
        pytorch_b0 = self.arch == "segformer_b0" and self.backend == "pytorch"
        if self.input_norm is not None and self.input_norm not in INPUT_NORMS:
            raise ValueError("input_norm must be one of " + ", ".join(INPUT_NORMS))
        if self.input_norm is not None and (self.normalization is not None or
                self.arch == "segformer_b0" and not pytorch_b0):
            raise ValueError("input_norm cannot be combined with model normalization")
        if (pytorch_b0 or self.arch not in ("unet", "fast_scnn", "enet", "segformer_b0")) and self.normalization:
            raise ValueError("X01-X09 models use input_norm, not normalization")
        from src.models.normalization import resolve_normalization
        resolve_normalization(self.arch, self.normalization)
        if self.arch == "segformer_b0" and not pytorch_b0:
            from src.models.segformer import PRETRAINED_MODEL_ID, PRETRAINED_REVISION, PRETRAINED_SHA256
            if self.initialization not in ("scratch", "pretrained"):
                raise ValueError("SegFormer requires explicit initialization: scratch or pretrained")
            identity = (self.pretrained_model_id, self.pretrained_revision, self.pretrained_sha256)
            if self.initialization == "pretrained" and identity != (
                    PRETRAINED_MODEL_ID, PRETRAINED_REVISION, PRETRAINED_SHA256):
                raise ValueError("pretrained_model_id/revision/sha256 must match verified mit-b0")
            if self.initialization == "scratch" and any(value is not None for value in identity):
                raise ValueError("scratch must not specify pretrained weights")
            expected_size = (1024, 2048) if protocol in NATIVE_RESOLUTION_PROTOCOLS else (256, 512)
            if tuple(self.image_size) != expected_size or self.num_classes != 4:
                if protocol in NATIVE_RESOLUTION_PROTOCOLS:
                    raise ValueError(f"{protocol} requires image_size [1024,2048] and 4 classes")
                raise ValueError("SegFormer comparison requires image_size [256,512] and 4 classes")
        elif any(value is not None for value in (self.initialization, self.pretrained_model_id,
                                                  self.pretrained_revision, self.pretrained_sha256)):
            raise ValueError("initialization metadata is only supported for segformer_b0")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        if isinstance(self.num_classes, bool) or not isinstance(self.num_classes, int) or self.num_classes <= 0:
            raise ValueError("num_classes must be a positive integer")
        if not isinstance(self.image_size, (tuple, list)) or len(self.image_size) != 2:
            raise ValueError("image_size must contain two positive integers")
        if any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in self.image_size):
            raise ValueError("image_size must contain two positive integers")
        if isinstance(self.batch_size, bool) or not isinstance(self.batch_size, int) or self.batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        if isinstance(self.num_epochs, bool) or not isinstance(self.num_epochs, int) or self.num_epochs <= 0:
            raise ValueError("num_epochs must be a positive integer")
        if isinstance(self.learning_rate, bool) or not isinstance(self.learning_rate, (int, float)):
            raise ValueError("learning_rate must be a finite positive number")
        if not math.isfinite(float(self.learning_rate)) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be a finite positive number")
        if isinstance(self.ignore_index, bool) or not isinstance(self.ignore_index, int) or self.ignore_index != 255:
            raise ValueError("ignore_index must be 255 for the project data contract")
        if not isinstance(self.classes, dict):
            raise ValueError("classes must be a mapping")
        if any(
            isinstance(index, bool) or not isinstance(index, int)
            or not isinstance(name, str) or not name.strip()
            for index, name in self.classes.items()
        ):
            raise ValueError("classes must map integer indices to non-empty names")
        if set(self.classes) != set(range(self.num_classes)):
            raise ValueError("classes must define one name for every class index")
        if len(set(self.classes.values())) != self.num_classes:
            raise ValueError("classes must have unique names")
        if self.num_classes == len(CANONICAL_CLASSES) and self.classes != CANONICAL_CLASSES:
            raise ValueError("classes must match the canonical road, vehicle, pedestrian, background mapping")
        object.__setattr__(self, "class_weights", validate_class_weights(self.class_weights, self.num_classes))
        if self.loss not in ("cross_entropy", "ce_dice"):
            raise ValueError("loss must be cross_entropy or ce_dice")
        if self.loss == "ce_dice" and self.class_weights is not None:
            raise ValueError("ce_dice uses unweighted CE; remove class_weights")
        if self.optimizer not in ("adam", "adamw"):
            raise ValueError("optimizer must be adam or adamw")
        if (isinstance(self.weight_decay, bool) or not isinstance(self.weight_decay, (int, float))
                or not math.isfinite(float(self.weight_decay)) or self.weight_decay < 0):
            raise ValueError("weight_decay must be a finite non-negative number")
        if self.optimizer == "adam" and self.weight_decay != 0:
            raise ValueError("weight_decay requires optimizer adamw")
        object.__setattr__(self, "weight_decay", float(self.weight_decay))
        if self.random_scale is not None:
            if (not isinstance(self.random_scale, (list, tuple)) or len(self.random_scale) != 2
                    or any(isinstance(value, bool) or not isinstance(value, (int, float))
                           or not math.isfinite(float(value)) for value in self.random_scale)
                    or not 1 <= self.random_scale[0] <= self.random_scale[1]):
                raise ValueError("random_scale must be [min, max] with 1 <= min <= max (zoom-in only)")
            object.__setattr__(self, "random_scale", tuple(float(value) for value in self.random_scale))
        if self.pretrained not in (None, "imagenet"):
            raise ValueError("pretrained must be null or imagenet")
        if self.pretrained == "imagenet":
            if self.arch not in PRETRAINED_ARCHS or self.arch == "segformer_b0" and not pytorch_b0:
                raise ValueError("pretrained imagenet requires a PyTorch encoder architecture")
            if self.input_norm != "imagenet":
                raise ValueError("pretrained imagenet requires input_norm: imagenet")
        if protocol in NATIVE_RESOLUTION_PROTOCOLS and (
                self.backend == "pytorch" or self.optimizer != "adam" or self.weight_decay != 0
                or self.random_scale is not None or self.input_norm is not None or self.pretrained is not None
                or self.arch not in ("unet", "fast_scnn", "enet", "segformer_b0")):
            raise ValueError("native-resolution protocols require the approved backend and Adam recipe")
        if protocol == NATIVE_RESOLUTION_SMOKE:
            expected = {"seed": 42, "num_classes": 4, "image_size": (1024, 2048),
                        "num_epochs": 1, "learning_rate": 1e-4, "normalization": "imagenet",
                        "loss": "ce_dice", "early_stopping": None, "class_weights": None}
            for key, value in expected.items():
                actual = tuple(self.image_size) if key == "image_size" else getattr(self, key)
                if actual != value:
                    raise ValueError(f"native-resolution-smoke requires {key}={value!r}; "
                                     "keep the bounded native-resolution one-epoch recipe")
        elif protocol == NATIVE_RESOLUTION_CONVERGENCE:
            expected = {"seed": 42, "num_classes": 4, "image_size": (1024, 2048),
                        "batch_size": {"unet": 2, "fast_scnn": 4, "enet": 4, "segformer_b0": 1}[self.arch],
                        "num_epochs": 100, "learning_rate": 1e-4, "normalization": "imagenet",
                        "loss": "ce_dice", "early_stopping": EarlyStoppingConfig(
                            patience=10, min_delta=0.001, start_epoch=30), "class_weights": None}
            for key, value in expected.items():
                actual = tuple(self.image_size) if key == "image_size" else getattr(self, key)
                if actual != value:
                    raise ValueError(f"{protocol} requires {key}={value!r}")

    @classmethod
    def from_yaml(cls, path: str | Path, *, protocol: str | None = None) -> "TrainingConfig":
        """Load and validate a configuration from a YAML file."""
        config_path = Path(path)
        with config_path.open("r", encoding="utf-8") as file:
            loaded = yaml.safe_load(file)

        if not isinstance(loaded, dict):
            raise ValueError("configuration root must be a YAML mapping")
        raw: dict[str, Any] = loaded
        if raw.get("arch") == "segformer_b0" and raw.get("backend") != "pytorch" and "classes" not in raw:
            raise ValueError("SegFormer comparison requires an explicit canonical classes mapping")

        unknown_keys = set(raw).difference(_CONFIG_KEYS)
        if unknown_keys:
            names = ", ".join(sorted(str(key) for key in unknown_keys))
            raise ValueError(f"unknown configuration keys: {names}")

        raw_image_size = raw.get("image_size", (256, 512))
        if not isinstance(raw_image_size, (list, tuple)):
            raise ValueError("image_size must be a YAML sequence of two integers")
        image_size = tuple(raw_image_size)

        if "classes" not in raw:
            classes = cls().classes
        elif not isinstance(raw["classes"], dict):
            raise ValueError("classes must be a YAML mapping")
        else:
            classes = raw["classes"]
        return cls(
            seed=raw.get("seed", 42),
            num_classes=raw.get("num_classes", 4),
            image_size=image_size,
            batch_size=raw.get("batch_size", 4),
            num_epochs=raw.get("num_epochs", 30),
            learning_rate=raw.get("learning_rate", 1e-4),
            ignore_index=raw.get("ignore_index", 255),
            class_weights=raw.get("class_weights"),
            loss=raw.get("loss", "cross_entropy"),
            arch=raw.get("arch", "unet"),
            backend=raw.get("backend"),
            optimizer=raw.get("optimizer", "adam"),
            weight_decay=raw.get("weight_decay", 0.0),
            random_scale=raw.get("random_scale"),
            input_norm=raw.get("input_norm"),
            pretrained=raw.get("pretrained"),
            normalization=raw.get("normalization"),
            initialization=raw.get("initialization"),
            pretrained_model_id=raw.get("pretrained_model_id"),
            pretrained_revision=raw.get("pretrained_revision"),
            pretrained_sha256=raw.get("pretrained_sha256"),
            early_stopping=(EarlyStoppingConfig.from_mapping(raw["early_stopping"])
                            if raw.get("early_stopping") is not None else None),
            classes=classes,
            protocol=protocol,
        )

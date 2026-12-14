"""Configuration loading for VisionGuard AI."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml

# Canonical class names, in the output order of the default model
# (constructelligence/construction-site-safety-hazards v0.3, YOLOv8s ONNX).
# The model is swappable: set model_path + class_names in config.yaml to use
# another YOLO-family PPE detector with the same output format.
CLASS_NAMES = [
    "Person",
    "Hardhat",
    "NO-Hardhat",
    "Safety Vest",
    "NO-Safety Vest",
    "NO-Mask",
    "Gloves",
    "Safety Shoes",
    "Excavator",
    "Wheel Loader",
    "Dump Truck",
    "Goggles",
    "NO-Goggles",
    "NO-Gloves",
]

# PPE item -> (worn class, missing class or None if the model has none)
PPE_ITEMS = {
    "hardhat": ("Hardhat", "NO-Hardhat"),
    "safety_vest": ("Safety Vest", "NO-Safety Vest"),
    "mask": (None, "NO-Mask"),
    "gloves": ("Gloves", "NO-Gloves"),
    "goggles": ("Goggles", "NO-Goggles"),
    "safety_shoes": ("Safety Shoes", None),
}


@dataclass
class Config:
    model_path: str = "models/buildvision-hazards-v0.3.onnx"
    class_names: list = field(default_factory=lambda: list(CLASS_NAMES))
    input_size: int = 640
    confidence_threshold: float = 0.35
    iou_threshold: float = 0.45
    required_ppe: list = field(default_factory=lambda: ["hardhat", "safety_vest"])
    inferred_violations: bool = True
    # Optional restricted zone as normalized [x1, y1, x2, y2] in 0..1.
    zone: Optional[list] = None
    incident_cooldown_seconds: float = 2.0
    max_snapshots: int = 10
    onnx_threads: int = 4

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Config":
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        cfg = cls(**data)
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if not 0.0 < self.confidence_threshold < 1.0:
            raise ValueError("confidence_threshold must be between 0 and 1")
        if not 0.0 < self.iou_threshold < 1.0:
            raise ValueError("iou_threshold must be between 0 and 1")
        bad = [p for p in self.required_ppe if p not in PPE_ITEMS]
        if bad:
            raise ValueError(f"Unknown PPE items {bad}; choose from {list(PPE_ITEMS)}")
        if self.zone is not None:
            if len(self.zone) != 4 or not all(0.0 <= v <= 1.0 for v in self.zone):
                raise ValueError("zone must be [x1, y1, x2, y2] with values in 0..1")
            if self.zone[0] >= self.zone[2] or self.zone[1] >= self.zone[3]:
                raise ValueError("zone x1<x2 and y1<y2 required")

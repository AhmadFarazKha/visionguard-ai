"""ONNX Runtime inference for the YOLO11n PPE detector.

The model graph contains no NMS, so letterboxing, decoding and class-aware
non-maximum suppression are implemented here in NumPy/OpenCV. This keeps the
runtime lightweight (no PyTorch) and suitable for CPU / edge deployment.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from .config import CLASS_NAMES, Config


@dataclass
class Detection:
    class_id: int
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)

    def to_dict(self) -> dict:
        return {
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": round(float(self.confidence), 4),
            "bbox_xyxy": [round(v, 1) for v in (self.x1, self.y1, self.x2, self.y2)],
        }


def letterbox(image: np.ndarray, size: int = 640, color: int = 114):
    """Resize keeping aspect ratio, pad with grey. Returns (canvas, scale, pad_x, pad_y)."""
    h, w = image.shape[:2]
    scale = min(size / w, size / h)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), color, dtype=np.uint8)
    pad_x, pad_y = (size - new_w) // 2, (size - new_h) // 2
    canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized
    return canvas, scale, pad_x, pad_y


def _iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_box = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
    area_boxes = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(
        0.0, boxes[:, 3] - boxes[:, 1]
    )
    union = area_box + area_boxes - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)


def nms(boxes: np.ndarray, scores: np.ndarray, class_ids: np.ndarray,
        iou_threshold: float) -> list[int]:
    """Class-aware NMS. Returns kept indices sorted by descending score."""
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size:
        idx = int(order[0])
        keep.append(idx)
        rest = order[1:]
        if rest.size == 0:
            break
        same_class = class_ids[rest] == class_ids[idx]
        ious = _iou(boxes[idx], boxes[rest])
        suppress = same_class & (ious > iou_threshold)
        order = rest[~suppress]
    return keep


def decode_output(output: np.ndarray, image_shape, scale: float, pad_x: int,
                  pad_y: int, conf_threshold: float, iou_threshold: float,
                  class_names=CLASS_NAMES) -> list[Detection]:
    """Decode a (1, 4+num_classes, anchors) YOLO output into detections."""
    preds = np.asarray(output)[0].T  # (anchors, 4 + classes)
    class_scores = preds[:, 4:]
    class_ids = class_scores.argmax(axis=1)
    scores = class_scores[np.arange(len(preds)), class_ids]
    mask = scores >= conf_threshold
    if not mask.any():
        return []
    preds, class_ids, scores = preds[mask], class_ids[mask], scores[mask]

    cx, cy, w, h = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    # Undo letterbox: back to original image coordinates.
    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad_x) / scale
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad_y) / scale
    img_h, img_w = image_shape[:2]
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, img_w - 1)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, img_h - 1)

    keep = nms(boxes, scores, class_ids, iou_threshold)
    detections = [
        Detection(
            class_id=int(class_ids[i]),
            class_name=class_names[int(class_ids[i])],
            confidence=float(scores[i]),
            x1=float(boxes[i][0]), y1=float(boxes[i][1]),
            x2=float(boxes[i][2]), y2=float(boxes[i][3]),
        )
        for i in keep
    ]
    return sorted(detections, key=lambda d: -d.confidence)


class PPEDetector:
    """Thin, CPU-first wrapper around the ONNX PPE model."""

    def __init__(self, config: Config):
        model_path = Path(config.model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found at {model_path}. Run: python scripts/download_model.py"
            )
        options = ort.SessionOptions()
        options.intra_op_num_threads = max(1, config.onnx_threads)
        self.session = ort.InferenceSession(
            str(model_path), sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.config = config
        self.last_inference_ms = 0.0

    def detect(self, image_bgr: np.ndarray) -> list[Detection]:
        canvas, scale, pad_x, pad_y = letterbox(image_bgr, self.config.input_size)
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        blob = rgb.astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))[None, ...]
        start = time.perf_counter()
        output = self.session.run(None, {self.input_name: blob})[0]
        self.last_inference_ms = (time.perf_counter() - start) * 1000.0
        return decode_output(
            output, image_bgr.shape, scale, pad_x, pad_y,
            self.config.confidence_threshold, self.config.iou_threshold,
            class_names=self.config.class_names,
        )

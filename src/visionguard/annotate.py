"""Drawing detections and a summary banner onto frames."""
from __future__ import annotations

import cv2
import numpy as np

from .detector import Detection

# BGR colors
COLORS = {
    "Hardhat": (0, 200, 0),
    "Safety Vest": (0, 200, 0),
    "Mask": (0, 200, 0),
    "Gloves": (0, 200, 0),
    "Goggles": (0, 200, 0),
    "Safety Shoes": (0, 200, 0),
    "NO-Hardhat": (0, 0, 255),
    "NO-Safety Vest": (0, 0, 255),
    "NO-Mask": (0, 0, 255),
    "NO-Gloves": (0, 0, 255),
    "NO-Goggles": (0, 0, 255),
    "Person": (255, 180, 0),
    "Safety Cone": (0, 165, 255),
    "Excavator": (0, 165, 255),
    "Wheel Loader": (0, 165, 255),
    "Dump Truck": (0, 165, 255),
    "machinery": (255, 0, 255),
    "vehicle": (255, 0, 255),
}
DEFAULT_COLOR = (200, 200, 200)


def annotate(image_bgr: np.ndarray, detections: list[Detection],
             summary: dict | None = None) -> np.ndarray:
    out = image_bgr.copy()
    h, w = out.shape[:2]
    thickness = max(2, int(round(min(w, h) / 400)))
    font_scale = max(0.5, min(w, h) / 1100)

    for det in detections:
        color = COLORS.get(det.class_name, DEFAULT_COLOR)
        x1, y1, x2, y2 = (int(round(v)) for v in (det.x1, det.y1, det.x2, det.y2))
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)
        label = f"{det.class_name} {det.confidence:.2f}"
        (tw, th), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
        )
        label_y = max(th + baseline + 4, y1)
        cv2.rectangle(out, (x1, label_y - th - baseline - 4),
                      (x1 + tw + 6, label_y), color, -1)
        cv2.putText(out, label, (x1 + 3, label_y - baseline - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255),
                    thickness, cv2.LINE_AA)

    if summary is not None:
        persons = summary.get("persons_detected", 0)
        violations = summary.get("direct_violations", 0) + summary.get(
            "inferred_violations", 0
        )
        status = "VIOLATION" if violations else "COMPLIANT"
        banner_color = (0, 0, 200) if violations else (0, 140, 0)
        text = f"VisionGuard AI | Persons: {persons} | Violations: {violations} | {status}"
        banner_h = int(44 * max(0.8, font_scale + 0.3))
        cv2.rectangle(out, (0, 0), (w, banner_h), banner_color, -1)
        cv2.putText(out, text, (12, int(banner_h * 0.68)),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale + 0.15, (255, 255, 255),
                    thickness, cv2.LINE_AA)
    return out

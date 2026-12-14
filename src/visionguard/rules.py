"""Transparent PPE violation rule engine.

Two kinds of violations are produced, and they are never conflated:

* ``direct``   — the model explicitly detected a missing-PPE class
  (``NO-Hardhat``, ``NO-Safety Vest``, ``NO-Mask``). High severity.
* ``inferred`` — a ``Person`` was detected but no matching worn-PPE box could
  be associated with that person. Medium severity, because occlusion or a
  missed PPE box can cause it. Can be disabled in the config.

An optional restricted zone (normalized rectangle) limits violations to
people inside that area, e.g. a hard-hat zone on a site camera.
"""
from __future__ import annotations

from dataclasses import dataclass

from .config import PPE_ITEMS, Config
from .detector import Detection


@dataclass
class Violation:
    type: str            # e.g. "NO-Hardhat"
    kind: str            # "direct" | "inferred"
    severity: str        # "high" | "medium"
    confidence: float
    bbox_xyxy: list
    message: str

    def to_dict(self) -> dict:
        return {
            "type": self.type,
            "kind": self.kind,
            "severity": self.severity,
            "confidence": round(float(self.confidence), 4),
            "bbox_xyxy": [round(v, 1) for v in self.bbox_xyxy],
            "message": self.message,
        }


def _center_inside(det: Detection, box: Detection) -> bool:
    cx, cy = det.center
    return box.x1 <= cx <= box.x2 and box.y1 <= cy <= box.y2


def _overlap_ratio(inner: Detection, outer: Detection) -> float:
    """Fraction of ``inner``'s area that lies inside ``outer``."""
    x1, y1 = max(inner.x1, outer.x1), max(inner.y1, outer.y1)
    x2, y2 = min(inner.x2, outer.x2), min(inner.y2, outer.y2)
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    return inter / inner.area if inner.area > 0 else 0.0


def _associated(item_det: Detection, person: Detection) -> bool:
    # Person boxes often start below the hard hat, so associate against a
    # slightly expanded person box (15% wider, 25% taller at the top).
    pw, ph = person.x2 - person.x1, person.y2 - person.y1
    expanded = Detection(
        class_id=person.class_id, class_name=person.class_name,
        confidence=person.confidence,
        x1=person.x1 - 0.15 * pw, y1=person.y1 - 0.25 * ph,
        x2=person.x2 + 0.15 * pw, y2=person.y2,
    )
    return _center_inside(item_det, expanded) or _overlap_ratio(item_det, expanded) >= 0.5


def _in_zone(det: Detection, config: Config, image_w: int, image_h: int) -> bool:
    if config.zone is None:
        return True
    zx1, zy1, zx2, zy2 = config.zone
    cx, cy = det.center
    return zx1 * image_w <= cx <= zx2 * image_w and zy1 * image_h <= cy <= zy2 * image_h


def evaluate(detections: list[Detection], config: Config,
             image_w: int, image_h: int) -> dict:
    """Apply the rules and return violations plus a compliance summary."""
    persons = [d for d in detections if d.class_name == "Person"]
    violations: list[Violation] = []

    for item in config.required_ppe:
        worn_name, missing_name = PPE_ITEMS[item]
        missing = ([d for d in detections if d.class_name == missing_name]
                   if missing_name else [])
        worn = ([d for d in detections if d.class_name == worn_name]
                if worn_name else [])
        violation_type = missing_name or f"NO-{worn_name}"

        for det in missing:
            if _in_zone(det, config, image_w, image_h):
                violations.append(Violation(
                    type=violation_type, kind="direct", severity="high",
                    confidence=det.confidence,
                    bbox_xyxy=[det.x1, det.y1, det.x2, det.y2],
                    message=f"{violation_type} detected — required PPE missing",
                ))

        if config.inferred_violations and worn_name:
            for person in persons:
                if not _in_zone(person, config, image_w, image_h):
                    continue
                has_worn = any(_associated(w, person) for w in worn)
                has_missing_flag = any(_associated(m, person) for m in missing)
                if not has_worn and not has_missing_flag:
                    violations.append(Violation(
                        type=violation_type, kind="inferred", severity="medium",
                        confidence=person.confidence,
                        bbox_xyxy=[person.x1, person.y1, person.x2, person.y2],
                        message=(
                            f"Person without detected {worn_name} "
                            "(inferred — verify manually)"
                        ),
                    ))

    compliant = 0
    for person in persons:
        ok = True
        for item in config.required_ppe:
            worn_name, missing_name = PPE_ITEMS[item]
            has_worn = worn_name is not None and any(
                _associated(d, person) for d in detections if d.class_name == worn_name
            )
            has_missing = missing_name is not None and any(
                _associated(d, person) for d in detections if d.class_name == missing_name
            )
            if has_missing or (worn_name is not None and not has_worn):
                ok = False
                break
        compliant += int(ok)

    total = len(persons)
    return {
        "violations": violations,
        "persons_detected": total,
        "compliant_persons": compliant,
        "compliance_rate": round(compliant / total, 4) if total else None,
        "direct_violations": sum(1 for v in violations if v.kind == "direct"),
        "inferred_violations": sum(1 for v in violations if v.kind == "inferred"),
    }

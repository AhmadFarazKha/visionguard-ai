"""Incident logging to CSV and JSON."""
from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

FIELDS = [
    "timestamp_utc", "source", "frame_time_seconds", "violation_type",
    "kind", "severity", "confidence", "bbox_xyxy", "snapshot_path", "message",
]


class IncidentLog:
    def __init__(self) -> None:
        self.records: list[dict] = []

    def add(self, violation, source: str, frame_time_seconds: float | None = None,
            snapshot_path: str = "") -> dict:
        record = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source": source,
            "frame_time_seconds": (
                round(frame_time_seconds, 2) if frame_time_seconds is not None else ""
            ),
            "violation_type": violation.type,
            "kind": violation.kind,
            "severity": violation.severity,
            "confidence": round(float(violation.confidence), 4),
            "bbox_xyxy": [round(v, 1) for v in violation.bbox_xyxy],
            "snapshot_path": snapshot_path,
            "message": violation.message,
        }
        self.records.append(record)
        return record

    def write_csv(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=FIELDS)
            writer.writeheader()
            for record in self.records:
                row = dict(record)
                row["bbox_xyxy"] = ";".join(str(v) for v in record["bbox_xyxy"])
                writer.writerow(row)
        return path

    def write_json(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.records, indent=2), encoding="utf-8")
        return path

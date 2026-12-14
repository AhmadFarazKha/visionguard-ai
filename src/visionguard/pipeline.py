"""Image and video processing pipelines."""
from __future__ import annotations

import time
from pathlib import Path

import cv2

from .annotate import annotate
from .config import Config
from .detector import PPEDetector
from .incident_log import IncidentLog
from .report import write_html_report, write_markdown_report
from .rules import evaluate


def _finish(result: dict, log: IncidentLog, output_dir: Path,
            annotated_name: str = "") -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    log.write_csv(output_dir / "incidents.csv")
    log.write_json(output_dir / "incidents.json")
    write_markdown_report(result, log.records, output_dir / "safety_report.md")
    write_html_report(result, log.records, output_dir / "safety_report.html",
                      annotated_image=annotated_name)
    result["incidents"] = log.records
    result["output_dir"] = str(output_dir)
    return result


def process_image(detector: PPEDetector, config: Config, input_path: str | Path,
                  output_dir: str | Path) -> dict:
    input_path, output_dir = Path(input_path), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    image = cv2.imread(str(input_path))
    if image is None:
        raise ValueError(f"Could not read image: {input_path}")
    h, w = image.shape[:2]

    start = time.perf_counter()
    detections = detector.detect(image)
    elapsed = time.perf_counter() - start
    summary = evaluate(detections, config, w, h)

    annotated = annotate(image, detections, summary)
    annotated_name = f"{input_path.stem}_annotated.jpg"
    cv2.imwrite(str(output_dir / annotated_name), annotated,
                [cv2.IMWRITE_JPEG_QUALITY, 92])

    log = IncidentLog()
    snapshot = ""
    if summary["violations"]:
        snapshot = f"{input_path.stem}_violation_snapshot.jpg"
        cv2.imwrite(str(output_dir / snapshot), annotated,
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
    for violation in summary["violations"]:
        log.add(violation, source=input_path.name, snapshot_path=snapshot)

    result = {
        "source": input_path.name,
        "image_size": [w, h],
        "detections": [d.to_dict() for d in detections],
        "violations": [v.to_dict() for v in summary["violations"]],
        "persons_detected": summary["persons_detected"],
        "compliant_persons": summary["compliant_persons"],
        "compliance_rate": summary["compliance_rate"],
        "direct_violations": summary["direct_violations"],
        "inferred_violations": summary["inferred_violations"],
        "inference_ms": detector.last_inference_ms,
        "fps": 1.0 / elapsed if elapsed else 0.0,
        "annotated_image": str(output_dir / annotated_name),
    }
    return _finish(result, log, output_dir, annotated_name)


def process_video(detector: PPEDetector, config: Config, input_path: str | Path,
                  output_dir: str | Path, frame_stride: int = 1,
                  max_frames: int | None = None) -> dict:
    input_path, output_dir = Path(input_path), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {input_path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    annotated_name = f"{input_path.stem}_annotated.mp4"
    writer = cv2.VideoWriter(
        str(output_dir / annotated_name),
        cv2.VideoWriter_fourcc(*"mp4v"),
        max(1.0, src_fps / frame_stride), (width, height),
    )

    log = IncidentLog()
    last_logged: dict[str, float] = {}
    snapshots = 0
    frames_processed = 0
    peak_persons = 0
    peak_compliant = 0
    all_detections: list[dict] = []
    inference_ms_total = 0.0
    frame_index = 0
    start = time.perf_counter()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_index += 1
            if (frame_index - 1) % frame_stride != 0:
                continue
            if max_frames is not None and frames_processed >= max_frames:
                break
            detections = detector.detect(frame)
            inference_ms_total += detector.last_inference_ms
            summary = evaluate(detections, config, width, height)
            annotated = annotate(frame, detections, summary)
            writer.write(annotated)
            frames_processed += 1
            peak_persons = max(peak_persons, summary["persons_detected"])
            peak_compliant = max(peak_compliant, summary["compliant_persons"])
            all_detections.extend(d.to_dict() for d in detections)

            frame_time = frame_index / src_fps
            for violation in summary["violations"]:
                key = f"{violation.type}:{violation.kind}"
                if frame_time - last_logged.get(key, -1e9) < config.incident_cooldown_seconds:
                    continue
                last_logged[key] = frame_time
                snapshot = ""
                if snapshots < config.max_snapshots:
                    snapshot = f"snapshot_{snapshots + 1:03d}_{violation.type}.jpg"
                    cv2.imwrite(str(output_dir / snapshot), annotated,
                                [cv2.IMWRITE_JPEG_QUALITY, 90])
                    snapshots += 1
                log.add(violation, source=input_path.name,
                        frame_time_seconds=frame_time, snapshot_path=snapshot)
    finally:
        cap.release()
        writer.release()

    elapsed = time.perf_counter() - start
    result = {
        "source": input_path.name,
        "frames_processed": frames_processed,
        "detections": all_detections,
        "persons_detected": peak_persons,
        "compliant_persons": peak_compliant,
        "compliance_rate": (round(peak_compliant / peak_persons, 4)
                            if peak_persons else None),
        "direct_violations": sum(1 for r in log.records if r["kind"] == "direct"),
        "inferred_violations": sum(1 for r in log.records if r["kind"] == "inferred"),
        "inference_ms": (inference_ms_total / frames_processed
                         if frames_processed else 0.0),
        "fps": frames_processed / elapsed if elapsed else 0.0,
        "annotated_video": str(output_dir / annotated_name),
    }
    return _finish(result, log, output_dir)

"""Reproduce every demo artifact in outputs/ from the sample photos.

Runs real inference on all samples, benchmarks CPU latency, writes
outputs/results_summary.json, and renders outputs/visionguard_demo.mp4
(1280x720, H.264) from the annotated results with explanatory captions.
The demo video is an edited presentation of annotated sample photos;
live camera/video-file inference is available through the CLI video mode.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from visionguard.config import Config  # noqa: E402
from visionguard.detector import PPEDetector  # noqa: E402
from visionguard.pipeline import process_image  # noqa: E402

SAMPLES = [
    "engineers_site.jpg",
    "site_workers_ppe.jpg",
    "workers_roof.jpg",
    "site_workers_no_ppe.jpg",
    "workers_bricklaying.jpg",
]
W, H, FPS = 1280, 720, 24


def font(size: int, bold: bool = True):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold
        else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def fit_cover(image: Image.Image, zoom: float = 1.0) -> Image.Image:
    """Center-crop/resize image to fill 1280x720 at the given zoom."""
    scale = max(W / image.width, H / image.height) * zoom
    resized = image.resize((int(image.width * scale), int(image.height * scale)),
                           Image.LANCZOS)
    x = (resized.width - W) // 2
    y = (resized.height - H) // 2
    return resized.crop((x, y, x + W, y + H))


def caption_bar(frame: Image.Image, text: str) -> Image.Image:
    draw = ImageDraw.Draw(frame, "RGBA")
    draw.rectangle([0, H - 92, W, H], fill=(10, 15, 26, 225))
    draw.text((36, H - 68), text, font=font(34), fill=(255, 255, 255))
    return frame


def title_card(lines: list[tuple[str, int, tuple]]) -> Image.Image:
    frame = Image.new("RGB", (W, H), (10, 15, 26))
    draw = ImageDraw.Draw(frame)
    draw.rectangle([0, 0, W, 14], fill=(245, 166, 35))
    y = 190
    for text, size, color in lines:
        f = font(size)
        bbox = draw.textbbox((0, 0), text, font=f)
        draw.text(((W - (bbox[2] - bbox[0])) / 2, y), text, font=f, fill=color)
        y += size + 34
    return frame


def main() -> int:
    config = Config.from_yaml(ROOT / "config.yaml")
    detector = PPEDetector(config)
    outputs = ROOT / "outputs"
    outputs.mkdir(exist_ok=True)

    results = {}
    for name in SAMPLES:
        result = process_image(detector, config,
                               ROOT / "assets" / "samples" / name,
                               outputs / Path(name).stem)
        counts = Counter(d["class_name"] for d in result["detections"])
        results[name] = {
            "persons_detected": result["persons_detected"],
            "compliant_persons": result["compliant_persons"],
            "compliance_rate": result["compliance_rate"],
            "direct_violations": result["direct_violations"],
            "inferred_violations": result["inferred_violations"],
            "detections_by_class": dict(counts),
            "annotated_image": str(Path(result["annotated_image"]).relative_to(ROOT)),
        }
        print(name, results[name])

    # CPU benchmark: warmup, then timed runs on one 1280px sample.
    bench_image = cv2.imread(str(ROOT / "assets" / "samples" / "engineers_site.jpg"))
    for _ in range(2):
        detector.detect(bench_image)
    times = []
    for _ in range(10):
        start = time.perf_counter()
        detector.detect(bench_image)
        times.append((time.perf_counter() - start) * 1000)
    benchmark = {
        "image": "engineers_site.jpg (1280x853)",
        "runs": len(times),
        "mean_ms_per_frame": round(sum(times) / len(times), 1),
        "min_ms_per_frame": round(min(times), 1),
        "max_ms_per_frame": round(max(times), 1),
        "fps": round(1000 / (sum(times) / len(times)), 1),
        "note": "Measured on the build machine CPU (4 threads, shared host); "
                "a typical laptop CPU is usually faster.",
    }
    print("benchmark", benchmark)
    (outputs / "results_summary.json").write_text(
        json.dumps({"samples": results, "benchmark": benchmark}, indent=2),
        encoding="utf-8",
    )

    # ---- Demo video -----------------------------------------------------
    eng = results["engineers_site.jpg"]
    roof = results["workers_roof.jpg"]
    nope = results["site_workers_no_ppe.jpg"]
    segments: list[tuple[Image.Image, str, float, bool]] = [
        (title_card([
            ("VisionGuard AI", 84, (255, 255, 255)),
            ("PPE safety compliance monitor for construction sites", 40, (245, 166, 35)),
            ("Computer Vision  |  YOLO  |  ONNX Runtime  |  OpenCV", 32, (190, 200, 215)),
        ]), "", 3.0, False),
        (Image.open(ROOT / eng["annotated_image"]).convert("RGB"),
         f"2 workers checked - {eng['direct_violations']} missing safety vest flagged",
         5.0, True),
        (Image.open(ROOT / roof["annotated_image"]).convert("RGB"),
         f"{roof['persons_detected']} workers tracked in a busy scene - hard hats + vests verified",
         5.0, True),
        (Image.open(ROOT / nope["annotated_image"]).convert("RGB"),
         f"No PPE on site - {nope['direct_violations']} violations logged with snapshots",
         5.0, True),
        (title_card([
            ("Every violation becomes an incident", 54, (255, 255, 255)),
            ("CSV + JSON log  |  snapshot  |  HTML safety report", 36, (245, 166, 35)),
            (f"CPU inference: {benchmark['mean_ms_per_frame']:.0f} ms/frame "
             f"({benchmark['fps']:.1f} FPS, shared build host)", 30, (190, 200, 215)),
        ]), "", 4.0, False),
        (title_card([
            ("Built by Ahmad Faraz Khan", 56, (255, 255, 255)),
            ("github.com/AhmadFarazKha", 40, (245, 166, 35)),
            ("Open source - AGPL-3.0", 32, (190, 200, 215)),
        ]), "", 3.0, False),
    ]

    raw_path = outputs / "_demo_raw.mp4"
    writer = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*"mp4v"),
                             FPS, (W, H))
    for image, caption, seconds, ken_burns in segments:
        frames = int(seconds * FPS)
        for i in range(frames):
            zoom = 1.0 + 0.07 * (i / max(1, frames - 1)) if ken_burns else 1.0
            frame = fit_cover(image, zoom)
            if caption:
                frame = caption_bar(frame, caption)
            writer.write(cv2.cvtColor(_to_array(frame), cv2.COLOR_RGB2BGR))
    writer.release()

    final_path = outputs / "visionguard_demo.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(raw_path), "-c:v", "libx264",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(final_path)],
        check=True, capture_output=True,
    )
    raw_path.unlink(missing_ok=True)
    print(f"Demo video: {final_path} ({final_path.stat().st_size / 1e6:.1f} MB)")
    return 0


def _to_array(image: Image.Image):
    import numpy as np
    return np.asarray(image)


if __name__ == "__main__":
    raise SystemExit(main())

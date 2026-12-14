"""VisionGuard AI command-line interface.

Examples:
    python -m visionguard.cli image --input assets/samples/site.jpg
    python -m visionguard.cli video --input site.mp4 --frame-stride 2
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import Config
from .detector import PPEDetector
from .pipeline import process_image, process_video

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="visionguard",
        description="VisionGuard AI — PPE workplace-safety compliance monitor",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("image", "video"):
        p = sub.add_parser(name, help=f"Run PPE detection on a {name}")
        p.add_argument("--input", required=True, help=f"Path to input {name}")
        p.add_argument("--output-dir", default="outputs",
                       help="Where annotated output, logs and reports go")
        p.add_argument("--config", default="config.yaml",
                       help="Path to config YAML (optional)")
        p.add_argument("--model", default=None, help="Override model ONNX path")
        p.add_argument("--conf", type=float, default=None,
                       help="Override confidence threshold")
        if name == "video":
            p.add_argument("--frame-stride", type=int, default=1,
                           help="Process every Nth frame (default 1)")
            p.add_argument("--max-frames", type=int, default=None,
                           help="Stop after N processed frames")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Input not found: {input_path}", file=sys.stderr)
        return 2
    suffix = input_path.suffix.lower()
    if args.command == "image" and suffix not in IMAGE_SUFFIXES:
        print(f"Unsupported image type: {suffix}", file=sys.stderr)
        return 2
    if args.command == "video" and suffix not in VIDEO_SUFFIXES:
        print(f"Unsupported video type: {suffix}", file=sys.stderr)
        return 2

    config = (Config.from_yaml(args.config)
              if Path(args.config).exists() else Config())
    if args.model:
        config.model_path = args.model
    if args.conf is not None:
        config.confidence_threshold = args.conf
    config.validate()

    detector = PPEDetector(config)
    if args.command == "image":
        result = process_image(detector, config, input_path, args.output_dir)
    else:
        result = process_video(detector, config, input_path, args.output_dir,
                               frame_stride=max(1, args.frame_stride),
                               max_frames=args.max_frames)

    print(json.dumps({
        k: result[k] for k in (
            "source", "persons_detected", "compliant_persons", "compliance_rate",
            "direct_violations", "inferred_violations", "inference_ms", "fps",
            "output_dir",
        )
    }, indent=2))
    print(f"Detections: {len(result['detections'])} | "
          f"Incidents logged: {len(result['incidents'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Download the pretrained PPE detection model (ONNX) from Hugging Face.

Default model: constructelligence/construction-site-safety-hazards v0.3
  - YOLOv8s fine-tuned from COCO on 7,450 construction-safety images
  - 14 classes: person, hardhat, no-hardhat, safety vest, no-safety vest,
    no-mask, gloves, safety shoes, excavator, wheel loader, dump truck,
    goggles, no-goggles, no-gloves
  - Weights AGPL-3.0; training data CC BY 4.0 (see README credits)
  - Model card: https://huggingface.co/constructelligence/construction-site-safety-hazards

Weights are downloaded, not committed to git (see .gitignore).
"""
from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

MODEL_URL = (
    "https://huggingface.co/constructelligence/construction-site-safety-hazards/"
    "resolve/main/buildvision-hazards-v0.3.onnx"
)
DEST = (Path(__file__).resolve().parent.parent
        / "models" / "buildvision-hazards-v0.3.onnx")


def main() -> int:
    DEST.parent.mkdir(parents=True, exist_ok=True)
    if DEST.exists() and DEST.stat().st_size > 1_000_000:
        print(f"Model already present: {DEST} ({DEST.stat().st_size / 1e6:.1f} MB)")
        return 0
    print(f"Downloading PPE model from {MODEL_URL}")
    request = urllib.request.Request(MODEL_URL, headers={"User-Agent": "VisionGuardAI/1.0"})
    with urllib.request.urlopen(request) as response, DEST.open("wb") as fh:
        while chunk := response.read(1024 * 256):
            fh.write(chunk)
    size_mb = DEST.stat().st_size / 1e6
    digest = hashlib.sha256(DEST.read_bytes()).hexdigest()
    print(f"Saved {DEST} ({size_mb:.1f} MB)")
    print(f"SHA256: {digest}")
    if size_mb < 1:
        print("Download looks too small — check the model URL.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

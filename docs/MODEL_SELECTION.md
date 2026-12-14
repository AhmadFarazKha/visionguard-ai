# Model selection — how the default detector was chosen

Three openly licensed, pretrained PPE detectors from Hugging Face were
evaluated on the same five Pexels sample photos in `assets/samples/`
(confidence 0.35, letterboxed 640×640, ONNX Runtime CPU, 4 threads) before
picking the default. This is a small qualitative check, not a benchmark —
the model cards' held-out metrics are the authoritative accuracy numbers.

| Model | Architecture | Size | Classes | Person detection on samples | PPE quality on samples | CPU latency (shared build host) |
|---|---|---|---|---|---|---|
| haroonx02/construction-ppe-yolo11n | YOLO11n | 10.7 MB | 10 | Good (2–7 persons found) | Missed bowed hard hats; false `NO-Safety Vest` on a worn vest | ~100–140 ms/frame |
| ayushgupta7777/safetyvision-yolov8 v2 | YOLOv8s | 42.7 MB | 13 | **None** — Person scores stayed ≈0 on every sample | Best worn-PPE boxes (all hard hats/vests found) | ~400 ms/frame |
| **constructelligence/construction-site-safety-hazards v0.3 (chosen)** | YOLOv8s | 44.8 MB | 14 | Good (2–8 persons found) | Correct hard-hat/vest calls on the engineer photo, no false direct violations on the compliant crew photo, 3 direct violations on the no-PPE photo | ~220–470 ms/frame |

## Decision

VisionGuard's core feature is **per-worker compliance**, which needs a
working Person class plus worn/missing PPE classes in one pass. The
Constructelligence v0.3 model was the only candidate that delivered all
three reliably on the samples, and it adds gloves, safety shoes and heavy
plant (excavator / wheel loader / dump truck) classes that are useful for
site-safety monitoring. Its model card reports mAP@50 0.634 overall on 573
held-out images (person 0.908, hardhat 0.899, safety vest 0.860,
no-safety vest 0.522, no-hardhat 0.379).

Trade-off accepted: it is slower on CPU than the nano model. On a typical
laptop CPU it should run faster than on the shared build host; for
higher-FPS video, use `--frame-stride` or swap in a nano model (below).

## Swapping the model

The detector is model-agnostic for YOLO-family ONNX exports with output
`(1, 4 + num_classes, anchors)` and no in-graph NMS. To use another model:

1. Put its `.onnx` file in `models/`.
2. Set `model_path` and `class_names` (canonical names, model output order)
   in `config.yaml`.

## Licenses

All three candidate weight sets are AGPL-3.0 (Ultralytics YOLO lineage);
training data is CC BY 4.0. That is why this repository is AGPL-3.0 too.

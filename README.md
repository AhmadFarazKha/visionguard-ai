# VisionGuard AI — PPE Safety Compliance Monitor

**Computer Vision · Object Detection · YOLO · ONNX Runtime · OpenCV · Python · Edge AI · Workplace Safety**

VisionGuard AI watches construction-site photos and video, detects workers and
their Personal Protective Equipment (PPE) — hard hats, safety vests, gloves,
goggles, safety shoes — and flags missing PPE as logged incidents with
snapshots and a safety report. It runs entirely on CPU with a lightweight
ONNX inference stack (no PyTorch needed at runtime), which makes it suitable
for edge deployment on site cameras, laptops, and small industrial PCs.

![VisionGuard AI annotated output](outputs/engineers_site/engineers_site_annotated.jpg)

*Real output: both hard hats and the worn safety vest are detected, and the
missing safety vest is flagged as a violation (red).*

## The problem

PPE non-compliance is a leading cause of preventable construction injuries,
and manual safety walks cannot watch every worker, every minute. VisionGuard
AI is a screening layer for safety officers: it surfaces the frames and
workers that need a closer look, with evidence (snapshot, timestamp,
confidence) attached to every incident.

> **Honest scope:** this is a decision-support tool for human review, not a
> certified safety system. It must not be the sole basis for compliance
> records or disciplinary action. See [Limitations](#limitations).

## Features

- **14-class PPE + plant detection** — Person, Hardhat, NO-Hardhat, Safety
  Vest, NO-Safety Vest, Gloves, NO-Gloves, Goggles, NO-Goggles, Safety
  Shoes, NO-Mask, Excavator, Wheel Loader, Dump Truck.
- **Image and video input** with annotated output (boxes, labels,
  confidence, compliance banner).
- **Transparent violation rule engine** with two clearly separated kinds:
  - *Direct* (high severity): the model explicitly detected a `NO-*` class.
  - *Inferred* (medium severity): a person was detected with no associated
    worn-PPE box — flagged as "verify manually", never silently merged with
    direct violations. Can be disabled in config.
- **Per-worker compliance** — PPE boxes are associated to person boxes;
  compliance rate is reported per image/frame.
- **Optional restricted zone** — only flag violations inside a configured
  region of the frame (e.g. a hard-hat zone).
- **Incident log** — CSV + JSON with UTC timestamp, violation type, kind,
  severity, confidence, bounding box, and snapshot path. Video mode
  de-duplicates repeat incidents with a configurable cooldown.
- **Safety reports** — Markdown report plus a self-contained HTML dashboard
  (no server needed).
- **Configurable required PPE** — hard hat and vest by default; add mask,
  gloves, goggles, or safety shoes in `config.yaml`.
- **Model-agnostic inference** — letterboxing, YOLO decoding, and class-aware
  NMS are implemented in NumPy/OpenCV, so any YOLO-family ONNX PPE model can
  be swapped in via config. See [docs/MODEL_SELECTION.md](docs/MODEL_SELECTION.md)
  for how the default model was evaluated against two alternatives.
- **Tested core logic** — 14 unit tests covering violation rules, zone
  filtering, NMS, letterbox decoding, incident logging, and report generation.

## Architecture

```mermaid
flowchart LR
    A[Image / Video / Camera frames] --> B[Letterbox 640x640<br/>OpenCV]
    B --> C[YOLOv8s PPE detector<br/>ONNX Runtime, CPU]
    C --> D[Decode + class-aware NMS<br/>NumPy]
    D --> E[Violation rule engine<br/>direct + inferred, zones]
    E --> F[Annotated output]
    E --> G[Incident log<br/>CSV + JSON + snapshots]
    E --> H[Safety report<br/>Markdown + HTML dashboard]
```

## Tech stack

| Layer | Technology |
|---|---|
| Language | Python 3.10+ |
| Computer Vision | OpenCV, YOLOv8 (object detection) |
| Inference / Edge AI | ONNX Runtime (CPU), no PyTorch at runtime |
| Numerics | NumPy |
| Config | YAML |
| Testing | pytest |
| MLOps practices | Model evaluation & selection doc, pinned lightweight requirements, reproducible demo script, measured latency reporting |

## Demo

- **Demo video (25 s, 1280×720):** [`outputs/visionguard_demo.mp4`](outputs/visionguard_demo.mp4)
  — an edited presentation of real annotated results on the sample photos,
  with captions. Live video-file inference is available via the CLI.
- **Annotated screenshots:** `outputs/<sample>/<sample>_annotated.jpg`
- **Incident logs & reports:** `outputs/<sample>/incidents.csv`,
  `incidents.json`, `safety_report.md`, `safety_report.html`
- **Machine-readable results:** [`outputs/results_summary.json`](outputs/results_summary.json)

![Busy scene with 8 workers](outputs/workers_roof/workers_roof_annotated.jpg)

![No PPE on site — violations flagged](outputs/site_workers_no_ppe/site_workers_no_ppe_annotated.jpg)

## Measured results (real inference, sample photos)

Confidence threshold 0.35, required PPE = hard hat + safety vest.
Reproduce with `python scripts/run_demo.py`.

| Sample | Persons | Compliant | Direct violations | Inferred violations | Key detections |
|---|---:|---:|---:|---:|---|
| engineers_site.jpg | 2 | 1 | 1 | 0 | Hardhat ×2, Safety Vest ×1, NO-Safety Vest ×1 |
| site_workers_ppe.jpg | 3 | 2 | 0 | 1 | Hardhat ×4, Safety Vest ×5 |
| workers_roof.jpg | 8 | 4 | 0 | 4 | Hardhat ×6, Safety Vest ×6 |
| site_workers_no_ppe.jpg | 2 | 0 | 3 | 0 | NO-Safety Vest ×2, NO-Hardhat ×1 |
| workers_bricklaying.jpg | 2 | 0 | 1 | 3 | NO-Safety Vest ×1 |

**CPU latency:** mean **369 ms/frame (2.7 FPS)**, min 210 ms, over 10 runs on
a 1280×853 image — measured on a shared 4-thread build host, so a typical
laptop CPU should be faster. For video, `--frame-stride` trades frame rate
for coverage; a GPU or a nano-sized model (see model selection doc) raises
throughput further.

**Model quality (from the model card, held-out test):** mAP@50 0.634 overall;
person 0.908, hardhat 0.899, safety vest 0.860, no-safety vest 0.522,
no-hardhat 0.379. Missing-PPE classes are the hardest — expect some missed
violations and occasional false alarms, which is exactly why inferred
violations are labelled "verify manually".

## Installation

### Windows (PowerShell)

```powershell
git clone https://github.com/AhmadFarazKha/visionguard-ai.git
cd visionguard-ai
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts\download_model.py
python scripts\download_samples.py
```

### Linux / macOS

```bash
git clone https://github.com/AhmadFarazKha/visionguard-ai.git
cd visionguard-ai
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_model.py
python scripts/download_samples.py
```

The model weights (~45 MB) are downloaded from Hugging Face by the setup
script and are not committed to git.

## Usage

```bash
# Single image
PYTHONPATH=src python -m visionguard.cli image \
  --input assets/samples/engineers_site.jpg --output-dir outputs/engineers_site

# Video file (process every 2nd frame)
PYTHONPATH=src python -m visionguard.cli video \
  --input site_camera.mp4 --output-dir outputs/site_camera --frame-stride 2

# Reproduce all demo artifacts + demo video
python scripts/run_demo.py

# Run the test suite
pip install pytest
python -m pytest tests -q
```

On Windows PowerShell, set the path with `$env:PYTHONPATH = "src"` first, or
install the package with `pip install -e .` and use the `visionguard` command.

Each run writes to the output directory: annotated image/video, violation
snapshots, `incidents.csv`, `incidents.json`, `safety_report.md`, and
`safety_report.html`.

### Configuration

Edit [`config.yaml`](config.yaml) to change the confidence threshold,
required PPE list, inferred-violation behaviour, restricted zone, incident
cooldown, or to swap in a different ONNX model + class list.

## Project structure

```
visionguard-ai/
├── config.yaml                  # thresholds, required PPE, zone, model
├── requirements.txt             # lightweight CPU stack (no PyTorch)
├── pyproject.toml
├── src/visionguard/
│   ├── config.py                # config schema + class definitions
│   ├── detector.py              # ONNX inference, letterbox, decode, NMS
│   ├── rules.py                 # violation rule engine + compliance
│   ├── annotate.py              # boxes, labels, status banner
│   ├── incident_log.py          # CSV/JSON incident logging
│   ├── report.py                # Markdown + HTML safety reports
│   ├── pipeline.py              # image/video processing pipelines
│   └── cli.py                   # command-line interface
├── scripts/
│   ├── download_model.py        # fetch ONNX weights from Hugging Face
│   ├── download_samples.py      # fetch Pexels sample photos
│   └── run_demo.py              # reproduce outputs/ + demo video
├── assets/samples/              # Pexels sample photos + SOURCES.md
├── outputs/                     # annotated results, logs, reports, demo video
├── docs/MODEL_SELECTION.md      # 3-model evaluation and decision
└── tests/                       # 14 unit tests
```

## Model and data credits

- **Default model:** [constructelligence/construction-site-safety-hazards](https://huggingface.co/constructelligence/construction-site-safety-hazards)
  v0.3 — YOLOv8s fine-tuned from COCO on 7,450 construction-safety images.
  Weights **AGPL-3.0**; training data **CC BY 4.0** (Roboflow Universe
  Construction Site Safety and related datasets — full attribution on the
  model card).
- **Sample photos:** Pexels, under the [Pexels License](https://www.pexels.com/license/);
  photographers credited in [`assets/samples/SOURCES.md`](assets/samples/SOURCES.md).
- **License of this repository:** AGPL-3.0 (see [LICENSE](LICENSE)), matching
  the Ultralytics YOLO lineage of the model weights. If you deploy this as a
  network service, AGPL-3.0 requires publishing the service source.

## Limitations

- Missing-PPE detection (`NO-Hardhat`, `NO-Safety Vest`) is weaker than
  worn-PPE detection; violations can be missed, especially for small,
  occluded, or back-facing workers.
- Head coverings that are not hard hats (e.g. turbans, caps) can occasionally
  be classified as a hard hat — visible in the no-PPE sample output.
- In crowded scenes, PPE-to-person association by box overlap can mis-assign
  items; inferred violations in crowds need human verification.
- CPU throughput on the shared build host was 2.7 FPS at 640×640; plan frame
  stride, a smaller model, or GPU/edge acceleration for dense video.
- Camera monitoring of workers needs a legal basis and a stated purpose in
  most jurisdictions.

## Roadmap

- [ ] Multi-object tracking (ByteTrack) so incidents follow a worker across frames
- [ ] INT8-quantized model option for faster CPU/edge inference
- [ ] Live RTSP camera mode with alert webhooks (Telegram/email)
- [ ] Fine-tune on site-specific footage and publish per-site evaluation
- [ ] Streamlit dashboard for browsing incidents and compliance trends

## Author

**Ahmad Faraz Khan** — AI Engineer
GitHub: [github.com/AhmadFarazKha](https://github.com/AhmadFarazKha)

Built as an end-to-end Computer Vision / Machine Learning portfolio project:
model evaluation, real-time-inference engineering on CPU, a transparent
safety rule engine, incident logging, reporting, tests, and reproducible
demo artifacts.

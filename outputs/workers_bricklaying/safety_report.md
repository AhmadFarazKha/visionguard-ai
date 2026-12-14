# VisionGuard AI — Safety Report

Generated: 2026-12-14 01:44 UTC

## Summary

| Metric | Value |
|---|---|
| Source | workers_bricklaying.jpg |
| Persons detected (peak frame / image) | 2 |
| Compliant persons | 0 |
| Compliance rate | 0% |
| Direct violations (NO-* classes) | 1 |
| Inferred violations (person without detected PPE) | 3 |
| Total detections | 3 |
| Inference time | 512.3 ms/frame |
| Throughput | 1.7 FPS |

## Detections by class

| Class | Count |
|---|---|
| Person | 2 |
| NO-Safety Vest | 1 |

## Incidents

| Time (UTC) | Type | Kind | Severity | Confidence | Snapshot |
|---|---|---|---|---|---|
| 2026-12-14T01:44:34+00:00 | NO-Hardhat | inferred | medium | 0.82 | workers_bricklaying_violation_snapshot.jpg |
| 2026-12-14T01:44:34+00:00 | NO-Hardhat | inferred | medium | 0.51 | workers_bricklaying_violation_snapshot.jpg |
| 2026-12-14T01:44:34+00:00 | NO-Safety Vest | direct | high | 0.66 | workers_bricklaying_violation_snapshot.jpg |
| 2026-12-14T01:44:34+00:00 | NO-Safety Vest | inferred | medium | 0.51 | workers_bricklaying_violation_snapshot.jpg |

## Notes

VisionGuard AI is a decision-support / screening tool for human review. It is not a certified safety system and must not be used as the sole basis for compliance records or disciplinary action.

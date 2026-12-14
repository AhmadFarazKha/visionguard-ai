# VisionGuard AI — Safety Report

Generated: 2026-12-14 01:44 UTC

## Summary

| Metric | Value |
|---|---|
| Source | workers_roof.jpg |
| Persons detected (peak frame / image) | 8 |
| Compliant persons | 4 |
| Compliance rate | 50% |
| Direct violations (NO-* classes) | 0 |
| Inferred violations (person without detected PPE) | 4 |
| Total detections | 20 |
| Inference time | 302.5 ms/frame |
| Throughput | 3.2 FPS |

## Detections by class

| Class | Count |
|---|---|
| Person | 8 |
| Hardhat | 6 |
| Safety Vest | 6 |

## Incidents

| Time (UTC) | Type | Kind | Severity | Confidence | Snapshot |
|---|---|---|---|---|---|
| 2026-12-14T01:44:33+00:00 | NO-Hardhat | inferred | medium | 0.84 | workers_roof_violation_snapshot.jpg |
| 2026-12-14T01:44:33+00:00 | NO-Hardhat | inferred | medium | 0.48 | workers_roof_violation_snapshot.jpg |
| 2026-12-14T01:44:33+00:00 | NO-Safety Vest | inferred | medium | 0.83 | workers_roof_violation_snapshot.jpg |
| 2026-12-14T01:44:33+00:00 | NO-Safety Vest | inferred | medium | 0.77 | workers_roof_violation_snapshot.jpg |

## Notes

VisionGuard AI is a decision-support / screening tool for human review. It is not a certified safety system and must not be used as the sole basis for compliance records or disciplinary action.

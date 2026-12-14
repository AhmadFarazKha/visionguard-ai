# VisionGuard AI — Safety Report

Generated: 2026-12-14 01:44 UTC

## Summary

| Metric | Value |
|---|---|
| Source | site_workers_no_ppe.jpg |
| Persons detected (peak frame / image) | 2 |
| Compliant persons | 0 |
| Compliance rate | 0% |
| Direct violations (NO-* classes) | 3 |
| Inferred violations (person without detected PPE) | 0 |
| Total detections | 6 |
| Inference time | 321.6 ms/frame |
| Throughput | 3.1 FPS |

## Detections by class

| Class | Count |
|---|---|
| Person | 2 |
| NO-Safety Vest | 2 |
| Hardhat | 1 |
| NO-Hardhat | 1 |

## Incidents

| Time (UTC) | Type | Kind | Severity | Confidence | Snapshot |
|---|---|---|---|---|---|
| 2026-12-14T01:44:33+00:00 | NO-Hardhat | direct | high | 0.44 | site_workers_no_ppe_violation_snapshot.jpg |
| 2026-12-14T01:44:33+00:00 | NO-Safety Vest | direct | high | 0.52 | site_workers_no_ppe_violation_snapshot.jpg |
| 2026-12-14T01:44:33+00:00 | NO-Safety Vest | direct | high | 0.45 | site_workers_no_ppe_violation_snapshot.jpg |

## Notes

VisionGuard AI is a decision-support / screening tool for human review. It is not a certified safety system and must not be used as the sole basis for compliance records or disciplinary action.

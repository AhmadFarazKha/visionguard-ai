"""Safety report generation (Markdown + static HTML dashboard)."""
from __future__ import annotations

import html
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

DISCLAIMER = (
    "VisionGuard AI is a decision-support / screening tool for human review. "
    "It is not a certified safety system and must not be used as the sole "
    "basis for compliance records or disciplinary action."
)


def _summary_lines(result: dict) -> list[tuple[str, str]]:
    rate = result.get("compliance_rate")
    return [
        ("Source", str(result.get("source", "-"))),
        ("Persons detected (peak frame / image)", str(result.get("persons_detected", 0))),
        ("Compliant persons", str(result.get("compliant_persons", 0))),
        ("Compliance rate", f"{rate:.0%}" if rate is not None else "n/a (no persons)"),
        ("Direct violations (NO-* classes)", str(result.get("direct_violations", 0))),
        ("Inferred violations (person without detected PPE)",
         str(result.get("inferred_violations", 0))),
        ("Total detections", str(len(result.get("detections", [])))),
        ("Inference time", f"{result.get('inference_ms', 0):.1f} ms/frame"),
        ("Throughput", f"{result.get('fps', 0):.1f} FPS" if result.get("fps") else "-"),
    ]


def write_markdown_report(result: dict, incidents: list[dict],
                          path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "# VisionGuard AI — Safety Report",
        "",
        f"Generated: {now}",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "|---|---|",
    ]
    lines += [f"| {k} | {v} |" for k, v in _summary_lines(result)]

    counts = Counter(d["class_name"] for d in result.get("detections", []))
    lines += ["", "## Detections by class", "", "| Class | Count |", "|---|---|"]
    lines += [f"| {name} | {n} |" for name, n in counts.most_common()] or ["| - | 0 |"]

    lines += ["", "## Incidents", ""]
    if incidents:
        lines += [
            "| Time (UTC) | Type | Kind | Severity | Confidence | Snapshot |",
            "|---|---|---|---|---|---|",
        ]
        for inc in incidents:
            lines.append(
                f"| {inc['timestamp_utc']} | {inc['violation_type']} | {inc['kind']} "
                f"| {inc['severity']} | {inc['confidence']:.2f} "
                f"| {inc['snapshot_path'] or '-'} |"
            )
    else:
        lines.append("No violations recorded.")

    lines += ["", "## Notes", "", DISCLAIMER, ""]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def write_html_report(result: dict, incidents: list[dict],
                      path: str | Path, annotated_image: str = "") -> Path:
    """Self-contained static dashboard (no server, no external assets)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    violations = result.get("direct_violations", 0) + result.get(
        "inferred_violations", 0
    )
    status = "VIOLATION DETECTED" if violations else "COMPLIANT"
    status_color = "#c62828" if violations else "#2e7d32"
    cards = "".join(
        f'<div class="card"><div class="k">{html.escape(k)}</div>'
        f'<div class="v">{html.escape(v)}</div></div>'
        for k, v in _summary_lines(result)
    )
    rows = "".join(
        "<tr>"
        f"<td>{html.escape(str(i['timestamp_utc']))}</td>"
        f"<td>{html.escape(str(i['violation_type']))}</td>"
        f"<td>{html.escape(str(i['kind']))}</td>"
        f"<td>{html.escape(str(i['severity']))}</td>"
        f"<td>{float(i['confidence']):.2f}</td>"
        f"<td>{html.escape(str(i['snapshot_path'] or '-'))}</td></tr>"
        for i in incidents
    ) or '<tr><td colspan="6">No violations recorded.</td></tr>'
    img = (
        f'<h2>Annotated output</h2><img src="{html.escape(annotated_image)}" '
        'style="max-width:100%;border-radius:8px">'
        if annotated_image else ""
    )
    doc = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>VisionGuard AI — Safety Report</title>
<style>
body{{font-family:system-ui,Segoe UI,Arial,sans-serif;margin:2rem;background:#111827;color:#e5e7eb}}
h1{{margin-bottom:.2rem}} .status{{display:inline-block;padding:.4rem 1rem;border-radius:999px;
background:{status_color};color:#fff;font-weight:700}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:1rem;margin:1.2rem 0}}
.card{{background:#1f2937;border-radius:10px;padding:1rem}} .k{{color:#9ca3af;font-size:.85rem}}
.v{{font-size:1.35rem;font-weight:700;margin-top:.3rem}}
table{{border-collapse:collapse;width:100%;background:#1f2937;border-radius:10px;overflow:hidden}}
th,td{{padding:.6rem .8rem;text-align:left;border-bottom:1px solid #374151}}
small{{color:#9ca3af}}
</style></head><body>
<h1>VisionGuard AI — Safety Report</h1>
<p>Generated {now} &nbsp; <span class="status">{status}</span></p>
<div class="grid">{cards}</div>
{img}
<h2>Incidents</h2>
<table><tr><th>Time (UTC)</th><th>Type</th><th>Kind</th><th>Severity</th>
<th>Confidence</th><th>Snapshot</th></tr>{rows}</table>
<p><small>{html.escape(DISCLAIMER)}</small></p>
</body></html>"""
    path.write_text(doc, encoding="utf-8")
    return path

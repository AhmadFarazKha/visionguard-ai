import csv
import json

from visionguard.incident_log import IncidentLog
from visionguard.report import write_html_report, write_markdown_report
from visionguard.rules import Violation


def make_log():
    log = IncidentLog()
    log.add(
        Violation(type="NO-Hardhat", kind="direct", severity="high",
                  confidence=0.87, bbox_xyxy=[10, 20, 60, 80],
                  message="NO-Hardhat detected — required PPE missing"),
        source="site.jpg", snapshot_path="snap.jpg",
    )
    return log


def sample_result():
    return {
        "source": "site.jpg",
        "persons_detected": 2,
        "compliant_persons": 1,
        "compliance_rate": 0.5,
        "direct_violations": 1,
        "inferred_violations": 0,
        "detections": [
            {"class_name": "Person"}, {"class_name": "Person"},
            {"class_name": "NO-Hardhat"},
        ],
        "inference_ms": 42.0,
        "fps": 20.0,
    }


def test_incident_log_csv_and_json(tmp_path):
    log = make_log()
    csv_path = log.write_csv(tmp_path / "incidents.csv")
    json_path = log.write_json(tmp_path / "incidents.json")

    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    assert len(rows) == 1
    assert rows[0]["violation_type"] == "NO-Hardhat"
    assert rows[0]["severity"] == "high"
    assert rows[0]["snapshot_path"] == "snap.jpg"

    records = json.loads(json_path.read_text(encoding="utf-8"))
    assert records[0]["kind"] == "direct"
    assert records[0]["bbox_xyxy"] == [10, 20, 60, 80]


def test_reports_are_generated(tmp_path):
    log = make_log()
    md = write_markdown_report(sample_result(), log.records, tmp_path / "r.md")
    html_path = write_html_report(sample_result(), log.records, tmp_path / "r.html")
    md_text = md.read_text(encoding="utf-8")
    assert "Safety Report" in md_text
    assert "NO-Hardhat" in md_text
    assert "50%" in md_text
    html_text = html_path.read_text(encoding="utf-8")
    assert "VIOLATION DETECTED" in html_text
    assert "NO-Hardhat" in html_text

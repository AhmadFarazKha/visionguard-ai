from visionguard.config import Config
from visionguard.detector import Detection
from visionguard.rules import evaluate

W, H = 1000, 800


def det(name, conf, x1, y1, x2, y2):
    return Detection(class_id=0, class_name=name, confidence=conf,
                     x1=x1, y1=y1, x2=x2, y2=y2)


def compliant_worker():
    return [
        det("Person", 0.95, 100, 100, 300, 600),
        det("Hardhat", 0.92, 160, 100, 240, 170),
        det("Safety Vest", 0.90, 130, 250, 270, 450),
    ]


def test_compliant_worker_has_no_violations():
    result = evaluate(compliant_worker(), Config(), W, H)
    assert result["violations"] == []
    assert result["persons_detected"] == 1
    assert result["compliant_persons"] == 1
    assert result["compliance_rate"] == 1.0


def test_direct_no_hardhat_is_high_severity():
    dets = compliant_worker() + [det("NO-Hardhat", 0.88, 500, 120, 560, 180)]
    result = evaluate(dets, Config(), W, H)
    direct = [v for v in result["violations"] if v.kind == "direct"]
    assert len(direct) == 1
    assert direct[0].type == "NO-Hardhat"
    assert direct[0].severity == "high"


def test_person_without_ppe_is_inferred_violation():
    dets = [det("Person", 0.93, 100, 100, 300, 600)]
    result = evaluate(dets, Config(), W, H)
    inferred = [v for v in result["violations"] if v.kind == "inferred"]
    assert {v.type for v in inferred} == {"NO-Hardhat", "NO-Safety Vest"}
    assert all(v.severity == "medium" for v in inferred)
    assert result["compliant_persons"] == 0


def test_inferred_can_be_disabled():
    cfg = Config(inferred_violations=False)
    result = evaluate([det("Person", 0.93, 100, 100, 300, 600)], cfg, W, H)
    assert result["violations"] == []


def test_no_double_count_when_direct_flag_present():
    # Person + explicit NO-Hardhat on the head: one hardhat violation, not two.
    dets = [
        det("Person", 0.95, 100, 100, 300, 600),
        det("NO-Hardhat", 0.90, 160, 100, 240, 170),
        det("Safety Vest", 0.90, 130, 250, 270, 450),
    ]
    result = evaluate(dets, Config(), W, H)
    hardhat_violations = [v for v in result["violations"] if v.type == "NO-Hardhat"]
    assert len(hardhat_violations) == 1
    assert hardhat_violations[0].kind == "direct"


def test_zone_limits_violations():
    cfg = Config(zone=[0.5, 0.0, 1.0, 1.0])  # right half only
    dets = [
        det("NO-Hardhat", 0.9, 100, 100, 160, 160),   # left: ignored
        det("NO-Hardhat", 0.9, 700, 100, 760, 160),   # right: flagged
    ]
    result = evaluate(dets, cfg, W, H)
    assert len(result["violations"]) == 1
    assert result["violations"][0].bbox_xyxy[0] == 700


def test_mask_only_when_required():
    dets = compliant_worker() + [det("NO-Mask", 0.9, 180, 180, 220, 220)]
    assert evaluate(dets, Config(), W, H)["violations"] == []
    cfg = Config(required_ppe=["hardhat", "safety_vest", "mask"])
    result = evaluate(dets, cfg, W, H)
    assert [v.type for v in result["violations"]] == ["NO-Mask"]


def test_empty_scene():
    result = evaluate([], Config(), W, H)
    assert result["persons_detected"] == 0
    assert result["compliance_rate"] is None
    assert result["violations"] == []

import numpy as np

from visionguard.config import CLASS_NAMES
from visionguard.detector import decode_output, letterbox, nms


def test_letterbox_keeps_aspect_and_pads_grey():
    image = np.zeros((480, 1280, 3), dtype=np.uint8)
    canvas, scale, pad_x, pad_y = letterbox(image, 640)
    assert canvas.shape == (640, 640, 3)
    assert scale == 0.5
    assert pad_x == 0 and pad_y == 200
    assert (canvas[0, 0] == 114).all()


def test_nms_suppresses_same_class_overlap_only():
    boxes = np.array([
        [0, 0, 100, 100],
        [5, 5, 105, 105],      # overlaps box 0, same class -> suppressed
        [5, 5, 105, 105],      # same box, different class -> kept
        [300, 300, 400, 400],  # far away -> kept
    ], dtype=float)
    scores = np.array([0.9, 0.8, 0.85, 0.7])
    classes = np.array([5, 5, 0, 5])
    keep = nms(boxes, scores, classes, iou_threshold=0.45)
    assert keep == [0, 2, 3]


def test_decode_output_maps_boxes_back_to_image():
    # One anchor: Person (class 0) centered in a 640 letterbox of a 1280x480
    # image (scale 0.5, pad_y 200). Box 100x200 in letterbox space.
    output = np.zeros((1, 4 + len(CLASS_NAMES), 1), dtype=np.float32)
    output[0, 0, 0], output[0, 1, 0] = 320, 320   # cx, cy
    output[0, 2, 0], output[0, 3, 0] = 100, 200   # w, h
    output[0, 4 + 0, 0] = 0.95                    # Person score
    detections = decode_output(output, (480, 1280, 3), scale=0.5,
                               pad_x=0, pad_y=200, conf_threshold=0.35,
                               iou_threshold=0.45)
    assert len(detections) == 1
    det = detections[0]
    assert det.class_name == "Person"
    assert abs(det.x1 - 540) < 1 and abs(det.x2 - 740) < 1
    assert abs(det.y1 - 40) < 1 and abs(det.y2 - 440) < 1


def test_decode_output_threshold_filters_weak_scores():
    output = np.zeros((1, 4 + len(CLASS_NAMES), 3), dtype=np.float32)
    output[0, 4:, :] = 0.10
    detections = decode_output(output, (480, 640, 3), scale=1.0, pad_x=0,
                               pad_y=0, conf_threshold=0.35, iou_threshold=0.45)
    assert detections == []

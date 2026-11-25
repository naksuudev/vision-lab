import numpy as np
import pytest
from app.tracking import Motion, Tracker
from app.schemas import Options


def detection(y):
    return {"track_id": 1, "box": [0, y, 10, y + 10]}


def test_speed_crossings_and_line_jitter():
    motion = Motion()
    motion.update([detection(30)], 1, 100, 0.5)
    d = detection(55)
    counts = motion.update([d], 2, 100, 0.5)
    assert counts == {"up": 0, "down": 1}
    assert d["speed_px_s"] == 25
    assert len(d["path"]) == 2
    motion.update([detection(45)], 3, 100, 0.5)
    assert motion.crossings == counts
    assert motion.update([detection(30)], 4, 100, 0.5)["up"] == 1


def test_expired_tracks_do_not_create_false_crossings():
    motion = Motion()
    motion.update([detection(30)], 0, 100, 0.5)
    counts = motion.update([detection(70)], 4, 100, 0.5)
    assert counts["down"] == 0


def test_bytetrack_real_boxes_preserve_id_and_reset_after_gap():
    from ultralytics.engine.results import Boxes

    image = np.zeros((100, 100, 3), dtype=np.uint8)
    tracker = Tracker()
    boxes = Boxes(np.array([[10, 10, 30, 30, 0.9, 0]], dtype=np.float32), (100, 100))
    a = tracker.apply(boxes, image, Options(), 1)
    b = tracker.apply(boxes, image, Options(), 1.1)
    assert a.shape[0] == 1 and b.shape[0] == 1
    assert a[0, 4] == b[0, 4]
    previous = tracker.tracker
    tracker.apply(boxes, image, Options(), 5)
    assert tracker.tracker is not previous
    tracker.apply(
        Boxes(np.empty((0, 6), dtype=np.float32), (100, 100)), image, Options(), 5.1
    )

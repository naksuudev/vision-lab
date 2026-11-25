from collections import deque
from types import SimpleNamespace
import math


class Motion:
    """Per-connection motion state; speed uses capture time, not inference time."""

    def __init__(self):
        self.paths = {}
        self.last = {}
        self.sides = {}
        self.crossings = {"up": 0, "down": 0}

    def update(self, detections, timestamp, height, line):
        for track_id in list(self.last):
            if timestamp - self.last[track_id][2] > 3:
                self.last.pop(track_id, None)
                self.paths.pop(track_id, None)
                self.sides.pop(track_id, None)
        for d in detections:
            tid = d.get("track_id")
            if tid is None:
                continue
            x1, y1, x2, y2 = d["box"]
            x, y = (x1 + x2) / 2, (y1 + y2) / 2
            previous = self.last.get(tid)
            d["speed_px_s"] = None
            if previous and timestamp > previous[2]:
                d["speed_px_s"] = round(
                    math.hypot(x - previous[0], y - previous[1])
                    / (timestamp - previous[2]),
                    2,
                )
            # Dead band prevents counting jitter directly on the virtual line.
            distance = y - height * line
            side = 1 if distance > 3 else (-1 if distance < -3 else 0)
            old_side = self.sides.get(tid, 0)
            if old_side and side and side != old_side:
                self.crossings["down" if side > 0 else "up"] += 1
            if side:
                self.sides[tid] = side
            self.last[tid] = (x, y, timestamp)
            self.paths.setdefault(tid, deque(maxlen=40)).append(
                [round(x, 1), round(y, 1)]
            )
            d["path"] = list(self.paths[tid])
        return self.crossings.copy()


class Tracker:
    def __init__(self):
        self.key = None
        self.tracker = None
        self.motion = Motion()
        self.timestamp = None

    def apply(self, boxes, image, options, timestamp):
        from ultralytics.trackers.byte_tracker import BYTETracker

        # Reset if geometry/model/settings change, or the source seeks/restarts/pauses.
        key = (
            options.model,
            options.device,
            tuple(options.prompts),
            options.line,
            image.shape[:2],
        )
        if (
            key != self.key
            or self.timestamp is None
            or not 0 < timestamp - self.timestamp < 3
        ):
            self.tracker = BYTETracker(
                SimpleNamespace(
                    track_high_thresh=0.25,
                    track_low_thresh=0.1,
                    new_track_thresh=0.25,
                    track_buffer=30,
                    match_thresh=0.8,
                    fuse_score=True,
                )
            )
            self.motion = Motion()
            self.key = key
        self.timestamp = timestamp
        return self.tracker.update(boxes.cpu().numpy(), image)

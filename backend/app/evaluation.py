"""Detection metrics for explicitly labeled images, using 101-point interpolated AP.

This is a transparent all-area evaluator, not the full COCO evaluator (which also
uses area ranges, crowd/ignore flags and max-detection conventions).
"""

import numpy as np
from .schemas import EvaluationRequest


def iou(a, b):
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, right - left) * max(0, bottom - top)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union > 0 else 0.0


def matches(images, label, threshold, confidence=0):
    targets = {
        i.image_id: [a for a in i.ground_truth if a.label == label] for i in images
    }
    predictions = sorted(
        (
            (p.confidence, i.image_id, p)
            for i in images
            for p in i.predictions
            if p.label == label and p.confidence >= confidence
        ),
        key=lambda p: -p[0],
    )
    used, true, overlaps = set(), [], []
    for _, image_id, prediction in predictions:
        candidates = [
            (iou(prediction.box, g.box), j)
            for j, g in enumerate(targets[image_id])
            if (image_id, j) not in used
        ]
        overlap, index = max(candidates, default=(0, -1))
        hit = overlap >= threshold and index >= 0
        true.append(int(hit))
        if hit:
            used.add((image_id, index))
            overlaps.append(overlap)
    return np.array(true), sum(map(len, targets.values())), overlaps


def average_precision(tp, total):
    if not total:
        return None
    if not len(tp):
        return 0.0
    recall = np.cumsum(tp) / total
    precision = np.cumsum(tp) / np.arange(1, len(tp) + 1)
    return float(
        np.mean(
            [max(precision[recall >= r], default=0) for r in np.linspace(0, 1, 101)]
        )
    )


def evaluate(request: EvaluationRequest):
    labels = sorted(
        {a.label for i in request.images for a in [*i.ground_truth, *i.predictions]}
    )
    per_class, overlaps, all_tp, all_fp, all_fn = [], [], 0, 0, 0
    aps = []
    for label in labels:
        true, total, matched_ious = matches(
            request.images, label, request.iou_threshold, request.confidence_threshold
        )
        tp, fp, fn = (
            int(true.sum()),
            int(len(true) - true.sum()),
            int(total - true.sum()),
        )
        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / total if total else 0
        thresholds = [
            average_precision(matches(request.images, label, float(t))[0], total)
            for t in np.linspace(0.5, 0.95, 10)
        ]
        if total:
            aps.append(thresholds)
        per_class.append(
            {
                "label": label,
                "ground_truth": total,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": precision,
                "recall": recall,
                "f1": 2 * precision * recall / (precision + recall)
                if precision + recall
                else 0,
                "ap50": thresholds[0],
                "ap50_95": float(np.mean(thresholds)) if total else None,
            }
        )
        overlaps.extend(matched_ious)
        all_tp += tp
        all_fp += fp
        all_fn += fn
    # Class-agnostic spatial assignment exposes misclassification rather than hiding it.
    matrix = np.zeros((len(labels) + 1, len(labels) + 1), dtype=int)
    lookup = {label: j for j, label in enumerate(labels)}
    for image in request.images:
        predictions = sorted(
            [
                p
                for p in image.predictions
                if p.confidence >= request.confidence_threshold
            ],
            key=lambda p: -p.confidence,
        )
        used = set()
        for prediction in predictions:
            overlap, index = max(
                (
                    (iou(prediction.box, g.box), j)
                    for j, g in enumerate(image.ground_truth)
                    if j not in used
                ),
                default=(0, -1),
            )
            if index >= 0 and overlap >= request.iou_threshold:
                used.add(index)
                matrix[
                    lookup[image.ground_truth[index].label], lookup[prediction.label]
                ] += 1
            else:
                matrix[-1, lookup[prediction.label]] += 1
        for j, target in enumerate(image.ground_truth):
            if j not in used:
                matrix[lookup[target.label], -1] += 1
    precision = all_tp / (all_tp + all_fp) if all_tp + all_fp else 0
    recall = all_tp / (all_tp + all_fn) if all_tp + all_fn else 0
    return {
        "images": len(request.images),
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall)
        if precision + recall
        else 0,
        "mean_matched_iou": float(np.mean(overlaps)) if overlaps else None,
        "map50": float(np.mean([a[0] for a in aps])) if aps else None,
        "map50_95": float(np.mean(aps)) if aps else None,
        "tp": all_tp,
        "fp": all_fp,
        "fn": all_fn,
        "per_class": per_class,
        "confusion_matrix": {
            "labels": [*labels, "(background)"],
            "rows": "ground truth",
            "columns": "prediction",
            "values": matrix.tolist(),
        },
        "method": "101-point interpolated AP, all areas; AP uses all supplied scores. Not the full COCO protocol.",
    }

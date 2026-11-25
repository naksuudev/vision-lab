# Labeled-data evaluation

The API consumes predictions and independently annotated ground truth. It does not infer ground truth from model output. All boxes use absolute **[x1, y1, x2, y2]** pixel coordinates, after EXIF orientation, in the same coordinate system. Class names must match exactly.

```json
{
  "images": [
    {
      "image_id": "image-001",
      "ground_truth": [{"label": "person", "box": [10, 20, 100, 200]}],
      "predictions": [{"label": "person", "box": [12, 21, 101, 199], "confidence": 0.9}]
    },
    {"image_id": "verified-empty-image", "ground_truth": [], "predictions": []}
  ],
  "iou_threshold": 0.5,
  "confidence_threshold": 0.25
}
```

The example is synthetic format documentation, not evidence of model performance. Provide your own held-out labels. Include all labeled images, including misses and verified empty images. Missing `ground_truth`, duplicate IDs, invalid boxes, and out-of-range thresholds are rejected. Limits: 1,000 images, 500 boxes per image per list, and 20,000 total boxes.

## Method

- Predictions are ordered by decreasing confidence; a prediction matches at most one unused ground-truth box of the same class and image at the requested IoU threshold. Duplicate detections are false positives.
- Precision = TP/(TP+FP), recall = TP/(TP+FN), F1 = 2PR/(P+R). Overall metrics use micro-averaged counts, filtered at `confidence_threshold`. Zero denominators yield zero. Per-class support/counts are returned so this convention is visible.
- Mean matched IoU averages same-class true positives only; it is `null` if no matches exist. It does not score missed objects.
- AP uses **all supplied prediction scores**, irrespective of the operating confidence threshold. Use low-threshold predictions for a valid precision/recall curve; predictions already discarded at inference cannot be recovered.
- AP is 101-point interpolated precision across recall 0..1. mAP@50 averages AP at IoU 0.50 across classes with ground truth. mAP@50:95 averages ten IoU thresholds (0.50 through 0.95, step 0.05). No-ground-truth datasets yield `null` mAP; prediction-only classes still contribute false positives to operating metrics.
- The confusion matrix matches spatially without class restrictions, in descending confidence order, at the operating IoU threshold. Rows are actual labels, columns are predicted labels. The background row counts unmatched predictions; the background column counts missed labels.

This is an all-area evaluator. It is **not the complete COCO protocol**: no crowd/ignore regions, area buckets, segmentation, or COCO max-detection conventions. For published COCO comparisons, use the official evaluator or Ultralytics validation on the correctly configured labeled dataset. This workspace does not ingest COCO/YOLO dataset archives directly; transform labels and predictions into the documented JSON format.

Do not optimize parameters on the final test set. Separate training, validation, and test data. Record model weights, software versions, device, image resolution, thresholds, and dataset provenance with reported scores.

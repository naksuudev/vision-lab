import pytest
from pydantic import ValidationError
from app.evaluation import iou, evaluate
from app.schemas import EvaluationRequest


def annotation(label="person", box=None, confidence=0.9):
    return {"label": label, "box": box or [0, 0, 10, 10], "confidence": confidence}


def request(truth, predictions, **kwargs):
    return EvaluationRequest.model_validate(
        {
            "images": [
                {"image_id": "a", "ground_truth": truth, "predictions": predictions}
            ],
            **kwargs,
        }
    )


def test_iou_known_geometry():
    assert iou([0, 0, 10, 10], [5, 0, 15, 10]) == pytest.approx(1 / 3)
    assert iou([0, 0, 10, 10], [10, 10, 20, 20]) == 0


def test_perfect():
    r = evaluate(request([annotation()], [annotation()]))
    for key in ("precision", "recall", "f1", "mean_matched_iou", "map50", "map50_95"):
        assert r[key] == 1


def test_duplicate_prediction_is_false_positive():
    r = evaluate(request([annotation()], [annotation(), annotation(confidence=0.8)]))
    assert r["tp"] == 1 and r["fp"] == 1 and r["fn"] == 0
    assert r["precision"] == 0.5
    assert r["recall"] == 1
    assert r["f1"] == pytest.approx(2 / 3)
    assert r["map50"] == 1  # Lower-ranked duplicate follows full recall.


def test_wrong_class_confusion_and_recall():
    r = evaluate(request([annotation()], [annotation("car")]))
    assert r["tp"] == 0 and r["fp"] == 1 and r["fn"] == 1
    assert r["map50"] == 0
    matrix = r["confusion_matrix"]
    assert (
        matrix["values"][matrix["labels"].index("person")][
            matrix["labels"].index("car")
        ]
        == 1
    )


def test_all_negative_dataset_ap_undefined():
    r = evaluate(request([], [annotation()]))
    assert r["map50"] is None and r["map50_95"] is None
    assert r["fp"] == 1


def test_missing_predictions_count_false_negatives():
    r = evaluate(request([annotation()], []))
    assert r["fn"] == 1 and r["recall"] == 0 and r["map50"] == 0
    assert r["mean_matched_iou"] is None


def test_ap_uses_all_scores_but_operating_metrics_use_threshold():
    r = evaluate(
        request([annotation()], [annotation(confidence=0.1)], confidence_threshold=0.5)
    )
    assert r["recall"] == 0
    assert r["map50"] == 1


def test_high_ranked_false_positive_lowers_ap():
    r = evaluate(
        request(
            [annotation()],
            [
                annotation(box=[20, 20, 30, 30], confidence=0.99),
                annotation(confidence=0.8),
            ],
        )
    )
    assert r["map50"] == 0.5


def test_matching_never_crosses_image_boundaries():
    r = evaluate(
        EvaluationRequest.model_validate(
            {
                "images": [
                    {
                        "image_id": "a",
                        "ground_truth": [annotation()],
                        "predictions": [],
                    },
                    {
                        "image_id": "b",
                        "ground_truth": [],
                        "predictions": [annotation()],
                    },
                ]
            }
        )
    )
    assert r["tp"] == 0 and r["fp"] == 1 and r["fn"] == 1


def test_duplicate_ids_and_degenerate_boxes_rejected():
    with pytest.raises(ValidationError):
        request([annotation(box=[10, 0, 0, 10])], [])
    with pytest.raises(ValidationError):
        EvaluationRequest.model_validate(
            {"images": [{"image_id": "a", "ground_truth": [], "predictions": []}] * 2}
        )

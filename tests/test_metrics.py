from pathlib import Path

import numpy as np
import pytest

from cuneiform.evaluation import evaluate
from cuneiform.schemas import Bundle


def test_equal_class_weight_and_unseen() -> None:
    y = np.array([1, 1, 1, 2, 99])
    predictions = np.array([[1, 2, 3, 4, 5]] * 5)
    results = evaluate(y, predictions, np.array([1, 1, 2, 3, 4, 5]), top_k=2)
    rare = next(row for row in results if row["group"] == "rare")
    assert rare["classes"] == 2
    assert rare["samples"] == 4
    assert rare["accuracy"] == 0.75
    assert rare["macro_recall_1"] == 0.5
    assert rare["macro_recall_k"] == rare["macro_recall_5"] == 1.0
    assert rare["macro_mrr_5"] == 0.75


def test_frequency_boundaries() -> None:
    reference = np.repeat([1, 2, 3, 4, 5], [1, 5, 6, 49, 50])
    data = evaluate(np.arange(1, 6), np.tile(np.arange(1, 6), (5, 1)), reference)
    assert {r["group"]: r["classes"] for r in data} == {
        "known": 5,
        "rare": 4,
        "very_rare": 2,
        "medium": 2,
        "frequent": 1,
    }


def test_all_published_metrics_match_raw_predictions() -> None:
    bundle = Bundle.model_validate_json(Path("artifacts/experiments.json").read_bytes())
    with np.load("artifacts/predictions.npz", allow_pickle=False) as arrays:
        for run in bundle.experiments:
            y = arrays[run.split + "_truth"]
            top = arrays[run.id]
            assert top.shape == (len(y), 5)
            assert np.all(np.diff(np.sort(top, axis=1), axis=1) > 0)
            rows = evaluate(y, top, arrays[run.split + "_reference"])
            for recorded, computed in zip(run.metrics, rows, strict=True):
                assert computed["group"] == recorded.group
                assert computed["macro_recall_1"] == pytest.approx(recorded.macro_recall_1)
                assert computed["macro_recall_5"] == pytest.approx(recorded.macro_recall_5)
                assert computed["macro_mrr_5"] == pytest.approx(recorded.macro_mrr_5)
                assert computed["accuracy"] == pytest.approx(recorded.accuracy)

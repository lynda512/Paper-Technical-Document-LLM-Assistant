from src.evaluation.retrieval_metrics import (
    evaluate_metrics,
    hit_at_k,
    precision_at_k,
    recall_at_k,
    rr_at_k,
)

ACTUAL = [10, 20, 30]
PREDICTED = [99, 10, 88, 30, 77]  # hits at rank 2 and rank 4


def test_precision_at_k():
    assert precision_at_k(ACTUAL, PREDICTED, k=5) == 2 / 5


def test_recall_at_k():
    assert recall_at_k(ACTUAL, PREDICTED, k=5) == 2 / 3


def test_rr_at_k_finds_first_hit():
    assert rr_at_k(ACTUAL, PREDICTED, k=5) == 1 / 2


def test_rr_at_k_no_hit_returns_zero():
    assert rr_at_k([1, 2], [3, 4, 5], k=3) == 0.0


def test_hit_at_k_counts_any_alternative_page_as_full_hit():
    assert hit_at_k(ACTUAL, PREDICTED, k=5) == 1.0
    assert hit_at_k(ACTUAL, PREDICTED, k=1) == 0.0
    assert hit_at_k([], PREDICTED, k=5) == 0.0


def test_empty_actual_returns_zero_for_all_metrics():
    assert precision_at_k([], [1, 2, 3], k=3) == 0.0
    assert recall_at_k([], [1, 2, 3], k=3) == 0.0
    assert rr_at_k([], [1, 2, 3], k=3) == 0.0


def test_evaluate_metrics_averages_across_batch():
    actual_batch = [[10, 20, 30], [40, 50]]
    predicted_batch = [[99, 10, 88, 30, 77], [40, 99, 50, 88, 77]]

    result = evaluate_metrics(actual_batch, predicted_batch, k=3)

    assert set(result.keys()) == {"Mean Precision@3", "Mean Recall@3", "MRR@3"}
    assert 0.0 <= result["Mean Precision@3"] <= 1.0

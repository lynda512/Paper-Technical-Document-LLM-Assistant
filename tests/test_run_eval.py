import pandas as pd
import pytest

from src.evaluation.run_eval import summarize_by_tag


def _records():
    rows = []
    for retriever, recalls in {"dense": [1, 0, 0], "hybrid": [1, 1, 0]}.items():
        for tag, recall in zip(["lookup", "lookup", "paraphrase"], recalls):
            rows.append({"chunk_size": 256, "retriever": retriever, "tag": tag, "question": "q",
                         "precision@5": recall / 5, "recall@5": recall, "mrr@5": recall})
    return pd.DataFrame(rows)


def test_summarize_by_tag_means_per_tag_and_overall():
    out = summarize_by_tag(_records(), k=5).set_index(["retriever", "tag"])

    assert out.loc[("dense", "lookup"), "recall@5"] == pytest.approx(0.5)
    assert out.loc[("hybrid", "lookup"), "recall@5"] == pytest.approx(1.0)
    assert out.loc[("hybrid", "paraphrase"), "recall@5"] == 0
    assert out.loc[("hybrid", "all"), "recall@5"] == pytest.approx(2 / 3)
    assert out.loc[("dense", "all"), "n_questions"] == 3
    assert out.loc[("dense", "lookup"), "n_questions"] == 2

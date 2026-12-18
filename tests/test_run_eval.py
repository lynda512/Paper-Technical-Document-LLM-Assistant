import pandas as pd
import pytest

from src.evaluation.run_eval import summarize_by


def _records():
    rows = []
    for retriever, recalls in {"dense": [1, 0, 0], "hybrid": [1, 1, 0]}.items():
        for qtype, recall in zip(["lookup", "lookup", "paraphrase"], recalls):
            rows.append({"chunk_size": 256, "retriever": retriever, "question_type": qtype,
                         "modality": "text", "question": "q",
                         "precision@5": recall / 5, "recall@5": recall, "mrr@5": recall})
    return pd.DataFrame(rows)


def test_summarize_by_means_per_group_and_overall():
    out = summarize_by(_records(), "question_type", k=5)

    assert set(out["breakdown"]) == {"question_type"}
    out = out.set_index(["retriever", "group"])
    assert out.loc[("dense", "lookup"), "recall@5"] == pytest.approx(0.5)
    assert out.loc[("hybrid", "lookup"), "recall@5"] == pytest.approx(1.0)
    assert out.loc[("hybrid", "paraphrase"), "recall@5"] == 0
    assert out.loc[("hybrid", "all"), "recall@5"] == pytest.approx(2 / 3)
    assert out.loc[("dense", "all"), "n_questions"] == 3
    assert out.loc[("dense", "lookup"), "n_questions"] == 2


# --- citation scoring and the run_config wiring ---------------------------------------
import numpy as np  # noqa: E402

from src.evaluation import run_eval  # noqa: E402
from src.evaluation.run_eval import score_answer, summarize_citations  # noqa: E402

CHUNKS = [{"doc": "a.pdf", "pages": [5], "text": "t"}, {"doc": "a.pdf", "pages": [6], "text": "t"}]


def test_score_answer_separates_wrong_page_from_made_up_page():
    resp = {"status": "success",
            "answer": "X [Source: a.pdf, Page: 5]. Y [Source: a.pdf, Page: 6]. Z [Source: b.pdf, Page: 9]."}
    s = score_answer(resp, {"a.pdf:5"}, CHUNKS)

    assert s["n_citations"] == 3
    assert s["citation_accuracy"] == pytest.approx(1 / 3)
    assert s["citations_in_context"] == pytest.approx(2 / 3)  # b.pdf p9 was never retrieved
    assert s["llm_error"] is False


def test_score_answer_flags_llm_errors_instead_of_scoring_them():
    s = score_answer({"status": "error", "answer": "Connection Error"}, {"a.pdf:5"}, CHUNKS)
    assert s["llm_error"] is True
    assert np.isnan(s["citation_accuracy"])


def test_summarize_citations_averages_over_citing_answers_only():
    scored = [
        score_answer({"status": "success", "answer": "[Source: a.pdf, Page: 5]"}, {"a.pdf:5"}, CHUNKS),
        score_answer({"status": "success", "answer": "no citation"}, {"a.pdf:5"}, CHUNKS),
        score_answer({"status": "error", "answer": "x"}, {"a.pdf:5"}, CHUNKS),
    ]
    out = summarize_citations(scored)

    assert out["citation_accuracy"] == 1.0
    assert out["cited_share"] == 0.5
    assert out["llm_errors"] == 1


class _FakePipe:
    class rag:  # noqa: N801 - mimics pipe.rag.retriever.close()
        class retriever:  # noqa: N801
            @staticmethod
            def close():
                pass

    def retrieve(self, question, k):
        return [{"doc": "a.pdf", "pages": [p], "text": "t", "meta": {}} for p in (9, 5, 6)][:k]

    def answer(self, question, chunks):
        return {"status": "success", "answer": "It is 40% [Source: a.pdf, Page: 5]."}


def test_run_config_reports_ndcg_and_citation_accuracy(monkeypatch):
    monkeypatch.setattr(run_eval, "build_pipeline", lambda *a: _FakePipe())
    testset = [{"id": "ncap-001", "question": "q?", "question_type": "lookup", "modality": "text",
                "sources": [{"doc": "a.pdf", "pages": [5]}]}]

    row, records = run_eval.run_config(testset, 256, "dense", 3, False, None, None, None, with_citations=True)

    assert row["ndcg@3"] == pytest.approx(1 / np.log2(3))  # the answer page is at rank 2
    assert row["citation_accuracy"] == 1.0
    assert row["cited_share"] == 1.0
    assert records[0]["n_citations"] == 1


class _BrokenLLMPipe(_FakePipe):
    def __init__(self):
        self.calls = 0

    def answer(self, question, chunks):
        self.calls += 1
        return {"status": "model_error", "answer": "Reload the model."}


def test_run_config_stops_after_consecutive_llm_errors(monkeypatch):
    pipe = _BrokenLLMPipe()
    monkeypatch.setattr(run_eval, "build_pipeline", lambda *a: pipe)
    testset = [{"id": f"ncap-{i:03d}", "question": "q?", "sources": [{"doc": "a.pdf", "pages": [5]}]}
               for i in range(1, 11)]

    row, records = run_eval.run_config(testset, 256, "dense", 3, False, None, None, None, with_citations=True)

    assert pipe.calls == run_eval.MAX_CONSECUTIVE_LLM_ERRORS
    assert "failed 3 questions in a row" in row["stopped_early"]
    assert "Reload the model" in row["stopped_early"]
    assert len(records) == 3  # answered questions are kept for the partial results
    assert row["llm_errors"] == 3


def test_testset_docs_lists_each_labelled_pdf_once():
    from src.evaluation.run_eval import testset_docs
    testset = [
        {"sources": [{"doc": "b.pdf", "pages": [1]}, {"doc": "a.pdf", "pages": [2]}]},
        {"sources": [{"doc": "a.pdf", "pages": [3]}]},
    ]
    assert testset_docs(testset) == ("a.pdf", "b.pdf")


def test_load_pages_indexes_only_testset_pdfs(make_pdf, tmp_path):
    from src.evaluation.run_eval import load_pages
    make_pdf("labelled.pdf", ["Labelled page one.", "Labelled page two."])
    make_pdf("unrelated.pdf", ["Unrelated page."])

    pages = load_pages(tmp_path, ("labelled.pdf",))

    assert {p["source"] for p in pages} == {"labelled.pdf"}


def test_load_pages_fails_on_missing_testset_pdf(tmp_path):
    from src.evaluation.run_eval import load_pages
    with pytest.raises(FileNotFoundError, match="missing.pdf"):
        load_pages(tmp_path, ("missing.pdf",))


class _FakeJudge:
    def __init__(self, verdicts):
        self.verdicts = list(verdicts)

    def grade(self, question, reference, answer):
        v = self.verdicts.pop(0)
        if v is None:
            return {"verdict": None, "correctness": float("nan"), "judge_reason": "judge down", "judge_error": True}
        score = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0, "refused": 0.0}[v]
        return {"verdict": v, "correctness": score, "judge_reason": "", "judge_error": False}


def _cases(n, ground_truth="40 km/h"):
    return [{"id": f"ncap-{i:03d}", "question": "q?", "ground_truth": ground_truth,
             "sources": [{"doc": "a.pdf", "pages": [5]}]} for i in range(1, n + 1)]


def test_run_config_grades_answers_for_correctness(monkeypatch):
    monkeypatch.setattr(run_eval, "build_pipeline", lambda *a: _FakePipe())
    judge = _FakeJudge(["correct", "partial", "refused", None])

    row, records = run_eval.run_config(_cases(4), 256, "dense", 3, False, None, None, None, judge=judge)

    assert row["correctness"] == pytest.approx(0.5)  # (1 + 0.5 + 0) / 3; the judge error is left out
    assert row["correct_share"] == pytest.approx(1 / 3)
    assert row["refused_share"] == pytest.approx(1 / 3)
    assert row["judge_errors"] == 1
    assert [r["verdict"] for r in records] == ["correct", "partial", "refused", None]
    assert row["cited_share"] == 1.0  # a judge implies answers, so citations are scored too


def test_run_config_stops_after_consecutive_judge_errors(monkeypatch):
    monkeypatch.setattr(run_eval, "build_pipeline", lambda *a: _FakePipe())

    row, records = run_eval.run_config(_cases(10), 256, "dense", 3, False, None, None, None,
                                       judge=_FakeJudge([None] * 10))

    assert len(records) == run_eval.MAX_CONSECUTIVE_LLM_ERRORS
    assert "judge down" in row["stopped_early"]

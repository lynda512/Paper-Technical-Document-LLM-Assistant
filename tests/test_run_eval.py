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


# --- resuming an answer run ---------------------------------------------------------------
class _CountingPipe(_FakePipe):
    def __init__(self, fail_from=None):
        self.asked, self.fail_from = [], fail_from

    def answer(self, question, chunks):
        self.asked.append(question)
        if self.fail_from is not None and len(self.asked) >= self.fail_from:
            return {"status": "model_error", "answer": "Reload the model."}
        return super().answer(question, chunks)


def _numbered(n):
    return [{"id": f"ncap-{i:03d}", "question": f"q{i}?", "ground_truth": "40%",
             "sources": [{"doc": "a.pdf", "pages": [5]}]} for i in range(1, n + 1)]


def _saved_row(i, answer="Saved [Source: a.pdf, Page: 5].", llm_error=False, verdict=None, judge_error=None):
    return {"chunk_size": 256, "retriever": "dense", "id": f"ncap-{i:03d}", "question": f"q{i}?",
            "answer": answer, "llm_error": llm_error, "verdict": verdict,
            "correctness": {"correct": 1.0, "incorrect": 0.0}.get(verdict, np.nan),
            "judge_reason": "ok" if verdict else None, "judge_error": judge_error}


def test_load_saved_answers_skips_failed_answers_and_failed_grades(tmp_path):
    path = tmp_path / "answers_per_question.csv"
    pd.DataFrame([
        _saved_row(1, verdict="correct", judge_error=False),
        _saved_row(2, answer="Connection Error", llm_error=True),
        _saved_row(3, verdict=None, judge_error=True),
        _saved_row(4, answer=None),
    ]).to_csv(path, index=False)

    saved = run_eval.load_saved_answers(path)

    assert set(saved) == {(256, "dense", "ncap-001"), (256, "dense", "ncap-003")}
    assert saved[(256, "dense", "ncap-001")]["grade"]["verdict"] == "correct"
    assert saved[(256, "dense", "ncap-001")]["grade"]["judge_error"] is False
    assert "grade" not in saved[(256, "dense", "ncap-003")]  # the judge failed: grade it again
    assert run_eval.load_saved_answers(tmp_path / "missing.csv") == {}


def test_run_config_reuses_saved_answers_and_asks_only_the_rest(monkeypatch):
    pipe = _CountingPipe()
    monkeypatch.setattr(run_eval, "build_pipeline", lambda *a: pipe)
    saved = {(256, "dense", "ncap-001"): {"answer": "Saved [Source: a.pdf, Page: 9]."},
             (256, "dense", "ncap-002"): {"answer": "Saved [Source: a.pdf, Page: 5]."}}
    progress = []

    row, records = run_eval.run_config(_numbered(3), 256, "dense", 3, False, None, None, None,
                                       with_citations=True, saved_answers=saved,
                                       on_answer=lambda recs: progress.append(len(recs)))

    assert pipe.asked == ["q3?"]
    assert records[0]["answer"].startswith("Saved")
    assert records[0]["citation_accuracy"] == 0.0  # a saved answer is scored again
    assert records[1]["citation_accuracy"] == 1.0
    assert progress == [1, 2, 3]  # progress is reported after every answer


def test_run_config_reuses_saved_grades_and_grades_the_rest(monkeypatch):
    pipe = _CountingPipe()
    monkeypatch.setattr(run_eval, "build_pipeline", lambda *a: pipe)
    graded = {"verdict": "correct", "correctness": 1.0, "judge_reason": "ok", "judge_error": False}
    saved = {(256, "dense", "ncap-001"): {"answer": "Saved.", "grade": graded},
             (256, "dense", "ncap-002"): {"answer": "Saved, not graded."}}
    judge = _FakeJudge(["incorrect", "partial"])

    row, records = run_eval.run_config(_numbered(3), 256, "dense", 3, False, None, None, None,
                                       judge=judge, saved_answers=saved)

    assert pipe.asked == ["q3?"]
    assert [r["verdict"] for r in records] == ["correct", "incorrect", "partial"]
    assert judge.verdicts == []


def test_keep_unreached_keeps_saved_rows_a_stopped_run_did_not_reach():
    previous = pd.DataFrame([_saved_row(i) for i in (1, 2, 3)])
    now = pd.DataFrame([dict(_saved_row(1), answer="new")])

    out = run_eval.keep_unreached(now, previous)

    assert out["id"].tolist() == ["ncap-001", "ncap-002", "ncap-003"]
    assert out.loc[0, "answer"] == "new"
    assert run_eval.keep_unreached(now, None) is now


def _run_main(monkeypatch, tmp_path, pipe, *extra):
    testset = tmp_path / "testset.json"
    testset.write_text(pd.Series(_numbered(6)).to_json(orient="values"), encoding="utf-8")
    monkeypatch.setattr(run_eval, "build_pipeline", lambda *a: pipe)
    monkeypatch.setattr("sys.argv", ["run_eval", "--testset", str(testset), "--k", "3",
                                     "--chunk-sizes", "256", "--retrievers", "dense", "--with-citations",
                                     "--out", str(tmp_path / "answers.csv"), *extra])
    try:
        run_eval.main()
    except SystemExit as stop:
        return str(stop)
    return ""


def test_main_resume_continues_a_run_that_stopped(monkeypatch, tmp_path):
    first = _CountingPipe(fail_from=3)  # answers q1, q2, then the LLM breaks
    message = _run_main(monkeypatch, tmp_path, first)
    assert "with --resume" in message
    saved = pd.read_csv(tmp_path / "answers_per_question.csv")
    assert saved["llm_error"].tolist() == [False, False, True, True, True]

    second = _CountingPipe()
    assert _run_main(monkeypatch, tmp_path, second, "--resume") == ""

    assert second.asked == ["q3?", "q4?", "q5?", "q6?"]  # q1, q2 reused; failed ones asked again
    done = pd.read_csv(tmp_path / "answers_per_question.csv")
    assert done["id"].tolist() == [f"ncap-{i:03d}" for i in range(1, 7)]
    assert not done["llm_error"].any()


def test_main_resume_needs_an_answer_run(monkeypatch, tmp_path, capsys):
    testset = tmp_path / "testset.json"
    testset.write_text("[]", encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["run_eval", "--testset", str(testset), "--resume"])
    with pytest.raises(SystemExit):
        run_eval.main()
    assert "--with-citations" in capsys.readouterr().err


def test_run_config_reused_answers_do_not_hide_a_broken_llm(monkeypatch):
    pipe = _BrokenLLMPipe()
    monkeypatch.setattr(run_eval, "build_pipeline", lambda *a: pipe)
    # Answers 2, 4 and 6 are saved; the LLM is broken for every question it's asked.
    saved = {(256, "dense", f"ncap-{i:03d}"): {"answer": "Saved."} for i in (2, 4, 6)}

    row, records = run_eval.run_config(_numbered(10), 256, "dense", 3, False, None, None, None,
                                       with_citations=True, saved_answers=saved)

    assert pipe.calls == run_eval.MAX_CONSECUTIVE_LLM_ERRORS  # questions 1, 3 and 5
    assert records[-1]["id"] == "ncap-005"
    assert "stopped_early" in row


def test_retriever_config_accepts_named_setups_and_other_rerankers():
    assert run_eval.retriever_config("hybrid+rerank") == run_eval.RETRIEVER_CONFIGS["hybrid+rerank"]
    assert run_eval.retriever_config("hybrid+rerank:BAAI/bge-reranker-base") == {
        "retrieval_mode": "hybrid", "reranker_model": "BAAI/bge-reranker-base"}
    for bad in ("bm25", "hybrid+rerank:", "dense+rerank:x"):
        with pytest.raises(ValueError):
            run_eval.retriever_config(bad)


def test_reranker_model_names_make_valid_store_folders(monkeypatch, tmp_path):
    seen = {}

    class _Pipe:
        def __init__(self, cs, rt, papers_dir, persist_dir, docs, embedding_model=None):
            seen["dir"] = persist_dir

    monkeypatch.setattr(run_eval, "EvalPipeline", _Pipe)
    run_eval.build_pipeline(1024, "hybrid+rerank:BAAI/bge-reranker-base", tmp_path, tmp_path, ())
    assert seen["dir"] == tmp_path / "cs1024_hybrid+rerank_BAAI_bge-reranker-base"


def test_summary_and_records_report_retrieval_time(monkeypatch, tmp_path):
    monkeypatch.setattr(run_eval, "build_pipeline", lambda *a: _FakePipe())
    testset = [{"id": "ncap-001", "question": "q?", "sources": [{"doc": "a.pdf", "pages": [5]}]}]
    row, records = run_eval.run_config(testset, 256, "dense", 5, False, None, tmp_path, tmp_path)
    assert row["retrieve_s"] >= 0
    assert all(r["retrieve_s"] >= 0 for r in records)


def test_embedding_model_reaches_the_pipeline_and_the_summary(monkeypatch, tmp_path):
    seen = {}

    def fake_build(cs, rt, papers_dir, store_dir, docs, embedding_model=None):
        seen["model"] = embedding_model
        return _FakePipe()

    monkeypatch.setattr(run_eval, "build_pipeline", fake_build)
    testset = [{"id": "ncap-001", "question": "q?", "sources": [{"doc": "a.pdf", "pages": [5]}]}]
    row, _ = run_eval.run_config(testset, 256, "dense", 5, False, None, tmp_path, tmp_path,
                                 embedding_model="BAAI/bge-m3")
    assert seen["model"] == "BAAI/bge-m3"
    assert row["embedding_model"] == "BAAI/bge-m3"

    row, _ = run_eval.run_config(testset, 256, "dense", 5, False, None, tmp_path, tmp_path)
    assert row["embedding_model"] == run_eval.get_settings().embedding_model


def test_eval_pipeline_passes_the_embedding_model_to_the_rag_config(monkeypatch, tmp_path):
    seen = {}

    class _Rag:
        def __init__(self, cfg):
            seen["cfg"] = cfg

        def index_chunks(self, chunks):
            pass

    monkeypatch.setattr(run_eval, "RAGPipeline", _Rag)
    monkeypatch.setattr(run_eval, "load_pages", lambda *a: [{"text": "Some text.", "page": 1,
                                                              "source": "a.pdf", "tables": []}])
    run_eval.EvalPipeline(256, "dense", tmp_path, tmp_path / "store", ("a.pdf",), "BAAI/bge-m3")
    assert seen["cfg"].embedding_model == "BAAI/bge-m3"
    assert seen["cfg"].retrieval_mode == "dense"


def test_decompose_suffix_turns_on_query_decomposition():
    cfg = run_eval.retriever_config("hybrid+rerank+decompose")
    assert cfg["query_decomposition"] is True
    assert cfg["retrieval_mode"] == "hybrid" and cfg["reranker_model"] == run_eval.DEFAULT_RERANKER
    cfg = run_eval.retriever_config("hybrid+rerank:BAAI/bge-reranker-base+decompose")
    assert cfg["reranker_model"] == "BAAI/bge-reranker-base" and cfg["query_decomposition"]
    assert "query_decomposition" not in run_eval.retriever_config("dense")
    with pytest.raises(ValueError):
        run_eval.retriever_config("bm25+decompose")


def test_records_show_the_sub_questions_that_were_run(monkeypatch, tmp_path):
    pipe = _FakePipe()
    pipe.last_queries = ["first part?", "second part?"]
    monkeypatch.setattr(run_eval, "build_pipeline", lambda *a: pipe)
    testset = [{"id": "ncap-001", "question": "q?", "sources": [{"doc": "a.pdf", "pages": [5]}]}]
    _, records = run_eval.run_config(testset, 256, "dense+decompose", 5, False, None, tmp_path, tmp_path)
    assert records[0]["queries"] == "first part? | second part?"

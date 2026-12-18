import json

import pandas as pd
import pytest

from src.evaluation import grade_answers
from src.evaluation.grade_answers import grade_file, load_references, needs_grading, summarize


class _FakeJudge:
    """Returns the queued verdicts in order; None stands for a judge failure."""
    def __init__(self, verdicts):
        self.verdicts, self.calls = list(verdicts), []

    def grade(self, question, reference, answer):
        self.calls.append((question, reference, answer))
        v = self.verdicts.pop(0)
        if v is None:
            return {"verdict": None, "correctness": float("nan"), "judge_reason": "judge down", "judge_error": True}
        return {"verdict": v, "correctness": {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}[v],
                "judge_reason": "r", "judge_error": False}


def _answers(n=3, **overrides):
    rows = [{"chunk_size": 1024, "retriever": "hybrid+rerank", "question_type": "lookup",
             "modality": "table" if i % 2 else "text", "scope": "single-section",
             "id": f"ncap-{i:03d}", "question": f"q{i}?", "answer": f"a{i}", "llm_error": False}
            for i in range(1, n + 1)]
    return pd.DataFrame(rows).assign(**overrides)


REFS = {f"ncap-{i:03d}": f"truth {i}" for i in range(1, 11)}


def test_load_references_maps_ids_to_ground_truth(tmp_path):
    path = tmp_path / "t.json"
    path.write_text(json.dumps([{"id": "ncap-001", "ground_truth": "40 km/h"}, {"id": "ncap-002"}]))
    assert load_references(path) == {"ncap-001": "40 km/h"}


def test_grade_file_grades_each_answer_against_its_reference():
    judge = _FakeJudge(["correct", "partial", "incorrect"])
    df, stopped = grade_file(_answers(), REFS, judge)

    assert stopped is None
    assert list(df["verdict"]) == ["correct", "partial", "incorrect"]
    assert list(df["correctness"]) == [1.0, 0.5, 0.0]
    assert judge.calls[0] == ("q1?", "truth 1", "a1")


def test_failed_answers_and_unknown_ids_are_not_graded():
    df = _answers()
    df.loc[0, "llm_error"] = True
    df.loc[2, "id"] = "ncap-999"
    judge = _FakeJudge(["correct"])

    graded, _ = grade_file(df, REFS, judge)

    assert len(judge.calls) == 1
    assert graded["verdict"].tolist()[1] == "correct"
    assert graded["verdict"].isna().tolist() == [True, False, True]


def test_grade_file_refuses_a_run_without_answers():
    with pytest.raises(ValueError, match="with-citations"):
        grade_file(_answers().drop(columns="answer"), REFS, _FakeJudge([]))


def test_needs_grading_retries_judge_errors_only():
    graded = pd.Series({"answer": "a", "llm_error": False, "verdict": "correct", "judge_error": False})
    failed = pd.Series({"answer": "a", "llm_error": False, "verdict": float("nan"), "judge_error": True})
    assert not needs_grading(graded)
    assert needs_grading(failed)


def test_grading_stops_after_consecutive_judge_errors_and_saves_progress():
    saves = []
    df, stopped = grade_file(_answers(5), REFS, _FakeJudge(["correct", None, None, None, "correct"]),
                             save=lambda d: saves.append(d.copy()))

    assert "failed 3 answers in a row" in stopped and "judge down" in stopped
    assert len(saves) == 4  # saved after every grade, including the failures
    assert df["verdict"].tolist()[0] == "correct"


def test_resume_from_a_saved_file_grades_only_what_is_left(tmp_path):
    out = tmp_path / "answers_per_question_graded.csv"
    first, _ = grade_file(_answers(4), REFS, _FakeJudge(["correct", None, None, None]))
    first.to_csv(out, index=False)

    judge = _FakeJudge(["partial", "incorrect", "correct"])
    second, stopped = grade_file(pd.read_csv(out), REFS, judge)

    assert stopped is None
    assert [c[0] for c in judge.calls] == ["q2?", "q3?", "q4?"]  # q1 was already graded
    assert second["verdict"].tolist() == ["correct", "partial", "incorrect", "correct"]


def test_summarize_reports_overall_and_per_group_correctness():
    df, _ = grade_file(_answers(4), REFS, _FakeJudge(["correct", "partial", None, "incorrect"]))
    s = summarize(df)

    overall = s[s["breakdown"] == "all"].iloc[0]
    assert overall["correctness"] == pytest.approx(0.5)  # (1 + 0.5 + 0) / 3; the judge error is left out
    assert overall["judge_errors"] == 1
    table = s[(s["breakdown"] == "modality") & (s["group"] == "table")].iloc[0]
    assert table["correctness"] == pytest.approx(1.0)  # ncap-001 correct; ncap-003 judge error


def test_main_writes_graded_and_summary_files(tmp_path, monkeypatch):
    src = tmp_path / "answers_per_question.csv"
    _answers(2).to_csv(src, index=False)
    testset = tmp_path / "t.json"
    testset.write_text(json.dumps([{"id": k, "ground_truth": v} for k, v in REFS.items()]))
    monkeypatch.setattr(grade_answers, "CorrectnessJudge", lambda llm: _FakeJudge(["correct", "partial"]))
    monkeypatch.setattr("sys.argv", ["grade_answers", str(src), "--testset", str(testset)])

    grade_answers.main()

    graded = pd.read_csv(tmp_path / "answers_per_question_graded.csv")
    assert graded["verdict"].tolist() == ["correct", "partial"]
    assert (tmp_path / "answers_per_question_graded_summary.csv").exists()

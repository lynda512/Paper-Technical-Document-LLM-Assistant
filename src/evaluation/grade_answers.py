"""
grade_answers.py - grade answers saved by an earlier eval run, in a second pass.

`run_eval --with-correctness` answers and grades in one run, so the answering model and
the judge model are both in use at once. On a machine that can hold only one local model
(LM Studio on an integrated GPU), split the work instead:

    # 1. answer with only the answering model loaded
    python -m src.evaluation.run_eval --testset data/testset_euroncap.json --k 5 \
        --chunk-sizes 1024 --retrievers hybrid+rerank --with-citations --out answers.csv

    # 2. unload it, load the judge model, then grade the saved answers
    python -m src.evaluation.grade_answers answers_per_question.csv \
        --testset data/testset_euroncap.json --judge-model mistralai/mistral-7b-instruct-v0.3

Writes <input>_graded.csv (the input plus verdict, correctness, judge_reason, judge_error)
after every answer, so a crash loses nothing: run the same command again and it skips
the answers already graded. Also writes <input>_graded_summary.csv with correctness per
setup, overall and by question type, modality and scope.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Make `src` importable when this script is run directly.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.evaluation.correctness import CorrectnessJudge, summarize_correctness

GRADE_COLUMNS = ["verdict", "correctness", "judge_reason", "judge_error"]
SETUP = ["chunk_size", "retriever"]
GROUPS = ["question_type", "modality", "scope"]
MAX_CONSECUTIVE_JUDGE_ERRORS = 3


def load_references(testset_path: Path) -> dict:
    """{question id: ground_truth} for every testset entry that has one."""
    cases = json.loads(Path(testset_path).read_text(encoding="utf-8"))
    return {c["id"]: c["ground_truth"] for c in cases if c.get("id") and c.get("ground_truth")}


def _is_true(value) -> bool:
    return str(value).strip().lower() in ("true", "1", "1.0")


def needs_grading(row) -> bool:
    """An answered row without a usable verdict yet (never graded, or the judge failed)."""
    if "answer" not in row or pd.isna(row["answer"]) or _is_true(row.get("llm_error", False)):
        return False
    verdict = row.get("verdict")
    return verdict is None or pd.isna(verdict) or _is_true(row.get("judge_error", False))


def grade_file(per_question: pd.DataFrame, references: dict, judge, save=None) -> tuple:
    """
    Grades every row that needs_grading(), in place. Calls save(df) after each grade.
    Returns (graded df, reason the run stopped early or None).
    """
    df = per_question.copy()
    if "answer" not in df.columns:
        raise ValueError("No 'answer' column: run run_eval with --with-citations first.")
    for col in GRADE_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan
    df[["verdict", "judge_reason", "judge_error"]] = df[["verdict", "judge_reason", "judge_error"]].astype(object)

    missing = sorted({str(i) for i in df["id"] if i not in references})
    if missing:
        print(f"No ground_truth in the testset for {len(missing)} id(s), skipped: {missing[:10]}")

    consecutive_errors = 0
    todo = [i for i, row in df.iterrows() if needs_grading(row) and row["id"] in references]
    for n, i in enumerate(todo, start=1):
        row = df.loc[i]
        grade = judge.grade(row["question"], references[row["id"]], row["answer"])
        for col in GRADE_COLUMNS:
            df.at[i, col] = grade[col]
        print(f"[{n}/{len(todo)}] {row['id']} ({row['chunk_size']}, {row['retriever']}): "
              f"{grade['verdict'] or 'judge error'}")
        if save is not None:
            save(df)
        consecutive_errors = consecutive_errors + 1 if grade["judge_error"] else 0
        if consecutive_errors >= MAX_CONSECUTIVE_JUDGE_ERRORS:
            return df, (f"the judge failed {consecutive_errors} answers in a row "
                        f"(last at {row['id']!r}). {grade['judge_reason']}")
    return df, None


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Correctness per setup: one "all" row, then one row per question type, modality and scope."""
    def grades(part):
        rows = part[part["verdict"].notna() | part["judge_error"].map(_is_true)]
        return [{"verdict": None if pd.isna(r.verdict) else r.verdict, "correctness": r.correctness,
                 "judge_error": _is_true(r.judge_error)} for r in rows.itertuples()]

    out = []
    for setup, part in df.groupby(SETUP, sort=False):
        base = dict(zip(SETUP, setup))
        out.append({**base, "breakdown": "all", "group": "all", "n_answers": len(grades(part)),
                    **summarize_correctness(grades(part))})
        for column in (c for c in GROUPS if c in df.columns):
            for value, sub in part.groupby(column, sort=False):
                out.append({**base, "breakdown": column, "group": value, "n_answers": len(grades(sub)),
                            **summarize_correctness(grades(sub))})
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser(description="Grade answers saved by run_eval --with-citations.")
    ap.add_argument("per_question", help="A *_per_question.csv written by run_eval --with-citations")
    ap.add_argument("--testset", required=True, help="Testset JSON holding each question's ground_truth")
    ap.add_argument("--judge-model", default=None, help="Model the judge uses (default: LLM_MODEL_NAME)")
    ap.add_argument("--out", default=None, help="Graded CSV (default: <input>_graded.csv)")
    args = ap.parse_args()

    src = Path(args.per_question)
    out = Path(args.out) if args.out else src.with_name(f"{src.stem}_graded.csv")
    # Resume: an existing graded file already holds the verdicts given so far.
    per_question = pd.read_csv(out if out.exists() else src)
    if out.exists():
        print(f"Resuming from {out}")

    from src.config import get_settings
    from src.llm.client import LLMClient
    s = get_settings()
    judge = CorrectnessJudge(LLMClient(args.judge_model or s.llm_model_name, base_url=s.llm_base_url,
                                       api_key=s.llm_api_key.get_secret_value(),
                                       auto_reload=s.llm_auto_reload, timeout=s.llm_timeout))

    graded, stopped_early = grade_file(per_question, load_references(Path(args.testset)), judge,
                                       save=lambda df: df.to_csv(out, index=False))
    graded.to_csv(out, index=False)

    summary = summarize(graded).round(3)
    summary_path = out.with_name(f"{out.stem}_summary.csv")
    summary.to_csv(summary_path, index=False)
    print("\n" + summary.to_string(index=False))
    print(f"\nSaved to {out}, {summary_path}")
    if stopped_early:
        sys.exit(f"\nStopped early; run the same command again to continue: {stopped_early}")


if __name__ == "__main__":
    main()

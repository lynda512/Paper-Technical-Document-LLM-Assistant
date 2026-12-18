"""
Answer correctness: does a generated answer state what the testset's ground_truth says?

Retrieval metrics check that the right page reached the LLM, and citation accuracy that
the answer points at it. Neither checks the answer itself. Here an LLM judge compares
each answer with the reference answer and returns one of:

    correct    every fact in the reference is stated, with nothing contradicting it
    partial    some of it is stated, or it is stated with an error alongside
    incorrect  the answer contradicts the reference or misses its point

An answer that gives the system prompt's "not enough information" reply is scored as
`refused` without calling the judge. On an answerable question that counts as a miss.
"""
import json
import re
from dataclasses import dataclass
from typing import Optional

import numpy as np

from src.evaluation.citations import CITATION_RE

VERDICT_SCORES = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0, "refused": 0.0}

# The refusal SYSTEM_PROMPT asks for ("The provided passages do not contain enough
# information to answer this."), plus close variants a model writes instead.
REFUSAL_RE = re.compile(
    r"(?:do(?:es)?\s+not|don't|doesn't)\s+contain\s+(?:enough|sufficient)\s+information"
    r"|(?:not\s+enough|insufficient)\s+information\s+(?:in|to)\b",
    re.IGNORECASE,
)

JUDGE_INSTRUCTIONS = """You grade answers to questions about technical documents (test protocols and rating rules).

You get a QUESTION, a REFERENCE answer known to be correct, and a CANDIDATE answer. Decide whether the candidate states what the reference states.

- correct: the candidate contains every fact in the reference (numbers, units, thresholds, names) and nothing that contradicts it. Extra correct detail, different wording and equivalent units are fine.
- partial: the candidate contains some of the reference's facts but misses others, or states them alongside a wrong fact.
- incorrect: the candidate contradicts the reference, misses its main point, or does not answer.

Judge facts only. Ignore citations, style and length.
Reply with JSON only, no other text: {"verdict": "correct" | "partial" | "incorrect", "reason": "<one short sentence>"}"""


def build_judge_prompt(question: str, reference: str, answer: str) -> str:
    """
    One user message holding the instructions and the case. The instructions are not sent
    as a system message, because some judge models' chat templates reject that role
    (Mistral 7B Instruct: "Only user and assistant roles are supported").
    """
    return f"{JUDGE_INSTRUCTIONS}\n\nQUESTION:\n{question}\n\nREFERENCE:\n{reference}\n\nCANDIDATE:\n{answer}"


def strip_citations(answer: str) -> str:
    """Drops [Source: ...] / [Table: ...] labels, which the judge should not weigh."""
    return re.sub(r"[ \t]{2,}", " ", CITATION_RE.sub("", answer or "")).strip()


def is_refusal(answer: str) -> bool:
    return bool(REFUSAL_RE.search(answer or ""))


def parse_verdict(text: str) -> Optional[dict]:
    """
    {"verdict", "reason"} from the judge's reply, or None if no verdict can be read.
    Accepts the JSON object anywhere in the reply; falls back to a bare verdict word.
    """
    for match in re.finditer(r"\{.*?\}", text or "", re.DOTALL):
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            continue
        verdict = str(data.get("verdict", "")).strip().lower()
        if verdict in ("correct", "partial", "incorrect"):
            return {"verdict": verdict, "reason": str(data.get("reason", "")).strip()}
    # "incorrect" contains "correct", so look for the longer words first
    word = re.search(r"\b(incorrect|partial|correct)\b", text or "", re.IGNORECASE)
    if word:
        return {"verdict": word.group(1).lower(), "reason": ""}
    return None


@dataclass
class CorrectnessJudge:
    """Grades answers with `llm`, anything with LLMClient's chat(system, messages) -> {"answer", "status"}."""
    llm: object

    def grade(self, question: str, reference: str, answer: str) -> dict:
        """
        {"verdict", "correctness", "judge_reason", "judge_error"}. A judge failure (server
        error or unreadable reply) is flagged with correctness NaN, never scored as wrong.
        """
        if is_refusal(answer):
            return {"verdict": "refused", "correctness": VERDICT_SCORES["refused"],
                    "judge_reason": "answer says the passages lack the information", "judge_error": False}

        response = self.llm.chat(
            system="",
            messages=[{"role": "user", "content": build_judge_prompt(question, reference, strip_citations(answer))}],
        )
        if response.get("status") != "success":
            return {"verdict": None, "correctness": float("nan"),
                    "judge_reason": response.get("answer", ""), "judge_error": True}
        parsed = parse_verdict(response["answer"])
        if parsed is None:
            return {"verdict": None, "correctness": float("nan"),
                    "judge_reason": f"unreadable judge reply: {response['answer'][:200]}", "judge_error": True}
        return {"verdict": parsed["verdict"], "correctness": VERDICT_SCORES[parsed["verdict"]],
                "judge_reason": parsed["reason"], "judge_error": False}


def summarize_correctness(graded) -> dict:
    """Summary-row correctness metrics over a config's CorrectnessJudge.grade() results."""
    ok = [g for g in graded if not g["judge_error"] and g["verdict"] is not None]
    share = lambda verdict: sum(g["verdict"] == verdict for g in ok) / len(ok) if ok else np.nan
    return {
        "correctness": np.mean([g["correctness"] for g in ok]) if ok else np.nan,
        "correct_share": share("correct"),
        "partial_share": share("partial"),
        "refused_share": share("refused"),
        "judge_errors": sum(g["judge_error"] for g in graded),
    }

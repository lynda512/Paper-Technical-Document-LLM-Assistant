import math

import pytest

from src.evaluation.correctness import (
    CorrectnessJudge, is_refusal, parse_verdict, strip_citations,
)
from src.llm.prompts import SYSTEM_PROMPT


class _FakeLLM:
    def __init__(self, reply, status="success"):
        self.reply, self.status, self.calls = reply, status, []

    def chat(self, system, messages):
        self.calls.append(messages[0]["content"])
        return {"answer": self.reply, "status": self.status}


@pytest.mark.parametrize("reply, verdict", [
    ('{"verdict": "correct", "reason": "Same threshold."}', "correct"),
    ('Here is my grade:\n{"verdict": "Partial", "reason": "Misses the unit."}', "partial"),
    ('```json\n{"verdict": "incorrect", "reason": "Wrong speed."}\n```', "incorrect"),
    ("Verdict: incorrect, the speeds differ.", "incorrect"),  # bare word fallback
])
def test_parse_verdict_reads_json_or_bare_word(reply, verdict):
    assert parse_verdict(reply)["verdict"] == verdict


def test_parse_verdict_returns_none_when_unreadable():
    assert parse_verdict("I cannot decide.") is None


def test_the_system_prompts_refusal_is_recognised():
    refusal = SYSTEM_PROMPT.split('state: "')[1].split('"')[0]
    assert is_refusal(refusal)
    assert is_refusal("The context does not contain sufficient information about CCFhol.")
    assert not is_refusal("The yellow band is 10 to 20 km/h [Source: a.pdf, Page: 3].")


def test_strip_citations_removes_labels_only():
    assert strip_citations("It is 40 km/h [Source: a.pdf, Page: 5] or less.") == "It is 40 km/h or less."
    assert strip_citations("10 Hz [Source: a.pdf, Page: 7; Source: b.pdf, Page: 16] cut-off.") == "10 Hz cut-off."


def test_grade_scores_judge_verdict_and_hides_citations_from_it():
    llm = _FakeLLM('{"verdict": "partial", "reason": "Misses the upper bound."}')
    g = CorrectnessJudge(llm).grade("Q?", "10 to 20 km/h", "From 10 km/h [Source: a.pdf, Page: 5].")

    assert (g["verdict"], g["correctness"], g["judge_error"]) == ("partial", 0.5, False)
    assert g["judge_reason"] == "Misses the upper bound."
    assert "[Source:" not in llm.calls[0] and "10 to 20 km/h" in llm.calls[0]


def test_grade_scores_refusal_without_calling_the_judge():
    llm = _FakeLLM('{"verdict": "correct"}')
    g = CorrectnessJudge(llm).grade("Q?", "40 km/h", "The provided passages do not contain enough information to answer this.")

    assert (g["verdict"], g["correctness"]) == ("refused", 0.0)
    assert llm.calls == []


@pytest.mark.parametrize("llm", [_FakeLLM("server down", status="error"), _FakeLLM("no idea")])
def test_judge_failures_are_flagged_not_scored(llm):
    g = CorrectnessJudge(llm).grade("Q?", "40 km/h", "It is 40 km/h.")
    assert g["judge_error"] is True and g["verdict"] is None
    assert math.isnan(g["correctness"])


def test_judge_sends_instructions_in_the_user_message_only():
    # Mistral 7B Instruct's chat template rejects the system role.
    class _RecordingLLM(_FakeLLM):
        def chat(self, system, messages):
            self.system = system
            return super().chat(system, messages)

    llm = _RecordingLLM('{"verdict": "correct"}')
    CorrectnessJudge(llm).grade("Q?", "40 km/h", "It is 40 km/h.")

    assert llm.system == ""
    assert "You grade answers" in llm.calls[0] and "REFERENCE:\n40 km/h" in llm.calls[0]

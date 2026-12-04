from src.llm.prompts import SYSTEM_PROMPT, build_user_prompt


def test_system_prompt_instructs_context_only_answers():
    assert "context" in SYSTEM_PROMPT.lower()
    assert "only" in SYSTEM_PROMPT.lower()


def test_build_user_prompt_includes_question_and_context():
    prompt = build_user_prompt("What is X?", "[Source: a.pdf, Page: 1]\nX is Y.")

    assert "What is X?" in prompt
    assert "[Source: a.pdf, Page: 1]" in prompt
    assert "X is Y." in prompt

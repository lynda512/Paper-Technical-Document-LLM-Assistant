from src.llm.prompts import SYSTEM_PROMPT, build_user_prompt


def test_system_prompt_instructs_context_only_answers():
    assert "context" in SYSTEM_PROMPT.lower()
    assert "only" in SYSTEM_PROMPT.lower()


def test_system_prompt_asks_for_parseable_page_citations():
    from src.evaluation.citations import parse_citations

    # The example must be in the format the citation metric parses, and must not be a
    # document-id example the model would copy verbatim (it did, with "[Doc: ...]").
    assert parse_citations(SYSTEM_PROMPT) == {"protocol.pdf:12"}
    assert "[Doc:" not in SYSTEM_PROMPT


def test_build_user_prompt_includes_question_and_context():
    prompt = build_user_prompt("What is X?", "[Source: a.pdf, Page: 1]\nX is Y.")

    assert "What is X?" in prompt
    assert "[Source: a.pdf, Page: 1]" in prompt
    assert "X is Y." in prompt

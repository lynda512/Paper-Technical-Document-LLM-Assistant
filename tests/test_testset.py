import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.evaluation.testset import TestCase as Case
from src.evaluation.testset import check_evidence, load_testset, normalize

REPO_TESTSET = Path(__file__).resolve().parents[1] / "data" / "testset_euroncap.json"


def _case(**overrides):
    data = {
        "id": "ncap-001",
        "question": "What is the HIC threshold?",
        "ground_truth": "HIC 1000.",
        "question_type": "lookup",
        "modality": "table",
        "sources": [{"doc": "a.pdf", "pages": [3], "section": "Head", "evidence": "HIC15 1000"}],
    }
    data.update(overrides)
    return Case(**data)


def test_valid_case_and_pages_are_sorted_unique():
    case = _case(sources=[{"doc": "a.pdf", "pages": [5, 3, 5], "section": "S", "evidence": "xyz"}])
    assert case.sources[0].pages == [3, 5]
    assert case.multi_section is False


@pytest.mark.parametrize("override", [
    {"modality": "image"},
    {"question_type": "other"},
    {"id": "q1"},
    {"sources": []},
    {"sources": [{"doc": "a.txt", "pages": [1], "section": "S", "evidence": "xyz"}]},
    {"sources": [{"doc": "a.pdf", "pages": [0], "section": "S", "evidence": "xyz"}]},
])
def test_invalid_fields_are_rejected(override):
    with pytest.raises(ValidationError):
        _case(**override)


def test_multi_section_needs_two_distinct_sections():
    one = [{"doc": "a.pdf", "pages": [1], "section": "S", "evidence": "xyz"},
           {"doc": "a.pdf", "pages": [2], "section": "S", "evidence": "yzw"}]
    with pytest.raises(ValidationError):
        _case(multi_section=True, sources=one)

    two = [one[0], {**one[1], "section": "T"}]
    assert _case(multi_section=True, sources=two).multi_section


def test_load_testset_rejects_duplicate_ids(tmp_path):
    case = _case().model_dump()
    path = tmp_path / "t.json"
    path.write_text(json.dumps([case, case]), encoding="utf-8")
    with pytest.raises(ValueError, match="ncap-001"):
        load_testset(path)


def test_check_evidence_reports_missing_and_alternative_pages():
    pages = {"a.pdf": {2: normalize("limit HIC15  1000 here"), 3: normalize("nothing"),
                       7: normalize("again HIC15 1000")}}
    result = check_evidence([_case()], pages)

    assert result["errors"] == ["ncap-001: evidence 'HIC15 1000' not on a.pdf p3"]
    assert result["alternatives"] == ["ncap-001: evidence also on a.pdf p2",
                                      "ncap-001: evidence also on a.pdf p7"]


def test_check_evidence_flags_unknown_document():
    result = check_evidence([_case()], {})
    assert result["errors"] == ["ncap-001: unknown document a.pdf"]


def test_repo_testset_meets_issue_6_requirements():
    cases = load_testset(REPO_TESTSET)

    assert 50 <= len(cases) <= 100
    assert {c.modality for c in cases} == {"text", "table", "formula", "diagram"}
    assert sum(c.multi_section for c in cases) >= 5

"""
Golden testset schema and label checks.

Each question is labelled with where its answer lives: document, page(s), section,
and an evidence phrase that must appear verbatim on those pages. The evidence makes
the labels checkable: `scripts/check_testset.py` re-reads the PDFs and fails if a
phrase is missing from a labelled page, and reports other pages that contain the same
phrase (likely alternative answer locations that should be labelled too).

    question_type  how the question is asked: lookup | paraphrase | acronym
    modality       what form the answer takes in the source: text | table | formula | diagram
    multi_section  the answer combines several sections (otherwise sources are alternatives)
"""
import json
import re
from pathlib import Path
from typing import Dict, List, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

QuestionType = Literal["lookup", "paraphrase", "acronym"]
Modality = Literal["text", "table", "formula", "diagram"]


class Source(BaseModel):
    doc: str = Field(pattern=r"\.pdf$")
    pages: List[int] = Field(min_length=1)
    section: str = Field(min_length=1)  # e.g. "3.3.7 Total AEB Car-to-Car Score"
    evidence: str = Field(min_length=3)  # phrase that appears verbatim on every page in `pages`

    @field_validator("pages")
    @classmethod
    def _positive_sorted_unique(cls, pages: List[int]) -> List[int]:
        if any(p < 1 for p in pages):
            raise ValueError("page numbers are 1-based")
        return sorted(set(pages))


class TestCase(BaseModel):
    id: str = Field(pattern=r"^ncap-\d{3}$")
    question: str = Field(min_length=10)
    ground_truth: str = Field(min_length=1)
    question_type: QuestionType
    modality: Modality
    # True when the answer combines information from several sections. Without it, several
    # sources are alternatives: each one answers the question on its own.
    multi_section: bool = False
    sources: List[Source] = Field(min_length=1)

    @model_validator(mode="after")
    def _multi_section_needs_sections(self) -> "TestCase":
        if self.multi_section and len({(s.doc, s.section) for s in self.sources}) < 2:
            raise ValueError(f"{self.id}: multi_section questions must cite at least two sections")
        return self


def load_testset(path: Path) -> List[TestCase]:
    """Load and validate a testset file; raises pydantic.ValidationError on bad entries."""
    cases = [TestCase(**raw) for raw in json.loads(Path(path).read_text(encoding="utf-8"))]
    ids = [c.id for c in cases]
    duplicates = {i for i in ids if ids.count(i) > 1}
    if duplicates:
        raise ValueError(f"duplicate ids: {sorted(duplicates)}")
    return cases


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def check_evidence(cases: List[TestCase], page_texts: Dict[str, Dict[int, str]]) -> Dict[str, List[str]]:
    """
    page_texts: {doc: {page: normalized text}}. Returns {"errors": [...], "alternatives": [...]}:
    errors are labels whose evidence is missing; alternatives are other pages with the same
    evidence (not necessarily wrong, but worth reviewing as additional answer pages).
    """
    errors, alternatives = [], []
    for case in cases:
        labelled = {(s.doc, p) for s in case.sources for p in s.pages}
        for src in case.sources:
            if src.doc not in page_texts:
                errors.append(f"{case.id}: unknown document {src.doc}")
                continue
            ev = normalize(src.evidence)
            found = [p for p, text in page_texts[src.doc].items() if ev in text]
            for p in src.pages:
                if p not in found:
                    errors.append(f"{case.id}: evidence {src.evidence!r} not on {src.doc} p{p}")
            for p in found:
                note = f"{case.id}: evidence also on {src.doc} p{p}"
                if (src.doc, p) not in labelled and note not in alternatives:
                    alternatives.append(note)
    return {"errors": errors, "alternatives": alternatives}

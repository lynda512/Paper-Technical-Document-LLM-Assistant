"""
Citation accuracy: are the pages an answer cites the pages that hold the answer?

The system prompt asks the model to cite passages by copying their context label,
e.g. "[Source: protocol.pdf, Page: 12]" (or "[Table: ...]" for table chunks). This
module parses those labels back into "doc:page" keys, the same keys the retrieval
metrics use, and compares them with the testset's labelled pages.
"""
import re
from typing import Iterable, Optional, Set

# [Source: file.pdf, Page: 12]  [Table: file.pdf, Page: 3]  [Source: file.pdf, Pages: 4, 5]
# [Source: file.pdf, Page 7-8]  -- label, document, then one or more pages or ranges.
# Models also merge several labels into one bracket, separated by semicolons:
# [Source: a.pdf, Page: 7; Source: b.pdf, Page: 16]
_ONE_SOURCE = (r"(?:Source|Table)\s*:\s*(?P<doc>[^\],;]+?)\s*,\s*Pages?\s*:?\s*"
               r"(?P<pages>\d+(?:\s*(?:,|-|–|and)\s*\d+)*)")
SOURCE_RE = re.compile(_ONE_SOURCE, re.IGNORECASE)
# A whole bracket of one or more labels (also what strip_citations removes).
CITATION_RE = re.compile(
    r"\[\s*" + _ONE_SOURCE.replace("?P<doc>", "?:").replace("?P<pages>", "?:")
    + r"(?:\s*;\s*" + _ONE_SOURCE.replace("?P<doc>", "?:").replace("?P<pages>", "?:") + r")*\s*;?\s*\]",
    re.IGNORECASE,
)


def _expand_pages(spec: str) -> Iterable[int]:
    for part in re.split(r"\s*(?:,|and)\s*", spec):
        bounds = [int(n) for n in re.split(r"\s*[-–]\s*", part) if n]
        if len(bounds) == 2 and 0 <= bounds[1] - bounds[0] <= 20:
            yield from range(bounds[0], bounds[1] + 1)
        else:
            yield from bounds


# Small models sometimes copy a label with stray spaces around the file name's
# punctuation ("EuroNCAP_ SA_Collision...", "Rating_ v9.0.1.pdf"). Removing them
# lets the citation still match; spaces between words are kept.
_SPACED_PUNCTUATION_RE = re.compile(r"\s*([_.\-])\s*")


def _normalize_doc(doc: str) -> str:
    return _SPACED_PUNCTUATION_RE.sub(r"\1", doc.strip())


def parse_citations(answer: str) -> Set[str]:
    """All pages the answer cites, as "doc:page" keys."""
    return {
        f"{_normalize_doc(m['doc'])}:{page}"
        for bracket in CITATION_RE.finditer(answer or "")
        for m in SOURCE_RE.finditer(bracket.group(0))
        for page in _expand_pages(m["pages"])
    }


def citation_accuracy(cited: Set[str], relevant: Set[str]) -> Optional[float]:
    """Share of cited pages that are labelled answer pages; None if nothing is cited."""
    if not cited:
        return None
    return len(cited & set(relevant)) / len(cited)

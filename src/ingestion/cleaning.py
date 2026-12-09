"""
Remove page boilerplate before chunking: running headers/footers, page numbers, and
leading front matter (cover, copyright notice, table of contents).

Boilerplate otherwise gets chunked like real content. A table of contents is the worst
case: it lists every section title next to a page number, so it matches many questions
lexically and semantically without answering any of them.

Works on one document's pages at a time (the dicts produced by pdf_loader).
"""
import logging
import re
from collections import Counter
from typing import Any, Dict, List

logger = logging.getLogger(__name__)

EDGE_LINES = 3             # lines at the top and bottom of a page that may be header/footer
MIN_REPEAT_FRACTION = 0.4  # a header/footer line must appear on at least this share of pages
MIN_REPEAT_PAGES = 3
MIN_PAGES = 4              # shorter documents are left alone: too few pages to tell repetition apart

_DOT_LEADER = re.compile(r"(\.\s?){5,}\s*\d+\s*$")  # "Introduction ........ 12"
_COPYRIGHT = re.compile(r"copyright|permission is granted|all rights reserved|intellectual property", re.I)
_COVER_MAX_WORDS = 40


def _norm(line: str) -> str:
    return " ".join(line.split())


def _lines(text: str) -> List[str]:
    return [_norm(l) for l in text.splitlines() if l.strip()]


def is_front_matter(text: str, has_tables: bool = False) -> bool:
    """
    Cover page, copyright notice or table-of-contents page. A detected table only
    protects short pages: PyMuPDF's table finder often reads a dotted table of
    contents as a table, which must not save it.
    """
    lines = _lines(text)
    words = len(text.split())
    if words <= _COVER_MAX_WORDS:
        return not has_tables
    flat = " ".join(lines)
    if words <= 120 and _COPYRIGHT.search(flat):
        return True
    if "table of contents" in flat.lower():
        return True
    return sum(bool(_DOT_LEADER.search(l)) for l in lines) / len(lines) >= 0.25


def _edge(lines: List[str]) -> List[str]:
    return lines[:EDGE_LINES] + lines[-EDGE_LINES:] if len(lines) > 2 * EDGE_LINES else lines


def find_repeated_edge_lines(pages: List[Dict[str, Any]]) -> set:
    """Exact lines that recur in the header/footer zone of many pages."""
    counts = Counter()
    for page in pages:
        counts.update(set(_edge(_lines(page["text"]))))
    threshold = max(MIN_REPEAT_PAGES, MIN_REPEAT_FRACTION * len(pages))
    return {line for line, n in counts.items() if n >= threshold and not re.fullmatch(r"\d+", line)}


def find_page_number_offset(pages: List[Dict[str, Any]]):
    """
    Printed page numbers are bare integers at the page edge that track the PDF page
    index with a constant offset (e.g. printed = index - 4 after the front matter).
    Returns that offset, or None if no consistent numbering is found.
    """
    offsets = Counter()
    for page in pages:
        for line in set(_edge(_lines(page["text"]))):
            if re.fullmatch(r"\d{1,4}", line):
                offsets[int(line) - page["page"]] += 1
    if not offsets:
        return None
    offset, n = offsets.most_common(1)[0]
    return offset if n >= max(MIN_REPEAT_PAGES, MIN_REPEAT_FRACTION * len(pages)) else None


def clean_document(
    pages: List[Dict[str, Any]],
    strip_boilerplate: bool = True,
    skip_front_matter: bool = True,
) -> List[Dict[str, Any]]:
    """Return the document's pages without front matter and header/footer lines."""
    if len(pages) < MIN_PAGES:
        return pages
    source = pages[0].get("source", "?")
    kept = list(pages)

    if skip_front_matter:
        start = 0
        # Only a leading run: a short divider page mid-document ("PART I") is content.
        while start < len(kept) - 1 and is_front_matter(kept[start]["text"], bool(kept[start].get("tables"))):
            start += 1
        if start:
            logger.info(f"{source}: skipping {start} front-matter page(s)")
        kept = kept[start:]

    if strip_boilerplate:
        repeated = find_repeated_edge_lines(pages)
        offset = find_page_number_offset(pages)
        removed = 0
        cleaned = []
        for page in kept:
            raw = page["text"].splitlines()
            content = [i for i, line in enumerate(raw) if line.strip()]
            edge = set(content[:EDGE_LINES] + content[-EDGE_LINES:])

            def is_boilerplate(i: int) -> bool:
                n = _norm(raw[i])
                is_page_number = offset is not None and n.isdigit() and int(n) - page["page"] == offset
                return i in edge and (n in repeated or is_page_number)

            drop = {i for i in edge if is_boilerplate(i)}
            removed += len(drop)
            text = "\n".join(line for i, line in enumerate(raw) if i not in drop).strip()
            if text or page.get("tables"):
                cleaned.append({**page, "text": text})
        if removed:
            logger.info(f"{source}: stripped {removed} header/footer line(s)")
        kept = cleaned

    return kept

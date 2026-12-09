"""
Validate the golden testset against the PDFs it was written from.

Checks the schema (src/evaluation/testset.py), that every evidence phrase appears on
each labelled page, and lists other pages carrying the same evidence (possible
unlabelled answer pages). Exits 1 on any error.

Usage:
    python scripts/download_euroncap.py                       # once, fetches the PDFs
    python scripts/check_testset.py                           # data/testset_euroncap.json
    python scripts/check_testset.py --testset other.json --papers-dir some/dir
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import fitz  # PyMuPDF

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluation.testset import check_evidence, load_testset, normalize  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--testset", default="data/testset_euroncap.json")
    ap.add_argument("--papers-dir", default="data/raw_papers")
    args = ap.parse_args()

    cases = load_testset(Path(args.testset))
    docs = {s.doc for c in cases for s in c.sources}
    page_texts = {}
    for doc in sorted(docs):
        path = Path(args.papers_dir) / doc
        if not path.exists():
            print(f"missing PDF: {path} (run scripts/download_euroncap.py)")
            return 1
        with fitz.open(path) as pdf:
            page_texts[doc] = {i + 1: normalize(p.get_text("text")) for i, p in enumerate(pdf)}

    result = check_evidence(cases, page_texts)
    for line in result["alternatives"]:
        print(f"note  {line}")
    for line in result["errors"]:
        print(f"ERROR {line}")

    print(f"\n{len(cases)} questions across {len(docs)} documents")
    for field in ("question_type", "modality"):
        counts = Counter(getattr(c, field) for c in cases)
        print(f"  {field:14s} " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    print(f"  multi_section  {sum(c.multi_section for c in cases)}")
    print("OK" if not result["errors"] else f"{len(result['errors'])} error(s)")
    return 1 if result["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())

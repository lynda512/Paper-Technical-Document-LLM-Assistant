from src.preprocessing.chunker import RecursiveChunker


def test_chunk_text_respects_chunk_size():
    chunker = RecursiveChunker(chunk_size=10, chunk_overlap=2)
    chunks = chunker.chunk_text("a" * 25, doc_metadata={"source": "doc.pdf", "page": 1})
    assert all(len(c["text"]) <= 10 for c in chunks)
    assert len(chunks) > 1


def test_chunk_text_attaches_metadata():
    chunker = RecursiveChunker(chunk_size=100, chunk_overlap=0)
    chunks = chunker.chunk_text(
        "hello world",
        doc_metadata={"source": "paper.pdf", "page": 3, "doc_id": "paper"},
    )

    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk["text"] == "hello world"
    assert chunk["file_name"] == "paper.pdf"
    assert chunk["page_number"] == 3
    assert chunk["doc_id"] == "paper"
    assert "chunk_id" in chunk


def test_chunk_text_overlap_reuses_boundary_text():
    chunker = RecursiveChunker(chunk_size=10, chunk_overlap=5)
    chunks = chunker.chunk_text("0123456789ABCDEFGHIJ", doc_metadata={})

    assert len(chunks) > 1
    assert chunks[0]["text"][-5:] == chunks[1]["text"][:5]


def test_chunk_text_defaults_missing_metadata():
    chunker = RecursiveChunker(chunk_size=50, chunk_overlap=0)
    chunks = chunker.chunk_text("no metadata here", doc_metadata={})

    assert chunks[0]["file_name"] == "unknown"
    assert chunks[0]["page_number"] == 0


def test_chunk_page_splits_text_and_keeps_tables_whole():
    chunker = RecursiveChunker(chunk_size=1000, chunk_overlap=0)
    page_data = {
        "text": "Some narrative text about the experiment.",
        "tables": ["| A | B |\n|---|---|\n| 1 | 2 |"],
        "source": "paper.pdf",
        "page": 4,
        "doc_id": "paper",
    }

    chunks = chunker.chunk_page(page_data)

    text_chunks = [c for c in chunks if c["content_type"] == "text"]
    table_chunks = [c for c in chunks if c["content_type"] == "table"]

    assert len(text_chunks) == 1
    assert text_chunks[0]["text"] == page_data["text"]

    assert len(table_chunks) == 1
    assert table_chunks[0]["text"] == page_data["tables"][0]
    assert table_chunks[0]["file_name"] == "paper.pdf"
    assert table_chunks[0]["page_number"] == 4
    assert table_chunks[0]["doc_id"] == "paper"


def test_chunk_page_with_no_tables_returns_only_text_chunks():
    chunker = RecursiveChunker(chunk_size=1000, chunk_overlap=0)
    chunks = chunker.chunk_page({"text": "just text", "source": "a.pdf", "page": 1})

    assert len(chunks) == 1
    assert chunks[0]["content_type"] == "text"


PAGE = {
    "text": "Narrative text. " * 20,
    "tables": ["| A | B |\n|---|---|\n| 1 | 2 |", "| C |\n|---|\n| 3 |"],
    "source": "paper.pdf",
    "page": 2,
}


def test_chunk_ids_are_stable_across_runs():
    # Re-indexing the same document must overwrite its chunks (upsert by id), not add copies.
    chunker = RecursiveChunker(chunk_size=100, chunk_overlap=20)
    first = [c["chunk_id"] for c in chunker.chunk_page(PAGE)]
    second = [c["chunk_id"] for c in chunker.chunk_page(PAGE)]
    assert first == second


def test_chunk_ids_are_unique_within_a_document():
    ids = [c["chunk_id"] for c in RecursiveChunker(chunk_size=100, chunk_overlap=20).chunk_page(PAGE)]
    assert len(ids) == len(set(ids))
    assert all(i.startswith("paper.pdf_p2_") for i in ids)


def test_chunk_ids_differ_between_chunk_settings():
    small = {c["chunk_id"] for c in RecursiveChunker(chunk_size=100, chunk_overlap=20).chunk_text(PAGE["text"], PAGE)}
    large = {c["chunk_id"] for c in RecursiveChunker(chunk_size=200, chunk_overlap=50).chunk_text(PAGE["text"], PAGE)}
    assert small.isdisjoint(large)


def _texts(chunker, text):
    return [c["text"] for c in chunker.chunk_text(text, doc_metadata={})]


def test_chunks_break_at_word_boundaries():
    text = " ".join(f"word{i}" for i in range(200))
    chunks = _texts(RecursiveChunker(chunk_size=50, chunk_overlap=10), text)

    words = set(text.split())
    assert len(chunks) > 1
    assert all(len(c) <= 50 for c in chunks)
    # every chunk is made of whole words: no word is cut in two
    assert all(set(c.split()) <= words for c in chunks)


def test_paragraphs_are_preferred_over_finer_boundaries():
    para_a = "First paragraph sentence one. Sentence two."
    para_b = "Second paragraph sentence one. Sentence two."
    chunks = _texts(RecursiveChunker(chunk_size=60, chunk_overlap=0), f"{para_a}\n\n{para_b}")

    assert chunks == [para_a, para_b]


def test_long_line_falls_back_to_sentences():
    text = "Alpha beta gamma delta. Epsilon zeta eta theta. Iota kappa lambda mu."
    chunks = _texts(RecursiveChunker(chunk_size=30, chunk_overlap=0), text)

    assert chunks == ["Alpha beta gamma delta.", "Epsilon zeta eta theta.", "Iota kappa lambda mu."]


def test_overlap_repeats_whole_trailing_words():
    text = " ".join(f"w{i:02d}" for i in range(30))  # "w00 w01 ... w29"
    chunks = _texts(RecursiveChunker(chunk_size=20, chunk_overlap=8), text)

    for prev, nxt in zip(chunks, chunks[1:]):
        shared = nxt.split()[0]
        assert shared in prev.split()  # the next chunk starts with a word from the previous one


def test_chunking_loses_no_text():
    text = "Para one line one.\nPara one line two.\n\nPara two is a little longer than the rest. It ends here."
    chunks = _texts(RecursiveChunker(chunk_size=40, chunk_overlap=0), text)

    assert "".join(chunks).replace(" ", "").replace("\n", "") == text.replace(" ", "").replace("\n", "")


def test_overlap_must_be_smaller_than_chunk_size():
    import pytest
    with pytest.raises(ValueError):
        RecursiveChunker(chunk_size=100, chunk_overlap=100)


def test_line_metadata_points_at_chunk_start():
    text = "line one\nline two\n\nline four is here"
    chunks = RecursiveChunker(chunk_size=20, chunk_overlap=0).chunk_text(text, doc_metadata={})

    assert [(c["text"], c["line"]) for c in chunks] == [("line one\nline two", 1), ("line four is here", 4)]


HEADER = "| Scenario | Speed | Score |\n|---|---|---|"
LONG_TABLE = HEADER + "\n" + "\n".join(f"| CCRs-{i:02d} | {10 + i} km/h | {i / 10:.1f} |" for i in range(40))


def test_short_table_stays_whole():
    table = HEADER + "\n| CCRs | 20 km/h | 1.0 |"
    assert RecursiveChunker(chunk_size=100, chunk_overlap=0, table_max_chars=384).split_table(table) == [table]


def test_long_table_splits_into_whole_rows_under_repeated_header():
    pieces = RecursiveChunker(chunk_size=100, chunk_overlap=0, table_max_chars=200).split_table(LONG_TABLE)

    assert len(pieces) > 1
    assert all(len(p) <= 200 for p in pieces)
    assert all(p.startswith(HEADER + "\n") for p in pieces)
    # every data row appears exactly once, intact
    rows = [r for p in pieces for r in p.split("\n")[2:]]
    assert rows == LONG_TABLE.split("\n")[2:]


def test_table_split_drops_empty_rows():
    table = HEADER + "\n" + "\n".join(["||||", "| A | 1 | 2 |"] * 20)
    pieces = RecursiveChunker(chunk_size=100, chunk_overlap=0, table_max_chars=100).split_table(table)

    assert all("||||" not in p for p in pieces)
    assert sum(p.count("| A | 1 | 2 |") for p in pieces) == 20


def test_row_longer_than_budget_is_kept_whole():
    long_row = "| " + "x" * 300 + " | y | z |"
    table = HEADER + "\n| a | b | c |\n" + long_row
    pieces = RecursiveChunker(chunk_size=100, chunk_overlap=0, table_max_chars=100).split_table(table)

    assert any(long_row in p for p in pieces)


def test_chunk_page_tags_split_table_pieces_with_unique_ids():
    chunker = RecursiveChunker(chunk_size=1000, chunk_overlap=0, table_max_chars=200)
    page = {"text": "", "tables": [LONG_TABLE], "source": "protocol.pdf", "page": 7}
    chunks = chunker.chunk_page(page)

    assert len(chunks) > 1
    assert all(c["content_type"] == "table" and c["page_number"] == 7 for c in chunks)
    ids = [c["chunk_id"] for c in chunks]
    assert len(ids) == len(set(ids))
    assert ids == [c["chunk_id"] for c in chunker.chunk_page(page)]  # stable across runs

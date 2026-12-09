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

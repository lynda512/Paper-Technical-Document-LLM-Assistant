from unittest.mock import MagicMock

from src.ingestion.pdf_loader import _extract_tables, load_pdf_pages, load_pdfs_from_dir


def test_load_pdf_pages_returns_text_and_metadata(make_pdf):
    pdf_path = make_pdf("paper.pdf", ["First page text.", "Second page text."])

    pages = load_pdf_pages(pdf_path)

    assert len(pages) == 2
    assert pages[0]["page"] == 1
    assert pages[1]["page"] == 2
    assert pages[0]["source"] == "paper.pdf"
    assert "First page" in pages[0]["text"]
    assert pages[0]["tables"] == []  # no tables on a plain-text page


def test_load_pdfs_from_dir_empty_returns_empty_list(tmp_path):
    assert load_pdfs_from_dir(tmp_path) == []


def test_load_pdfs_from_dir_finds_all_pdfs(make_pdf, tmp_path):
    make_pdf("a.pdf", ["A"])
    make_pdf("b.pdf", ["B1", "B2"])

    pages = load_pdfs_from_dir(tmp_path)

    assert len(pages) == 3
    assert {p["source"] for p in pages} == {"a.pdf", "b.pdf"}


def _fake_table(row_count, col_count, markdown="| a | b |\n|---|---|\n| 1 | 2 |"):
    table = MagicMock()
    table.row_count = row_count
    table.col_count = col_count
    table.to_markdown.return_value = markdown
    return table


def test_extract_tables_filters_out_degenerate_detections():
    page = MagicMock()
    page.find_tables.return_value.tables = [
        _fake_table(1, 5),  # too few rows -> dropped
        _fake_table(3, 1),  # too few cols -> dropped
        _fake_table(3, 4),  # kept
    ]

    tables = _extract_tables(page)

    assert len(tables) == 1
    assert tables[0].startswith("| a | b |")


def test_extract_tables_returns_empty_list_when_detection_fails():
    page = MagicMock()
    page.find_tables.side_effect = RuntimeError("boom")

    assert _extract_tables(page) == []


def test_extract_tables_skips_table_whose_markdown_conversion_fails():
    good = _fake_table(2, 2)
    bad = _fake_table(2, 2)
    bad.to_markdown.side_effect = RuntimeError("boom")
    page = MagicMock()
    page.find_tables.return_value.tables = [bad, good]

    tables = _extract_tables(page)

    assert tables == [good.to_markdown.return_value]

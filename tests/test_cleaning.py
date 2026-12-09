from src.ingestion.cleaning import clean_document, find_page_number_offset, is_front_matter

def body(page_no):
    return "\n".join(f"Page {page_no}, sentence {i}: AEB test conduct and scoring rules." for i in range(12))


BODY = body(0)
COVER = "EUROPEAN NEW CAR ASSESSMENT PROGRAMME\n(Euro NCAP)\nTEST PROTOCOL\nVersion 4.3.1"
COPYRIGHT = (
    "Copyright 2024 Euro NCAP - This work is the intellectual property of Euro NCAP. "
    "Permission is granted for this material to be shared for non-commercial purposes."
)
TOC = "Table of Contents\n" + "\n".join(f"{i} SECTION {i} ........................ {i}" for i in range(1, 15))


def page(n, text, **extra):
    return {"page": n, "source": "doc.pdf", "text": text, "tables": [], **extra}


def body_page(n, printed):
    # Running header like the Euro NCAP protocols: version, date, printed page number.
    return page(n, f"Version 4.3.1\nFebruary 2024\n{printed}\n3.1.4\n{body(n)}\nSection ending on page {n}.")


def document(n_body=8):
    front = [page(1, COVER), page(2, COPYRIGHT), page(3, TOC)]
    return front + [body_page(i, i - 3) for i in range(4, 4 + n_body)]


def test_front_matter_detection():
    assert is_front_matter(COVER)
    assert is_front_matter(COPYRIGHT)
    assert is_front_matter(TOC)
    assert not is_front_matter(BODY)


def test_skips_leading_front_matter_only():
    pages = document()
    pages.insert(6, page(7, "PART I\nPEDESTRIAN IMPACT"))  # short divider mid-document: content, keep
    for i, p in enumerate(pages):
        p["page"] = i + 1
    cleaned = clean_document(pages, strip_boilerplate=False)
    assert [p["page"] for p in cleaned][:1] == [4]
    assert any("PART I" in p["text"] for p in cleaned)


def test_strips_running_header_and_page_numbers_but_not_content():
    cleaned = clean_document(document())
    for p in cleaned:
        lines = p["text"].splitlines()
        assert "Version 4.3.1" not in lines and "February 2024" not in lines
        assert lines[0] == "3.1.4"  # section number at the edge survives: not a page number
        assert lines[-1] == f"Section ending on page {p['page']}."


def test_page_number_offset_detected():
    pages = document()
    assert find_page_number_offset(pages) == -3


def test_options_disable_cleaning():
    pages = document()
    assert clean_document(pages, strip_boilerplate=False, skip_front_matter=False) == pages


def test_short_documents_are_left_alone():
    pages = [page(1, COVER), body_page(2, 1)]
    assert clean_document(pages) == pages


def test_short_page_with_table_is_content_but_toc_with_table_is_not():
    table = ["| a | b |\n|---|---|\n| 1 | 2 |"]

    pages = document()
    pages[2]["tables"] = table  # table of contents misread as a table: still front matter
    assert clean_document(pages)[0]["page"] == 4

    pages = document()
    pages[0]["tables"] = table  # short page carrying a real table: content
    assert clean_document(pages)[0]["page"] == 1

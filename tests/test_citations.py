import pytest

from src.evaluation.citations import citation_accuracy, parse_citations


def test_parses_source_and_table_labels():
    answer = ("The weight is 40% [Source: rating.pdf, Page: 5]. The split is shown in "
              "[Table: sa.pdf, Page: 21].")
    assert parse_citations(answer) == {"rating.pdf:5", "sa.pdf:21"}


@pytest.mark.parametrize("label, pages", [
    ("[Source: a.pdf, Pages: 4, 5]", {4, 5}),
    ("[Source: a.pdf, Page 7-9]", {7, 8, 9}),
    ("[source: a.pdf, page: 3 and 6]", {3, 6}),
])
def test_parses_page_lists_and_ranges(label, pages):
    assert parse_citations(f"See {label}.") == {f"a.pdf:{p}" for p in pages}


@pytest.mark.parametrize("label, key", [
    ("[Source: EuroNCAP_ SA_Collision_Avoidance_Assessment_v10.4.1.pdf, Page: 8]",
     "EuroNCAP_SA_Collision_Avoidance_Assessment_v10.4.1.pdf:8"),
    ("[Source: EuroNCAP_Overall_Rating_ v9.0.1.pdf, Page: 7]", "EuroNCAP_Overall_Rating_v9.0.1.pdf:7"),
    ("[Source: report - final . pdf, Page: 2]", "report-final.pdf:2"),
    ("[Source: My Report.pdf, Page: 3]", "My Report.pdf:3"),
])
def test_removes_stray_spaces_around_file_name_punctuation(label, key):
    assert parse_citations(f"See {label}.") == {key}


def test_ignores_text_without_page_labels():
    assert parse_citations("See [Doc: 2302.13971v1] and page 5 of the protocol.") == set()
    assert parse_citations(None) == set()


def test_citation_accuracy_is_share_of_cited_pages_that_are_relevant():
    relevant = {"a.pdf:5", "b.pdf:8"}
    assert citation_accuracy({"a.pdf:5"}, relevant) == 1.0
    assert citation_accuracy({"a.pdf:5", "a.pdf:6"}, relevant) == 0.5
    assert citation_accuracy({"c.pdf:1"}, relevant) == 0.0
    assert citation_accuracy(set(), relevant) is None


def test_parses_several_sources_merged_into_one_bracket():
    answer = ("Filtered with a Butterworth filter [Source: a.pdf, Page: 7; Source: b.pdf, Pages: 16, 17; "
              "Table: c.pdf, Page: 2].")
    assert parse_citations(answer) == {"a.pdf:7", "b.pdf:16", "b.pdf:17", "c.pdf:2"}

from src.ingestion.symbol_fonts import decode_page_symbols, symbol_replacements


def test_symbol_codes_decode_to_comparison_signs():
    spans = [("Times New Roman", "2 points < 1.70kN; 0 points "), ("Symbol", "\uf0b3"), ("SymbolMT", "30\uf0b0C"),
             ("Symbol", "\uf0a3")]
    assert symbol_replacements(spans) == {"\uf0b3": "≥", "\uf0b0": "°", "\uf0a3": "≤"}


def test_the_same_code_decodes_by_font():
    assert symbol_replacements([("Wingdings2", "\uf050")]) == {"\uf050": "✓"}
    assert symbol_replacements([("Symbol", "\uf050")]) == {"\uf050": "Π"}
    assert symbol_replacements([("Wingdings-Regular", "\uf0e0")]) == {"\uf0e0": "→"}


def test_unknown_codes_and_fonts_are_left_alone():
    assert symbol_replacements([("Wingdings", "\uf041"), ("SomeIconFont", "\uf0b3")]) == {}


class _Page:
    def __init__(self, spans):
        self.spans, self.reads = spans, 0

    def get_text(self, kind):
        assert kind == "dict"
        self.reads += 1
        return {"blocks": [{"lines": [{"spans": [{"font": f, "text": t} for f, t in self.spans]}]},
                           {"type": 1}]}  # an image block has no lines


def test_decode_page_symbols_fixes_text_and_tables():
    page = _Page([("Times", "Q3 2 points "), ("Symbol", "\uf0a3"), ("Times", " 50g")])
    text, table = decode_page_symbols(page, "Q3 2 points \uf0a3 50g", "|a|\n|---|\n|\uf0a3 50g|")
    assert text == "Q3 2 points ≤ 50g"
    assert table == "|a|\n|---|\n|≤ 50g|"


def test_decode_page_symbols_skips_pages_without_symbol_codes():
    page = _Page([])
    assert decode_page_symbols(page, "plain text", "") == ("plain text", "")
    assert page.reads == 0

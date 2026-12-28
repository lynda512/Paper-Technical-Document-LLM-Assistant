"""
Decode symbol-font characters that PDF text extraction returns as private-use codes.

PDFs set in the old Symbol and Wingdings fonts store glyphs such as "≥" by their position
in the font, so PyMuPDF returns them as U+F020-U+F0FF instead of real characters. A model
reading "0 points \uf0b3 2.62kN" sees a gap where "≥" belongs, which changes the meaning of
a scoring limit. The same code means different glyphs in different fonts, so each one is
decoded by the font of the span it appears in.
"""
import re
from typing import Dict, Iterable, Tuple

_PRIVATE_USE = re.compile("[\uf020-\uf0ff]")

# Adobe Symbol encoding: font code -> Unicode.
_SYMBOL = {
    0x22: "∀", 0x24: "∃", 0x27: "∋", 0x2A: "∗", 0x2D: "−", 0x40: "≅", 0x5E: "⊥",
    **dict(zip(range(0x41, 0x5B), "ΑΒΧΔΕΦΓΗΙϑΚΛΜΝΟΠΘΡΣΤΥςΩΞΨΖ")),
    **dict(zip(range(0x61, 0x7B), "αβχδεφγηιϕκλμνοπθρστυϖωξψζ")),
    0xA1: "ϒ", 0xA2: "′", 0xA3: "≤", 0xA4: "⁄", 0xA5: "∞", 0xA6: "ƒ", 0xAB: "↔",
    0xAC: "←", 0xAD: "↑", 0xAE: "→", 0xAF: "↓", 0xB0: "°", 0xB1: "±", 0xB2: "″",
    0xB3: "≥", 0xB4: "×", 0xB5: "∝", 0xB6: "∂", 0xB7: "•", 0xB8: "÷", 0xB9: "≠",
    0xBA: "≡", 0xBB: "≈", 0xBC: "…", 0xC5: "⊕", 0xC6: "∅", 0xC7: "∩", 0xC8: "∪",
    0xD0: "∠", 0xD1: "∇", 0xD5: "∏", 0xD6: "√", 0xD7: "⋅", 0xD8: "¬", 0xD9: "∧",
    0xDA: "∨", 0xDB: "⇔", 0xDC: "⇐", 0xDD: "⇑", 0xDE: "⇒", 0xDF: "⇓", 0xE0: "◊",
    0xE5: "∑", 0xF2: "∫",
    # Pieces of tall brackets in multi-line formulas.
    0xE6: "⎛", 0xE7: "⎜", 0xE8: "⎝", 0xE9: "⎡", 0xEA: "⎢", 0xEB: "⎣", 0xEC: "⎧",
    0xED: "⎨", 0xEE: "⎩", 0xEF: "⎪", 0xF6: "⎞", 0xF7: "⎟", 0xF8: "⎠", 0xF9: "⎤",
    0xFA: "⎥", 0xFB: "⎦", 0xFC: "⎫", 0xFD: "⎬", 0xFE: "⎭",
}
# Only the Wingdings glyphs these documents use: ticks in applicability tables, arrows in
# flowchart notes, bullets.
_WINGDINGS = {0x9F: "•", 0xA7: "▪", 0xD8: "➢", 0xE0: "→", 0xE8: "→", 0xF0: "⇨", 0xFC: "✓", 0xFB: "✗"}
_WINGDINGS2 = {0x50: "✓", 0x4F: "✗", 0x98: "•"}


def _table_for(font: str) -> Dict[int, str]:
    name = font.lower().replace(" ", "").replace("-", "")
    if "wingdings2" in name:
        return _WINGDINGS2
    if "wingdings" in name:
        return _WINGDINGS
    if "symbol" in name:
        return _SYMBOL
    return {}


def symbol_replacements(spans: Iterable[Tuple[str, str]]) -> Dict[str, str]:
    """
    {private-use character: Unicode text} for the (font, text) spans of a page. A code that
    no table knows is left out, so it stays as it is rather than being guessed.
    """
    found = {}
    for font, text in spans:
        table = _table_for(font)
        for ch in _PRIVATE_USE.findall(text):
            decoded = table.get(ord(ch) - 0xF000)
            if decoded:
                found.setdefault(ch, decoded)
    return found


def decode_page_symbols(page, *texts: str):
    """
    The given texts of a PyMuPDF page with symbol-font characters decoded. The page's
    fonts are read only when a text contains a private-use character.
    """
    if not any(_PRIVATE_USE.search(t or "") for t in texts):
        return texts
    spans = ((s["font"], s["text"]) for b in page.get_text("dict")["blocks"]
             for line in b.get("lines", []) for s in line["spans"])
    table = str.maketrans(symbol_replacements(spans))
    return tuple((t or "").translate(table) for t in texts)

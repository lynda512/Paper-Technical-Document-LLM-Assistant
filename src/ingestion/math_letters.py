"""
Plain letters for Unicode math alphanumerics.

The Euro NCAP protocols typeset formulas with Unicode math letters, e.g.
"𝐶𝑜𝑟𝑟𝑒𝑐𝑡𝑖𝑜𝑛 𝐹𝑎𝑐𝑡𝑜𝑟 = 𝐴𝑐𝑡𝑢𝑎𝑙 𝑡𝑒𝑠𝑡𝑒𝑑 𝑠𝑐𝑜𝑟𝑒". The embedder's tokenizer reads each such
word as [UNK], and BM25 can't match it against a question that says "correction
factor". Mapping them to plain letters fixes both, and the LLM reads them better too.

Only math letters and digits are mapped (U+1D400-U+1D7FF, plus the letterlike
symbols that fill its gaps, such as "ℎ" for math italic h). Full NFKC would also
rewrite superscripts and fractions ("m/s²" -> "m/s2"), which changes their meaning.
"""
import re
import unicodedata

# U+1D400-U+1D7FF: Mathematical Alphanumeric Symbols.
# U+2102-U+2134: letterlike symbols used for the reserved holes in that block
# (ℎ for math italic h, ℬ ℰ ℱ ℋ ℐ ℒ ℳ ℛ for script capitals, ℂ ℍ ℕ ℙ ℚ ℝ ℤ for
# double-struck ones, and so on). Only those that decompose to one plain letter are mapped.
_MATH_CHAR = re.compile("[\U0001D400-\U0001D7FF\u2102-\u2134]")


def _plain(match: re.Match) -> str:
    ch = match.group(0)
    plain = unicodedata.normalize("NFKC", ch)
    if len(plain) == 1 and plain.isascii() and plain.isalnum():
        return plain
    # e.g. Greek math letters (𝛼 -> α), which are still readable as Greek
    if len(plain) == 1 and unicodedata.category(plain).startswith("L"):
        return plain
    return ch


def plain_math_letters(text: str) -> str:
    """'𝐶𝑜𝑟𝑟𝑒𝑐𝑡𝑖𝑜𝑛 𝐹𝑎𝑐𝑡𝑜𝑟' -> 'Correction Factor'; other characters are left alone."""
    return _MATH_CHAR.sub(_plain, text)

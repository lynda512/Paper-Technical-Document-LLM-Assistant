from src.ingestion.math_letters import plain_math_letters


def test_math_italic_words_become_plain():
    assert plain_math_letters("𝐶𝑜𝑟𝑟𝑒𝑐𝑡𝑖𝑜𝑛 𝐹𝑎𝑐𝑡𝑜𝑟= 𝐴𝑐𝑡𝑢𝑎𝑙 𝑡𝑒𝑠𝑡𝑒𝑑 𝑠𝑐𝑜𝑟𝑒") == \
        "Correction Factor= Actual tested score"


def test_bold_italic_and_digits():
    assert plain_math_letters("𝑬𝒎𝒊𝒏 𝟏𝟐") == "Emin 12"


def test_letterlike_hole_for_italic_h():
    # math italic h is not in the math block; fonts use U+210E instead
    assert plain_math_letters("𝑤𝑖𝑑𝑡ℎ") == "width"


def test_greek_math_letters_stay_greek():
    assert plain_math_letters("𝛼 + 𝛽") == "α + β"


def test_other_characters_are_untouched():
    text = "m/s² ≥ 2.62 kN, ½ point, ℃ and [−50%] × 2"
    assert plain_math_letters(text) == text

"""OCR keyword matching must not accept tiny fragments of the brand name."""

from auto_annotate import find_keyword, score


def item(text, box=(0, 0, 10, 10)):
    return {"text": text, "box": box, "confidence": 0.9}


def test_fragments_do_not_match():
    assert score("heineken", "E") < 65
    assert score("corona", "ra") < 65
    assert find_keyword([item("E")], "Heineken", 100, 100) == []
    assert find_keyword([item("ra")], "Corona", 100, 100) == []
    assert find_keyword([item("ona")], "Corona", 100, 100) == []          # half a word


def test_real_and_misread_names_still_match():
    assert find_keyword([item("Heineken")], "Heineken", 100, 100)
    assert find_keyword([item("Heineker")], "Heineken", 100, 100)       # OCR misread
    assert find_keyword([item("Heineke")], "Heineken", 100, 100)        # letter cut off
    assert find_keyword([item("CORONA EXTRA")], "Corona", 100, 100)
    assert find_keyword([item("Hooch")], "Hillbilly Hooch", 100, 100)   # one word of a long name

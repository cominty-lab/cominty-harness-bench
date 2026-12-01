"""Behaviour of the official GAIA scorer, on invented examples (never real GAIA answers).

Tests marked "quirk" document known weaknesses: they pin current behaviour, not desired behaviour.
"""
import pytest

from bench.scoring import mode, score


# ---- numbers -------------------------------------------------------------
@pytest.mark.parametrize("answer, gt, expected", [
    ("42", "42", True),
    (" 42 ", "42", True),            # surrounding spaces are fine
    ("42.0", "42", True),
    ("$1,250", "1250", True),        # $ and thousands commas are stripped
    ("15%", "15", True),
    ("41", "42", False),
    ("42 km", "42", False),          # units other than $ and % are NOT stripped
    ("forty-two", "42", False),
    ("42.001", "42", False),         # exact equality, no tolerance
    (None, "42", False),
])
def test_numbers(answer, gt, expected):
    assert mode(gt) == "number"
    assert score(answer, gt) is expected


# ---- lists ---------------------------------------------------------------
@pytest.mark.parametrize("answer, gt, expected", [
    ("apple, pear", "apple, pear", True),
    ("Apple,Pear", "apple, pear", True),     # case and spaces ignored
    ("apple; pear", "apple, pear", True),    # , and ; are interchangeable
    ("pear, apple", "apple, pear", False),   # order matters
    ("apple", "apple, pear", False),         # length must match
    ("3, 5", "3, 5", True),
    ("3.0, $5", "3, 5", True),               # numeric elements normalised
    ("St. Louis, Rome", "St. Louis, Rome", True),
    ("St Louis, Rome", "St. Louis, Rome", False),  # punctuation kept in list elements
])
def test_lists(answer, gt, expected):
    assert mode(gt) == "list"
    assert score(answer, gt) is expected


# ---- strings -------------------------------------------------------------
@pytest.mark.parametrize("answer, gt, expected", [
    ("Paris", "Paris", True),
    ("paris.", "Paris", True),               # punctuation removed
    ("New  York", "New York", True),
    ("Saint Petersburg", "St. Petersburg", False),  # no abbreviation handling
    ("The Beatles", "Beatles", False),       # articles are NOT removed
    ("Paris, France", "Paris", False),       # extra words fail
])
def test_strings(answer, gt, expected):
    assert mode(gt) == "string"
    assert score(answer, gt) is expected


# ---- known quirks (pin behaviour) ----------------------------------------
def test_quirk_spaces_removed_in_strings():
    # all whitespace is removed: wrong spacing still matches
    assert score("thecatsatonthemat", "The cat sat on the mat") is True


def test_quirk_thousands_comma_in_ground_truth_is_a_list():
    # a gold answer like "5,876" is not a float -> treated as the list ["5", "876"]
    assert mode("5,876") == "list"
    assert score("5876", "5,876") is False
    assert score("5,876", "5,876") is True


def test_quirk_markdown_or_sentence_fails():
    # why the prompt must force a short FINAL ANSWER and why extraction matters
    assert score("**42**", "42") is False
    assert score("The answer is 42.", "42") is False

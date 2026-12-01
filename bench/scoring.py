"""Thin wrapper around the official GAIA scorer (bench/vendor/scorer.py, unmodified).

score() silences the scorer's prints/warnings; mode() tells which branch the scorer uses.
"""
import contextlib
import io
import warnings

from bench.vendor.scorer import question_scorer


def _is_float(s: str) -> bool:
    try:
        float(s)
        return True
    except (TypeError, ValueError):
        return False


def mode(ground_truth: str) -> str:
    """'number' | 'list' | 'string', mirroring the official scorer's branching."""
    if _is_float(ground_truth):
        return "number"
    if any(c in ground_truth for c in ",;"):
        return "list"
    return "string"


def score(model_answer: str | None, ground_truth: str) -> bool:
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return bool(question_scorer(model_answer, ground_truth))

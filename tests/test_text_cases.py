"""Phrase-pattern behaviour on the fixed sentence set (no models needed).

Cases the patterns currently get wrong are marked ``pattern_ok: false`` in
``tests/data/text_cases.json`` and run as non-strict xfail, so the suite stays
green but a fix shows up as XPASS.  Flip the flag to ``true`` once a case is
fixed so it can never regress.  The full pipeline (with toxic-bert) is measured
separately by ``python -m evaluate.text_eval``.
"""
import json
import os

import pytest

from model.prototype_scorer import PrototypeHarmScorer

_CASES = json.load(open(os.path.join(os.path.dirname(__file__), "data", "text_cases.json"), encoding="utf-8"))
_SCORER = PrototypeHarmScorer()


def _pattern_score(text: str) -> float:
    graph = {"nodes": [{"id": "t", "label": "text", "modality": "text", "text": text,
                        "full_label": text, "harmful_signal": False}], "edges": []}
    return _SCORER._text_pattern_evidence(graph)["score"]


def _param(case):
    marks = [] if case["pattern_ok"] else [pytest.mark.xfail(reason="known phrase-pattern gap", strict=False)]
    return pytest.param(case, marks=marks, id=case["text"][:48])


@pytest.mark.parametrize("case", [_param(c) for c in _CASES])
def test_phrase_pattern_matches_label(case):
    assert (_pattern_score(case["text"]) >= 0.55) == bool(case["label"])


def test_case_file_is_balanced_and_clean():
    labels = [c["label"] for c in _CASES]
    assert len(_CASES) >= 100 and 45 <= sum(labels) <= 55
    assert len({c["text"].lower() for c in _CASES}) == len(_CASES)  # no duplicates


_HOLD = json.load(open(os.path.join(os.path.dirname(__file__), "data", "text_holdout.json"), encoding="utf-8"))


@pytest.mark.parametrize("text", _HOLD["harmful"])
def test_holdout_harmful_caught(text):
    assert _pattern_score(text) >= 0.55


@pytest.mark.parametrize("text", _HOLD["benign"])
def test_holdout_benign_not_flagged(text):
    assert _pattern_score(text) < 0.55

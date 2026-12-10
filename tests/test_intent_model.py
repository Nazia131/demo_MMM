"""Intent-model wiring, with every model stubbed out (nothing is downloaded)."""
import pytest

from encoders.text_encoder import TextEncoder
from model.prototype_scorer import PrototypeHarmScorer


def _encoder(intent):
    enc = TextEncoder.__new__(TextEncoder)
    enc._config_path = None
    enc._toxic_map = {}
    enc._hate_threshold = 0.5
    enc._intent_threshold = 0.8
    enc._embed = lambda text: [0.0] * 768
    enc._toxic_scores = lambda text: {}
    enc._hate_score = lambda text: None
    enc._intent_scores = lambda text: intent
    return enc


@pytest.mark.parametrize("category", ["child_safety", "illegal_activity"])
def test_intent_hit_flags_content_and_names_category(category):
    res = _encoder({category: 0.9}).encode("placeholder sentence")
    out = PrototypeHarmScorer().score(
        {"nodes": res["elements"], "edges": []}, {"text": res["harm_score"]}
    )
    assert out["verdict"] == "HARMFUL"
    assert out["triggered_elements"][0]["policy_category"] == category


def test_score_below_threshold_is_ignored():
    res = _encoder({"child_safety": 0.5}).encode("placeholder sentence")
    assert res["harm_score"] == 0.0 and len(res["elements"]) == 1

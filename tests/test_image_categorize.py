"""Image concept pooling: paraphrase prompts must not dilute a clear category."""
import pytest

from encoders.image_encoder import ImageEncoder
from utils.config import get_coefficient, get_visual_concepts


def _encoder():
    enc = object.__new__(ImageEncoder)
    cfg = get_visual_concepts()
    enc._concepts = [{**e, "harmful": True} for e in cfg["harmful"]] + \
                    [{**e, "harmful": False} for e in cfg["safe"]]
    enc._min_conf = float(get_coefficient("image_harmful_min_confidence"))
    return enc


def _probs(enc, per_prompt):
    """Softmax-like vector: ``per_prompt`` maps prompt index -> probability; rest share the remainder."""
    n = len(enc._concepts)
    rest = (1.0 - sum(per_prompt.values())) / (n - len(per_prompt))
    return [per_prompt.get(i, rest) for i in range(n)]


def _idx(enc, category):
    return [i for i, c in enumerate(enc._concepts) if c["category"] == category]


def test_paraphrases_of_one_category_are_pooled_not_diluted():
    enc = _encoder()
    weapons = _idx(enc, "weapons_threat")
    assert len(weapons) >= 5
    # A gun photo: the mass is split across the weapon paraphrases, none above 0.25.
    probs = _probs(enc, {i: 0.15 for i in weapons})
    assert max(probs) < enc._min_conf          # the old per-prompt rule saw nothing
    out = enc._categorize(probs)
    assert out["top_category"] == "weapons_threat" and out["top_is_harmful"]
    assert out["harm_score"] == pytest.approx(0.15 * len(weapons))
    assert out["concepts"][0]["category"] == "weapons_threat"


def test_a_clearly_benign_image_stays_safe():
    enc = _encoder()
    safe = _idx(enc, "neutral_scene")
    out = enc._categorize(_probs(enc, {safe[2]: 0.9}))
    assert not out["top_is_harmful"] and out["harm_score"] == 0.0 and out["concepts"] == []


def test_concepts_are_one_per_category_sorted_best_first():
    enc = _encoder()
    w, v = _idx(enc, "weapons_threat"), _idx(enc, "violent_threat")
    out = enc._categorize(_probs(enc, {**{i: 0.1 for i in w}, **{i: 0.2 for i in v}}))
    cats = [c["category"] for c in out["concepts"]]
    assert len(cats) == len(set(cats))
    assert [c["confidence"] for c in out["concepts"]] == sorted((c["confidence"] for c in out["concepts"]), reverse=True)
    assert out["concepts"][0]["prompt"] in {enc._concepts[i]["prompt"] for i in v + w}

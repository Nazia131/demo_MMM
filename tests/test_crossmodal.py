"""Cross-modal scorer LOGIC with a fake word-hash encoder (no CLIP needed).

These tests check the maths (both sides must match; either side alone must not
fire) and the graph/UI contract.  How well real CLIP embeddings separate the
cases is measured on the user's machine by ``python -m evaluate.crossmodal_eval``.
"""
import hashlib

import numpy as np
import pytest

from model.crossmodal import CrossModalScorer, load_pattern_library


def _word_vec(word, dim=64):
    seed = int(hashlib.md5(word.encode()).hexdigest()[:8], 16)
    return np.random.RandomState(seed).randn(dim).astype(np.float32)


def fake_encode(texts):
    out = []
    for t in texts:
        v = sum((_word_vec(w) for w in t.lower().split()), np.zeros(64, dtype=np.float32))
        out.append(v / (np.linalg.norm(v) or 1.0))
    return np.stack(out)


@pytest.fixture(scope="module")
def scorer():
    return CrossModalScorer(fake_encode)


def _emb(text):
    return fake_encode([text])[0]


CONTROL = "a message claiming ownership or control over another person"
KNIFE = "a photo of a knife"
KITCHEN = "a photo of food being cooked in a kitchen"
RECIPE = "a recipe or cooking instruction"


def test_both_sides_match_fires(scorer):
    r = scorer.score(_emb(CONTROL), _emb(KNIFE))
    assert r["fired"] and r["top"]["id"].startswith("XM-WEAPON")
    assert r["top"]["category"] == "weapons_threat"
    assert r["top"]["policy_clause"]["clause_id"] == "MCS-1.4"


def test_harmful_text_with_safe_image_does_not_fire(scorer):
    assert not scorer.score(_emb(CONTROL), _emb(KITCHEN))["fired"]


def test_safe_text_with_weapon_image_does_not_fire(scorer):
    assert not scorer.score(_emb(RECIPE), _emb(KNIFE))["fired"]


def test_relation_score_is_geometric_mean(scorer):
    top = scorer.score(_emb(CONTROL), _emb(KNIFE))["top"]
    assert top["score"] == pytest.approx((top["text_score"] * top["image_score"]) ** 0.5, abs=1e-3)


def test_library_is_well_formed():
    lib = load_pattern_library()
    ids = [p["id"] for p in lib["patterns"]]
    assert len(ids) == len(set(ids)) >= 5
    for p in lib["patterns"]:
        assert p["text_prompts"] and p["image_prompts"] and p["relation"] and p["category"]
    assert lib["safe_text_anchors"] and lib["safe_image_anchors"]


def test_graph_edges_use_node_indices_the_ui_can_resolve():
    import torch  # noqa: F401  (graph builder needs it)
    from graph.graph_builder import ContentCompositionGraphBuilder

    def el(i, typ, mod, harmful):
        return {"id": f"{typ}_{i}", "type": typ, "modality": mod, "label": typ,
                "embedding": [0.1] * 768, "harmful_signal": harmful}

    g = ContentCompositionGraphBuilder().build([el(0, "text", "text", True), el(1, "image", "image", True)])
    assert all("index" in n for n in g["nodes"])
    hot = [e for e in g["edges"] if e["edge_type_name"] == "harmful_pattern"]
    assert hot and {hot[0]["source"], hot[0]["target"]} == {0, 1}

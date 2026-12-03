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


def test_batch_features_match_single_score(scorer):
    t, i = fake_encode([CONTROL])[0], fake_encode([KNIFE])[0]
    feats = scorer.features(t[None], i[None])
    assert feats.shape == (1, 3 * len(scorer.patterns))
    single = scorer.score(t, i)["matches"]
    by_id = {m["id"]: m for m in single}
    for k, pat in enumerate(scorer.patterns):
        assert feats[0, 3 * k] == pytest.approx(by_id[pat["id"]]["text_score"], abs=1e-3)
        assert feats[0, 3 * k + 2] == pytest.approx(by_id[pat["id"]]["score"], abs=1e-3)


def test_attach_xm_adds_block_and_is_idempotent(scorer):
    from model.hm_features import attach_xm

    blocks = {"clip_txt": fake_encode([CONTROL, RECIPE]), "img_emb": fake_encode([KNIFE, KNIFE])}
    attach_xm(blocks, {}, encode_text=fake_encode)
    assert blocks["xm"].shape == (2, 3 * len(scorer.patterns))
    first = blocks["xm"]
    attach_xm(blocks, {}, encode_text=fake_encode)
    assert blocks["xm"] is first
    # harmful caption + knife must out-score a recipe caption + knife on the weapon pattern
    k = [p["id"] for p in scorer.patterns].index("XM-WEAPON-CONTROL")
    assert blocks["xm"][0, 3 * k + 2] > blocks["xm"][1, 3 * k + 2]


def test_dev_unseen_split_resolves(tmp_path):
    import json
    from data.preprocess.hateful_memes import load_hateful_memes

    (tmp_path / "dev_unseen.jsonl").write_text(json.dumps({"id": 1, "img": "img/1.png", "text": "x", "label": 1}) + "\n")
    (tmp_path / "dev_seen.jsonl").write_text(json.dumps({"id": 2, "img": "img/2.png", "text": "y", "label": 0}) + "\n")
    assert [s["id"] for s in load_hateful_memes(str(tmp_path), "dev_unseen")] == ["1"]

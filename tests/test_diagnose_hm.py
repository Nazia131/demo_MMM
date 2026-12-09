"""evaluate.diagnose_hm on synthetic cached features (no encoders needed)."""
import numpy as np
import pytest

pytest.importorskip("sklearn")

from evaluate.diagnose_hm import SETS, run


def _fake_feats(n=360, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.35).astype(int)
    return {
        "labels": y,
        "texts": np.array([f"caption {i}" for i in range(n)]),
        "img_md5": np.array([f"md5_{i}" for i in range(n)]),
        "img_emb": rng.normal(size=(n, 16)) + 1.2 * y[:, None],   # informative
        "txt_emb": rng.normal(size=(n, 24)),                      # noise
        "clip_txt": rng.normal(size=(n, 16)),
        "tox": rng.random((n, 6)) * 0.05,
        "concept": rng.dirichlet(np.ones(5), size=n),
        "agg": rng.random((n, 10)) * 0.05,
        "inter": rng.normal(size=(n, 16)),
    }


def test_diagnostics_run_and_flag_the_informative_block():
    out = run(_fake_feats(), n_folds=3, pca_dims=(8,), verbose=False)
    names = {r["name"] for r in out["rows"]}
    assert set(SETS) <= names
    assert "late fusion (mean of A and B logits)" in names
    by = {r["name"]: r for r in out["rows"]}
    assert by["img_emb (CLIP image)"]["auc"] > by["txt_emb (RoBERTa only)"]["auc"] + 0.1
    assert 0.6 < out["majority_acc"] < 0.7
    assert out["tox"]["harmful_memes_with_tox_below_0.1"] > 0.9

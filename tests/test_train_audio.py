"""AudioHate loader + audio training pipeline, with a stub encoder (no Whisper)."""
import numpy as np
import pytest

from data.audiohate import discover
from model import train_audio


def _touch(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")


def test_discover_labels_versions_and_non_hate(tmp_path):
    for ver in ("raw", "processed"):
        for cls in ("hate", "non_hate"):
            for i in range(2):
                _touch(tmp_path / cls / ver / f"{i}.wav")
    _touch(tmp_path / "other" / "x.wav")  # unlabelled -> skipped

    items = discover(str(tmp_path), "processed")
    assert len(items) == 4
    assert {it["label"] for it in items if "non_hate" in it["id"]} == {0}
    assert {it["label"] for it in items if it["id"].startswith("hate/")} == {1}
    assert len(discover(str(tmp_path), "any")) == 8


def test_discover_handles_real_folder_names(tmp_path):
    for ver in ("Raw Data", "Processed Data"):
        for cls in ("Hate", "Non-Hate"):
            _touch(tmp_path / ver / cls / "h3_s64.wav")
    assert len(discover(str(tmp_path), "any")) == 4
    items = discover(str(tmp_path), "processed")
    assert len(items) == 2 and all(it["version"] == "processed" for it in items)
    assert sorted(it["label"] for it in items) == [0, 1]


def test_grouped_split_keeps_a_sentence_together():
    from data.audiohate import group_key

    ids, labels = [], []
    for lab, cls in ((1, "Hate"), (0, "Non-Hate")):
        for s in range(1, 41):
            for spk in ("h1", "h2", "h3"):
                ids.append(f"x/{cls}/{spk}_s{s}.wav")
                labels.append(lab)
    y = np.array(labels)
    groups = [group_key(i, l) for i, l in zip(ids, labels, strict=True)]
    splits = train_audio.split_indices(y, seed=3, groups=groups)
    where = {}
    for name, idx in splits.items():
        for i in idx:
            assert where.setdefault(groups[i], name) == name  # one split per sentence
    assert sum(len(v) for v in splits.values()) == len(ids)
    assert all(len(v) > 0 for v in splits.values())


class _StubEncoder:
    """Hate clips get higher transcript_harm / pitch_cov, with noise."""

    def __init__(self):
        self.rng = np.random.default_rng(0)
        self.calls = 0

    def encode(self, path):
        self.calls += 1
        hate = "/hate/" in path.replace("\\", "/")
        return {
            "transcript": "some words here" if self.rng.random() > 0.1 else "",
            "transcript_harm": float(np.clip(self.rng.normal(0.7 if hate else 0.2, 0.2), 0, 1)),
            "acoustic_features": {
                "rms_energy": 0.1, "spectral_centroid": 1500.0, "pitch_mean": 150.0, "pitch_std": 30.0,
                "pitch_cov": float(abs(self.rng.normal(0.35 if hate else 0.2, 0.08))),
                "zero_crossing_rate": 0.05, "tempo": 100.0, "duration": 3.0,
            },
            "warnings": [],
        }


def test_extract_cache_resume_and_train(tmp_path):
    data = tmp_path / "data"
    for cls in ("hate", "non_hate"):
        for i in range(40):
            _touch(data / cls / "processed" / f"{i}.wav")
    items = train_audio.pick_subset(discover(str(data)), 60, seed=1)
    assert len(items) == 60 and sum(it["label"] for it in items) == 30

    cache = str(tmp_path / "cache.jsonl")
    enc = _StubEncoder()
    rows = train_audio.extract_features(items, enc, cache)
    assert len(rows) == 60 and enc.calls == 60
    train_audio.extract_features(items, enc, cache)  # resume: nothing re-extracted
    assert enc.calls == 60

    pytest.importorskip("joblib")
    report = train_audio.train(rows, str(tmp_path / "out"), seed=1)
    assert (tmp_path / "out" / "audio_clf.joblib").exists()
    assert report["feature_sets"]["all"]["test"]["auc"] > 0.7
    assert "suggested_acoustic_agitation_sigma_ratio" in report["acoustic_calibration"]
    assert {"tfidf_only", "tfidf_plus_all"} <= set(report["feature_sets"])
    assert report["saved_feature_set"] in report["feature_sets"]

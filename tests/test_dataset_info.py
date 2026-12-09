"""Tests for data.dataset_info (stdlib only; no models or images)."""

import json

from data import dataset_info


def _write(tmp_path, split, rows):
    with open(tmp_path / f"{split}.jsonl", "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


def _info(tmp_path, **sizes):
    info = {}
    for split in sizes:
        rows = dataset_info.read_split(str(tmp_path), split)
        info[split] = dataset_info.summarise(rows)
    return info


def test_facebook_layout_matches(tmp_path):
    _write(tmp_path, "train", [{"id": str(40000 + i), "label": i % 3 == 0} for i in range(8500)])
    _write(tmp_path, "dev", [{"id": str(i), "label": i % 2} for i in range(500)])
    assert dataset_info.verdict(_info(tmp_path, train=0, dev=0)) == "matches Facebook Hateful Memes"


def test_other_dataset_is_rejected_with_reasons(tmp_path):
    _write(tmp_path, "train", [{"id": f"train_{i}", "label": 0} for i in range(3008)])
    out = dataset_info.verdict(_info(tmp_path, train=0))
    assert out.startswith("does NOT look like") and "3008" in out and "integers" in out


def test_missing_train_is_reported(tmp_path):
    assert "no train.jsonl" in dataset_info.verdict({})


def test_missing_split_returns_none(tmp_path):
    assert dataset_info.read_split(str(tmp_path), "train") is None

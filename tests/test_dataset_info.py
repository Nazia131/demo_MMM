"""Tests for data.dataset_info (stdlib only; no models or images)."""

import json

from data import dataset_info


def _write(tmp_path, split, rows):
    with open(tmp_path / f"{split}.jsonl", "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


def test_harmeme_layout(tmp_path):
    _write(tmp_path, "train", [{"id": f"train_{i}", "label": i % 3 == 0} for i in range(3008)])
    info = {"train": dataset_info.summarise(dataset_info.read_split(str(tmp_path), "train"))}
    assert "HarMeme" in dataset_info.guess(info)


def test_facebook_layout(tmp_path):
    _write(tmp_path, "train", [{"id": str(40000 + i), "label": i % 3 == 0} for i in range(8500)])
    info = {"train": dataset_info.summarise(dataset_info.read_split(str(tmp_path), "train"))}
    assert "Facebook" in dataset_info.guess(info)


def test_unknown_layout_is_not_guessed(tmp_path):
    _write(tmp_path, "train", [{"id": str(i), "label": 0} for i in range(100)])
    info = {"train": dataset_info.summarise(dataset_info.read_split(str(tmp_path), "train"))}
    assert dataset_info.guess(info).startswith("neither")


def test_missing_split_returns_none(tmp_path):
    assert dataset_info.read_split(str(tmp_path), "train") is None

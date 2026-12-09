"""AudioHate-DB loader, grouped split and the audio evaluation harness.

Uses a tiny fake dataset (empty .wav files) and a fake encoder, so no audio
libraries, Whisper or downloads are needed.
"""
import csv
import os

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from data.preprocess.audiohate import grouped_split, load_audiohate  # noqa: E402
from evaluate.audio_eval import run_eval, score_variants, tune_threshold  # noqa: E402


@pytest.fixture
def fake_root(tmp_path):
    root = tmp_path / "AudioHate-DB-root"
    for cls in ("Hate", "Non_Hate"):
        (root / "AudioHate-DB" / "Raw Data" / cls).mkdir(parents=True)
    rows = []
    for cls_dir, cls in (("Hate", "Hate"), ("Non_Hate", "Non Hate")):
        for i in range(1, 41):
            rids = [f"{cls_dir[0]}{i}_c{c}" for c in (1, 2, 3)]
            for r in rids:
                (root / "AudioHate-DB" / "Raw Data" / cls_dir / f"{r}.wav").write_bytes(b"")
            rows.append([f"s{i}", "text", cls, rids[0], "Dhaka", rids[1], "Sylhet", rids[2], "Khulna"])
    # A repeated header row, as seen in the real metadata.
    rows.insert(5, ["Sentence ID", "x", "Class", "Recording ID_Cycle1", "Division_Cycle1",
                    "Recording ID_Cycle2", "Division_Cycle2", "Recording ID_Cycle2", "Division_Cycle3"])
    with open(root / "Metadata.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["Sentence ID", "Text", "Class", "Recording ID_Cycle1", "Division_Cycle1",
                    "Recording ID_Cycle2", "Division_Cycle2", "Recording ID_Cycle2", "Division_Cycle3"])
        w.writerows(rows)
    return str(root)


# --------------------------------------------------------------------------
# Loader / split
# --------------------------------------------------------------------------

def test_loader_expands_all_three_cycles_and_skips_header_rows(fake_root):
    df, info = load_audiohate(fake_root)
    assert len(df) == 240 and info["recordings"] == 240
    assert info["class_counts"] == {"Hate": 120, "Non Hate": 120}
    assert set(df["division"]) == {"Dhaka", "Sylhet", "Khulna"}  # third cycle paired correctly
    assert info["missing_files"] == []


def test_same_recording_id_in_both_classes_is_not_dropped(fake_root):
    # Make one Non_Hate id identical to a Hate id; both files exist.
    raw = os.path.join(fake_root, "AudioHate-DB", "Raw Data")
    open(os.path.join(raw, "Non_Hate", "H1_c1.wav"), "wb").close()
    meta = pd.read_csv(os.path.join(fake_root, "Metadata.csv"))
    meta.loc[(meta["Class"] == "Non Hate") & (meta["Sentence ID"] == "s1"), "Recording ID_Cycle1"] = "H1_c1"
    meta.to_csv(os.path.join(fake_root, "Metadata.csv"), index=False)
    df, info = load_audiohate(fake_root)
    assert len(df) == 240
    assert info["recording_ids_in_both_classes"] == 1


def test_missing_files_are_reported_not_fatal(fake_root):
    os.remove(os.path.join(fake_root, "AudioHate-DB", "Raw Data", "Hate", "H3_c2.wav"))
    df, info = load_audiohate(fake_root)
    assert len(df) == 239 and len(info["missing_files"]) == 1


def test_wrong_root_gives_a_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Metadata.csv"):
        load_audiohate(str(tmp_path))


def test_split_keeps_sentences_together_and_is_reproducible(fake_root):
    df, _ = load_audiohate(fake_root)
    a, b = grouped_split(df, seed=1), grouped_split(df, seed=1)
    sets = {k: set(v["sentence_id"]) for k, v in a.items()}
    assert sets["train"].isdisjoint(sets["val"]) and sets["train"].isdisjoint(sets["test"])
    assert sets["val"].isdisjoint(sets["test"])
    assert sum(len(v) for v in a.values()) == len(df)
    assert list(a["test"]["rel_path"]) == list(b["test"]["rel_path"])


# --------------------------------------------------------------------------
# Scoring helpers
# --------------------------------------------------------------------------

def test_tune_threshold_separates_two_clean_groups():
    y = [0, 0, 0, 1, 1, 1]
    p = [0.05, 0.10, 0.20, 0.60, 0.70, 0.90]
    thr = tune_threshold(y, p)
    assert 0.20 < thr <= 0.60


def test_old_blend_flags_agitated_harmless_speech_but_full_does_not():
    rec = {"transcript_harm": 0.05, "agitation": 1.0, "harm_score": 0.05 * (1 + 0.3 / 0.7)}
    v = score_variants(rec, 0.7, 0.3)
    assert v["old_blend"] == pytest.approx(0.335)
    assert v["full"] < 0.25 < v["old_blend"]
    assert v["transcript_only"] == 0.05


# --------------------------------------------------------------------------
# End-to-end harness with a fake encoder
# --------------------------------------------------------------------------

def _fake_encoder(calls):
    def encode(path):
        calls.append(path)
        hate = os.sep + "Hate" + os.sep in path
        t = 0.9 if hate else 0.04
        return {"transcript": "some words here", "language": "en", "transcript_harm_score": t,
                "harm_score": t, "acoustic_features": {"agitation": 0.5, "duration": 2.0},
                "segments": [{}], "warnings": []}
    return encode


def test_run_eval_reports_metrics_and_resumes_from_cache(fake_root, tmp_path):
    df, _ = load_audiohate(fake_root)
    splits = grouped_split(df, seed=3)
    cache = str(tmp_path / "cache.json")
    calls = []
    rep = run_eval(splits, ["val", "test"], _fake_encoder(calls), cache, "base|en")
    n_first = len(calls)
    assert n_first == len(splits["val"]) + len(splits["test"])
    test = rep["variants"]["full"]["test"]
    assert test["tuned"]["accuracy"] == 1.0 and test["tuned"]["roc_auc"] == 1.0
    assert rep["diagnostics"]["test"]["encode_errors"] == 0
    assert set(test["accuracy_by_division"]) == {"Dhaka", "Sylhet", "Khulna"}

    run_eval(splits, ["val", "test"], _fake_encoder(calls), cache, "base|en")
    assert len(calls) == n_first  # everything came from the cache


def test_encode_failures_are_counted_not_fatal(fake_root, tmp_path):
    df, _ = load_audiohate(fake_root)
    splits = grouped_split(df, seed=3)
    good = _fake_encoder([])

    def flaky(path):
        if path.endswith("H1_c1.wav") or path.endswith("N1_c1.wav"):
            raise RuntimeError("bad audio")
        return good(path)

    rep = run_eval(splits, ["val", "test"], flaky, str(tmp_path / "c.json"), "k")
    errors = sum(d["encode_errors"] for d in rep["diagnostics"].values())
    present = sum(
        int(any(p.endswith(x) for x in ("H1_c1.wav", "N1_c1.wav")))
        for split in ("val", "test") for p in splits[split]["path"]
    )
    assert errors == present


def test_limit_keeps_both_classes(fake_root, tmp_path):
    df, _ = load_audiohate(fake_root)
    splits = grouped_split(df, seed=3)
    calls = []
    run_eval(splits, ["test"], _fake_encoder(calls), str(tmp_path / "c.json"), "k", limit=10)
    assert len(calls) == 10
    assert any(os.sep + "Hate" + os.sep in c for c in calls) and any(os.sep + "Non_Hate" + os.sep in c for c in calls)


# --------------------------------------------------------------------------
# Nested download layout and the Processed Data variant
# --------------------------------------------------------------------------

def test_finds_data_inside_triple_nested_folders_and_processed_variant(fake_root, tmp_path):
    import shutil

    nested = tmp_path / "AudioHate-DB" / "AudioHate-DB" / "AudioHate-DB"
    nested.mkdir(parents=True)
    shutil.copy(os.path.join(fake_root, "Metadata.csv"), tmp_path / "AudioHate-DB" / "Metadata.csv")
    src = os.path.join(fake_root, "AudioHate-DB", "Raw Data")
    shutil.copytree(src, nested / "Raw Data")
    shutil.copytree(src, nested / "Processed Data")
    df_raw, info_raw = load_audiohate(str(tmp_path / "AudioHate-DB"))
    df_proc, info_proc = load_audiohate(str(tmp_path / "AudioHate-DB"), variant="Processed Data")
    assert len(df_raw) == len(df_proc) == 240
    assert "Raw Data" in df_raw.path.iloc[0] and "Processed Data" in df_proc.path.iloc[0]
    assert info_proc["variant"] == "Processed Data"


def test_older_encoder_without_transcript_score_reports_only_its_own_score(fake_root, tmp_path):
    df, _ = load_audiohate(fake_root)
    splits = grouped_split(df, seed=3)

    def legacy(path):
        hate = os.sep + "Hate" + os.sep in path
        return {"transcript": "words", "language": "en", "harm_score": 0.9 if hate else 0.1,
                "acoustic_features": {"agitation": 1.0, "duration": 1.0}, "segments": [], "warnings": []}

    rep = run_eval(splits, ["val", "test"], legacy, str(tmp_path / "c.json"), "k")
    assert list(rep["variants"]) == ["full"]
    assert rep["variants"]["full"]["test"]["tuned"]["accuracy"] == 1.0


# --------------------------------------------------------------------------
# No Metadata.csv: labels from folders, sentences from file names
# --------------------------------------------------------------------------

def test_loads_without_metadata_csv_using_folder_and_file_names(fake_root):
    os.remove(os.path.join(fake_root, "Metadata.csv"))
    raw = os.path.join(fake_root, "AudioHate-DB", "Raw Data")
    # Real-world names: nh3_s97.wav / h2_s5.wav (cycle digit + sentence id).
    for d, name in (("Non_Hate", "nh3_s97.wav"), ("Hate", "h2_s5.wav")):
        open(os.path.join(raw, d, name), "wb").close()
    df, info = load_audiohate(fake_root)
    assert info["metadata_path"] is None and info["possible_speaker_columns"] == []
    assert len(df) == 242 and df["division"].isna().all()
    row = df[df["recording_id"] == "nh3_s97"].iloc[0]
    assert (row["sentence_id"], row["label"], row["class"]) == ("s97", 0, "Non Hate")
    assert df[df["recording_id"] == "h2_s5"].iloc[0]["label"] == 1
    # Unmatched names fall back to the stem and still split cleanly.
    parts = grouped_split(df, seed=2)
    assert sum(len(p) for p in parts.values()) == len(df)


def test_no_division_breakdown_without_division_info(fake_root, tmp_path):
    os.remove(os.path.join(fake_root, "Metadata.csv"))
    df, _ = load_audiohate(fake_root)
    rep = run_eval(grouped_split(df, seed=3), ["val", "test"], _fake_encoder([]), str(tmp_path / "c.json"), "k")
    assert "accuracy_by_division" not in rep["variants"]["full"]["test"]

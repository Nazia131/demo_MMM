"""AudioHate-DB loader and sentence-grouped split.

AudioHate-DB (Mendeley Data, DOI 10.17632/hhd57tyy8y.1) holds English speech by
Bangladeshi speakers, labelled Hate / Non Hate.  Expected layout (``root`` is
the folder that contains ``Metadata.csv``)::

    root/
    +-- Metadata.csv            Sentence ID, Class, Recording ID_Cycle*, Division*, ...
    +-- AudioHate-DB/Raw Data/
        +-- Hate/*.wav
        +-- Non_Hate/*.wav

Each sentence was recorded in several cycles, so the same sentence appears in
several clips.  Splits therefore group by ``sentence_id``: every recording of a
sentence lands on one side of the train / val / test boundary.

Use :func:`load_audiohate` then :func:`grouped_split`.
"""

from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

CLASS_TO_LABEL = {"Hate": 1, "Non Hate": 0}
_CLASS_FOLDER = {"Hate": "Hate", "Non Hate": "Non_Hate"}
_FILE_RE = re.compile(r"^[a-z]*?(\d+)_(s\d+)$", re.IGNORECASE)  # e.g. nh3_s97 -> cycle 3, s97
_SPEAKER_HINTS = ("speaker", "participant", "subject", "gender", "age", "person")


def _find_paths(root: str, variant: str = "Raw Data") -> Tuple[Optional[str], str]:
    """Return ``(metadata_csv or None, data_dir)``; search a few levels down.

    The Mendeley download unzips into nested ``AudioHate-DB/AudioHate-DB/...``
    folders, so ``Metadata.csv`` and the ``Raw Data`` / ``Processed Data``
    folders are looked up recursively (4 levels) instead of at fixed paths.
    ``data_dir`` is the first folder named ``variant`` that holds both class
    folders (``Hate`` and ``Non_Hate``).  ``Metadata.csv`` is optional.
    """
    root = os.path.abspath(root)
    meta, data = None, None
    base = root.rstrip(os.sep).count(os.sep)
    for cur, dirs, files in os.walk(root):
        if cur.count(os.sep) - base >= 4:
            dirs[:] = []
        if meta is None:
            meta = next((os.path.join(cur, f) for f in files if f.lower() == "metadata.csv"), None)
        if data is None and os.path.basename(cur).lower() == variant.lower():
            names = {d.lower() for d in dirs}
            if {"hate", "non_hate"} <= names:
                data = cur
        if meta and data:
            break
    if data is None:
        listing = sorted(os.listdir(root)) if os.path.isdir(root) else "(folder missing)"
        raise FileNotFoundError(
            f"AudioHate-DB not found under {root!r}. Need a {variant!r} folder "
            f"with Hate and Non_Hate inside (Metadata.csv, found: {meta}, is "
            f"optional). Folder contains: {listing}. Point --audio-root at the "
            "unzipped dataset folder."
        )
    return meta, data


def _rows_from_metadata(meta_path: str, raw_dir: str) -> Tuple[List[str], List[Dict[str, Any]], List[str]]:
    """Expand ``Metadata.csv`` to one row per recording that exists on disk."""
    meta = pd.read_csv(meta_path)

    # Drop repeated header rows and anything that is not a real sentence row.
    meta = meta[meta["Sentence ID"].astype(str).str.match(r"^s\d+$", na=False)]
    meta = meta[meta["Class"].isin(CLASS_TO_LABEL)]

    # Pair each recording column with its division column by position: pandas
    # renames repeated headers, so building one name from the other misses some.
    rec_cols = [c for c in meta.columns if c.startswith("Recording ID")]
    div_cols = [c for c in meta.columns if c.startswith("Division")]
    division_for = dict(zip(rec_cols, div_cols, strict=False))

    rows, missing = [], []
    for _, r in meta.iterrows():
        cls = r["Class"]
        for col in rec_cols:
            rid = r[col]
            if pd.isna(rid):
                continue
            rid = str(rid).strip()
            rel = os.path.join(_CLASS_FOLDER[cls], f"{rid}.wav")
            full = os.path.join(raw_dir, rel)
            if not os.path.isfile(full):
                missing.append(rel)
                continue
            dcol = division_for.get(col)
            rows.append({
                "sentence_id": r["Sentence ID"], "recording_id": rid,
                "rel_path": rel, "path": full,
                "label": CLASS_TO_LABEL[cls], "class": cls,
                "division": r[dcol] if dcol else None,
            })
    return list(meta.columns), rows, missing


def _rows_from_folders(data_dir: str) -> List[Dict[str, Any]]:
    """No Metadata.csv: label from the class folder, sentence from the file name.

    ``nh3_s97.wav`` in ``Non_Hate`` is recording cycle 3 of sentence ``s97``.
    Names that do not follow that pattern use the file stem as the sentence id.
    There is no division information in this mode.
    """
    present = {n.lower(): n for n in os.listdir(data_dir)}
    rows: List[Dict[str, Any]] = []
    for cls, folder in _CLASS_FOLDER.items():
        actual = present.get(folder.lower())
        if actual is None:
            continue
        for name in sorted(os.listdir(os.path.join(data_dir, actual))):
            stem, ext = os.path.splitext(name)
            if ext.lower() != ".wav":
                continue
            m = _FILE_RE.match(stem)
            rows.append({
                "sentence_id": m.group(2).lower() if m else stem, "recording_id": stem,
                "rel_path": os.path.join(actual, name),
                "path": os.path.join(data_dir, actual, name),
                "label": CLASS_TO_LABEL[cls], "class": cls, "division": None,
            })
    return rows


def load_audiohate(root: str, variant: str = "Raw Data") -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Read the metadata and expand it to one row per existing recording.

    ``variant`` picks the audio folder: ``"Raw Data"`` or ``"Processed Data"``.
    Returns ``(df, info)``.  ``df`` has ``sentence_id, recording_id, path`` (absolute),
    ``rel_path``, ``label`` (1 = Hate), ``class`` and ``division``.  ``info`` is a
    diagnostics dict (missing files, duplicates, possible speaker columns).
    """
    meta_path, raw_dir = _find_paths(root, variant)
    if meta_path:
        columns, rows, missing = _rows_from_metadata(meta_path, raw_dir)
    else:
        columns, rows, missing = [], _rows_from_folders(raw_dir), []
    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("No recordings found: Metadata.csv matched no files on disk, or the class folders hold no .wav files.")

    # The key is the file, not the recording id: the same id could legitimately
    # appear in both class folders, and dropping on id alone would delete rows.
    before = len(df)
    df = df.drop_duplicates(subset=["rel_path"]).reset_index(drop=True)
    ids_in_both = set(df.loc[df.label == 1, "recording_id"]) & set(df.loc[df.label == 0, "recording_id"])

    info = {
        "metadata_path": meta_path,
        "variant": variant,
        "raw_dir": raw_dir,
        "metadata_columns": columns,
        "sentences": int(df["sentence_id"].nunique()),
        "recordings": int(len(df)),
        "duplicates_dropped": int(before - len(df)),
        "missing_files": missing,
        "recording_ids_in_both_classes": len(ids_in_both),
        "class_counts": {k: int(v) for k, v in df["class"].value_counts().items()},
        # Speaker columns would allow a speaker-disjoint split; none = unknown.
        "possible_speaker_columns": [
            c for c in columns if any(h in c.lower() for h in _SPEAKER_HINTS)
        ],
    }
    return df, info


def grouped_split(df: pd.DataFrame, seed: int = 42, val_frac: float = 0.15,
                  test_frac: float = 0.15) -> Dict[str, pd.DataFrame]:
    """Train / val / test split with every recording of a sentence kept together."""
    from sklearn.model_selection import GroupShuffleSplit

    groups = df["sentence_id"]
    rest_idx, test_idx = next(
        GroupShuffleSplit(n_splits=1, test_size=test_frac, random_state=seed).split(df, groups=groups)
    )
    rest = df.iloc[rest_idx].reset_index(drop=True)
    test = df.iloc[test_idx].reset_index(drop=True)
    train_idx, val_idx = next(
        GroupShuffleSplit(n_splits=1, test_size=val_frac / (1.0 - test_frac), random_state=seed)
        .split(rest, groups=rest["sentence_id"])
    )
    parts = {
        "train": rest.iloc[train_idx].reset_index(drop=True),
        "val": rest.iloc[val_idx].reset_index(drop=True),
        "test": test,
    }
    seen = [set(p["sentence_id"]) for p in parts.values()]
    if not (seen[0].isdisjoint(seen[1]) and seen[0].isdisjoint(seen[2]) and seen[1].isdisjoint(seen[2])):
        raise AssertionError("sentence leakage between splits")
    return parts

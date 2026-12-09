"""AudioHate-DB loader.

AudioHate-DB (Mendeley Data, DOI 10.17632/hhd57tyy8y.1) holds English speech
with a Bangladeshi accent: 1,515 hate and 1,503 non-hate WAV clips, sorted into
class folders (hate / non_hate) and version folders (raw / processed).

The raw and processed folders contain the *same* utterances, so training on
both would leak test clips into train.  ``discover`` therefore returns a single
version at a time (processed by default).

    python -m data.audiohate --data-dir /path/to/AudioHate
"""

from __future__ import annotations

import argparse
import os
import re
from collections import Counter
from typing import Dict, List

_AUDIO_EXT = (".wav", ".flac", ".mp3", ".ogg", ".m4a")
_NON_HATE_TOKENS = ("non_hate", "non-hate", "nonhate", "non hate")


def _parts(path: str) -> List[str]:
    return [p.lower() for p in os.path.normpath(path).split(os.sep)]


def _label_from_path(rel_path: str) -> int | None:
    """1 = hate, 0 = non-hate, None = cannot tell. Non-hate is checked first
    because "non_hate" also contains the substring "hate"."""
    for part in _parts(rel_path)[:-1]:
        if any(tok in part for tok in _NON_HATE_TOKENS):
            return 0
    for part in _parts(rel_path)[:-1]:
        if "hate" in part:
            return 1
    return None


def _version_from_path(rel_path: str) -> str | None:
    # Real folder names look like "Raw Data" / "Processed Data", so match on
    # substrings rather than exact names.
    for part in _parts(rel_path)[:-1]:
        if "raw" in part:
            return "raw"
        if "process" in part:
            return "processed"
    return None


_NAME_RE = re.compile(r"^([A-Za-z]+\d+)_s(\d+)$")  # e.g. h3_s64 -> speaker/batch "h3", sentence 64


def group_key(item_id: str, label: int, mode: str = "sentence") -> str:
    """Key used to keep related clips on the same side of a train/test split.

    ``clip``     every clip is its own group (plain random split).
    ``sentence`` clips sharing a class and sentence number (h1_s64, h2_s64, ...)
                 stay together, so the same sentence read by different speakers
                 cannot appear in both train and test.  Names that do not match
                 the ``<speaker>_s<number>`` pattern fall back to per-clip groups.
    """
    if mode == "clip":
        return item_id
    stem = os.path.splitext(os.path.basename(item_id))[0]
    m = _NAME_RE.match(stem)
    return f"{label}:s{m.group(2)}" if m else item_id


def discover(data_dir: str, version: str = "processed") -> List[Dict]:
    """Find labelled clips under ``data_dir``.

    Parameters
    ----------
    data_dir : str
        Root of the extracted dataset.
    version : {"processed", "raw", "any"}
        Which recording version to keep.  Clips whose path has no version
        folder are always kept.
    """
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"AudioHate directory not found: {data_dir}")
    items: List[Dict] = []
    skipped = 0
    for dirpath, _dirs, files in os.walk(data_dir):
        for name in sorted(files):
            if not name.lower().endswith(_AUDIO_EXT):
                continue
            full = os.path.join(dirpath, name)
            rel = os.path.relpath(full, data_dir)
            label = _label_from_path(rel)
            if label is None:
                skipped += 1
                continue
            ver = _version_from_path(rel)
            if version != "any" and ver is not None and ver != version:
                continue
            items.append({"id": rel.replace(os.sep, "/"), "path": full, "label": label, "version": ver})
    if skipped:
        print(f"[audiohate] skipped {skipped} audio files with no hate/non_hate folder in their path")
    items.sort(key=lambda it: it["id"])
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description="Check how AudioHate-DB is laid out on disk.")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--version", default="processed", choices=("processed", "raw", "any"))
    args = parser.parse_args()
    everything = discover(args.data_dir, "any")
    by_version = Counter((it["version"], it["label"]) for it in everything)
    print("all clips found, by (version, label):")
    for (ver, lab), n in sorted(by_version.items(), key=str):
        print(f"  version={ver} {'hate' if lab else 'non_hate'}: {n}")
    stems = Counter(os.path.splitext(os.path.basename(it["id"]))[0] for it in everything)
    dup = sum(1 for n in stems.values() if n > 1)
    print(f"file names that appear more than once (likely raw/processed twins): {dup}")

    items = discover(args.data_dir, args.version)
    counts = Counter(it["label"] for it in items)
    print(f"\nselected version={args.version}: clips={len(items)} hate={counts.get(1, 0)} non_hate={counts.get(0, 0)}")
    for it in items[:3]:
        print("  e.g.", it["id"], "->", "hate" if it["label"] else "non_hate")


if __name__ == "__main__":
    main()

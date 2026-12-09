#!/usr/bin/env python3
"""Tell which meme dataset a data folder holds (Facebook Hateful Memes vs HarMeme).

Both ``data.prepare_harmeme`` (HarMeme-COVID) and the Facebook Hateful Memes
download write ``train.jsonl`` / ``dev.jsonl`` / ``test.jsonl`` into the same
default folder, ``data/hateful_memes``.  The folder name therefore says nothing
about what is inside.  This script reads only the jsonl files (no images, no
models, no GPU) and prints the evidence:

    python -m data.dataset_info                          # default folder
    python -m data.dataset_info --data-dir data/my_folder

Fingerprints used (all from the dataset papers / this repo's converter):

* Facebook Hateful Memes: ~8,500 train rows, 500 dev_seen, integer-like ids,
  ~36 % hateful in train.
* HarMeme-COVID via ``data.prepare_harmeme``: ~3,000 train rows, ~175 dev,
  ~354 test, ids prefixed ``train_`` / ``dev_`` / ``test_``.

It reports a best guess plus the numbers behind it; if the numbers match
neither, it says so instead of guessing.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional

SPLITS = ("train", "dev", "test")


def read_split(data_dir: str, split: str) -> Optional[List[Dict[str, Any]]]:
    """Return the rows of ``<data_dir>/<split>.jsonl`` or ``None`` if the file is absent."""
    path = os.path.join(data_dir, f"{split}.jsonl")
    if not os.path.isfile(path):
        return None
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def summarise(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Row count, labelled-positive rate and id style for one split."""
    labelled = [r for r in rows if r.get("label") in (0, 1)]
    ids = [str(r.get("id", "")) for r in rows]
    return {
        "rows": len(rows),
        "positive_rate": (sum(r["label"] for r in labelled) / len(labelled)) if labelled else None,
        "ids_prefixed_with_split": bool(ids) and all(i.split("_", 1)[0] in SPLITS for i in ids),
        "ids_numeric": bool(ids) and all(i.isdigit() for i in ids),
    }


def guess(info: Dict[str, Dict[str, Any]]) -> str:
    """Best-effort dataset name from split summaries; says so when nothing matches."""
    train = info.get("train")
    if not train:
        return "unknown (no train.jsonl found)"
    n = train["rows"]
    if 8000 <= n <= 9000 and train["ids_numeric"]:
        return "Facebook Hateful Memes (8.5k-row train, numeric ids)"
    if 2900 <= n <= 3100 and train["ids_prefixed_with_split"]:
        return "HarMeme-COVID (converted by data.prepare_harmeme)"
    return "neither (row counts / id style match no known layout; check the source of this folder)"


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entry point; returns a process exit code."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data-dir", default=os.path.join("data", "hateful_memes"))
    args = parser.parse_args(argv)

    info: Dict[str, Dict[str, Any]] = {}
    for split in SPLITS:
        rows = read_split(args.data_dir, split)
        if rows is None:
            print(f"{split:5s} : missing")
            continue
        info[split] = summarise(rows)
        s = info[split]
        rate = "n/a" if s["positive_rate"] is None else f"{s['positive_rate']:.1%}"
        print(f"{split:5s} : {s['rows']:5d} rows | positive {rate} | "
              f"split-prefixed ids={s['ids_prefixed_with_split']} | numeric ids={s['ids_numeric']}")
    print(f"\nLooks like: {guess(info)}")
    return 0 if info else 1


if __name__ == "__main__":
    sys.exit(main())

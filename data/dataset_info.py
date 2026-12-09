#!/usr/bin/env python3
"""Check that a data folder holds Facebook Hateful Memes in the layout CHEM expects.

Reads only the jsonl files (no images, no models, no GPU)::

    python -m data.dataset_info                          # data/hateful_memes
    python -m data.dataset_info --data-dir data/my_folder

Facebook Hateful Memes fingerprint: about 8,500 train rows with integer-like
ids and about 36 % hateful in train; ``dev_seen`` has 500 rows.  If the numbers
do not match, the script says so instead of guessing.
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
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def summarise(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Row count, labelled-positive rate and id style for one split."""
    labelled = [r for r in rows if r.get("label") in (0, 1)]
    ids = [str(r.get("id", "")) for r in rows]
    return {
        "rows": len(rows),
        "positive_rate": (sum(r["label"] for r in labelled) / len(labelled)) if labelled else None,
        "ids_numeric": bool(ids) and all(i.isdigit() for i in ids),
    }


def verdict(info: Dict[str, Dict[str, Any]]) -> str:
    """Say whether the folder matches Facebook Hateful Memes, with the reason if not."""
    train = info.get("train")
    if not train:
        return "cannot tell: no train.jsonl found"
    problems = []
    if not 8000 <= train["rows"] <= 9000:
        problems.append(f"train has {train['rows']} rows (expected about 8,500)")
    if not train["ids_numeric"]:
        problems.append("train ids are not plain integers")
    dev = info.get("dev")
    if dev and dev["rows"] != 500:
        problems.append(f"dev has {dev['rows']} rows (dev_seen has 500)")
    if problems:
        return "does NOT look like Facebook Hateful Memes: " + "; ".join(problems)
    return "matches Facebook Hateful Memes"


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entry point; returns 0 only when the folder matches."""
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
        print(f"{split:5s} : {s['rows']:5d} rows | hateful {rate} | numeric ids={s['ids_numeric']}")
    result = verdict(info)
    print(f"\nResult: {result}")
    return 0 if result.startswith("matches") else 1


if __name__ == "__main__":
    sys.exit(main())

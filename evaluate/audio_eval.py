"""Evaluate the CHEM audio encoder on AudioHate-DB (CPU friendly, resumable).

Nothing is trained.  Each clip goes through :class:`encoders.audio_encoder.AudioEncoder`
once (Whisper -> transcript toxicity + acoustics); the per-clip results are
cached to a JSON file, so a stopped run resumes where it left off and every
score variant below is computed from the cache without re-running Whisper.

    python -m evaluate.audio_eval --audio-root D:/data/AudioHate-DB --language en
    python -m evaluate.audio_eval --audio-root D:/data/AudioHate-DB --limit 40   # smoke test
    python -m evaluate.audio_eval --audio-root D:/data/AudioHate-DB --splits val test --whisper-model small

Splits keep every recording of a sentence together (see
``data.preprocess.audiohate``).  Thresholds are tuned on the validation split
only and then applied unchanged to the test split.

Score variants compared (all from the same cached run):

* ``transcript_only``  -- toxicity of the transcript alone
* ``full``             -- the current encoder score (transcript amplified by agitation)
* ``old_blend``        -- the previous formula ``max(t, 0.7 t + 0.3 agitation)``

Outputs: ``evaluate_outputs/audio_eval_report.json`` plus a printed summary.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from data.preprocess.audiohate import grouped_split, load_audiohate
from utils.config import get_coefficient

EncodeFn = Callable[[str], Dict[str, Any]]


# --------------------------------------------------------------------------- #
# Scoring helpers
# --------------------------------------------------------------------------- #
def score_variants(rec: Dict[str, Any], w_transcript: float, w_acoustic: float) -> Dict[str, float]:
    """The three comparable scores for one cached clip result."""
    t = float(rec.get("transcript_harm", 0.0))
    a = float(rec.get("agitation", 0.0))
    return {
        "transcript_only": t,
        "full": float(rec.get("harm_score", t)),
        "old_blend": max(t, w_transcript * t + w_acoustic * a),
    }


def tune_threshold(y: Sequence[int], p: Sequence[float]) -> float:
    """Threshold in [0.01, 0.99] that maximises F1 on ``(y, p)``; ties -> higher."""
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    best_t, best_f1 = 0.5, -1.0
    for t in np.round(np.arange(0.01, 1.0, 0.01), 2):
        pred = p >= t
        tp = int(((pred == 1) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        f1 = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0
        if f1 >= best_f1:
            best_t, best_f1 = float(t), f1
    return best_t


def _metrics(y: Sequence[int], p: Sequence[float], threshold: float) -> Dict[str, Any]:
    from model.hm_fusion import metric_report

    rep = metric_report(list(y), list(p), threshold)
    keep = ("n_samples", "n_harmful", "threshold", "accuracy", "precision", "recall", "f1", "roc_auc")
    return {k: rep[k] for k in keep} | {"confusion_matrix": rep.get("confusion_matrix")}


# --------------------------------------------------------------------------- #
# Cache
# --------------------------------------------------------------------------- #
def _load_cache(path: str) -> Dict[str, Any]:
    if os.path.isfile(path):
        try:
            with open(path, "r", encoding="utf-8") as fh:
                return json.load(fh)
        except (OSError, ValueError):
            print(f"[audio_eval] cache {path} unreadable; starting fresh.")
    return {}


def _save_cache(path: str, cache: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(cache, fh)
    os.replace(tmp, path)


def _record(out: Dict[str, Any]) -> Dict[str, Any]:
    feats = out.get("acoustic_features", {}) or {}
    return {
        "transcript": out.get("transcript", ""),
        "language": out.get("language", "unknown"),
        "transcript_harm": float(out.get("transcript_harm_score", 0.0)),
        "legacy": "transcript_harm_score" not in out,
        "harm_score": float(out.get("harm_score", 0.0)),
        "agitation": float(feats.get("agitation", 0.0)),
        "duration": float(feats.get("duration", 0.0)),
        "n_segments": len(out.get("segments", []) or []),
        "n_warnings": len(out.get("warnings", []) or []),
    }


# --------------------------------------------------------------------------- #
# Core
# --------------------------------------------------------------------------- #
def run_eval(
    splits: Dict[str, Any],
    which: Sequence[str],
    encode_fn: EncodeFn,
    cache_path: str,
    cache_key_prefix: str,
    limit: Optional[int] = None,
    save_every: int = 20,
) -> Dict[str, Any]:
    """Encode every clip of the chosen splits (cached) and build the report."""
    w_t = get_coefficient("audio_transcript_weight")
    w_a = get_coefficient("audio_acoustic_weight")
    cache = _load_cache(cache_path)

    scored: Dict[str, List[Dict[str, Any]]] = {}
    done = 0
    t0 = time.time()
    for name in which:
        frame = splits[name]
        if limit:
            # Deterministic, class-balanced subset for smoke tests.
            per_class = max(1, limit // 2)
            frame = pd.concat(
                [g.sample(min(len(g), per_class), random_state=0) for _, g in frame.groupby("label")]
            ).reset_index(drop=True)
        rows = []
        for i, r in frame.iterrows():
            key = f"{cache_key_prefix}|{r['rel_path']}"
            if key not in cache:
                try:
                    cache[key] = _record(encode_fn(r["path"]))
                except Exception as exc:  # keep going; count it
                    cache[key] = {"error": f"{type(exc).__name__}: {exc}"}
                done += 1
                if done % save_every == 0:
                    _save_cache(cache_path, cache)
                    rate = (time.time() - t0) / done
                    print(f"[audio_eval] {name}: {i + 1}/{len(frame)}  ({rate:.1f}s/clip)")
            rec = cache[key]
            rows.append({"label": int(r["label"]), "division": r.get("division"),
                         "sentence_id": r["sentence_id"], "rec": rec})
        scored[name] = rows
    _save_cache(cache_path, cache)

    report: Dict[str, Any] = {"cache": cache_path, "variants": {}, "diagnostics": {}}
    ok = {n: [r for r in rows if "error" not in r["rec"]] for n, rows in scored.items()}
    report["diagnostics"] = {
        n: {
            "clips": len(rows),
            "encode_errors": len(rows) - len(ok[n]),
            "empty_transcripts": sum(1 for r in ok[n] if not r["rec"]["transcript"].strip()),
            "non_english_detected": sum(1 for r in ok[n] if r["rec"]["language"] not in ("en", "unknown")),
            "mean_words": float(np.mean([len(r["rec"]["transcript"].split()) for r in ok[n]])) if ok[n] else 0.0,
        }
        for n, rows in scored.items()
    }

    legacy = any(r["rec"].get("legacy") for rows in ok.values() for r in rows)
    if legacy:
        print("[audio_eval] older AudioEncoder (no transcript score): reporting its own score only ('full'); the transcript_only / old_blend rows need the updated encoder.")
    for variant in ("full",) if legacy else ("transcript_only", "full", "old_blend"):
        result: Dict[str, Any] = {}
        y_val = [r["label"] for r in ok.get("val", [])]
        p_val = [score_variants(r["rec"], w_t, w_a)[variant] for r in ok.get("val", [])]
        tuned = tune_threshold(y_val, p_val) if len(set(y_val)) == 2 else None
        result["tuned_on_val_threshold"] = tuned
        for name in which:
            y = [r["label"] for r in ok[name]]
            p = [score_variants(r["rec"], w_t, w_a)[variant] for r in ok[name]]
            if not y:
                continue
            entry = {"fixed_0.5": _metrics(y, p, 0.5)}
            if tuned is not None:
                entry["tuned"] = _metrics(y, p, tuned)
            if name == "test" and ok[name] and any(r["division"] is not None for r in ok[name]):
                by_div: Dict[str, Any] = {}
                thr = tuned if tuned is not None else 0.5
                for d in sorted({str(r["division"]) for r in ok[name]}):
                    sub = [r for r in ok[name] if str(r["division"]) == d]
                    sy = [r["label"] for r in sub]
                    sp = [score_variants(r["rec"], w_t, w_a)[variant] for r in sub]
                    by_div[d] = {"n": len(sub),
                                 "accuracy": float(np.mean((np.asarray(sp) >= thr).astype(int) == np.asarray(sy)))}
                entry["accuracy_by_division"] = by_div
            result[name] = entry
        report["variants"][variant] = result
    return report


def print_report(report: Dict[str, Any]) -> None:
    print("\n=== diagnostics ===")
    for n, d in report["diagnostics"].items():
        print(f"{n:>5}: {d}")
    for variant, res in report["variants"].items():
        print(f"\n=== {variant} (threshold tuned on val: {res.get('tuned_on_val_threshold')}) ===")
        for split in ("val", "test"):
            if split not in res:
                continue
            for mode in ("tuned", "fixed_0.5"):
                m = res[split].get(mode)
                if m:
                    print(f"{split:>5} {mode:>9}  thr={m['threshold']:.2f}  acc={m['accuracy']:.3f}  "
                          f"P={m['precision']:.3f}  R={m['recall']:.3f}  F1={m['f1']:.3f}  "
                          f"AUROC={m['roc_auc']:.3f}  n={m['n_samples']}")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audio-root", required=True, help="Folder that holds Metadata.csv")
    ap.add_argument("--splits", nargs="+", default=["val", "test"], choices=["train", "val", "test"])
    ap.add_argument("--variant", default="Raw Data", choices=["Raw Data", "Processed Data"],
                    help="Which audio folder of the dataset to use")
    ap.add_argument("--whisper-model", default="base")
    ap.add_argument("--language", default="en", help="Force Whisper language ('auto' to detect)")
    ap.add_argument("--limit", type=int, default=None, help="Use ~N clips per split (smoke test)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default="evaluate_outputs")
    args = ap.parse_args(argv)

    df, info = load_audiohate(args.audio_root, args.variant)
    print(f"[audio_eval] {info['recordings']} recordings, {info['sentences']} sentences, "
          f"classes {info['class_counts']}")
    if not info["metadata_path"]:
        print("[audio_eval] no Metadata.csv found: labels come from the Hate / Non_Hate folders and "
              "sentences from the file names (e.g. nh3_s97 = sentence s97); no division breakdown.")
    if info["missing_files"]:
        print(f"[audio_eval] WARNING: {len(info['missing_files'])} files named in Metadata.csv are missing")
    if info["recording_ids_in_both_classes"]:
        print(f"[audio_eval] NOTE: {info['recording_ids_in_both_classes']} recording ids occur in both class folders")
    if info["possible_speaker_columns"]:
        print(f"[audio_eval] speaker-like columns {info['possible_speaker_columns']}: "
              "consider a speaker-disjoint split")
    else:
        print("[audio_eval] no speaker column: the split is by sentence, so a speaker can "
              "appear in train and test (an upper-bound risk for learned models)")

    splits = grouped_split(df, seed=args.seed)
    print({k: len(v) for k, v in splits.items()})

    language = None if args.language == "auto" else args.language
    from encoders.audio_encoder import AudioEncoder

    try:
        enc = AudioEncoder(whisper_model=args.whisper_model, language=language)
    except TypeError:  # older encoder without the language option
        print("[audio_eval] this AudioEncoder has no language option; Whisper will auto-detect.")
        enc = AudioEncoder(whisper_model=args.whisper_model)
    prefix = f"{args.whisper_model}|{language}|{args.variant}"
    cache_path = os.path.join(args.out_dir, f"audio_cache_{args.whisper_model}_{language or 'auto'}_{args.variant.split()[0].lower()}.json")

    report = run_eval(splits, args.splits, enc.encode, cache_path, prefix, limit=args.limit)
    report["dataset"] = {k: v for k, v in info.items() if k != "missing_files"} | {
        "missing_files": len(info["missing_files"]), "split_sizes": {k: len(v) for k, v in splits.items()}}
    report["settings"] = {"whisper_model": args.whisper_model, "language": language, "variant": args.variant, "seed": args.seed,
                          "limit": args.limit}
    print_report(report)
    out = os.path.join(args.out_dir, "audio_eval_report.json")
    os.makedirs(args.out_dir, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, default=str)
    print(f"\n[audio_eval] report -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

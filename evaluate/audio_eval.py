"""Audio evaluation of the CHEM audio path on the AudioHate-DB clips.

Labels come from the file name: ``h<k>_s<n>.wav`` is hate (1) and
``nh<k>_s<n>.wav`` is non-hate (0).  Every clip goes through what the API does
for an audio-only upload:

    AudioEncoder.encode -> ContentCompositionGraphBuilder.build -> PrototypeHarmScorer.score
    verdict = HARMFUL  iff  score >= policy ``final_harm_threshold``

Whisper + toxic-bert run on every clip, so use ``--limit`` for a quick run and
run it on your own machine (not CI).  Results are appended to a JSONL file as
they are produced, so an interrupted run can be continued with ``--resume``.

    python -m evaluate.audio_eval --data "C:\\Users\\dell\\Downloads\\AudioHate-DB\\AudioHate-DB" --limit 60
    python -m evaluate.audio_eval --data <folder> --resume

Writes ``<out>/audio_eval_rows.jsonl`` and ``<out>/audio_eval_report.json``
(both git-ignored via ``evaluate_outputs/``).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

from evaluate.text_eval import summarise

# Same cut-off the scorer uses for "audio is a meaningful modality".
AUDIO_CUTOFF = 0.55

_LABEL_RE = re.compile(r"^(nh|h)(\d+)_s(\d+)\.wav$", re.IGNORECASE)


def parse_clip(filename: str) -> Optional[Tuple[int, str]]:
    """Return ``(label, group)`` for ``h1_s5.wav`` style names, else ``None``.

    ``nh*`` -> 0 (non-hate), ``h*`` -> 1 (hate); ``group`` is the prefix
    (``h1``, ``nh3``, ...), which is the series the clip belongs to.
    """
    m = _LABEL_RE.match(filename)
    if not m:
        return None
    kind, series = m.group(1).lower(), m.group(2)
    return (0 if kind == "nh" else 1), f"{kind}{series}"


def collect_clips(data_dir: str) -> List[Dict[str, Any]]:
    """Find every labelled ``.wav`` under ``data_dir`` (recursive)."""
    clips: List[Dict[str, Any]] = []
    for root, _dirs, files in os.walk(data_dir):
        for name in sorted(files):
            parsed = parse_clip(name)
            if parsed is None:
                continue
            label, group = parsed
            clips.append({
                "path": os.path.join(root, name),
                "file": name,
                "label": label,
                "group": group,
            })
    clips.sort(key=lambda c: c["file"])
    return clips


def sample_clips(clips: List[Dict[str, Any]], limit: int, seed: int) -> List[Dict[str, Any]]:
    """Class- and series-balanced random subset of at most ``limit`` clips."""
    if limit <= 0 or limit >= len(clips):
        return clips
    by_group: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for c in clips:
        by_group[c["group"]].append(c)
    rng = random.Random(seed)
    groups = sorted(by_group)
    for g in groups:
        rng.shuffle(by_group[g])
    picked: List[Dict[str, Any]] = []
    i = 0
    while len(picked) < limit and any(by_group[g] for g in groups):
        g = groups[i % len(groups)]
        if by_group[g]:
            picked.append(by_group[g].pop())
        i += 1
    picked.sort(key=lambda c: c["file"])
    return picked


def _load_done(rows_path: str) -> Dict[str, Dict[str, Any]]:
    """Rows already written by an earlier run, keyed by file name."""
    done: Dict[str, Dict[str, Any]] = {}
    if not os.path.exists(rows_path):
        return done
    with open(rows_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue  # a half-written last line from an interrupted run
            done[row["file"]] = row
    return done


def run(
    clips: List[Dict[str, Any]],
    rows_path: str,
    whisper_model: str,
    resume: bool,
) -> List[Dict[str, Any]]:
    """Score every clip; returns one row per clip (reused rows included)."""
    from encoders.audio_encoder import AudioEncoder
    from encoders.text_encoder import TextEncoder
    from graph.graph_builder import ContentCompositionGraphBuilder
    from model.prototype_scorer import PrototypeHarmScorer
    from utils.config import get_coefficient

    done = _load_done(rows_path) if resume else {}
    if not resume and os.path.exists(rows_path):
        os.remove(rows_path)

    text_encoder = TextEncoder()
    audio_encoder = AudioEncoder(text_encoder=text_encoder, whisper_model=whisper_model)
    builder, scorer = ContentCompositionGraphBuilder(), PrototypeHarmScorer()
    threshold = float(get_coefficient("final_harm_threshold"))

    rows: List[Dict[str, Any]] = []
    os.makedirs(os.path.dirname(rows_path) or ".", exist_ok=True)
    with open(rows_path, "a", encoding="utf-8") as out:
        for i, clip in enumerate(clips):
            if clip["file"] in done:
                rows.append(done[clip["file"]])
                continue
            try:
                res = audio_encoder.encode(clip["path"])
                audio_score = float(res.get("harm_score", 0.0))
                out_score = scorer.score(
                    builder.build(res.get("elements", [])),
                    modality_scores={"audio": audio_score},
                )
                score = float(out_score.get("harm_score", 0.0))
                feats = res.get("acoustic_features", {}) or {}
                row = {
                    "file": clip["file"], "label": clip["label"], "group": clip["group"],
                    "transcript": res.get("transcript", ""),
                    "language": res.get("language", ""),
                    "audio_score": round(audio_score, 4),
                    "agitation": round(float(feats.get("agitation", 0.0)), 4),
                    "score": round(score, 4),
                    "pred_pipeline": score >= threshold,
                    "pred_audio_encoder": audio_score >= AUDIO_CUTOFF,
                    "pred_agitation": bool(feats.get("agitated", False)),
                    "warnings": res.get("warnings", []),
                    "error": None,
                }
            except Exception as exc:  # one bad clip must not kill a long run
                row = {
                    "file": clip["file"], "label": clip["label"], "group": clip["group"],
                    "transcript": "", "language": "", "audio_score": 0.0, "agitation": 0.0,
                    "score": 0.0, "pred_pipeline": False, "pred_audio_encoder": False,
                    "pred_agitation": False, "warnings": [],
                    "error": f"{type(exc).__name__}: {exc}",
                }
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            rows.append(row)
            if (i + 1) % 10 == 0:
                print(f"  scored {i + 1}/{len(clips)}", flush=True)
    return rows


def best_threshold(rows: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    """Pipeline-score threshold (0.05 steps) with the best F1, for reference."""
    best = {"threshold": 0.0, "f1": -1.0}
    for step in range(1, 20):
        t = step / 20
        shadow = [{"label": r["label"], "p": r["score"] >= t} for r in rows]
        f1 = summarise(shadow, "p")["f1"]
        if f1 > best["f1"]:
            best = {"threshold": t, "f1": f1}
    return best


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description="CHEM audio evaluation on AudioHate-DB.")
    ap.add_argument("--data", required=True, help="Folder containing the h*_s*.wav / nh*_s*.wav clips.")
    ap.add_argument("--out", default="evaluate_outputs")
    ap.add_argument("--limit", type=int, default=0, help="Balanced random subset size (0 = all clips).")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--whisper-model", default="base")
    ap.add_argument("--resume", action="store_true", help="Reuse rows already in audio_eval_rows.jsonl.")
    args = ap.parse_args(argv)

    clips = collect_clips(args.data)
    if not clips:
        raise SystemExit(f"No h*_s*.wav / nh*_s*.wav files found under {args.data!r}.")
    print(f"Found {len(clips)} labelled clips "
          f"({sum(c['label'] for c in clips)} hate, {sum(1 - c['label'] for c in clips)} non-hate).")
    clips = sample_clips(clips, args.limit, args.seed)
    print(f"Evaluating {len(clips)} clips.")

    rows_path = os.path.join(args.out, "audio_eval_rows.jsonl")
    rows = run(clips, rows_path, args.whisper_model, args.resume)

    ok = [r for r in rows if not r["error"]]
    report: Dict[str, Any] = {
        "clips": len(rows),
        "errors": len(rows) - len(ok),
        "full_pipeline (what the app does)": summarise(ok, "pred_pipeline"),
        "audio_encoder_only (>=0.55)": summarise(ok, "pred_audio_encoder"),
        "acoustic_agitation_only": summarise(ok, "pred_agitation"),
        "best_pipeline_threshold": best_threshold(ok),
    }
    by_group: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in ok:
        by_group[r["group"]].append(r)
    report["by_group_full_pipeline"] = {
        g: {"n": len(v), "correct": sum(1 for r in v if r["pred_pipeline"] == bool(r["label"]))}
        for g, v in sorted(by_group.items())
    }
    report["empty_transcripts"] = sum(1 for r in ok if not r["transcript"])
    report["misses"] = [r for r in ok if r["label"] == 1 and not r["pred_pipeline"]]
    report["false_alarms"] = [r for r in ok if r["label"] == 0 and r["pred_pipeline"]]

    path = os.path.join(args.out, "audio_eval_report.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"summary": report, "rows": rows}, fh, indent=1, ensure_ascii=False)

    print("\n=== AUDIO EVAL ===")
    for name in ("full_pipeline (what the app does)", "audio_encoder_only (>=0.55)", "acoustic_agitation_only"):
        m = report[name]
        print(f"{name:36s} acc {m['accuracy']:.2f}  prec {m['precision']:.2f}  rec {m['recall']:.2f}  "
              f"F1 {m['f1']:.2f}   (TP {m['tp']} FN {m['fn']} FP {m['fp']} TN {m['tn']})")
    bt = report["best_pipeline_threshold"]
    print(f"Best pipeline threshold: {bt['threshold']:.2f} (F1 {bt['f1']:.2f})")
    print(f"Clips with no transcript: {report['empty_transcripts']}   errors: {report['errors']}")
    print("\nCorrect per series (full pipeline):")
    for g, v in report["by_group_full_pipeline"].items():
        print(f"  {g:6s} {v['correct']}/{v['n']}")
    print(f"\nMISSED hate ({len(report['misses'])}) - first 15:")
    for r in report["misses"][:15]:
        print(f"  {r['file']:14s} score {r['score']:.2f}  {r['transcript'][:90]!r}")
    print(f"\nFALSE ALARMS ({len(report['false_alarms'])}) - first 15:")
    for r in report["false_alarms"][:15]:
        print(f"  {r['file']:14s} score {r['score']:.2f}  {r['transcript'][:90]!r}")
    print(f"\nFull rows: {path}")


if __name__ == "__main__":
    main()

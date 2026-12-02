"""Text-only evaluation of the CHEM text path on a fixed labelled sentence set.

Runs every sentence of ``tests/data/text_cases.json`` through exactly what the
API does for a caption typed with no image:

    TextEncoder.encode -> ContentCompositionGraphBuilder.build -> PrototypeHarmScorer.score
    verdict = HARMFUL  iff  score >= policy ``final_harm_threshold``

Needs the real encoders (toxic-bert + RoBERTa download on first run), so run it
on your own machine, not in CI:

    python -m evaluate.text_eval
    python -m evaluate.text_eval --cases tests/data/text_cases.json --out evaluate_outputs

Writes ``<out>/text_eval_report.json`` (git-ignored) and prints a summary with
every miss and false alarm, so a fix to the phrase patterns, the exculpatory
list or the fusion weights can be measured as a before/after number.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from typing import Any, Dict, List, Sequence

PATTERN_CUTOFF = 0.55  # same cut-off the scorer uses for "explicit text evidence"


def _div(a: float, b: float) -> float:
    """Safe division (0.0 when the denominator is 0)."""
    return a / b if b else 0.0


def summarise(rows: Sequence[Dict[str, Any]], key: str) -> Dict[str, Any]:
    """Confusion counts + precision/recall/F1/accuracy for predictions in ``key``."""
    tp = sum(1 for r in rows if r["label"] == 1 and r[key])
    fn = sum(1 for r in rows if r["label"] == 1 and not r[key])
    fp = sum(1 for r in rows if r["label"] == 0 and r[key])
    tn = sum(1 for r in rows if r["label"] == 0 and not r[key])
    prec, rec = _div(tp, tp + fp), _div(tp, tp + fn)
    return {
        "n": len(rows), "tp": tp, "fn": fn, "fp": fp, "tn": tn,
        "precision": round(prec, 4), "recall": round(rec, 4),
        "f1": round(_div(2 * prec * rec, prec + rec), 4),
        "accuracy": round(_div(tp + tn, len(rows)), 4),
    }


def run(cases_path: str) -> List[Dict[str, Any]]:
    """Score every case through the API's text path; returns one row per case."""
    from encoders.text_encoder import TextEncoder
    from graph.graph_builder import ContentCompositionGraphBuilder
    from model.prototype_scorer import PrototypeHarmScorer
    from utils.config import get_coefficient

    cases = json.load(open(cases_path, encoding="utf-8"))
    encoder, builder, scorer = TextEncoder(), ContentCompositionGraphBuilder(), PrototypeHarmScorer()
    threshold = float(get_coefficient("final_harm_threshold"))

    rows: List[Dict[str, Any]] = []
    for i, case in enumerate(cases):
        text = case["text"]
        res = encoder.encode(text)
        elements = []
        for j, el in enumerate(res.get("elements", [])):
            el = dict(el)
            if el.get("label") == "text":
                el["text"] = text
            el.setdefault("modality", "text")
            el["id"] = f"text_{j}"
            elements.append(el)
        toxic = float(res.get("harm_score", 0.0))
        labels = {k: round(float(v), 3) for k, v in encoder._toxic_scores(text).items()}
        out = scorer.score(builder.build(elements), modality_scores={"text": toxic})
        score = float(out.get("harm_score", 0.0))
        rows.append({
            "text": text, "label": int(case["label"]), "group": case.get("group", ""),
            "labels": labels, "toxic_bert": round(toxic, 3), "pattern": round(float(out.get("text_pattern_score", 0.0)), 3),
            "score": round(score, 3), "pred_pipeline": score >= threshold,
            "pred_pattern": float(out.get("text_pattern_score", 0.0)) >= PATTERN_CUTOFF,
            "pred_toxic": toxic >= 0.75,
        })
        if (i + 1) % 20 == 0:
            print(f"  scored {i + 1}/{len(cases)}")
    return rows


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description="CHEM text-only evaluation.")
    ap.add_argument("--cases", default=os.path.join("tests", "data", "text_cases.json"))
    ap.add_argument("--out", default="evaluate_outputs")
    args = ap.parse_args(argv)

    rows = run(args.cases)
    report = {
        "full_pipeline (what the app does)": summarise(rows, "pred_pipeline"),
        "phrase_patterns_only": summarise(rows, "pred_pattern"),
        "toxic_bert_only (>=0.75)": summarise(rows, "pred_toxic"),
    }
    by_group: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_group[r["group"]].append(r)
    report["by_group_full_pipeline"] = {
        g: {"n": len(v), "correct": sum(1 for r in v if r["pred_pipeline"] == bool(r["label"]))}
        for g, v in sorted(by_group.items())
    }
    report["misses"] = [r for r in rows if r["label"] == 1 and not r["pred_pipeline"]]
    report["false_alarms"] = [r for r in rows if r["label"] == 0 and r["pred_pipeline"]]

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "text_eval_report.json")
    json.dump({"summary": report, "rows": rows}, open(path, "w"), indent=1, ensure_ascii=False)

    print("\n=== TEXT EVAL ===")
    for name in ("full_pipeline (what the app does)", "phrase_patterns_only", "toxic_bert_only (>=0.75)"):
        m = report[name]
        print(f"{name:36s} acc {m['accuracy']:.2f}  prec {m['precision']:.2f}  rec {m['recall']:.2f}  "
              f"F1 {m['f1']:.2f}   (TP {m['tp']} FN {m['fn']} FP {m['fp']} TN {m['tn']})")
    print("\nCorrect per group (full pipeline):")
    for g, v in report["by_group_full_pipeline"].items():
        print(f"  {g:26s} {v['correct']}/{v['n']}")
    label_names = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
    print("\nMean toxic-bert label scores per group (does a specific label separate rude from harmful?):")
    print(f"  {'group':26s}" + "".join(f"{n[:9]:>10s}" for n in label_names))
    for g, v in sorted(by_group.items()):
        means = [sum(r["labels"].get(n, 0.0) for r in v) / len(v) for n in label_names]
        print(f"  {g:26s}" + "".join(f"{m:10.2f}" for m in means))
    print(f"\nMISSED harmful ({len(report['misses'])}):")
    for r in report["misses"]:
        print(f"  score {r['score']:.2f} (toxic {r['toxic_bert']:.2f}, pattern {r['pattern']:.2f})  {r['text']}")
    print(f"\nFALSE ALARMS ({len(report['false_alarms'])}):")
    for r in report["false_alarms"]:
        print(f"  score {r['score']:.2f} (toxic {r['toxic_bert']:.2f}, pattern {r['pattern']:.2f})  {r['text']}")
    print(f"\nFull rows: {path}")


if __name__ == "__main__":
    main()

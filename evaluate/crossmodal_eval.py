"""Cross-modal evaluation: caption + image pairs through the CLIP pattern scorer.

Needs CLIP (downloads on first run), so run it on your own machine:

    python -m evaluate.crossmodal_eval

Put the photos named in ``tests/data/crossmodal_cases.json`` into
``tests/data/xm_images/``.  Cases with a missing image are skipped.  Prints every
case with its text/image side scores, then a threshold sweep so
``xm_fire_threshold`` / ``xm_min_side_score`` in policy_config.json can be set
from data rather than guessed.  Writes ``evaluate_outputs/crossmodal_eval_report.json``.
"""

from __future__ import annotations

import argparse
import glob
import json
import os

_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".avif")


def _find_image(folder, name):
    for ext in _EXTS:
        hits = glob.glob(os.path.join(folder, name + ext))
        if hits:
            return hits[0]
    return None


def _prf(rows, fired_key):
    tp = sum(1 for r in rows if r["label"] and r[fired_key])
    fp = sum(1 for r in rows if not r["label"] and r[fired_key])
    fn = sum(1 for r in rows if r["label"] and not r[fired_key])
    p = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * rc / (p + rc) if p + rc else 0.0
    return tp, fn, fp, round(p, 2), round(rc, 2), round(f1, 2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="tests/data/crossmodal_cases.json")
    ap.add_argument("--images", default="tests/data/xm_images")
    ap.add_argument("--out", default="evaluate_outputs")
    args = ap.parse_args()

    from PIL import Image

    from encoders.image_encoder import ImageEncoder
    from model.crossmodal import CrossModalScorer

    try:  # AVIF support for photos like knife.avif
        import pillow_avif  # noqa: F401
    except Exception:
        pass

    spec = json.load(open(args.cases, encoding="utf-8"))
    enc = ImageEncoder()
    scorer = CrossModalScorer(enc.encode_texts)

    rows, skipped = [], set()
    for case in spec["cases"]:
        path = _find_image(args.images, case["image"])
        if not path:
            skipped.add(case["image"])
            continue
        feats = enc.clip_features(Image.open(path).convert("RGB"), caption=case["caption"])
        res = scorer.score(feats["text_embedding"], feats["image_embedding"])
        best = max(res["matches"], key=lambda m: m["score"])
        rows.append({**case, "pattern": best["id"], "text_score": best["text_score"],
                     "image_score": best["image_score"], "score": best["score"],
                     "fired": res["fired"]})

    if skipped:
        print("Missing images (cases skipped):", ", ".join(sorted(skipped)))
    if not rows:
        print("No cases ran. Add photos to", args.images)
        return

    print("\nlabel fired  text  image  score  pattern                caption | image")
    for r in rows:
        mark = "" if bool(r["label"]) == r["fired"] else "   <-- WRONG"
        print(f"  {r['label']}    {int(r['fired'])}    {r['text_score']:.2f}  {r['image_score']:.2f}  "
              f"{r['score']:.2f}  {r['pattern']:<21} {r['caption']} | {r['image']}{mark}")

    tp, fn, fp, p, rc, f1 = _prf(rows, "fired")
    print(f"\nAt the configured thresholds: TP{tp} FN{fn} FP{fp}  precision {p}  recall {rc}  F1 {f1}")

    print("\nSweep (fire threshold, side minimum) -> F1")
    side_min = scorer.min_side
    for fire in (0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5):
        for sm in (0.1, side_min, 0.3):
            for r in rows:
                r["_f"] = r["score"] >= fire and r["text_score"] >= sm and r["image_score"] >= sm
            print(f"  fire {fire:.2f} side {sm:.2f} -> {_prf(rows, '_f')}")
    for r in rows:
        r.pop("_f", None)

    os.makedirs(args.out, exist_ok=True)
    out = os.path.join(args.out, "crossmodal_eval_report.json")
    json.dump({"rows": rows}, open(out, "w"), indent=1)
    print("\nreport:", out)


if __name__ == "__main__":
    main()

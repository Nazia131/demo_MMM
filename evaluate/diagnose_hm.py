"""Diagnose why text / image / fused accuracy is low, from cached features only.

No encoders and no GPU are needed: it reads the ``.npz`` written by
``python -m model.hm_fusion extract`` and runs 5-fold, caption/image-grouped
cross-validation on the TRAIN split (the dev split is never touched).

It answers, with numbers from your own data:

1. What accuracy does "always predict SAFE" get?  (Any model must beat it.)
2. Does toxic-bert carry any signal on these memes?
3. Which feature block is informative on its own (RoBERTa, toxic-bert, CLIP
   image, CLIP concepts, CLIP caption)?
4. Does adding more dimensions help or just overfit (fusion vs PCA-reduced)?
5. How much accuracy is lost to the decision threshold (0.5 vs the
   balanced-accuracy threshold the trainer uses vs the accuracy-optimal one)?
6. Does averaging a text model and an image model (late fusion) beat one
   big concatenated model?

Run::

    python -m evaluate.diagnose_hm --data-dir data/hateful_memes
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from model.hm_features import FEATURE_SETS, default_cache_path, load_features
from model.hm_fusion import group_ids

#: Named block combinations to evaluate (single blocks first, then the project's sets).
SETS: Dict[str, Sequence[str]] = {
    "tox (toxic-bert only)": ("tox",),
    "txt_emb (RoBERTa only)": ("txt_emb",),
    "clip_txt (CLIP caption)": ("clip_txt",),
    "A text = RoBERTa+tox": FEATURE_SETS["text"],
    "img_emb (CLIP image)": ("img_emb",),
    "concept (CLIP policy concepts)": ("concept",),
    "B image = CLIP+concept": FEATURE_SETS["image"],
    "C concat = RoBERTa+CLIP": FEATURE_SETS["concat"],
    "fusion (all blocks)": FEATURE_SETS["fusion"],
}


def _matrix(blocks: Dict[str, np.ndarray], names: Sequence[str]) -> np.ndarray:
    return np.concatenate([np.asarray(blocks[n], dtype=np.float32) for n in names], axis=1)


def _acc(y: np.ndarray, p: np.ndarray, t: float) -> float:
    return float(((p >= t).astype(int) == y).mean())


def _best_threshold(y: np.ndarray, p: np.ndarray, kind: str) -> float:
    """``accuracy`` or ``balanced`` optimum over a 0.05..0.95 grid (ties -> nearest 0.5)."""
    best_t, best_v = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 91):
        pred = (p >= t).astype(int)
        if kind == "accuracy":
            v = float((pred == y).mean())
        else:
            tpr = float(((pred == 1) & (y == 1)).sum()) / max(1, int((y == 1).sum()))
            tnr = float(((pred == 0) & (y == 0)).sum()) / max(1, int((y == 0).sum()))
            v = 0.5 * (tpr + tnr)
        if v > best_v + 1e-12 or (abs(v - best_v) <= 1e-12 and abs(t - 0.5) < abs(best_t - 0.5)):
            best_t, best_v = float(t), v
    return best_t


def _oof(X: np.ndarray, y: np.ndarray, folds: list, C: float, pca: Optional[int], seed: int) -> np.ndarray:
    """Out-of-fold harmful-class probabilities from a scaled (+PCA) logistic regression."""
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    steps: List[Any] = [StandardScaler()]
    if pca and pca < min(X.shape[1], len(y) // 2):
        steps.append(PCA(n_components=pca, random_state=seed))
    steps.append(LogisticRegression(C=C, class_weight="balanced", max_iter=3000, random_state=seed))
    return cross_val_predict(make_pipeline(*steps), X, y, cv=folds, method="predict_proba")[:, 1]


def _row(name: str, dims: int, y: np.ndarray, p: np.ndarray) -> Dict[str, Any]:
    from sklearn.metrics import roc_auc_score

    t_bal, t_acc = _best_threshold(y, p, "balanced"), _best_threshold(y, p, "accuracy")
    return {
        "name": name,
        "dims": int(dims),
        "auc": float(roc_auc_score(y, p)),
        "acc@0.5": _acc(y, p, 0.5),
        "acc@balanced_thr": _acc(y, p, t_bal),
        "acc@best_thr": _acc(y, p, t_acc),
        "best_thr": t_acc,
        "pred_harmful@0.5": float((p >= 0.5).mean()),
    }


def run(feats: Dict[str, Any], n_folds: int = 5, C: float = 0.03, seed: int = 42,
        pca_dims: Sequence[int] = (32, 128), verbose: bool = True) -> Dict[str, Any]:
    """Run every diagnostic on a loaded feature cache and return the results."""
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold

    y = np.asarray(feats["labels"]).astype(int)
    groups = group_ids(feats["texts"], feats["img_md5"])
    folds = list(StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed).split(
        np.zeros(len(y)), y, groups))

    out: Dict[str, Any] = {"n": int(len(y)), "harmful_rate": float(y.mean())}
    out["majority_acc"] = float(max(y.mean(), 1 - y.mean()))

    # --- toxic-bert signal on its own ---------------------------------------
    tox_max = np.asarray(feats["agg"])[:, 4]  # agg column 4 = tox_max (see hm_features.derive_blocks)
    out["tox"] = {
        "mean_harmful": float(tox_max[y == 1].mean()), "mean_safe": float(tox_max[y == 0].mean()),
        "auc": float(roc_auc_score(y, tox_max)),
        "harmful_memes_with_tox_below_0.1": float((tox_max[y == 1] < 0.1).mean()),
    }

    rows, oofs = [], {}
    for name, blocks in SETS.items():
        X = _matrix(feats, blocks)
        p = _oof(X, y, folds, C, None, seed)
        oofs[name] = p
        rows.append(_row(name, X.shape[1], y, p))
    Xf = _matrix(feats, FEATURE_SETS["fusion"])
    for k in pca_dims:
        p = _oof(Xf, y, folds, C, k, seed)
        rows.append(_row(f"fusion + PCA{k}", min(k, Xf.shape[1]), y, p))
        oofs[f"fusion + PCA{k}"] = p

    # --- late fusion: average the text and image models' logits --------------
    def _logit(p: np.ndarray) -> np.ndarray:
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))

    z = 0.5 * (_logit(oofs["A text = RoBERTa+tox"]) + _logit(oofs["B image = CLIP+concept"]))
    rows.append(_row("late fusion (mean of A and B logits)", 0, y, 1 / (1 + np.exp(-z))))

    out["rows"] = rows
    out["rows_per_feature_fusion"] = float(len(y) * (n_folds - 1) / n_folds / Xf.shape[1])
    if verbose:
        _print(out)
    return out


def _print(out: Dict[str, Any]) -> None:
    print(f"\nTRAIN cross-validation: {out['n']} memes, {out['harmful_rate']:.1%} harmful")
    print(f"Always-SAFE baseline accuracy: {out['majority_acc']:.1%}  <- every model must beat this\n")
    t = out["tox"]
    print(f"toxic-bert max score: harmful mean {t['mean_harmful']:.3f} vs safe mean {t['mean_safe']:.3f}, "
          f"AUC {t['auc']:.3f}; {t['harmful_memes_with_tox_below_0.1']:.0%} of harmful memes score < 0.1\n")
    head = f"{'feature set':38s} {'dims':>5s} {'AUC':>6s} {'acc@.5':>7s} {'acc@bal':>8s} {'acc@best':>9s} {'thr':>5s} {'%pred+':>7s}"
    print(head)
    print("-" * len(head))
    for r in out["rows"]:
        print(f"{r['name']:38s} {r['dims']:5d} {r['auc']:6.3f} {r['acc@0.5']:7.3f} {r['acc@balanced_thr']:8.3f} "
              f"{r['acc@best_thr']:9.3f} {r['best_thr']:5.2f} {r['pred_harmful@0.5']:7.1%}")
    print(f"\nfusion has {out['rows_per_feature_fusion']:.2f} training rows per feature "
          "(well under 1 means it can memorise).")
    print("acc@bal = accuracy at the balanced-accuracy threshold the trainer uses; acc@best = accuracy-optimal "
          "threshold (slightly optimistic, picked on the same out-of-fold predictions).")


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Diagnose low text/image/fusion accuracy from cached features.")
    p.add_argument("--data-dir", default=os.path.join("data", "hateful_memes"))
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--C", type=float, default=0.03, help="Logistic-regression inverse regularisation.")
    p.add_argument("--limit", type=int, default=None, help="Use the cache built with --limit N.")
    p.add_argument("--json-out", default=None)
    args = p.parse_args(argv)

    path = default_cache_path(args.data_dir, "train", args.limit)
    if not os.path.isfile(path):
        raise SystemExit(f"{path} not found. Run: python -m model.hm_fusion extract --data-dir {args.data_dir} --splits train")
    out = run(load_features(path), n_folds=args.folds, C=args.C)
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2)


if __name__ == "__main__":
    main()

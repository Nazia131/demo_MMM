"""Train the CHEM audio classifier on AudioHate-DB.

Whisper, toxic-bert and librosa are used as frozen feature extractors (via
:class:`encoders.audio_encoder.AudioEncoder`); a small scikit-learn classifier
is fitted on top of the per-clip features.  Nothing here fine-tunes Whisper.

Stages (each resumable)
-----------------------
1. extract  -- run AudioEncoder on every clip, append one JSON line per clip to
               a cache file.  Re-running skips clips already cached.
2. train    -- stratified 70/15/15 split, ablations (transcript-only,
               acoustic-only, both), threshold picked on validation F1,
               test metrics + a suggested ``acoustic_agitation_sigma_ratio``.

Quick pass, then the whole dataset::

    python -m model.train_audio --data-dir /path/to/AudioHate --limit 200
    python -m model.train_audio --data-dir /path/to/AudioHate
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

_OUT_DIR = os.path.normpath(os.path.join(os.path.dirname(__file__), "checkpoints"))

ACOUSTIC = [
    "rms_energy", "spectral_centroid", "pitch_mean", "pitch_std", "pitch_cov",
    "zero_crossing_rate", "tempo", "duration",
]
TRANSCRIPT = ["transcript_harm", "has_speech", "n_words"]
FEATURE_SETS = {
    "transcript_only": TRANSCRIPT,
    "acoustic_only": ACOUSTIC,
    "all": TRANSCRIPT + ACOUSTIC,
}
# Sets that learn from the transcript *words* (TF-IDF) instead of only the
# zero-shot toxic-bert score; the listed columns are extra numeric inputs.
TEXT_SETS = {
    "tfidf_only": [],
    "tfidf_plus_all": ["transcript_harm"] + ACOUSTIC,
}


class TextAcousticModel:
    """TF-IDF on the transcript (+ optional scaled numeric features) -> logistic regression."""

    def __init__(self, numeric_cols: Sequence[str] = (), C: float = 1.0):
        self.numeric_cols = list(numeric_cols)
        self.C = C

    def _design(self, rows, fit: bool):
        from scipy.sparse import csr_matrix, hstack

        texts = [r["transcript"] for r in rows]
        parts = [self.vec.fit_transform(texts) if fit else self.vec.transform(texts)]
        if self.numeric_cols:
            num = _matrix(rows, self.numeric_cols)
            parts.append(csr_matrix(self.scaler.fit_transform(num) if fit else self.scaler.transform(num)))
        return hstack(parts).tocsr()

    def fit(self, rows, y):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler

        self.vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        self.scaler = StandardScaler()
        self.clf = LogisticRegression(max_iter=2000, class_weight="balanced", C=self.C)
        self.clf.fit(self._design(rows, True), y)
        return self

    def predict_proba(self, rows):
        return self.clf.predict_proba(self._design(rows, False))


# --------------------------------------------------------------------------- #
# Stage 1: feature extraction (cached, resumable)
# --------------------------------------------------------------------------- #
def _row(item: Dict[str, Any], res: Dict[str, Any]) -> Dict[str, Any]:
    feats = res.get("acoustic_features") or {}
    transcript = res.get("transcript") or ""
    row = {
        "id": item["id"],
        "label": int(item["label"]),
        "transcript": transcript,
        "transcript_harm": float(res.get("transcript_harm", 0.0)),
        "has_speech": float(bool(transcript.strip())),
        "n_words": float(len(transcript.split())),
        "warnings": list(res.get("warnings") or []),
    }
    for name in ACOUSTIC:
        row[name] = float(feats.get(name, 0.0) or 0.0)
    return row


def _read_cache(path: str) -> Dict[str, Dict[str, Any]]:
    rows: Dict[str, Dict[str, Any]] = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    r = json.loads(line)
                    rows[r["id"]] = r
    return rows


def pick_subset(items: List[Dict], limit: Optional[int], seed: int) -> List[Dict]:
    """Class-balanced random subset of ``limit`` clips (all clips if None)."""
    if not limit or limit >= len(items):
        return items
    rng = np.random.default_rng(seed)
    out: List[Dict] = []
    for label in (0, 1):
        group = [it for it in items if it["label"] == label]
        idx = rng.permutation(len(group))[: limit // 2]
        out.extend(group[i] for i in sorted(idx))
    return out


def extract_features(items: Sequence[Dict], encoder: Any, cache_path: str) -> List[Dict[str, Any]]:
    os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
    cache = _read_cache(cache_path)
    todo = [it for it in items if it["id"] not in cache]
    print(f"[train_audio] {len(items)} clips selected, {len(items) - len(todo)} cached, {len(todo)} to extract")
    t0 = time.time()
    with open(cache_path, "a", encoding="utf-8") as fh:
        for n, item in enumerate(todo, 1):
            try:
                res = encoder.encode(item["path"])
            except Exception as exc:  # one bad file must not kill a long run
                print(f"[train_audio] SKIP {item['id']}: {type(exc).__name__}: {exc}")
                continue
            row = _row(item, res)
            cache[row["id"]] = row
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            if n % 25 == 0 or n == len(todo):
                rate = (time.time() - t0) / n
                print(f"[train_audio] {n}/{len(todo)}  {rate:.1f}s/clip  eta {rate * (len(todo) - n) / 60:.1f} min")
    return [cache[it["id"]] for it in items if it["id"] in cache]


# --------------------------------------------------------------------------- #
# Stage 2: training + evaluation
# --------------------------------------------------------------------------- #
def _matrix(rows: Sequence[Dict[str, Any]], cols: Sequence[str]) -> np.ndarray:
    return np.nan_to_num(np.array([[r[c] for c in cols] for r in rows], dtype=float))


def _metrics(y: np.ndarray, p: np.ndarray, thr: float) -> Dict[str, float]:
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score

    pred = (p >= thr).astype(int)
    pr, rc, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    auc = float(roc_auc_score(y, p)) if len(set(y.tolist())) > 1 else float("nan")
    return {"accuracy": float(accuracy_score(y, pred)), "precision": float(pr),
            "recall": float(rc), "f1": float(f1), "auc": auc, "threshold": float(thr)}


def _best_threshold(y: np.ndarray, p: np.ndarray) -> float:
    from sklearn.metrics import f1_score

    grid = np.linspace(0.05, 0.95, 91)
    scores = [f1_score(y, (p >= t).astype(int), zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])


def _candidates(seed: int) -> Dict[str, Any]:
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return {
        "logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
        "gboost": GradientBoostingClassifier(random_state=seed),
    }


def split_indices(y: np.ndarray, seed: int, groups: Optional[Sequence[str]] = None) -> Dict[str, np.ndarray]:
    """Stratified 70/15/15 split; with ``groups``, whole groups stay together."""
    from sklearn.model_selection import train_test_split

    if groups is not None:
        rng = np.random.default_rng(seed)
        out: Dict[str, List[int]] = {"train": [], "val": [], "test": []}
        for lab in (0, 1):
            gs = sorted({g for g, yy in zip(groups, y, strict=True) if yy == lab})
            rng.shuffle(gs)
            n_tr, n_va = int(round(0.70 * len(gs))), int(round(0.15 * len(gs)))
            parts = {"train": gs[:n_tr], "val": gs[n_tr:n_tr + n_va], "test": gs[n_tr + n_va:]}
            for name, members in parts.items():
                keep = set(members)
                out[name] += [i for i, (g, yy) in enumerate(zip(groups, y, strict=True)) if yy == lab and g in keep]
        if not all(out.values()):
            raise SystemExit("Grouped split left an empty train/val/test set; use --group-by clip or more data.")
        return {k: np.array(sorted(v)) for k, v in out.items()}

    idx = np.arange(len(y))
    tr, rest = train_test_split(idx, test_size=0.30, stratify=y, random_state=seed)
    va, te = train_test_split(rest, test_size=0.50, stratify=y[rest], random_state=seed)
    return {"train": tr, "val": va, "test": te}


def suggest_sigma_ratio(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Pitch-CoV cut-off that best separates hate from non-hate (Youden's J)."""
    from sklearn.metrics import roc_curve

    y = np.array([r["label"] for r in rows])
    cov = np.array([r["pitch_cov"] for r in rows], dtype=float)
    out: Dict[str, Any] = {
        "pitch_cov_quantiles": {
            cls: {q: float(np.quantile(cov[y == lab], q)) for q in (0.1, 0.5, 0.9)}
            for cls, lab in (("non_hate", 0), ("hate", 1))
            if (y == lab).any()
        }
    }
    if len(set(y.tolist())) > 1 and cov.max() > 0:
        fpr, tpr, thr = roc_curve(y, cov)
        j = tpr - fpr
        out["suggested_acoustic_agitation_sigma_ratio"] = float(thr[int(np.argmax(j))])
        out["pitch_cov_alone_auc"] = float(np.trapezoid(tpr, fpr))
    return out


def train(rows: List[Dict[str, Any]], out_dir: str, seed: int = 42, group_by: str = "clip") -> Dict[str, Any]:
    import joblib

    from data.audiohate import group_key

    y = np.array([r["label"] for r in rows])
    if len(rows) < 20 or len(set(y.tolist())) < 2:
        raise SystemExit(f"Need >= 20 clips from both classes to train (have {len(rows)}).")
    groups = None if group_by == "clip" else [group_key(r["id"], r["label"], group_by) for r in rows]
    if groups is not None:
        print(f"[train_audio] grouped split by {group_by}: {len(set(groups))} groups for {len(rows)} clips")
    splits = split_indices(y, seed, groups)
    report: Dict[str, Any] = {
        "group_by": group_by,
        "n_clips": len(rows),
        "n_train": int(len(splits["train"])), "n_val": int(len(splits["val"])), "n_test": int(len(splits["test"])),
        "no_speech_clips": int(sum(1 for r in rows if not r["has_speech"])),
        "feature_sets": {},
    }
    if len(splits["test"]) < 200:
        print(f"[train_audio] WARNING: only {len(splits['test'])} test clips, so each clip moves accuracy by "
              f"{100 / len(splits['test']):.1f} points. Treat these numbers as noisy until you run the full set.")
    best = None
    all_sets = [(n, c, False) for n, c in FEATURE_SETS.items()] + [(n, c, True) for n, c in TEXT_SETS.items()]
    for set_name, cols, is_text in all_sets:
        if is_text:
            X = np.empty(len(rows), dtype=object)
            for i, r in enumerate(rows):
                X[i] = r
            candidates = {"tfidf_logreg": TextAcousticModel(cols)}
        else:
            X = _matrix(rows, cols)
            candidates = _candidates(seed)
        fitted = {}
        for model_name, model in candidates.items():
            model.fit(X[splits["train"]], y[splits["train"]])
            pv = model.predict_proba(X[splits["val"]])[:, 1]
            fitted[model_name] = (model, _metrics(y[splits["val"]], pv, 0.5)["auc"], pv)
        name = max(fitted, key=lambda k: fitted[k][1])
        model, val_auc, pv = fitted[name]
        thr = _best_threshold(y[splits["val"]], pv)
        pt = model.predict_proba(X[splits["test"]])[:, 1]
        res = {"model": name, "val_auc": val_auc, "test": _metrics(y[splits["test"]], pt, thr)}
        report["feature_sets"][set_name] = res
        print(f"[train_audio] {set_name:16s} {name:7s} test acc={res['test']['accuracy']:.3f} "
              f"f1={res['test']['f1']:.3f} auc={res['test']['auc']:.3f} thr={thr:.2f}")
        if best is None or val_auc > best[3]:
            best = (model, cols, thr, val_auc, set_name)
    report["acoustic_calibration"] = suggest_sigma_ratio(rows)

    os.makedirs(out_dir, exist_ok=True)
    model, cols, thr, _auc, best_set = best
    report["saved_feature_set"] = best_set
    print(f"[train_audio] saving the feature set with the best validation AUC: {best_set}")
    joblib.dump({"model": model, "columns": cols, "threshold": thr, "feature_set": best_set},
                os.path.join(out_dir, "audio_clf.joblib"))
    with open(os.path.join(out_dir, "audio_report.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(f"[train_audio] saved {os.path.join(out_dir, 'audio_clf.joblib')} and audio_report.json")
    sr = report["acoustic_calibration"].get("suggested_acoustic_agitation_sigma_ratio")
    if sr is not None:
        print(f"[train_audio] suggested acoustic_agitation_sigma_ratio = {sr:.4f} (currently 1.0 in policy_config.json)")
    return report


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main() -> None:
    from data.audiohate import discover

    p = argparse.ArgumentParser(description="Train the CHEM audio classifier on AudioHate-DB.")
    p.add_argument("--data-dir", required=True, help="Root folder of the extracted AudioHate-DB.")
    p.add_argument("--version", default="processed", choices=("processed", "raw", "any"))
    p.add_argument("--limit", type=int, default=None, help="Class-balanced subset size for a quick pass.")
    p.add_argument("--whisper-model", default="base", help="tiny / base / small ...")
    p.add_argument("--cache", default=None, help="Feature cache (jsonl). Default depends on whisper model.")
    p.add_argument("--out-dir", default=_OUT_DIR)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--group-by", default="sentence", choices=("sentence", "clip"),
                   help="sentence: keep clips of the same sentence in one split (no leakage). clip: plain random split.")
    p.add_argument("--train-only", action="store_true", help="Skip extraction, use the cache as is.")
    p.add_argument("--extract-only", action="store_true", help="Only fill the cache.")
    p.add_argument("--inspect", type=int, default=0, metavar="N",
                   help="Print N cached transcripts per class (with toxic-bert score) and exit.")
    args = p.parse_args()

    if args.inspect:
        path = args.cache or os.path.join(args.out_dir, f"audio_features_{args.whisper_model}.jsonl")
        cached = list(_read_cache(path).values())
        for lab, name in ((1, "HATE"), (0, "NON_HATE")):
            group = [r for r in cached if r["label"] == lab]
            hs = [r["transcript_harm"] for r in group]
            print(f"\n=== {name}: {len(group)} clips, mean toxic-bert score "
                  f"{np.mean(hs) if hs else 0:.3f}, empty transcripts {sum(not r['has_speech'] for r in group)}")
            for r in group[: args.inspect]:
                print(f"  [{r['transcript_harm']:.2f}] {r['transcript'][:160]!r}")
        return

    cache_path = args.cache or os.path.join(args.out_dir, f"audio_features_{args.whisper_model}.jsonl")
    items = pick_subset(discover(args.data_dir, args.version), args.limit, args.seed)
    if not items:
        raise SystemExit("No labelled clips found. Run: python -m data.audiohate --data-dir <path>")

    if args.train_only:
        rows = list(_read_cache(cache_path).values())
        if args.limit:
            keep = {it["id"] for it in items}
            rows = [r for r in rows if r["id"] in keep]
    else:
        from encoders.audio_encoder import AudioEncoder

        rows = extract_features(items, AudioEncoder(whisper_model=args.whisper_model), cache_path)
    if args.extract_only:
        return
    train(rows, args.out_dir, args.seed, args.group_by)


if __name__ == "__main__":
    main()

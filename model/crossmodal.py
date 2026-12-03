"""Cross-modal harm scoring in CLIP's shared text-image space.

A pattern from ``policy/pattern_library.json`` says what the *text* does and what
the *image* shows.  Both sides are matched by meaning (CLIP similarity against
concept prompts, relative to safe anchors), so no sentence or object is
hard-coded.  A pattern fires only when BOTH sides match: the relation score is
the geometric mean of the two side scores, which is what lets a harmless caption
plus a dangerous image (or the reverse) compose into harm.

All thresholds are ``xm_*`` coefficients in ``policy/policy_config.json``.
"""

from __future__ import annotations

import json
import os
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from utils.config import get_coefficient, get_policy_clause

_LIB_PATH = os.path.normpath(
    os.path.join(os.path.dirname(__file__), "..", "policy", "pattern_library.json")
)


def load_pattern_library(path: Optional[str] = None) -> Dict[str, Any]:
    """Read the cross-modal pattern library (JSON)."""
    with open(path or _LIB_PATH, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max()
    e = np.exp(z)
    return e / e.sum()


class CrossModalScorer:
    """Score (caption, image) pairs against the pattern library.

    ``encode_text`` maps a list of strings to an ``[n, d]`` array of L2-normalised
    embeddings in the SAME space as the image embeddings (CLIP).
    """

    def __init__(
        self,
        encode_text: Callable[[Sequence[str]], np.ndarray],
        library: Optional[Dict[str, Any]] = None,
        config_path: Optional[str] = None,
    ) -> None:
        self.library = library or load_pattern_library()
        self.patterns: List[Dict[str, Any]] = self.library.get("patterns", [])
        self._config_path = config_path
        self.logit_scale = float(get_coefficient("xm_logit_scale", config_path))
        self.min_side = float(get_coefficient("xm_min_side_score", config_path))
        self.fire = float(get_coefficient("xm_fire_threshold", config_path))

        # Unique prompt tables per side; patterns point at row indices so a
        # prompt shared by several patterns is embedded and normalised once.
        self._t_prompts, self._t_idx = self._index("text_prompts", "safe_text_anchors")
        self._i_prompts, self._i_idx = self._index("image_prompts", "safe_image_anchors")
        self._t_emb = np.asarray(encode_text(self._t_prompts), dtype=np.float32)
        self._i_emb = np.asarray(encode_text(self._i_prompts), dtype=np.float32)

    def _index(self, key: str, anchor_key: str):
        prompts: List[str] = []
        pos: Dict[str, int] = {}

        def add(p: str) -> int:
            if p not in pos:
                pos[p] = len(prompts)
                prompts.append(p)
            return pos[p]

        per_pattern = {pat["id"]: [add(p) for p in pat.get(key, [])] for pat in self.patterns}
        for anchor in self.library.get(anchor_key, []):
            add(anchor)
        return prompts, per_pattern

    def _side_scores(self, emb: np.ndarray, table: np.ndarray, idx: Dict[str, List[int]]):
        probs = _softmax(self.logit_scale * (table @ emb))
        return {pid: float(probs[rows].sum()) for pid, rows in idx.items()}, probs

    def features(self, text_emb: np.ndarray, image_emb: np.ndarray) -> np.ndarray:
        """Batch features for the learned fusion head: ``[N, 3 * n_patterns]``.

        For every pattern: (text side, image side, relation) -- the same numbers
        :meth:`score` reports, vectorised, so the classifier can learn how much
        each cross-modal pattern matters instead of using a fixed threshold.
        """
        T = np.atleast_2d(np.asarray(text_emb, dtype=np.float32))
        I = np.atleast_2d(np.asarray(image_emb, dtype=np.float32))
        T = T / np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
        I = I / np.maximum(np.linalg.norm(I, axis=1, keepdims=True), 1e-9)

        def soft(x):
            z = self.logit_scale * x
            z = z - z.max(axis=1, keepdims=True)
            e = np.exp(z)
            return e / e.sum(axis=1, keepdims=True)

        pt, pi = soft(T @ self._t_emb.T), soft(I @ self._i_emb.T)
        cols = []
        for pat in self.patterns:
            ts = pt[:, self._t_idx[pat["id"]]].sum(axis=1)
            is_ = pi[:, self._i_idx[pat["id"]]].sum(axis=1)
            cols += [ts, is_, np.sqrt(ts * is_)]
        return np.stack(cols, axis=1).astype(np.float32)

    def score(self, text_emb: Sequence[float], image_emb: Sequence[float]) -> Dict[str, Any]:
        """Return all pattern matches; ``score`` is the best relation score."""
        t = np.asarray(text_emb, dtype=np.float32)
        i = np.asarray(image_emb, dtype=np.float32)
        t = t / (np.linalg.norm(t) or 1.0)
        i = i / (np.linalg.norm(i) or 1.0)
        t_scores, _ = self._side_scores(t, self._t_emb, self._t_idx)
        i_scores, _ = self._side_scores(i, self._i_emb, self._i_idx)

        results = []
        for pat in self.patterns:
            ts, is_ = t_scores[pat["id"]], i_scores[pat["id"]]
            rel = float(np.sqrt(ts * is_))
            clause = None
            try:
                clause = get_policy_clause(pat["category"], self._config_path)
            except Exception:
                clause = None
            results.append({
                "id": pat["id"],
                "category": pat["category"],
                "relation": pat.get("relation", "related_to"),
                "description": pat.get("description", ""),
                "text_score": round(ts, 4),
                "image_score": round(is_, 4),
                "score": round(rel, 4),
                "fired": bool(ts >= self.min_side and is_ >= self.min_side and rel >= self.fire),
                "policy_clause": clause,
            })
        results.sort(key=lambda r: r["score"], reverse=True)
        fired = [r for r in results if r["fired"]]
        top = fired[0] if fired else (results[0] if results else None)
        return {
            "score": fired[0]["score"] if fired else 0.0,
            "fired": bool(fired),
            "top": top,
            "matches": results,
        }


def clip_text_encoder(model_name: Optional[str] = None, device: str = "cpu") -> Callable[[Sequence[str]], np.ndarray]:
    """Load only CLIP's text tower (no image encoder) for training/eval-time use.

    ``model_name`` must match the CLIP model that produced the cached features
    (``meta['clip_model']``), otherwise prompt and feature spaces differ.
    """
    import clip
    import torch

    name = model_name or os.environ.get("CHEM_CLIP_MODEL", "ViT-B/32")
    model, _ = clip.load(name, device=device)
    model.eval()

    def encode(texts: Sequence[str]) -> np.ndarray:
        tokens = clip.tokenize(list(texts), truncate=True).to(device)
        with torch.no_grad():
            f = model.encode_text(tokens)
            f = f / f.norm(dim=-1, keepdim=True)
        return f.float().cpu().numpy()

    return encode

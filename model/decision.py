"""Threshold-aware combination of the learned signals (fusion head, GAT).

Each learned model has its own probability scale and decision threshold.  Each
probability is first mapped to a common scale where **0.5 is that model's own
threshold**, so averaging them is meaningful and the verdict is ``score >= 0.5``.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

DECISION_POINT = 0.5


def normalise(prob: float, threshold: float) -> float:
    """Piecewise-linear map: ``threshold -> 0.5``, 0 -> 0, 1 -> 1."""
    p = min(max(float(prob), 0.0), 1.0)
    t = min(max(float(threshold), 1e-6), 1.0 - 1e-6)
    if p < t:
        return 0.5 * p / t
    return 0.5 + 0.5 * (p - t) / (1.0 - t)


def combine(
    signals: Dict[str, Tuple[float, float]],
    gat_weight: float,
) -> Optional[float]:
    """Weighted mean of normalised signals; ``None`` when there are none.

    ``signals`` maps name -> (probability, threshold).  ``gat_weight`` is the
    GAT's share when both ``fusion`` and ``gat`` are present; a lone signal gets
    full weight.
    """
    parts = {k: normalise(p, t) for k, (p, t) in signals.items() if k in ("fusion", "gat")}
    if not parts:
        return None
    if len(parts) == 1:
        return next(iter(parts.values()))
    w = min(max(float(gat_weight), 0.0), 1.0)
    return w * parts["gat"] + (1.0 - w) * parts["fusion"]

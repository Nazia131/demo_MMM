"""Inference wrapper for the trained CHEM GAT (used by the API).

Loads ``model/checkpoints/best_gat.pt`` + ``best_gat.threshold.json`` written by
``python -m model.train``.  The GAT was trained on graphs of the text and image
elements of memes only, so :meth:`applies_to` refuses graphs that contain audio,
video or action nodes: its output would be out-of-distribution there.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

from model.gat_model import CHEMGraphAttentionNetwork

_CKPT_DIR = os.path.normpath(os.path.join(os.path.dirname(__file__), "checkpoints"))
DEFAULT_CHECKPOINT = os.path.join(_CKPT_DIR, "best_gat.pt")
_TRAINED_MODALITIES = {"text", "image"}


class TypedGAT(nn.Module):
    """Binds one graph's ``edge_type`` to the GAT so explainers (which call
    ``model(x, edge_index, batch)``) still see the relation types."""

    def __init__(self, model: CHEMGraphAttentionNetwork, edge_type: torch.Tensor) -> None:
        super().__init__()
        self.model = model
        self.edge_type = edge_type

    def forward(self, x, edge_index, batch=None, *args, **kwargs):
        return self.model(x, edge_index, batch, self.edge_type)


class GATScorer:
    """Harmful-class probability + per-edge attention for one composition graph."""

    def __init__(self, checkpoint_path: Optional[str] = None, device: str = "cpu") -> None:
        path = checkpoint_path or os.environ.get("CHEM_GAT_CHECKPOINT", DEFAULT_CHECKPOINT)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"GAT checkpoint not found: {path}")
        ckpt = torch.load(path, map_location=device)
        self.model = CHEMGraphAttentionNetwork().to(device)
        # A checkpoint from before edge-type support has no lin_edge weights.
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        self.device = device
        self.path = path
        self.val_auc = ckpt.get("val_auc")
        self.threshold = self._load_threshold(path)

    @staticmethod
    def _load_threshold(ckpt_path: str) -> float:
        thr_path = os.path.splitext(ckpt_path)[0] + ".threshold.json"
        if os.path.isfile(thr_path):
            with open(thr_path, encoding="utf-8") as fh:
                return float(json.load(fh)["threshold"])
        return 0.5

    @staticmethod
    def applies_to(graph: Dict[str, Any]) -> bool:
        """True for graphs with text AND image nodes and nothing else (the trained domain)."""
        mods = {n.get("modality") for n in graph.get("nodes", [])}
        return mods == _TRAINED_MODALITIES

    def typed_model(self, graph: Dict[str, Any]) -> TypedGAT:
        return TypedGAT(self.model, graph["data"].edge_type.to(self.device))

    @torch.no_grad()
    def predict(self, graph: Dict[str, Any]) -> Dict[str, Any]:
        data = graph["data"]
        x = data.x.float().to(self.device)
        ei = data.edge_index.to(self.device)
        et = data.edge_type.to(self.device)
        out = self.model.get_attention_weights(x, ei, None, et)
        prob = float(out["log_probs"][0, 1].exp())

        # Layer-1 attention averaged over heads, matched back to the real edges
        # (GATConv appends self-loops, which we drop).
        e1, alpha = out["layer1"]["edge_index"], out["layer1"]["alpha"].mean(dim=1)
        weights = {(int(s), int(d)): float(a) for s, d, a in zip(e1[0], e1[1], alpha) if s != d}
        edges: List[Dict[str, Any]] = [
            {"source": int(s), "target": int(d), "attention": round(weights.get((int(s), int(d)), 0.0), 4)}
            for s, d in zip(ei[0], ei[1])
        ]
        return {"prob": prob, "threshold": self.threshold, "edge_attention": edges}

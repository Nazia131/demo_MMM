"""GAT: edge-type awareness, checkpoint scorer, decision combination."""
import json

import pytest
import torch

from model.decision import DECISION_POINT, combine, normalise
from model.gat_model import GAT_NUM_EDGE_TYPES, CHEMGraphAttentionNetwork


def _graph():
    x = torch.randn(3, 768)
    ei = torch.tensor([[0, 1, 0], [1, 2, 2]])
    return x, ei, torch.tensor([0, 1, 4])


def test_edge_types_change_the_output():
    torch.manual_seed(0)
    m = CHEMGraphAttentionNetwork().eval()
    x, ei, et = _graph()
    with torch.no_grad():
        a = m(x, ei, None, et)
        b = m(x, ei, None, torch.zeros_like(et))
        c = m(x, ei)  # type-blind legacy call
    assert not torch.allclose(a, b), "edge types must influence the prediction"
    assert c.shape == a.shape == (1, 2)


def test_edge_type_width_matches_config():
    from graph.edge_types import EDGE_TYPES

    assert len(EDGE_TYPES) == GAT_NUM_EDGE_TYPES


def test_gat_trains_to_use_edge_type():
    """Two graphs identical except for one edge's TYPE: the model can separate them."""
    torch.manual_seed(1)
    m = CHEMGraphAttentionNetwork(dropout=0.0)
    x = torch.randn(3, 768)
    ei = torch.tensor([[0, 1], [1, 2]])
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    data = [(torch.tensor([0, 0]), 0), (torch.tensor([0, 4]), 1)]
    for _ in range(200):
        m.train()
        for et, y in data:
            opt.zero_grad()
            loss = torch.nn.functional.nll_loss(m(x, ei, None, et), torch.tensor([y]))
            loss.backward()
            opt.step()
    m.eval()
    with torch.no_grad():
        p0 = m(x, ei, None, data[0][0])[0, 1].exp().item()
        p1 = m(x, ei, None, data[1][0])[0, 1].exp().item()
    assert p1 > 0.8 and p0 < 0.2


def test_scorer_loads_checkpoint_and_reports_attention(tmp_path):
    from graph.graph_builder import ContentCompositionGraphBuilder
    from model.gat_scorer import GATScorer

    model = CHEMGraphAttentionNetwork()
    path = tmp_path / "g.pt"
    torch.save({"state_dict": model.state_dict(), "val_auc": 0.8}, path)
    (tmp_path / "g.threshold.json").write_text(json.dumps({"threshold": 0.37}))

    def el(i, typ, harmful):
        return {"id": f"{typ}_{i}", "type": typ, "modality": typ, "label": typ,
                "embedding": [0.1] * 768, "harmful_signal": harmful}

    g = ContentCompositionGraphBuilder().build([el(0, "text", True), el(1, "image", True)])
    sc = GATScorer(str(path))
    assert sc.threshold == pytest.approx(0.37) and sc.applies_to(g)
    pred = sc.predict(g)
    assert 0.0 <= pred["prob"] <= 1.0 and len(pred["edge_attention"]) == len(g["edges"])
    assert sc.typed_model(g)(g["data"].x, g["data"].edge_index).shape == (1, 2)

    audio = {"nodes": [{"modality": "text"}, {"modality": "audio"}]}
    assert not sc.applies_to(audio) and not sc.applies_to({"nodes": [{"modality": "text"}]})


def test_normalise_puts_each_models_threshold_at_one_half():
    assert normalise(0.26, 0.26) == pytest.approx(DECISION_POINT)
    assert normalise(0.0, 0.3) == 0 and normalise(1.0, 0.3) == pytest.approx(1.0)
    assert normalise(0.2, 0.4) < 0.5 < normalise(0.5, 0.4)


def test_combine_weights_and_single_signal():
    assert combine({}, 0.5) is None
    assert combine({"fusion": (0.9, 0.4)}, 0.5) == pytest.approx(normalise(0.9, 0.4))
    both = combine({"fusion": (0.9, 0.4), "gat": (0.1, 0.4)}, 0.5)
    assert both == pytest.approx(0.5 * normalise(0.9, 0.4) + 0.5 * normalise(0.1, 0.4))
    assert combine({"fusion": (0.9, 0.4), "gat": (0.1, 0.4)}, 1.0) == pytest.approx(normalise(0.1, 0.4))

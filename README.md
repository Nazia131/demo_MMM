# CHEM — Compositional Harm Emergence Modeling

**A Policy-Aware Multimodal AI Content-Moderation System with Explainable Decision Intelligence.**

CHEM detects harm that *emerges from the composition* of otherwise-innocuous
elements across text, image, audio and video. Instead of scoring each modality
in isolation, CHEM decomposes content into typed **elements**, wires them into a
**Content Composition Graph (CCG)**, and classifies the graph with a **Graph
Attention Network (GAT)**. Decisions are grounded in a **Harm Pattern Library**
mined from data and mapped to real platform policy clauses (Meta Community
Standards, YouTube Community Guidelines, EU DSA), and every decision is
**explained** with SHAP attributions and a GNNExplainer minimal subgraph.

> **Scope & intent.** CHEM is a defensive content-moderation research system for
> a final-year engineering project. It is designed to *detect and explain*
> harmful content, not to produce it.

---

## Key properties

- **Nothing is hardcoded.** Every harm category, visual concept, policy clause
  and numeric coefficient lives in [`policy/policy_config.json`](policy/policy_config.json).
  Python modules read from it via `utils/config.py`.
- **Compositional.** Harm is modelled as a *pattern of relationships* between
  elements, not a single toxic token or pixel.
- **Cross-modal fusion is dynamic.** Modality weights normalise over whichever
  modalities are actually present; a cross-modal bonus is added only when
  harmful signals co-occur across ≥2 modalities (with per-modality minimums).
- **Explainable by construction.** SHAP + GNNExplainer + matched library pattern
  → a human-readable rationale citing the exact policy clause.

---

## Architecture

```
             ┌─────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐
  text ────▶ │ TextEncoder │  │ ImageEncoder │  │ AudioEncoder │  │ VideoEncoder │
  image ───▶ │  RoBERTa +  │  │  CLIP ViT-   │  │  Whisper +   │  │  VideoMAE +  │
  audio ───▶ │  toxic-bert │  │  B/32 (0-shot│  │  librosa +   │  │  CLIP frames │
  video ───▶ │             │  │  vs concepts)│  │  toxic-bert  │  │              │
             └──────┬──────┘  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘
                    └──────── typed "elements" (768-d embeddings) ───────┘
                                          │
                              ┌───────────▼────────────┐
                              │  ContentCompositionGraph│  co-occurrence / semantic /
                              │  Builder  → PyG Data     │  temporal / target-pointing /
                              └───────────┬────────────┘  harmful-pattern edges
                                          │
                    ┌─────────────────────▼──────────────────────┐
                    │  GAT (2× GATConv) + global mean pool + head │
                    └───────────────┬─────────────┬──────────────┘
                                    │             │
                    ┌───────────────▼──┐   ┌──────▼───────────────┐
                    │  Harm Pattern     │   │  Explainability      │
                    │  Library (graph   │   │  SHAP + GNNExplainer │
                    │  similarity match)│   │  → policy rationale  │
                    └───────────────────┘   └──────────────────────┘
                                    │
                              ┌─────▼──────┐
                              │ FastAPI    │  POST /analyze  ·  GET /health
                              └────────────┘
```

---

## Repository layout

```
demo_MMM/
├── api/app.py                # FastAPI service (POST /analyze, GET /health)
├── data/
│   ├── download_datasets.py  # Facebook Hateful Memes / UCF-Crime instructions
│   ├── download_hm.py        # community Hugging Face mirror of Facebook Hateful Memes
│   ├── prepare_harmeme.py    # MemeLens HarMeme-COVID -> CHEM jsonl layout
│   ├── dataset_info.py       # tells you which dataset a data folder holds
│   ├── create_synthetic_demo.py
│   └── preprocess/{hateful_memes.py, ucf_crime.py}   # loaders
├── encoders/                 # per-modality decomposition into typed elements
│   ├── text_encoder.py       # RoBERTa + unitary/toxic-bert
│   ├── image_encoder.py      # CLIP ViT-B/32 zero-shot vs config concepts
│   ├── ocr_encoder.py        # EasyOCR: text embedded in images
│   ├── audio_encoder.py      # Whisper transcript + librosa acoustics
│   └── video_encoder.py      # VideoMAE actions + CLIP frames
├── graph/                    # Content Composition Graph (builder, edge types, plots)
├── harm_pattern_library/     # mine -> tag -> build library.json
├── model/
│   ├── gat_model.py          # CHEMGraphAttentionNetwork
│   ├── train.py              # GAT training, early stopping, W&B
│   ├── harm_scorer.py        # inference + graph similarity + dynamic fusion
│   ├── prototype_scorer.py   # deterministic fallback scorer
│   ├── hm_features.py        # feature extraction for the learned fusion head
│   └── hm_fusion.py          # learned fusion classifiers + frozen bundles
├── explainability/           # SHAP, GNNExplainer, rationale generator
├── evaluate/                 # metrics, ablations, zero-shot, text/prototype/fusion evals
├── policy/policy_config.json # SINGLE SOURCE OF TRUTH
├── static/index.html         # demo front end
├── tests/                    # pytest suite (pure-Python parts)
├── docs/                     # notes that are not part of the how-to (see docs/README)
├── utils/                    # config, embeddings, text context
├── requirements.txt
└── README.md
```

---

## 1. Setup

```bash
# Python 3.10+ recommended. Use a fresh virtual environment.
python3 -m venv .venv && source .venv/bin/activate

pip3 install --upgrade pip
pip3 install -r requirements.txt

# torch-geometric wheels must match your installed torch/CUDA build.
# If the pip line in requirements.txt fails, install it explicitly, e.g.:
#   pip install torch-geometric
# See https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html
```

Model weights (RoBERTa, toxic-bert, CLIP, Whisper, VideoMAE) download
automatically from Hugging Face / OpenAI on first use and are cached locally.
A GPU is strongly recommended for training; inference runs on CPU.

Always run commands **from the project root** so absolute imports resolve:

```bash
cd demo_MMM
export PYTHONPATH="$PWD:$PYTHONPATH"   # or run modules with `python -m`
```

---

## 2. Datasets

CHEM's meme pipeline reads `train.jsonl` / `dev.jsonl` / `test.jsonl` plus an
`img/` folder (`{id, img, text, label}`, label 0/1). **Two different datasets can
fill that layout, and the default folder name `data/hateful_memes` is used for
both**, so the folder name does not tell you which one you have. Run this first:

```bash
python3 -m data.dataset_info --data-dir data/hateful_memes
```

| | Facebook Hateful Memes | HarMeme (COVID-19 memes) |
|---|---|---|
| Task | hateful / not hateful | harmful / not (3 harm levels collapsed to binary) |
| Size | about 8,500 train, 500 dev_seen | about 3,000 train, about 175 dev, 354 test |
| How to get it | `python3 -m data.download_datasets --dataset hateful_memes` (licence-gated; prints instructions) or `python3 data/download_hm.py` (unofficial Hugging Face mirror, check its licence) | MemeLens, then `data.prepare_harmeme` (below) |
| Loader | `data/preprocess/hateful_memes.py` | same loader, after conversion |

Use a separate `--data-dir` per dataset (for example `data/fb_hateful_memes` and
`data/harmeme`) so cached features and models never mix. Every training and
evaluation command takes `--data-dir`. **Always state the dataset next to any
number you report.**

### HarMeme via MemeLens

Download only the `Harmful_Covid_en__HarMeme` folder of
[QCRI/MemeLens](https://huggingface.co/datasets/QCRI/MemeLens) (CC-BY-NC-4.0),
then convert it:

```bash
pip install huggingface_hub pyarrow pandas
python3 -c "from huggingface_hub import snapshot_download as d; d('QCRI/MemeLens', repo_type='dataset', allow_patterns=['Harmful_Covid_en__HarMeme/*'], local_dir='memelens_harmeme')"
python3 -m data.prepare_harmeme --src memelens_harmeme/Harmful_Covid_en__HarMeme --out-dir data/harmeme --positive any
```

`--positive any` makes `partially-harmful` and `very-harmful` positive (about
35 % positive); `--positive very` keeps only `very-harmful`. Delete
`<data-dir>/.cache/` after re-running the conversion, because cached features
were built from the old labels. HarMeme scores are not comparable with Facebook
Hateful Memes scores.

### UCF-Crime (video anomaly evaluation)

UCF-Crime is hosted on Kaggle and must be downloaded manually:

1. Create a free Kaggle account and accept the dataset terms.
2. Search **"UCF Crime Dataset"** on <https://www.kaggle.com/datasets>.
3. Download and extract into `data/ucf_crime/` with per-category subfolders
   (e.g. `Abuse/`, `Assault/`, … and `Normal_Videos/`).

```bash
python3 -m data.download_datasets --dataset ucf_crime   # prints the instructions
```

---

## 3. Build the Harm Pattern Library

Mines frequent harmful subgraphs from the training set and tags each with a
policy clause:

```bash
python3 -m harm_pattern_library.library_builder \
    --data-dir data/hateful_memes \
    --min-support 0.05 \
    --out harm_pattern_library/library.json
```

---

## 4. Train the GAT

```bash
python3 -m model.train \
    --data-dir data/hateful_memes \
    --epochs 200 \
    --batch-size 32 \
    --wandb-project chem-final
```

- 70/15/15 train/val/test split, Adam (`lr=5e-3`, `weight_decay=5e-4`),
  early stopping (patience 20) on validation **F1**.
- Best checkpoint saved to `model/checkpoints/best_gat.pt`.
- Metrics logged to Weights & Biases (set `WANDB_MODE=offline` to run without an
  account). Final test accuracy / precision / recall / F1 / AUC are printed.

---

## 5. Run the API

```bash
# Optional: point at your trained artifacts (defaults shown).
export CHEM_MODEL_PATH=model/checkpoints/best_gat.pt
export CHEM_LIBRARY_PATH=harm_pattern_library/library.json

uvicorn api.app:app --host 0.0.0.0 --port 8000
```

Health check:

```bash
curl http://localhost:8000/health
```

Analyse content (any subset of modalities):

```bash
curl -X POST http://localhost:8000/analyze \
  -F 'text=they should not be allowed here' \
  -F 'image=@examples/meme.png'
```

Response (abridged):

```json
{
  "harm_score": 0.71,
  "verdict": "HARMFUL",
  "policy_clause": {"clause_id": "MCS-3.2", "title": "Hate Speech", "source": "Meta Community Standards"},
  "triggered_category": "MCS-3.2",
  "triggered_elements": [...],
  "nodes": [...],
  "edges": [...],
  "explanation": "This content was flagged under Hate Speech. The following elements combined to form a harmful pattern: ...",
  "cross_modal_flag": true,
  "shap_scores": [...],
  "modality_scores": {"text": 0.62, "image": 0.44}
}
```

---

## 6. Evaluation

```bash
# GAT metrics on a held-out slice of TRAIN graphs (official dev is no longer pooled in)
python3 -m evaluate.metrics --checkpoint model/checkpoints/best_gat.pt --data-dir data/hateful_memes

# Zero-shot (leave-one-category-out). Needs a dataset with NATIVE category labels;
# on Hateful Memes (binary labels only) it now stops with an explanation instead of
# scoring model-derived categories. See section 6b for the valid binary evaluation.
python3 -m evaluate.zero_shot_eval --held-out-category weapons_threat --data-dir data/hateful_memes

# Ablations: no-graph / no-policy-tags / no-temporal-edges / GCN-instead-of-GAT
python3 -m evaluate.ablation_study --data-dir data/hateful_memes
```

---

## 6b. Binary meme benchmark - learned fusion + frozen evaluation

The meme benchmark is a **binary, multimodal** task (hateful / not hateful). The
datasets have no CHEM policy-category labels, so the 10-category taxonomy is used only for
explanations, never as ground truth. The benchmark classifier is a small
learned fusion head over text + image features.

**Protocol (no leakage)**

| Split | Used for |
|---|---|
| official `train.jsonl` -> train (85 %) | fitting scaler + classifier |
| official `train.jsonl` -> val (15 %, stratified, caption/image-grouped) | model selection + decision threshold |
| official `dev.jsonl` | evaluated **once**, from frozen bundles (`evaluate/hm_eval.py`) |

Scaler statistics, hyper-parameters, the final model and the threshold are all
chosen without looking at dev. Memes that share a caption or an image are kept
on the same side of the train/val split.

**Features** (`model/hm_features.py`): RoBERTa caption embedding, toxic-bert
scores, CLIP image embedding, CLIP policy-concept probabilities (a vector, not a
thresholded score), CLIP caption embedding and an image x caption interaction
block. Baselines A-D use subsets; `fusion` uses all.

```powershell
# 1) extract + cache features (CPU: roughly 30-60 min for train+dev; resumable)
python -m model.hm_fusion extract --data-dir data/hateful_memes --splits train dev

# 2) train baselines A-D + fusion on TRAIN only; threshold + model chosen on VAL
python -m model.hm_fusion train --data-dir data/hateful_memes

# 3) evaluate frozen bundles on the untouched dev split (+ error analysis files)
python -m evaluate.hm_eval --data-dir data/hateful_memes --all
```

When `model/checkpoints/hm_fusion/final.joblib` exists, the API uses it for
requests that contain **both** a caption and an image (`inference_mode =
learned_fusion`); everything else, and any load failure, falls back to the
deterministic prototype. Bundles are pickle files: only load ones you trained.

**Results.** The numbers from the earlier run are kept in
[`docs/results_unverified.md`](docs/results_unverified.md) because it is not
recorded which dataset they were produced on. Re-run the three commands above
with an explicit `--data-dir` and report the output together with the output of
`python3 -m data.dataset_info`.

Notes for reading any run:

- A dev split of a few hundred memes is noisy (about +/-7 points of accuracy), so
  models within a few points of each other are statistically indistinguishable.
- GAT metrics from `model.train` use a different split and must not be compared
  with the fusion table.
- Dev is used once. Iterate with `model.hm_fusion train --cv-folds 5`, not with dev.

## Design guarantees (project constraints)

| Constraint | Where it is enforced |
|---|---|
| No hardcoded harm categories / concepts / clauses | `policy/policy_config.json` + `utils/config.py` |
| No hardcoded acoustic thresholds | `encoders/audio_encoder.py` — agitation is `pitch_std/pitch_mean` relative to the signal |
| Dynamic modality weights | `model/harm_scorer.fuse_modality_scores` normalises over present modalities |
| Cross-modal bonus (0.2), min image 0.3 / audio 0.25 | `coefficients` in config, applied in fusion |
| Models loaded once | encoder/scorer classes load in `__init__`; API loads at startup |
| Every function/class documented | docstrings throughout |

---

## Testing

```bash
pytest -q
```

Unit tests focus on the pure-Python components that do not require the heavy
model stack (config loading, embedding normalisation, graph construction logic,
pattern tagging rules, metric computation).

---

## Citation

If you use CHEM in academic work, please cite this repository and the underlying
datasets (Hateful Memes; UCF-Crime) and models (RoBERTa, CLIP, Whisper,
VideoMAE, toxic-bert) per their respective licenses.

# mech-interp: linear probes

A small mechanistic interpretability project exploring **linear probes** on a tiny modern LLM (Gemma 3 270M). The goal is to learn the probing pipeline end-to-end before moving on to more interesting questions like eval awareness.

## Stack

- **Model**: `google/gemma-3-270m` (18 layers, d_model=640, ~270M params)
- **Mech interp library**: [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens) for activation caching
- **Probe**: scikit-learn `LogisticRegression` (L2)
- **Data**: SST-2 (binary sentiment) for the sanity check
- **Hardware**: Apple Silicon via PyTorch MPS backend

## Plan

1. **Sanity probe** — sentiment, layer-by-layer accuracy curve. (this repo, phase 1)
2. **Other linear features** — language ID, POS, truthfulness.
3. **Eval awareness probe** — does the model linearly represent "this looks like a benchmark prompt"?
4. **Causal interventions** — add/subtract probe directions, see if behavior shifts.

## Setup

```bash
# from the repo root
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Gemma is gated on HuggingFace — accept the license at
# https://huggingface.co/google/gemma-3-270m and then:
huggingface-cli login
```

## Run

```bash
python 01_sanity_probe.py
```

Or open it as a notebook via `jupytext --to ipynb 01_sanity_probe.py` (the `# %%` cell markers are jupytext-compatible).

## What to look for

The output plot (`probe_by_layer.png`) shows probe accuracy at each layer's residual stream. A typical pattern:

- **Early layers**: near chance (model hasn't built up the abstraction yet)
- **Mid layers**: accuracy climbs sharply
- **Late layers**: plateau or slight drop (representations get more task-specific)

If you see this shape, the pipeline is working and the model linearly represents the feature you probed.

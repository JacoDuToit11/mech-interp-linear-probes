# mech-interp: linear probes

A small mechanistic interpretability project exploring **linear probes** on a tiny modern LLM (Gemma 3 270M). The aim is to learn the probing pipeline end-to-end on features we *know* are there (sentiment, factual truth), then point the same machinery at harder safety-relevant questions like eval awareness.

The core idea: if a concept is linearly represented in the model's residual stream, a simple logistic-regression classifier can read it off. Probing each layer and plotting accuracy tells us **where** in the network a feature becomes legible.

## Stack

- **Model**: `google/gemma-3-270m` (18 layers, d_model=640, ~270M params)
- **Mech interp library**: [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens) for activation caching
- **Probe**: scikit-learn `LogisticRegression` (L2) on the mean-pooled residual stream per layer
- **Hardware**: runs on CPU (default, for correctness) or Apple Silicon MPS

## Results

See [`results/REPORT.md`](results/REPORT.md) for the auto-generated summary. Headline numbers:

| experiment | best layer | best acc | baseline | what it shows |
|---|---|---|---|---|
| `sentiment` | 7 | 0.87 | 0.52 | gradual mid-layer climb (sanity check passes) |
| `truth` | 8 | 1.00 | 0.50 | **sharp phase transition** ~layer 6, perfect by layer 8 |

![truth probe by layer](results/probe_truth.png)

## Repo layout

```
probe.py        generic probing framework (one pipeline, many experiments)
report.py       scans results/ → builds results/REPORT.md
visualize.py    PCA + probe-direction geometry plots
data/           curated datasets (e.g. eval_awareness_sample.jsonl)
notebooks/      original step-by-step sanity notebook
results/        plots, JSON, and the auto-generated REPORT.md
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Gemma is gated on HuggingFace — accept the license at
# https://huggingface.co/google/gemma-3-270m and then:
huggingface-cli login
```

## Usage

The framework is experiment-driven — each probe is just a `(text, label)` loader registered in `probe.py`.

```bash
python probe.py list                 # show available experiments
python probe.py truth                # run the truth/falsehood probe
python probe.py sentiment --n 400    # sanity probe, 400 examples
python probe.py eval_awareness       # Phase 3 starter sample
python probe.py truth --layers 0,3,6,9,12 --device mps

python visualize.py truth --layer 8  # geometry: PCA vs. probe direction
python report.py                     # rebuild results/REPORT.md
```

Each run writes `results/probe_<name>.png` + `results/results_<name>.json` and refreshes `results/REPORT.md` automatically.

**Adding a new experiment:** write a loader returning `(texts, labels)` and add one entry to the `EXPERIMENTS` dict in `probe.py`. Everything downstream is shared.

## Roadmap

1. ✅ **Sanity probe** — sentiment, layer-by-layer accuracy curve.
2. ✅ **Truth probe** — true/false factual statements (deception-adjacent, clean signal).
3. ⏳ **Eval awareness** — does the model represent "this looks like a benchmark/test"? Starter sample in `data/`; scale with MMLU + WildChat.
4. ⏳ **Causal interventions** — add/subtract probe directions, see if behavior shifts.

## How to read the curves

Probe accuracy at each layer's residual stream typically:

- **Early layers**: near baseline (abstraction not built yet)
- **Mid layers**: accuracy climbs — where the feature becomes legible
- **Late layers**: plateau or dip as representations re-specialize for next-token prediction

A gradual climb (sentiment) vs. a sharp phase transition (truth) tells you *how* the model assembles that feature.

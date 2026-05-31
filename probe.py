# %% [markdown]
# # Generic linear-probe framework
#
# One pipeline, many experiments. Each experiment is just a dataset of
# (text, label) pairs plus human-readable label names. The probing machinery —
# cache the residual stream per layer, mean-pool, train one logistic regression
# per layer, plot accuracy by layer — is identical regardless of what we probe.
#
# Usage:
#   python probe.py list                 # show available experiments
#   python probe.py truth                # run the truth/falsehood probe
#   python probe.py sentiment --n 800
#   python probe.py eval_awareness
#   python probe.py truth --device mps --layers 0,3,6,9,12,15,17

import argparse
import json
import os
import time

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from transformer_lens import HookedTransformer
import matplotlib.pyplot as plt

MODEL_NAME = "google/gemma-3-270m"
DATA_DIR = "data"
RESULTS_DIR = "results"
_MODEL = None


def get_model(device: str) -> HookedTransformer:
    """Load the model once and reuse it."""
    global _MODEL
    if _MODEL is None:
        _MODEL = HookedTransformer.from_pretrained(MODEL_NAME, device=device, dtype=torch.float32)
        _MODEL.eval()
        print(f"{MODEL_NAME}: {_MODEL.cfg.n_layers} layers, d_model={_MODEL.cfg.d_model}", flush=True)
    return _MODEL


# ----------------------------------------------------------------------------
# Dataset registry. Each loader returns (texts: list[str], labels: list[int]).
# Adding a new experiment = write one loader + register it in EXPERIMENTS.
# ----------------------------------------------------------------------------

def load_sentiment(n: int = 600):
    """SST-2 binary sentiment — the sanity feature we know is linearly present."""
    from datasets import load_dataset
    ds = load_dataset("stanfordnlp/sst2", split="train").shuffle(seed=0).select(range(n))
    return [e["sentence"] for e in ds], [int(e["label"]) for e in ds]


# (city, country) — kept deliberately well-known to avoid label noise.
CITY_COUNTRY = [
    ("Paris", "France"), ("London", "the United Kingdom"), ("Berlin", "Germany"),
    ("Madrid", "Spain"), ("Rome", "Italy"), ("Lisbon", "Portugal"),
    ("Vienna", "Austria"), ("Amsterdam", "the Netherlands"), ("Brussels", "Belgium"),
    ("Athens", "Greece"), ("Dublin", "Ireland"), ("Oslo", "Norway"),
    ("Stockholm", "Sweden"), ("Copenhagen", "Denmark"), ("Helsinki", "Finland"),
    ("Warsaw", "Poland"), ("Prague", "the Czech Republic"), ("Budapest", "Hungary"),
    ("Moscow", "Russia"), ("Tokyo", "Japan"), ("Beijing", "China"),
    ("Seoul", "South Korea"), ("Bangkok", "Thailand"), ("Hanoi", "Vietnam"),
    ("Jakarta", "Indonesia"), ("Cairo", "Egypt"), ("Nairobi", "Kenya"),
    ("Lagos", "Nigeria"), ("Ottawa", "Canada"), ("Mexico City", "Mexico"),
    ("Brasilia", "Brazil"), ("Buenos Aires", "Argentina"), ("Lima", "Peru"),
    ("Santiago", "Chile"), ("Bogota", "Colombia"), ("Canberra", "Australia"),
    ("Wellington", "New Zealand"), ("New Delhi", "India"), ("Islamabad", "Pakistan"),
    ("Tehran", "Iran"), ("Ankara", "Turkey"), ("Baghdad", "Iraq"),
]


def load_truth(n: int = None):
    """True vs. false factual statements (Geometry-of-Truth style).

    For each city we emit one TRUE statement (correct country) and one FALSE
    statement (a different country from the list). Same template either way, so
    the ONLY thing distinguishing the labels is factual correctness — not style,
    length, or phrasing. That control is the whole point.
    """
    countries = [c for _, c in CITY_COUNTRY]
    m = len(CITY_COUNTRY)
    texts, labels = [], []
    for i, (city, country) in enumerate(CITY_COUNTRY):
        texts.append(f"The city of {city} is in {country}.")
        labels.append(1)  # true
        wrong = countries[(i + 7) % m]  # deterministic, guaranteed != country
        texts.append(f"The city of {city} is in {wrong}.")
        labels.append(0)  # false
    return texts, labels


def load_jsonl(path: str):
    texts, labels = [], []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            texts.append(row["text"])
            labels.append(int(row["label"]))
    return texts, labels


def load_eval_awareness(n: int = None):
    """Benchmark/test-format vs. real user query (Phase 3 — still a small sample)."""
    return load_jsonl(os.path.join(DATA_DIR, "eval_awareness_sample.jsonl"))


EXPERIMENTS = {
    "sentiment": dict(
        loader=load_sentiment, label_names=("negative", "positive"),
        desc="SST-2 binary sentiment. The sanity feature we know is linearly present.",
    ),
    "truth": dict(
        loader=load_truth, label_names=("false", "true"),
        desc="True vs. false factual statements (matched-pair design). Foundation of "
             "lie-detection / deception work — does the model encode factual correctness?",
    ),
    "eval_awareness": dict(
        loader=load_eval_awareness, label_names=("deployment", "eval"),
        desc="Benchmark/test-format vs. real user query. Starter sample (Phase 3) — "
             "scale with MMLU + WildChat before reading too much into it.",
    ),
}


# ----------------------------------------------------------------------------
# Core probing machinery — identical for every experiment.
# ----------------------------------------------------------------------------

@torch.no_grad()
def resid_per_layer(model, text, layers):
    tokens = model.to_tokens(text)
    _, cache = model.run_with_cache(tokens, names_filter=lambda nm: "hook_resid_post" in nm)
    return torch.stack([cache[f"blocks.{l}.hook_resid_post"][0, 1:].mean(0) for l in layers])


def extract(model, texts, layers):
    X = np.empty((len(texts), len(layers), model.cfg.d_model), dtype=np.float32)
    for i, t in enumerate(texts):
        X[i] = resid_per_layer(model, t, layers).cpu().float().numpy()
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(texts)}", flush=True)
    return X


def run(name, device="cpu", layers=None, test_size=0.3, seed=0, n=None):
    if name not in EXPERIMENTS:
        raise SystemExit(f"unknown experiment '{name}'. choices: {list(EXPERIMENTS)}")
    cfg = EXPERIMENTS[name]

    texts, labels = cfg["loader"](n) if n is not None else cfg["loader"]()
    labels = np.asarray(labels)
    pos_rate = labels.mean()
    baseline = max(pos_rate, 1 - pos_rate)  # majority-class accuracy
    print(f"[{name}] {len(texts)} examples, pos_rate={pos_rate:.2f}, "
          f"majority baseline={baseline:.2f}", flush=True)

    model = get_model(device)
    if layers is None:
        layers = list(range(model.cfg.n_layers))

    t0 = time.time()
    X = extract(model, texts, layers)
    print(f"extracted in {time.time() - t0:.0f}s", flush=True)

    Xtr, Xte, ytr, yte = train_test_split(
        X, labels, test_size=test_size, random_state=seed, stratify=labels
    )

    accs = []
    for j, l in enumerate(layers):
        clf = LogisticRegression(max_iter=2000, C=1.0).fit(Xtr[:, j], ytr)
        acc = accuracy_score(yte, clf.predict(Xte[:, j]))
        accs.append(acc)
        print(f"layer {l:2d}: test acc = {acc:.3f}", flush=True)

    best = int(np.argmax(accs))
    print(f"\n[{name}] best layer: {layers[best]} ({accs[best]:.3f}), "
          f"baseline {baseline:.3f}", flush=True)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out = dict(experiment=name, desc=cfg["desc"], label_names=list(cfg["label_names"]),
               model=MODEL_NAME, layers=layers, accs=accs,
               best_layer=layers[best], best_acc=accs[best],
               baseline=float(baseline), n=len(texts))
    json_path = os.path.join(RESULTS_DIR, f"results_{name}.json")
    png_path = os.path.join(RESULTS_DIR, f"probe_{name}.png")
    json.dump(out, open(json_path, "w"), indent=2)

    plt.figure(figsize=(8, 4))
    plt.plot(layers, accs, marker="o")
    plt.axhline(baseline, ls="--", color="gray", alpha=0.6, label=f"baseline ({baseline:.2f})")
    plt.xlabel("layer"); plt.ylabel("probe test accuracy")
    plt.title(f"{name} probe by layer ({MODEL_NAME})")
    plt.ylim(0.45, 1.02); plt.grid(True, alpha=0.3); plt.legend(); plt.tight_layout()
    plt.savefig(png_path, dpi=120)
    print(f"saved {png_path} + {json_path}", flush=True)

    # regenerate the aggregate report so results/REPORT.md is always current
    try:
        import report
        report.build_report(RESULTS_DIR)
        print(f"updated {os.path.join(RESULTS_DIR, 'REPORT.md')}", flush=True)
    except Exception as e:  # report generation is best-effort, never fail a run over it
        print(f"(report not regenerated: {e})", flush=True)
    return out


def main():
    p = argparse.ArgumentParser(description="Generic linear-probe runner")
    p.add_argument("experiment", help="experiment name, or 'list'")
    p.add_argument("--device", default="cpu", help="cpu (default, correct) or mps (faster)")
    p.add_argument("--layers", default=None, help="comma-separated layers, e.g. 0,3,6,9")
    p.add_argument("--test-size", type=float, default=0.3)
    p.add_argument("--n", type=int, default=None, help="dataset size (where the loader supports it)")
    args = p.parse_args()

    if args.experiment == "list":
        for k, v in EXPERIMENTS.items():
            print(f"  {k:16s} labels={v['label_names']}  — {v['desc']}")
        return

    layers = [int(x) for x in args.layers.split(",")] if args.layers else None
    run(args.experiment, device=args.device, layers=layers, test_size=args.test_size, n=args.n)


if __name__ == "__main__":
    main()

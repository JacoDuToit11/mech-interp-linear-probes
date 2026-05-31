# %% [markdown]
# # Representation-geometry visualizer
#
# For a given experiment + layer, shows two views of the SAME activations:
#   left  — PCA to 2D (unsupervised: directions of maximum variance)
#   right — logistic-regression projection w·x+b (supervised: the probe direction)
#
# Side by side they make the point that a feature can be a clean linear
# direction (right) even when it is NOT the dominant axis of variance (left).
#
# Usage:
#   python visualize.py truth --layer 8
#   python visualize.py sentiment --layer 9 --device cpu

import argparse
import os

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

import probe  # reuse the framework: model loading, dataset registry, extraction

RESULTS_DIR = "results"


def visualize(name, layer, device="cpu", seed=0):
    if name not in probe.EXPERIMENTS:
        raise SystemExit(f"unknown experiment '{name}'. choices: {list(probe.EXPERIMENTS)}")
    cfg = probe.EXPERIMENTS[name]
    neg_name, pos_name = cfg["label_names"]

    texts, labels = cfg["loader"]()
    labels = np.asarray(labels)
    model = probe.get_model(device)

    # extract just the one layer we care about
    X = probe.extract(model, texts, [layer])[:, 0, :]  # [N, d_model]

    pca = PCA(n_components=2)
    X2 = pca.fit_transform(X)
    evr = pca.explained_variance_ratio_

    Xtr, Xte, ytr, yte = train_test_split(X, labels, test_size=0.3, random_state=seed, stratify=labels)
    clf = LogisticRegression(max_iter=2000).fit(Xtr, ytr)
    acc = clf.score(Xte, yte)
    scores = X @ clf.coef_[0] + clf.intercept_[0]
    print(f"[{name}] layer {layer}: LR test acc {acc:.3f}, "
          f"PC1={evr[0]:.0%}, PC2={evr[1]:.0%}", flush=True)

    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    palette = [("#d62728", neg_name, 0), ("#2ca02c", pos_name, 1)]
    for color, label_name, lab in palette:
        m = labels == lab
        ax[0].scatter(X2[m, 0], X2[m, 1], s=14, alpha=0.6, c=color, label=label_name)
    ax[0].set_title(f"PCA of layer-{layer} vectors (unsupervised)\n"
                    f"PC1={evr[0]:.0%}, PC2={evr[1]:.0%} of variance")
    ax[0].set_xlabel("PC1"); ax[0].set_ylabel("PC2"); ax[0].legend()

    for color, label_name, lab in palette:
        ax[1].hist(scores[labels == lab], bins=30, alpha=0.6, color=color, label=label_name)
    ax[1].axvline(0, ls="--", color="k", alpha=0.7, label="decision boundary")
    ax[1].set_title(f"Logistic-regression projection (supervised)\ntest acc {acc:.3f}")
    ax[1].set_xlabel("score along probe direction"); ax[1].set_ylabel("count"); ax[1].legend()

    plt.suptitle(f"{name} — representation geometry ({probe.MODEL_NAME})", y=1.02)
    plt.tight_layout()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out = os.path.join(RESULTS_DIR, f"geometry_{name}_layer{layer}.png")
    plt.savefig(out, dpi=120, bbox_inches="tight")
    print(f"saved {out}", flush=True)
    return out


def main():
    p = argparse.ArgumentParser(description="Probe representation-geometry visualizer")
    p.add_argument("experiment")
    p.add_argument("--layer", type=int, required=True)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    visualize(args.experiment, args.layer, device=args.device)


if __name__ == "__main__":
    main()

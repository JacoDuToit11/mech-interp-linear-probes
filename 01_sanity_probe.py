# %% [markdown]
# # Linear probe sanity check: sentiment on Gemma 3 270M
#
# Goal: confirm the pipeline works by probing for a feature we *know* should be
# linearly represented (binary sentiment on SST-2). We extract the residual
# stream at each layer, train a logistic regression per layer on the
# mean-pooled vector, and plot accuracy by layer.
#
# Expected shape of the curve: low early, climbing through middle layers,
# plateauing late. If we see that, the pipeline is solid.

# %%
import torch
import numpy as np
from datasets import load_dataset
from transformer_lens import HookedTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

# %% [markdown]
# ## Device setup
# MPS for Apple Silicon. Sticking with float32 for the residual stream — Gemma
# 3 270M is tiny enough that there's no memory pressure, and MPS + bf16 + TL
# hooks has historically had rough edges.

# %%
device = "mps" if torch.backends.mps.is_available() else "cpu"
dtype = torch.float32
print(f"device: {device}, dtype: {dtype}")

# %% [markdown]
# ## Load the model
# `HookedTransformer.from_pretrained` wraps the HF model and exposes named
# hook points at every interesting site (residual stream, attention output,
# MLP output, etc.).

# %%
MODEL_NAME = "google/gemma-3-270m"
model = HookedTransformer.from_pretrained(MODEL_NAME, device=device, dtype=dtype)
model.eval()

n_layers = model.cfg.n_layers
d_model = model.cfg.d_model
print(f"{MODEL_NAME}: {n_layers} layers, d_model={d_model}")

# %% [markdown]
# ## Load SST-2
# 67k labeled sentences, binary positive/negative. We use a small subset for
# train (fast) and the full validation split for eval.

# %%
N_TRAIN = 1500
train_ds = load_dataset("stanfordnlp/sst2", split="train").shuffle(seed=0).select(range(N_TRAIN))
val_ds = load_dataset("stanfordnlp/sst2", split="validation")
print(f"train: {len(train_ds)}, val: {len(val_ds)}")
print("example:", train_ds[0])

# %% [markdown]
# ## Activation caching
# For each input we want a [n_layers, d_model] tensor: the post-block residual
# stream at every layer, mean-pooled across content tokens (skipping BOS).
#
# `names_filter` keeps only the hooks we need, so the cache stays small.

# %%
RESID_HOOK = lambda l: f"blocks.{l}.hook_resid_post"

@torch.no_grad()
def resid_per_layer(text: str) -> torch.Tensor:
    tokens = model.to_tokens(text)
    _, cache = model.run_with_cache(
        tokens,
        names_filter=lambda n: "hook_resid_post" in n,
    )
    return torch.stack([cache[RESID_HOOK(l)][0, 1:].mean(0) for l in range(n_layers)])

# %% [markdown]
# ## Extract activations for the whole dataset
# This is the expensive step. On a tiny model + 1500 examples it should still
# only take a minute or two on MPS.

# %%
def extract(dataset, text_key="sentence", label_key="label"):
    feats = np.empty((len(dataset), n_layers, d_model), dtype=np.float32)
    labels = np.empty(len(dataset), dtype=np.int64)
    for i, ex in enumerate(dataset):
        feats[i] = resid_per_layer(ex[text_key]).cpu().float().numpy()
        labels[i] = ex[label_key]
        if (i + 1) % 200 == 0:
            print(f"  {i + 1}/{len(dataset)}")
    return feats, labels

print("extracting train activations...")
X_train, y_train = extract(train_ds)
print("extracting val activations...")
X_val, y_val = extract(val_ds)
print(f"X_train: {X_train.shape}, X_val: {X_val.shape}")

# %% [markdown]
# ## Train one probe per layer
# Plain L2-regularised logistic regression. We train on the mean-pooled
# residual stream at layer `l` and report validation accuracy.

# %%
accs = []
for layer in range(n_layers):
    probe = LogisticRegression(max_iter=2000, C=1.0)
    probe.fit(X_train[:, layer], y_train)
    preds = probe.predict(X_val[:, layer])
    acc = accuracy_score(y_val, preds)
    accs.append(acc)
    print(f"layer {layer:2d}: val acc = {acc:.3f}")

best_layer = int(np.argmax(accs))
print(f"\nbest layer: {best_layer} ({accs[best_layer]:.3f})")

# %% [markdown]
# ## Plot accuracy by layer

# %%
plt.figure(figsize=(8, 4))
plt.plot(range(n_layers), accs, marker="o")
plt.axhline(0.5, ls="--", color="gray", alpha=0.6, label="chance")
plt.xlabel("layer")
plt.ylabel("probe val accuracy")
plt.title(f"sentiment probe by layer ({MODEL_NAME})")
plt.ylim(0.45, 1.0)
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("probe_by_layer.png", dpi=120)
plt.show()
print("saved probe_by_layer.png")

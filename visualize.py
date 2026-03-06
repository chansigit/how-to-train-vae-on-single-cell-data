"""Visualize VAE/CVAE latent space with UMAP.

Uses mu directly (no reparameterization) for deterministic embeddings.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import scanpy as sc
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(description="Visualize VAE/CVAE latent space")
parser.add_argument("--data-dir", type=str, required=True,
                    help="Directory containing train.pt and test.pt")
parser.add_argument("--checkpoint", type=str, required=True,
                    help="Path to model checkpoint (.pt file)")
parser.add_argument("--split", choices=["train", "test", "all"], default="test",
                    help="Which data split to visualize (default: test)")
args = parser.parse_args()

from models import VAE, CVAE

# ---------------------------------------------------------------------------
# Load checkpoint and reconstruct model
# ---------------------------------------------------------------------------
ckpt_path = Path(args.checkpoint)
ckpt = torch.load(ckpt_path, weights_only=False)
model_type = ckpt["model_type"]
ckpt_input_dim = ckpt["input_dim"]
latent_dim = ckpt["latent_dim"]
n_conditions = ckpt["n_conditions"]

print(f"Loading {model_type.upper()} checkpoint from {ckpt_path}")
print(f"  input_dim={ckpt_input_dim}, latent_dim={latent_dim}, n_conditions={n_conditions}, epoch={ckpt['epoch']}")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if model_type == "cvae":
    model = CVAE(ckpt_input_dim, latent_dim, n_conditions).to(device)
else:
    model = VAE(ckpt_input_dim, latent_dim).to(device)

model.load_state_dict(ckpt["model_state_dict"])
model.eval()

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
data_dir = Path(args.data_dir)
train_data = torch.load(data_dir / "train.pt", weights_only=False)
test_data = torch.load(data_dir / "test.pt", weights_only=False)

if args.split == "train":
    X = train_data["X"]
    cell_types_l2 = train_data["cell_types_l2"]
    donors = train_data.get("donor", ["unknown"] * len(X))
elif args.split == "test":
    X = test_data["X"]
    cell_types_l2 = test_data["cell_types_l2"]
    donors = test_data.get("donor", ["unknown"] * len(X))
else:  # all
    X = torch.cat([train_data["X"], test_data["X"]], dim=0)
    cell_types_l2 = train_data["cell_types_l2"] + test_data["cell_types_l2"]
    donors = train_data.get("donor", ["unknown"] * len(train_data["X"])) + \
             test_data.get("donor", ["unknown"] * len(test_data["X"]))

print(f"Split: {args.split} | {len(X)} cells")

# ---------------------------------------------------------------------------
# Encode — use mu directly (no reparameterization)
# ---------------------------------------------------------------------------
cond_idx = None
if model_type == "cvae":
    metadata = json.loads((data_dir / "metadata.json").read_text())
    condition_categories = metadata["donor_categories"]
    cat_to_idx = {c: i for i, c in enumerate(condition_categories)}

    if args.split == "train":
        cond_labels = train_data["donor"]
    elif args.split == "test":
        cond_labels = test_data["donor"]
    else:
        cond_labels = train_data["donor"] + test_data["donor"]
    cond_idx = torch.tensor([cat_to_idx[c] for c in cond_labels], dtype=torch.long)

print("Computing latent embeddings (using mu, no reparameterization)...")
all_mu = []
with torch.no_grad():
    batch_size = 512
    for i in range(0, len(X), batch_size):
        batch_x = X[i:i + batch_size].to(device)
        if model_type == "cvae" and cond_idx is not None:
            batch_c = cond_idx[i:i + batch_size].to(device)
            cond_onehot = F.one_hot(batch_c, n_conditions).float()
            enc_input = torch.cat([batch_x, cond_onehot], dim=1)
            mu, _ = model.encoder(enc_input)
        else:
            mu, _ = model.encoder(batch_x)
        all_mu.append(mu.cpu().numpy())

latent = np.concatenate(all_mu, axis=0)
print(f"Latent shape: {latent.shape}")

# ---------------------------------------------------------------------------
# UMAP
# ---------------------------------------------------------------------------
print("Running UMAP...")
adata_latent = sc.AnnData(latent)
adata_latent.obs["celltype"] = np.array(cell_types_l2)
adata_latent.obs["donor"] = np.array(donors)
sc.pp.neighbors(adata_latent, use_rep="X")
sc.tl.umap(adata_latent)

# Output directory = same as checkpoint
out_dir = ckpt_path.parent
prefix = ckpt_path.stem  # e.g. "vae_best_model"

# Plot 1: celltype
for ext in ["png", "pdf"]:
    fig, ax = plt.subplots(figsize=(10, 7))
    sc.pl.umap(adata_latent, color="celltype", ax=ax, show=False, frameon=False)
    ax.set_aspect("equal")
    path = out_dir / f"{prefix}_umap_celltype.{ext}"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")

# Plot 2: donor
for ext in ["png", "pdf"]:
    fig, ax = plt.subplots(figsize=(10, 7))
    sc.pl.umap(adata_latent, color="donor", ax=ax, show=False, frameon=False)
    ax.set_aspect("equal")
    path = out_dir / f"{prefix}_umap_donor.{ext}"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")

print("Done.")

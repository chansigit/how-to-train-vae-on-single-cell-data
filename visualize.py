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

from models import VAE, CVAE, CVAE_Cont

# ---------------------------------------------------------------------------
# Load checkpoint and reconstruct model
# ---------------------------------------------------------------------------
ckpt_path = Path(args.checkpoint)
ckpt = torch.load(ckpt_path, weights_only=False)
model_type = ckpt["model_type"]
cond_type = ckpt.get("cond_type")  # onehot / batch_qc / cell_qc / None
ckpt_input_dim = ckpt["input_dim"]
latent_dim = ckpt["latent_dim"]
n_conditions = ckpt.get("n_conditions", 0)
cond_dim = ckpt.get("cond_dim", 0)

print(f"Loading {model_type.upper()} checkpoint from {ckpt_path}")
print(f"  input_dim={ckpt_input_dim}, latent_dim={latent_dim}, cond_type={cond_type}, cond_dim={cond_dim}, epoch={ckpt['epoch']}")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if model_type == "cvae" and cond_type is not None:
    # New-style CVAE from train_final.py (all condition types use CVAE_Cont)
    model = CVAE_Cont(ckpt_input_dim, latent_dim, cond_dim).to(device)
elif model_type == "cvae":
    # Old-style CVAE from train_vae.py (one-hot with integer indices)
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
cond_vec = None
metadata = json.loads((data_dir / "metadata.json").read_text())
donor_categories = metadata["donor_categories"]

if args.split == "train":
    split_donors = train_data["donor"]
elif args.split == "test":
    split_donors = test_data["donor"]
else:
    split_donors = train_data["donor"] + test_data["donor"]

if model_type == "cvae" and cond_type is None:
    # Old-style CVAE (integer indices → one-hot inside model)
    cat_to_idx = {c: i for i, c in enumerate(donor_categories)}
    cond_vec = torch.tensor([cat_to_idx[c] for c in split_donors], dtype=torch.long)

elif model_type == "cvae" and cond_type == "onehot":
    cat_to_idx = {c: i for i, c in enumerate(donor_categories)}
    cond_np = np.zeros((len(split_donors), len(donor_categories)), dtype=np.float32)
    for i, d in enumerate(split_donors):
        cond_np[i, cat_to_idx[d]] = 1.0
    cond_vec = torch.from_numpy(cond_np)

elif model_type == "cvae" and cond_type == "batch_qc":
    batch_qc_stats = metadata["batch_qc_stats"]
    raw = np.array([batch_qc_stats[d] for d in donor_categories])
    mean, std = raw.mean(axis=0), raw.std(axis=0)
    std[std == 0] = 1.0
    normed = {d: ((np.array(batch_qc_stats[d]) - mean) / std) for d in donor_categories}
    cond_vec = torch.tensor([normed[d].tolist() for d in split_donors], dtype=torch.float32)

elif model_type == "cvae" and cond_type == "cell_qc":
    batch_qc_stats = metadata["batch_qc_stats"]
    raw_batch = np.array([batch_qc_stats[d] for d in donor_categories])
    batch_mean, batch_std = raw_batch.mean(axis=0), raw_batch.std(axis=0)
    batch_std[batch_std == 0] = 1.0
    normed_batch = {d: ((np.array(batch_qc_stats[d]) - batch_mean) / batch_std) for d in donor_categories}
    batch_part = np.array([normed_batch[d] for d in split_donors], dtype=np.float32)

    # Per-cell QC (z-score using stats from full data)
    cell_qc_all = torch.cat([train_data["cell_qc"], test_data["cell_qc"]], dim=0).numpy()
    cell_mean, cell_std = cell_qc_all.mean(axis=0), cell_qc_all.std(axis=0)
    cell_std[cell_std == 0] = 1.0
    if args.split == "train":
        cell_qc_split = train_data["cell_qc"].numpy()
    elif args.split == "test":
        cell_qc_split = test_data["cell_qc"].numpy()
    else:
        cell_qc_split = cell_qc_all
    cell_part = ((cell_qc_split - cell_mean) / cell_std).astype(np.float32)

    cond_vec = torch.from_numpy(np.concatenate([batch_part, cell_part], axis=1))

print("Computing latent embeddings (using mu, no reparameterization)...")
all_mu = []
with torch.no_grad():
    batch_size = 512
    for i in range(0, len(X), batch_size):
        batch_x = X[i:i + batch_size].to(device)
        if model_type == "cvae" and cond_type is None and cond_vec is not None:
            # Old-style CVAE with integer indices
            batch_c = cond_vec[i:i + batch_size].to(device)
            cond_onehot = F.one_hot(batch_c, n_conditions).float()
            enc_input = torch.cat([batch_x, cond_onehot], dim=1)
            mu, _ = model.encoder(enc_input)
        elif model_type == "cvae" and cond_vec is not None:
            # New-style CVAE (float condition vector)
            batch_c = cond_vec[i:i + batch_size].to(device)
            enc_input = torch.cat([batch_x, batch_c], dim=1)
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

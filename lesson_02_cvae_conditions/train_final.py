"""Train a VAE or CVAE on the training split.

CVAE condition types (--cond-type):
  onehot:   one-hot donor encoding (8-dim)
  batch_qc: z-scored per-batch mean QC stats (3-dim)
  cell_qc:  cat(batch_qc, z-scored per-cell QC) (6-dim)
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from models import VAE, CVAE_Cont, vae_loss

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(description="Train VAE/CVAE on training split")
parser.add_argument("--data-dir", type=str, default="data/processed/train_only")
parser.add_argument("--latent-dim", type=int, default=20)
parser.add_argument("--epochs", type=int, default=11)
parser.add_argument("--kl-anneal-epochs", type=int, default=50)
parser.add_argument("--batch-size", type=int, default=256)
parser.add_argument("--lr", type=float, default=1e-3)
parser.add_argument("--model", choices=["vae", "cvae"], default="cvae")
parser.add_argument("--cond-type", choices=["onehot", "batch_qc", "cell_qc"], default="onehot",
                    help="Condition type for CVAE (ignored for VAE)")
parser.add_argument("--output-dir", type=str, default=None,
                    help="Directory for checkpoints and plots (default: <script_dir>/outputs)")
args = parser.parse_args()

# ---------------------------------------------------------------------------
# Data loading — train split only
# ---------------------------------------------------------------------------
data_dir = Path(args.data_dir)
out_dir = Path(args.output_dir) if args.output_dir else Path(__file__).resolve().parent / "outputs"
out_dir.mkdir(parents=True, exist_ok=True)
print(f"Loading data from {data_dir}/")

train_data = torch.load(data_dir / "train.pt", weights_only=False)

X_train = train_data["X"]
donors_train = train_data["donor"]
input_dim = X_train.shape[1]

metadata = json.loads((data_dir / "metadata.json").read_text())
donor_categories = metadata["donor_categories"]

print(f"Train data: {len(X_train)} cells, {input_dim} features")

# ---------------------------------------------------------------------------
# Build condition vectors
# ---------------------------------------------------------------------------
cond_dim = 0

if args.model == "cvae":
    if args.cond_type == "onehot":
        # One-hot donor encoding (8-dim)
        cond_dim = len(donor_categories)
        cat_to_idx = {c: i for i, c in enumerate(donor_categories)}
        cond_np = np.zeros((len(donors_train), cond_dim), dtype=np.float32)
        for i, d in enumerate(donors_train):
            cond_np[i, cat_to_idx[d]] = 1.0
        cond_tensor = torch.from_numpy(cond_np)
        print(f"Condition: onehot donor ({cond_dim}-dim)")

    elif args.cond_type == "batch_qc":
        # Z-scored per-batch mean QC stats (3-dim)
        batch_qc_stats = metadata["batch_qc_stats"]
        raw = np.array([batch_qc_stats[d] for d in donor_categories])
        mean = raw.mean(axis=0)
        std = raw.std(axis=0)
        std[std == 0] = 1.0
        normed = {d: ((np.array(batch_qc_stats[d]) - mean) / std) for d in donor_categories}
        cond_dim = raw.shape[1]

        cond_np = np.array([normed[d] for d in donors_train], dtype=np.float32)
        cond_tensor = torch.from_numpy(cond_np)

        print(f"Condition: batch_qc ({cond_dim}-dim, z-scored)")
        for d in donor_categories:
            print(f"  {d}: {[f'{v:.3f}' for v in normed[d]]}")

    elif args.cond_type == "cell_qc":
        # cat(batch_qc, cell_qc) — 6-dim
        batch_qc_stats = metadata["batch_qc_stats"]
        raw_batch = np.array([batch_qc_stats[d] for d in donor_categories])
        batch_mean = raw_batch.mean(axis=0)
        batch_std = raw_batch.std(axis=0)
        batch_std[batch_std == 0] = 1.0
        normed_batch = {d: ((np.array(batch_qc_stats[d]) - batch_mean) / batch_std) for d in donor_categories}

        batch_part = np.array([normed_batch[d] for d in donors_train], dtype=np.float32)

        # Per-cell QC (z-score across training cells)
        cell_qc_np = train_data["cell_qc"].numpy()
        cell_mean = cell_qc_np.mean(axis=0)
        cell_std = cell_qc_np.std(axis=0)
        cell_std[cell_std == 0] = 1.0
        cell_part = ((cell_qc_np - cell_mean) / cell_std).astype(np.float32)

        cond_np = np.concatenate([batch_part, cell_part], axis=1)
        cond_dim = cond_np.shape[1]
        cond_tensor = torch.from_numpy(cond_np)

        print(f"Condition: cell_qc ({cond_dim}-dim = 3 batch + 3 cell, z-scored)")

    loader = DataLoader(TensorDataset(X_train, cond_tensor), batch_size=args.batch_size, shuffle=True)
else:
    loader = DataLoader(TensorDataset(X_train), batch_size=args.batch_size, shuffle=True)

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

if args.model == "cvae":
    model = CVAE_Cont(input_dim, args.latent_dim, cond_dim).to(device)
else:
    model = VAE(input_dim, args.latent_dim).to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

# Prefix for output files
model_prefix = args.model if args.model == "vae" else f"cvae_{args.cond_type}"

print(f"Model: {args.model.upper()} | cond_type: {args.cond_type if args.model == 'cvae' else 'N/A'} | "
      f"Params: {sum(p.numel() for p in model.parameters()):,}")

# ---------------------------------------------------------------------------
# Training (no validation)
# ---------------------------------------------------------------------------
history = {"train_total": [], "train_recon": [], "train_kl": []}

for epoch in range(1, args.epochs + 1):
    beta = min(1.0, epoch / args.kl_anneal_epochs)
    model.train()
    epoch_total, epoch_recon, epoch_kl = 0.0, 0.0, 0.0

    for batch_data in loader:
        if args.model == "cvae":
            batch_x, batch_c = batch_data[0].to(device), batch_data[1].to(device)
            recon, mu, logvar = model(batch_x, batch_c)
        else:
            batch_x = batch_data[0].to(device)
            recon, mu, logvar = model(batch_x)

        loss, recon_loss, kl_loss = vae_loss(recon, batch_x, mu, logvar, beta)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        n = batch_x.size(0)
        epoch_total += loss.item() * n
        epoch_recon += recon_loss.item() * n
        epoch_kl += kl_loss.item() * n

    history["train_total"].append(epoch_total / len(X_train))
    history["train_recon"].append(epoch_recon / len(X_train))
    history["train_kl"].append(epoch_kl / len(X_train))

    print(f"Epoch {epoch:3d}/{args.epochs} | beta={beta:.3f} | "
          f"loss={history['train_total'][-1]:.4f} "
          f"(recon={history['train_recon'][-1]:.4f}, kl={history['train_kl'][-1]:.4f})")

# ---------------------------------------------------------------------------
# Save checkpoint
# ---------------------------------------------------------------------------
ckpt = {
    "model_state_dict": model.state_dict(),
    "epoch": args.epochs,
    "model_type": args.model,
    "cond_type": args.cond_type if args.model == "cvae" else None,
    "input_dim": input_dim,
    "latent_dim": args.latent_dim,
    "cond_dim": cond_dim,
}
ckpt_path = out_dir / f"{model_prefix}_final_model.pt"
torch.save(ckpt, ckpt_path)
print(f"Checkpoint saved to {ckpt_path}")

# ---------------------------------------------------------------------------
# Loss curves
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
epochs_range = range(1, args.epochs + 1)

panels = [
    ("Total Loss", "train_total"),
    ("Reconstruction Loss", "train_recon"),
    ("KL Loss", "train_kl"),
]
for ax, (title, key) in zip(axes, panels):
    ax.plot(epochs_range, history[key], label="Train")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)

title = f"CVAE ({args.cond_type})" if args.model == "cvae" else "VAE"
fig.suptitle(f"{title} Final Training Loss Curves", fontsize=14, y=1.02)
fig.tight_layout()

for ext in ["png", "pdf"]:
    path = out_dir / f"{model_prefix}_final_loss_curves.{ext}"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Loss curves saved to {path}")
plt.close(fig)

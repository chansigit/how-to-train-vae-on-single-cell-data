"""Train a VAE or CVAE on single-cell RNA-seq data.

Expects preprocessed data from preprocess_data.py.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from torch.utils.data import DataLoader, TensorDataset
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from models import VAE, CVAE, vae_loss

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(description="Train a VAE/CVAE on preprocessed scRNA-seq data")
parser.add_argument("--data-dir", type=str, default="data/processed/train_only",
                    help="Directory containing train.pt and test.pt from preprocess_data.py")
parser.add_argument("--latent-dim", type=int, default=20)
parser.add_argument("--epochs", type=int, default=200)
parser.add_argument("--kl-anneal-epochs", type=int, default=50)
parser.add_argument("--batch-size", type=int, default=256)
parser.add_argument("--lr", type=float, default=1e-3)
parser.add_argument("--model", choices=["vae", "cvae"], default="vae",
                    help="Model type (default: vae)")
parser.add_argument("--condition-key", type=str, default="donor",
                    help="Key in .pt files to use as condition for CVAE (default: donor)")
parser.add_argument("--output-dir", type=str, default=None,
                    help="Directory for checkpoints and plots (default: <script_dir>/outputs)")
args = parser.parse_args()

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
data_dir = Path(args.data_dir)
out_dir = Path(args.output_dir) if args.output_dir else Path(__file__).resolve().parent / "outputs"
out_dir.mkdir(parents=True, exist_ok=True)
print(f"Loading data from {data_dir}/")

train_data = torch.load(data_dir / "train.pt", weights_only=False)
test_data = torch.load(data_dir / "test.pt", weights_only=False)

X_train = train_data["X"]
X_test = test_data["X"]
input_dim = X_train.shape[1]

# Load condition info for CVAE
n_conditions = 0
if args.model == "cvae":
    metadata = json.loads((data_dir / "metadata.json").read_text())
    condition_categories = metadata["donor_categories"]
    n_conditions = len(condition_categories)
    cat_to_idx = {c: i for i, c in enumerate(condition_categories)}

    train_cond = torch.tensor([cat_to_idx[c] for c in train_data[args.condition_key]], dtype=torch.long)
    test_cond = torch.tensor([cat_to_idx[c] for c in test_data[args.condition_key]], dtype=torch.long)

    train_loader = DataLoader(TensorDataset(X_train, train_cond), batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(TensorDataset(X_test, test_cond), batch_size=args.batch_size)
else:
    train_loader = DataLoader(TensorDataset(X_train), batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(TensorDataset(X_test), batch_size=args.batch_size)

print(f"Model: {args.model.upper()} | Train: {len(X_train)} cells, Test: {len(X_test)} cells, Features: {input_dim}")
if n_conditions > 0:
    print(f"Conditioning on '{args.condition_key}' with {n_conditions} categories")

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
LATENT_DIM = args.latent_dim

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

if args.model == "cvae":
    model = CVAE(input_dim, LATENT_DIM, n_conditions).to(device)
else:
    model = VAE(input_dim, LATENT_DIM).to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

# Loss tracking: 6 series
history = {
    "train_total": [], "train_recon": [], "train_kl": [],
    "val_total": [], "val_recon": [], "val_kl": [],
}

best_val_loss = float("inf")
model_prefix = args.model  # "vae" or "cvae"

for epoch in range(1, args.epochs + 1):
    beta = min(1.0, epoch / args.kl_anneal_epochs)

    # Train
    model.train()
    epoch_total, epoch_recon, epoch_kl = 0.0, 0.0, 0.0
    for batch_data in train_loader:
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

    # Validate
    model.eval()
    epoch_total, epoch_recon, epoch_kl = 0.0, 0.0, 0.0
    with torch.no_grad():
        for batch_data in test_loader:
            if args.model == "cvae":
                batch_x, batch_c = batch_data[0].to(device), batch_data[1].to(device)
                recon, mu, logvar = model(batch_x, batch_c)
            else:
                batch_x = batch_data[0].to(device)
                recon, mu, logvar = model(batch_x)
            loss, recon_loss, kl_loss = vae_loss(recon, batch_x, mu, logvar, beta)
            n = batch_x.size(0)
            epoch_total += loss.item() * n
            epoch_recon += recon_loss.item() * n
            epoch_kl += kl_loss.item() * n

    val_total = epoch_total / len(X_test)
    history["val_total"].append(val_total)
    history["val_recon"].append(epoch_recon / len(X_test))
    history["val_kl"].append(epoch_kl / len(X_test))

    # Best model checkpoint
    if val_total < best_val_loss:
        best_val_loss = val_total
        torch.save({
            "model_state_dict": model.state_dict(),
            "epoch": epoch,
            "val_loss": val_total,
            "model_type": args.model,
            "input_dim": input_dim,
            "latent_dim": LATENT_DIM,
            "n_conditions": n_conditions,
        }, out_dir / f"{model_prefix}_best_model.pt")

    print(f"Epoch {epoch:3d}/{args.epochs} | beta={beta:.3f} | "
          f"train={history['train_total'][-1]:.4f} (recon={history['train_recon'][-1]:.4f}, kl={history['train_kl'][-1]:.4f}) | "
          f"val={val_total:.4f} (recon={history['val_recon'][-1]:.4f}, kl={history['val_kl'][-1]:.4f})"
          + (" *" if val_total <= best_val_loss else ""))

# Save last model
torch.save({
    "model_state_dict": model.state_dict(),
    "epoch": args.epochs,
    "val_loss": history["val_total"][-1],
    "model_type": args.model,
    "input_dim": input_dim,
    "latent_dim": LATENT_DIM,
    "n_conditions": n_conditions,
}, out_dir / f"{model_prefix}_last_model.pt")
print(f"Best model saved to {out_dir / f'{model_prefix}_best_model.pt'} (val_loss={best_val_loss:.4f})")
print(f"Last model saved to {out_dir / f'{model_prefix}_last_model.pt'}")

# ---------------------------------------------------------------------------
# Loss curves — 3-panel figure
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
epochs_range = range(1, len(history["train_total"]) + 1)

panels = [
    ("Total Loss", "train_total", "val_total"),
    ("Reconstruction Loss", "train_recon", "val_recon"),
    ("KL Loss", "train_kl", "val_kl"),
]
for ax, (title, train_key, val_key) in zip(axes, panels):
    ax.plot(epochs_range, history[train_key], label="Train")
    ax.plot(epochs_range, history[val_key], label="Val")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)

fig.suptitle(f"{args.model.upper()} Loss Curves", fontsize=14, y=1.02)
fig.tight_layout()

for ext in ["png", "pdf"]:
    path = out_dir / f"{model_prefix}_loss_curves.{ext}"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Loss curves saved to {path}")
plt.close(fig)

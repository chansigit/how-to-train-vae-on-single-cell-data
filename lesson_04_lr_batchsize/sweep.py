"""Lesson 4: LR × Batch Size sweep for CVAE (onehot batch conditioning).

Trains 35 CVAE models across a grid of 7 learning rates × 5 batch sizes
with early stopping.  Saves per-run checkpoints + loss curves and a final
summary heatmap.
"""

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from torch.utils.data import DataLoader, TensorDataset
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from models import CVAE, vae_loss

# ---------------------------------------------------------------------------
# Sweep grid & constants
# ---------------------------------------------------------------------------
LR_VALUES = [2**-i for i in range(6, 13)]  # 2^-6 … 2^-12
BS_VALUES = [64, 128, 512, 2048, 20480]
MAX_EPOCHS = 100
KL_ANNEAL_EPOCHS = 50
LATENT_DIM = 20
PATIENCE = 10
WARMUP_EPOCHS = 5

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "processed" / "train_only"
OUT_DIR = Path(__file__).resolve().parent / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Per-run training
# ---------------------------------------------------------------------------
def train_one(lr, batch_size, X_train, cond_train, X_test, cond_test, device):
    prefix = f"lr{lr:.2e}_bs{batch_size}"
    print(f"\n{'='*60}")
    print(f"  {prefix}  (lr={lr:.6f}, bs={batch_size})")
    print(f"{'='*60}")

    train_loader = DataLoader(
        TensorDataset(X_train, cond_train),
        batch_size=batch_size, shuffle=True,
    )
    test_loader = DataLoader(
        TensorDataset(X_test, cond_test),
        batch_size=batch_size,
    )

    input_dim = X_train.shape[1]
    n_conditions = int(cond_train.max().item()) + 1
    model = CVAE(input_dim, LATENT_DIM, n_conditions).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history = {
        "train_total": [], "train_recon": [], "train_kl": [],
        "val_total": [], "val_recon": [], "val_kl": [],
    }

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = None
    patience_counter = 0
    stopped_early = False

    for epoch in range(1, MAX_EPOCHS + 1):
        beta = min(1.0, epoch / KL_ANNEAL_EPOCHS)

        # --- Train ---
        model.train()
        t_total, t_recon, t_kl = 0.0, 0.0, 0.0
        for batch_x, batch_c in train_loader:
            batch_x, batch_c = batch_x.to(device), batch_c.to(device)
            recon, mu, logvar = model(batch_x, batch_c)
            loss, recon_loss, kl_loss = vae_loss(recon, batch_x, mu, logvar, beta)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            n = batch_x.size(0)
            t_total += loss.item() * n
            t_recon += recon_loss.item() * n
            t_kl += kl_loss.item() * n

        history["train_total"].append(t_total / len(X_train))
        history["train_recon"].append(t_recon / len(X_train))
        history["train_kl"].append(t_kl / len(X_train))

        # --- Validate ---
        model.eval()
        v_total, v_recon, v_kl = 0.0, 0.0, 0.0
        with torch.no_grad():
            for batch_x, batch_c in test_loader:
                batch_x, batch_c = batch_x.to(device), batch_c.to(device)
                recon, mu, logvar = model(batch_x, batch_c)
                loss, recon_loss, kl_loss = vae_loss(recon, batch_x, mu, logvar, beta)
                n = batch_x.size(0)
                v_total += loss.item() * n
                v_recon += recon_loss.item() * n
                v_kl += kl_loss.item() * n

        val_total = v_total / len(X_test)
        history["val_total"].append(val_total)
        history["val_recon"].append(v_recon / len(X_test))
        history["val_kl"].append(v_kl / len(X_test))

        improved = val_total < best_val_loss
        if improved:
            best_val_loss = val_total
            best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        elif epoch > WARMUP_EPOCHS:
            patience_counter += 1

        marker = " *" if improved else ""
        print(f"  Epoch {epoch:3d}/{MAX_EPOCHS} | beta={beta:.3f} | "
              f"train={history['train_total'][-1]:.4f} | "
              f"val={val_total:.4f}{marker}")

        if patience_counter >= PATIENCE:
            stopped_early = True
            print(f"  Early stopping at epoch {epoch} (best={best_epoch})")
            break

    # --- Save best checkpoint ---
    torch.save({
        "model_state_dict": best_state,
        "epoch": best_epoch,
        "val_loss": best_val_loss,
        "model_type": "cvae",
        "input_dim": input_dim,
        "latent_dim": LATENT_DIM,
        "n_conditions": n_conditions,
        "lr": lr,
        "batch_size": batch_size,
    }, OUT_DIR / f"{prefix}_best_model.pt")

    # --- Save loss curves ---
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

    stop_info = f" (early stop @ {epoch})" if stopped_early else ""
    fig.suptitle(f"CVAE {prefix}{stop_info}", fontsize=14, y=1.02)
    fig.tight_layout()
    for ext in ["png", "pdf"]:
        fig.savefig(OUT_DIR / f"{prefix}_loss_curves.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {
        "lr": lr,
        "batch_size": batch_size,
        "best_val_loss": best_val_loss,
        "best_epoch": best_epoch,
        "stopped_early": stopped_early,
        "total_epochs": epoch,
    }


# ---------------------------------------------------------------------------
# Summary heatmaps
# ---------------------------------------------------------------------------
def plot_summary(results):
    lr_labels = [f"2^-{i}" for i in range(6, 13)]
    bs_labels = [str(b) for b in BS_VALUES]

    val_grid = np.full((len(LR_VALUES), len(BS_VALUES)), np.nan)
    epoch_grid = np.full((len(LR_VALUES), len(BS_VALUES)), np.nan)

    lr_index = {lr: i for i, lr in enumerate(LR_VALUES)}
    bs_index = {bs: i for i, bs in enumerate(BS_VALUES)}

    for r in results:
        i = lr_index[r["lr"]]
        j = bs_index[r["batch_size"]]
        val_grid[i, j] = r["best_val_loss"]
        epoch_grid[i, j] = r["best_epoch"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # Left: best val loss
    im1 = ax1.imshow(val_grid, cmap="RdYlGn_r", aspect="auto")
    ax1.set_xticks(range(len(bs_labels)))
    ax1.set_xticklabels(bs_labels)
    ax1.set_yticks(range(len(lr_labels)))
    ax1.set_yticklabels(lr_labels)
    ax1.set_xlabel("Batch Size")
    ax1.set_ylabel("Learning Rate")
    ax1.set_title("Best Validation Loss")
    for i in range(len(LR_VALUES)):
        for j in range(len(BS_VALUES)):
            if not np.isnan(val_grid[i, j]):
                ax1.text(j, i, f"{val_grid[i, j]:.4f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im1, ax=ax1, shrink=0.8)

    # Right: best epoch (convergence speed)
    im2 = ax2.imshow(epoch_grid, cmap="YlOrRd", aspect="auto")
    ax2.set_xticks(range(len(bs_labels)))
    ax2.set_xticklabels(bs_labels)
    ax2.set_yticks(range(len(lr_labels)))
    ax2.set_yticklabels(lr_labels)
    ax2.set_xlabel("Batch Size")
    ax2.set_ylabel("Learning Rate")
    ax2.set_title("Best Epoch (convergence speed)")
    for i in range(len(LR_VALUES)):
        for j in range(len(BS_VALUES)):
            if not np.isnan(epoch_grid[i, j]):
                ax2.text(j, i, f"{int(epoch_grid[i, j])}", ha="center", va="center", fontsize=8)
    fig.colorbar(im2, ax=ax2, shrink=0.8)

    fig.suptitle("CVAE (onehot) — LR × Batch Size Sweep", fontsize=14, y=1.02)
    fig.tight_layout()
    for ext in ["png", "pdf"]:
        fig.savefig(OUT_DIR / f"sweep_summary.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Summary heatmaps saved to {OUT_DIR}/sweep_summary.png/pdf")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load data once
    print(f"Loading data from {DATA_DIR}/")
    train_data = torch.load(DATA_DIR / "train.pt", weights_only=False)
    test_data = torch.load(DATA_DIR / "test.pt", weights_only=False)
    metadata = json.loads((DATA_DIR / "metadata.json").read_text())

    X_train = train_data["X"]
    X_test = test_data["X"]

    donor_categories = metadata["donor_categories"]
    cat_to_idx = {c: i for i, c in enumerate(donor_categories)}
    cond_train = torch.tensor([cat_to_idx[c] for c in train_data["donor"]], dtype=torch.long)
    cond_test = torch.tensor([cat_to_idx[c] for c in test_data["donor"]], dtype=torch.long)

    print(f"Train: {len(X_train)} cells | Test: {len(X_test)} cells | "
          f"Genes: {X_train.shape[1]} | Donors: {len(donor_categories)}")
    print(f"Grid: {len(LR_VALUES)} LRs × {len(BS_VALUES)} BSs = {len(LR_VALUES)*len(BS_VALUES)} runs\n")

    # Run sweep
    results = []
    for lr in LR_VALUES:
        for bs in BS_VALUES:
            result = train_one(lr, bs, X_train, cond_train, X_test, cond_test, device)
            results.append(result)

    # Save CSV
    csv_path = OUT_DIR / "sweep_results.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["lr", "batch_size", "best_val_loss",
                                                "best_epoch", "stopped_early", "total_epochs"])
        writer.writeheader()
        writer.writerows(results)
    print(f"\nSweep results saved to {csv_path}")

    # Print summary table
    print(f"\n{'lr':>12s}  {'bs':>6s}  {'val_loss':>10s}  {'best_ep':>7s}  {'stopped':>7s}  {'tot_ep':>6s}")
    print("-" * 60)
    for r in results:
        print(f"{r['lr']:12.6f}  {r['batch_size']:6d}  {r['best_val_loss']:10.4f}  "
              f"{r['best_epoch']:7d}  {str(r['stopped_early']):>7s}  {r['total_epochs']:6d}")

    # Summary heatmaps
    plot_summary(results)


if __name__ == "__main__":
    main()

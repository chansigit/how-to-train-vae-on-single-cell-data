"""Lesson 5: Train CVAE with NB loss on raw counts.

Uses the same encoder input (log-normalized expression + onehot batch)
as the MSE CVAE, but the decoder outputs NB parameters (mu, theta)
and training loss is negative NB log-likelihood on raw counts.

Hyperparams match the best config from Lesson 4: LR=2^-8, BS=64.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from torch.utils.data import DataLoader, TensorDataset
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from models import CVAE_NB, nb_loss

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DATA_DIR = Path(__file__).resolve().parent / "data"
OUT_DIR = Path(__file__).resolve().parent / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

LR = 2**-8  # 3.9e-3
BATCH_SIZE = 64
MAX_EPOCHS = 100
KL_ANNEAL_EPOCHS = 50
LATENT_DIM = 20
PATIENCE = 10
WARMUP_EPOCHS = 5


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ------------------------------------------------------------------
    # Load data
    # ------------------------------------------------------------------
    print(f"Loading data from {DATA_DIR}/")
    train_data = torch.load(DATA_DIR / "train_counts.pt", weights_only=False)
    test_data = torch.load(DATA_DIR / "test_counts.pt", weights_only=False)
    metadata = json.loads((DATA_DIR / "metadata.json").read_text())

    X_log_train = train_data["X_log"]
    X_counts_train = train_data["X_counts"]
    log_lib_train = train_data["log_library"]

    X_log_test = test_data["X_log"]
    X_counts_test = test_data["X_counts"]
    log_lib_test = test_data["log_library"]

    donor_categories = metadata["donor_categories"]
    cat_to_idx = {c: i for i, c in enumerate(donor_categories)}
    n_conditions = len(donor_categories)

    cond_train = torch.tensor(
        [cat_to_idx[c] for c in train_data["donor"]], dtype=torch.long
    )
    cond_test = torch.tensor(
        [cat_to_idx[c] for c in test_data["donor"]], dtype=torch.long
    )

    input_dim = X_log_train.shape[1]
    print(f"Train: {len(X_log_train)} cells | Test: {len(X_log_test)} cells | "
          f"Genes: {input_dim} | Donors: {n_conditions}")

    # ------------------------------------------------------------------
    # DataLoaders
    # ------------------------------------------------------------------
    train_loader = DataLoader(
        TensorDataset(X_log_train, X_counts_train, log_lib_train, cond_train),
        batch_size=BATCH_SIZE, shuffle=True,
    )
    test_loader = DataLoader(
        TensorDataset(X_log_test, X_counts_test, log_lib_test, cond_test),
        batch_size=BATCH_SIZE,
    )

    # ------------------------------------------------------------------
    # Model + optimizer
    # ------------------------------------------------------------------
    model = CVAE_NB(input_dim, LATENT_DIM, n_conditions).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    print(f"LR={LR:.6f} | BS={BATCH_SIZE} | max_epochs={MAX_EPOCHS} | "
          f"patience={PATIENCE} | warmup={WARMUP_EPOCHS}")

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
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
        for batch_xlog, batch_xcounts, batch_lib, batch_c in train_loader:
            batch_xlog = batch_xlog.to(device)
            batch_xcounts = batch_xcounts.to(device)
            batch_lib = batch_lib.to(device)
            batch_c = batch_c.to(device)

            mu_x, theta, mu_z, logvar_z = model(batch_xlog, batch_c, batch_lib)
            loss, recon_loss, kl_loss = nb_loss(
                batch_xcounts, mu_x, theta, mu_z, logvar_z, beta
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            n = batch_xlog.size(0)
            t_total += loss.item() * n
            t_recon += recon_loss.item() * n
            t_kl += kl_loss.item() * n

        history["train_total"].append(t_total / len(X_log_train))
        history["train_recon"].append(t_recon / len(X_log_train))
        history["train_kl"].append(t_kl / len(X_log_train))

        # --- Validate ---
        model.eval()
        v_total, v_recon, v_kl = 0.0, 0.0, 0.0
        with torch.no_grad():
            for batch_xlog, batch_xcounts, batch_lib, batch_c in test_loader:
                batch_xlog = batch_xlog.to(device)
                batch_xcounts = batch_xcounts.to(device)
                batch_lib = batch_lib.to(device)
                batch_c = batch_c.to(device)

                mu_x, theta, mu_z, logvar_z = model(batch_xlog, batch_c, batch_lib)
                loss, recon_loss, kl_loss = nb_loss(
                    batch_xcounts, mu_x, theta, mu_z, logvar_z, beta
                )

                n = batch_xlog.size(0)
                v_total += loss.item() * n
                v_recon += recon_loss.item() * n
                v_kl += kl_loss.item() * n

        val_total = v_total / len(X_log_test)
        history["val_total"].append(val_total)
        history["val_recon"].append(v_recon / len(X_log_test))
        history["val_kl"].append(v_kl / len(X_log_test))

        improved = val_total < best_val_loss
        if improved:
            best_val_loss = val_total
            best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        elif epoch > WARMUP_EPOCHS:
            patience_counter += 1

        marker = " *" if improved else ""
        print(f"Epoch {epoch:3d}/{MAX_EPOCHS} | beta={beta:.3f} | "
              f"train={history['train_total'][-1]:.4f} | "
              f"val={val_total:.4f}{marker}")

        if patience_counter >= PATIENCE:
            stopped_early = True
            print(f"Early stopping at epoch {epoch} (best={best_epoch})")
            break

    # ------------------------------------------------------------------
    # Save checkpoint
    # ------------------------------------------------------------------
    torch.save({
        "model_state_dict": best_state,
        "epoch": best_epoch,
        "val_loss": best_val_loss,
        "model_type": "cvae_nb",
        "input_dim": input_dim,
        "latent_dim": LATENT_DIM,
        "n_conditions": n_conditions,
    }, OUT_DIR / "cvae_nb_best_model.pt")
    print(f"\nBest model saved to {OUT_DIR / 'cvae_nb_best_model.pt'} "
          f"(epoch={best_epoch}, val_loss={best_val_loss:.4f})")

    # ------------------------------------------------------------------
    # Loss curves — 3-panel figure
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    epochs_range = range(1, len(history["train_total"]) + 1)

    panels = [
        ("Total Loss (NB)", "train_total", "val_total"),
        ("Reconstruction Loss (-log NB)", "train_recon", "val_recon"),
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
    fig.suptitle(f"CVAE-NB Loss Curves (LR={LR:.4f}, BS={BATCH_SIZE}){stop_info}",
                 fontsize=14, y=1.02)
    fig.tight_layout()

    for ext in ["png", "pdf"]:
        path = OUT_DIR / f"cvae_nb_loss_curves.{ext}"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"Loss curves saved to {path}")
    plt.close(fig)

    print("\nDone.")


if __name__ == "__main__":
    main()

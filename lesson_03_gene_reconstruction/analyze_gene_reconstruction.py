"""Lesson 3: Per-gene reconstruction quality of CVAE (onehot).

Evaluates which genes are reconstructed well vs. poorly on the held-out
test set. Outputs:
  - gene_reconstruction.csv  — all genes ranked by Pearson r
  - correlation_histogram.png/pdf — distribution of per-gene correlations
  - top100_genes.csv / bottom100_genes.csv — best/worst reconstructed
  - stdout analysis of why top/bottom genes behave as they do
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(description="Per-gene reconstruction analysis")
parser.add_argument("--data-dir", type=str, default=None,
                    help="Directory with test.pt, metadata.json, gene_names.txt")
parser.add_argument("--model-path", type=str, default=None,
                    help="Path to CVAE checkpoint")
parser.add_argument("--output-dir", type=str, default=None,
                    help="Output directory (default: <script_dir>/outputs)")
parser.add_argument("--prefix", type=str, default="",
                    help="Prefix for output filenames (e.g. 'filtered_')")
args = parser.parse_args()

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = Path(args.data_dir) if args.data_dir else ROOT / "data" / "processed" / "train_only"
MODEL_PATH = Path(args.model_path) if args.model_path else ROOT / "lesson_02_cvae_conditions" / "outputs" / "cvae_onehot_final_model.pt"
OUTPUT_DIR = Path(args.output_dir) if args.output_dir else Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
prefix = args.prefix

# ---------------------------------------------------------------------------
# Import shared model definitions
# ---------------------------------------------------------------------------
sys.path.insert(0, str(ROOT))
from models import CVAE_Cont  # noqa: E402


def compute_correlation(true_col, recon_col):
    """Compute Pearson and Spearman r, returning 0 for constant inputs."""
    if np.std(true_col) == 0 or np.std(recon_col) == 0:
        return 0.0, 0.0
    pr, _ = pearsonr(true_col, recon_col)
    sr, _ = spearmanr(true_col, recon_col)
    return pr, sr


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --- Load data ---
    test_data = torch.load(DATA_DIR / "test.pt", map_location="cpu")
    X_test = test_data["X"]
    donors_test = test_data["donor"]

    with open(DATA_DIR / "metadata.json") as f:
        metadata = json.load(f)
    donor_categories = metadata["donor_categories"]

    gene_names = (DATA_DIR / "gene_names.txt").read_text().strip().split("\n")
    assert len(gene_names) == X_test.shape[1], "gene_names length mismatch"

    n_cells, n_genes = X_test.shape
    n_donors = len(donor_categories)
    print(f"Data: {DATA_DIR}")
    print(f"Model: {MODEL_PATH}")
    print(f"Test set: {n_cells} cells, {n_genes} genes, {n_donors} donors")

    # --- Build onehot condition vectors ---
    donor_to_idx = {d: i for i, d in enumerate(donor_categories)}
    donor_indices = torch.tensor([donor_to_idx[d] for d in donors_test], dtype=torch.long)
    cond_onehot = torch.nn.functional.one_hot(donor_indices, n_donors).float()

    # --- Load model ---
    ckpt = torch.load(MODEL_PATH, map_location="cpu")
    model = CVAE_Cont(
        input_dim=ckpt["input_dim"],
        latent_dim=ckpt["latent_dim"],
        cond_dim=ckpt["cond_dim"],
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    # --- Deterministic reconstruction (using mu, no reparameterization) ---
    batch_size = 512
    recon_all = []

    with torch.no_grad():
        for start in range(0, n_cells, batch_size):
            end = min(start + batch_size, n_cells)
            X_batch = X_test[start:end].to(device)
            cond_batch = cond_onehot[start:end].to(device)

            enc_input = torch.cat([X_batch, cond_batch], dim=1)
            mu, _ = model.encoder(enc_input)

            dec_input = torch.cat([mu, cond_batch], dim=1)
            recon_batch = model.decoder(dec_input)

            recon_all.append(recon_batch.cpu())

    recon_all = torch.cat(recon_all, dim=0).numpy()
    X_true = X_test.numpy()

    # --- Per-gene metrics ---
    pearson_rs = np.zeros(n_genes)
    spearman_rs = np.zeros(n_genes)
    std_true = X_true.std(axis=0)
    mean_true = X_true.mean(axis=0)
    mean_recon = recon_all.mean(axis=0)
    rmse = np.sqrt(((recon_all - X_true) ** 2).mean(axis=0))
    frac_nonzero = (X_true > 0).mean(axis=0)

    # Relative RMSE: RMSE / mean(|true|)
    mean_abs_true = np.abs(X_true).mean(axis=0)
    rel_rmse = np.where(mean_abs_true > 1e-8, rmse / mean_abs_true, np.nan)

    for g in range(n_genes):
        pearson_rs[g], spearman_rs[g] = compute_correlation(X_true[:, g], recon_all[:, g])

    # --- Build and save full CSV ---
    df = pd.DataFrame({
        "gene": gene_names,
        "pearson_r": pearson_rs,
        "spearman_r": spearman_rs,
        "rmse": rmse,
        "relative_rmse": rel_rmse,
        "mean_true": mean_true,
        "mean_recon": mean_recon,
        "std_true": std_true,
        "frac_nonzero": frac_nonzero,
    })
    df = df.sort_values("pearson_r", ascending=False).reset_index(drop=True)

    csv_path = OUTPUT_DIR / f"{prefix}gene_reconstruction.csv"
    df.to_csv(csv_path, index=False, float_format="%.6f")
    print(f"\nSaved {len(df)} genes to {csv_path}")

    # --- Save top/bottom 100 ---
    top100 = df.head(100)
    bot100 = df.tail(100)
    top100.to_csv(OUTPUT_DIR / f"{prefix}top100_genes.csv", index=False, float_format="%.6f")
    bot100.to_csv(OUTPUT_DIR / f"{prefix}bottom100_genes.csv", index=False, float_format="%.6f")

    # --- Histogram of correlations ---
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].hist(df["pearson_r"], bins=50, edgecolor="black", alpha=0.8, color="#4C72B0")
    axes[0].set_xlabel("Pearson r")
    axes[0].set_ylabel("Number of genes")
    axes[0].set_title(f"Per-gene Pearson r ({n_genes} genes)")
    axes[0].axvline(df["pearson_r"].median(), color="red", ls="--",
                    label=f'median={df["pearson_r"].median():.3f}')
    axes[0].legend()

    axes[1].hist(df["spearman_r"], bins=50, edgecolor="black", alpha=0.8, color="#55A868")
    axes[1].set_xlabel("Spearman r")
    axes[1].set_ylabel("Number of genes")
    axes[1].set_title(f"Per-gene Spearman r ({n_genes} genes)")
    axes[1].axvline(df["spearman_r"].median(), color="red", ls="--",
                    label=f'median={df["spearman_r"].median():.3f}')
    axes[1].legend()

    plt.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUTPUT_DIR / f"{prefix}correlation_histogram.{ext}", dpi=150)
    plt.close()
    print(f"Saved {prefix}correlation_histogram.png/pdf")

    # --- Print top/bottom 10 ---
    display_cols = ["gene", "pearson_r", "spearman_r", "relative_rmse",
                    "mean_true", "std_true", "frac_nonzero"]

    print("\n=== Top 10 genes (highest Pearson r) ===")
    print(df[display_cols].head(10).to_string(index=False))

    print("\n=== Bottom 10 genes (lowest Pearson r) ===")
    print(df[display_cols].tail(10).to_string(index=False))

    # --- Analysis of top 100 vs bottom 100 ---
    print("\n" + "=" * 70)
    print("ANALYSIS: Why top 100 vs bottom 100 genes differ")
    print("=" * 70)

    for label, subset in [("Top 100", top100), ("Bottom 100", bot100)]:
        print(f"\n--- {label} ---")
        print(f"  Pearson r:      {subset['pearson_r'].min():.3f} – {subset['pearson_r'].max():.3f}  (median {subset['pearson_r'].median():.3f})")
        print(f"  Spearman r:     {subset['spearman_r'].min():.3f} – {subset['spearman_r'].max():.3f}  (median {subset['spearman_r'].median():.3f})")
        print(f"  Mean expression: {subset['mean_true'].min():.4f} – {subset['mean_true'].max():.4f}  (median {subset['mean_true'].median():.4f})")
        print(f"  Std expression:  {subset['std_true'].min():.4f} – {subset['std_true'].max():.4f}  (median {subset['std_true'].median():.4f})")
        print(f"  Frac nonzero:    {subset['frac_nonzero'].min():.4f} – {subset['frac_nonzero'].max():.4f}  (median {subset['frac_nonzero'].median():.4f})")
        print(f"  Relative RMSE:   median {subset['relative_rmse'].median():.4f}")

    # --- Correlation between gene stats and reconstruction quality ---
    print(f"\n--- Drivers of reconstruction quality (all {n_genes} genes) ---")
    valid = df.dropna(subset=["relative_rmse"])
    for stat_col in ["mean_true", "std_true", "frac_nonzero"]:
        r, _ = spearmanr(valid[stat_col], valid["pearson_r"])
        print(f"  Spearman(pearson_r, {stat_col:15s}) = {r:.3f}")


if __name__ == "__main__":
    main()

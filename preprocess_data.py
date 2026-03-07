"""Preprocess PBMC data for VAE training.

Supports two HVG selection modes to compare information leakage:
  train_only: select HVGs on training split only (no leakage)
  full:       select HVGs on the full dataset (leakage)
"""

import argparse
import json
from pathlib import Path

import numpy as np
import scipy.sparse
import scanpy as sc
import scvi
import torch


def to_dense(X):
    if scipy.sparse.issparse(X):
        return np.asarray(X.toarray(), dtype=np.float32)
    return np.array(X, dtype=np.float32)


def main():
    parser = argparse.ArgumentParser(description="Preprocess PBMC data for VAE training")
    parser.add_argument("--hvg-mode", choices=["train_only", "full"], default="train_only",
                        help="HVG selection strategy (default: train_only)")
    parser.add_argument("--n-hvgs", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default="data/processed")
    args = parser.parse_args()

    # ------------------------------------------------------------------
    # Load raw data
    # ------------------------------------------------------------------
    print("Loading dataset...")
    adata = scvi.data.pbmc_seurat_v4_cite_seq()
    if "protein_counts" in adata.obsm:
        del adata.obsm["protein_counts"]
    print(f"Raw data: {adata.n_obs} cells, {adata.n_vars} genes")

    cell_types_l1 = list(adata.obs["celltype.l1"].values)
    cell_types_l2 = list(adata.obs["celltype.l2"].values)
    donors = list(adata.obs["donor"].values)
    donor_categories = sorted(adata.obs["donor"].unique().tolist())

    # ------------------------------------------------------------------
    # 90/10 train/test split on raw counts
    # ------------------------------------------------------------------
    n = adata.n_obs
    perm = np.random.RandomState(args.seed).permutation(n)
    split = int(0.9 * n)
    train_idx, test_idx = perm[:split], perm[split:]

    adata_train = adata[train_idx].copy()
    adata_test = adata[test_idx].copy()

    # ------------------------------------------------------------------
    # HVG selection
    # ------------------------------------------------------------------
    if args.hvg_mode == "train_only":
        sc.pp.highly_variable_genes(adata_train, n_top_genes=args.n_hvgs, flavor="seurat_v3")
        hvg_mask = adata_train.var["highly_variable"]
    else:  # full
        sc.pp.highly_variable_genes(adata, n_top_genes=args.n_hvgs, flavor="seurat_v3")
        hvg_mask = adata.var["highly_variable"]

    gene_names = list(adata.var_names[hvg_mask])
    adata_train = adata_train[:, hvg_mask].copy()
    adata_test = adata_test[:, hvg_mask].copy()

    # ------------------------------------------------------------------
    # Normalize each split independently
    # ------------------------------------------------------------------
    sc.pp.normalize_total(adata_train)
    sc.pp.log1p(adata_train)
    sc.pp.normalize_total(adata_test)
    sc.pp.log1p(adata_test)

    print(f"After filtering: {adata_train.n_vars} genes, "
          f"Train: {adata_train.n_obs}, Test: {adata_test.n_obs}")

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------
    out = Path(args.output_dir) / args.hvg_mode
    out.mkdir(parents=True, exist_ok=True)

    train_ct_l1 = [cell_types_l1[i] for i in train_idx]
    test_ct_l1 = [cell_types_l1[i] for i in test_idx]
    train_ct_l2 = [cell_types_l2[i] for i in train_idx]
    test_ct_l2 = [cell_types_l2[i] for i in test_idx]
    train_donors = [donors[i] for i in train_idx]
    test_donors = [donors[i] for i in test_idx]

    # Per-cell QC metrics (from raw adata, before HVG/normalization)
    # log1p-transform nFeature and nCount to put them on comparable scale to pct_mt
    qc_cols = ["nFeature_RNA", "nCount_RNA", "pct_counts_mt"]
    log_cols = {"nFeature_RNA", "nCount_RNA"}
    cell_qc_all = np.column_stack([
        np.log1p(adata.obs[col].values.astype(np.float32)) if col in log_cols
        else adata.obs[col].values.astype(np.float32)
        for col in qc_cols
    ])
    train_cell_qc = torch.from_numpy(cell_qc_all[train_idx])
    test_cell_qc = torch.from_numpy(cell_qc_all[test_idx])

    torch.save({"X": torch.from_numpy(to_dense(adata_train.X)),
                "cell_types": train_ct_l1,
                "cell_types_l2": train_ct_l2,
                "donor": train_donors,
                "cell_qc": train_cell_qc}, out / "train.pt")
    torch.save({"X": torch.from_numpy(to_dense(adata_test.X)),
                "cell_types": test_ct_l1,
                "cell_types_l2": test_ct_l2,
                "donor": test_donors,
                "cell_qc": test_cell_qc}, out / "test.pt")

    (out / "gene_names.txt").write_text("\n".join(gene_names) + "\n")

    # ------------------------------------------------------------------
    # Per-batch QC stats (log1p for nFeature/nCount, raw for pct_mt)
    # ------------------------------------------------------------------
    qc_cols = ["nFeature_RNA", "nCount_RNA", "pct_counts_mt"]
    batch_qc_stats = {}
    for donor in donor_categories:
        mask = adata.obs["donor"] == donor
        means = []
        for col in qc_cols:
            val = float(adata.obs.loc[mask, col].mean())
            means.append(float(np.log1p(val)) if col in log_cols else val)
        batch_qc_stats[donor] = means
    print(f"Batch QC stats (log1p nFeature/nCount, raw pct_mt):")
    for d, v in batch_qc_stats.items():
        print(f"  {d}: {[f'{x:.2f}' for x in v]}")

    metadata = {
        "hvg_mode": args.hvg_mode,
        "n_hvgs": args.n_hvgs,
        "seed": args.seed,
        "n_train": adata_train.n_obs,
        "n_test": adata_test.n_obs,
        "n_genes": len(gene_names),
        "donor_categories": donor_categories,
        "batch_qc_stats": batch_qc_stats,
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

    print(f"Saved to {out}/")
    for k, v in metadata.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()

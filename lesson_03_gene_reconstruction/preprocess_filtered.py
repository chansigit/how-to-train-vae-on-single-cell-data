"""Preprocess PBMC data with improved gene selection for Lesson 3.

Changes from the original preprocess_data.py:
  1. Select more initial HVGs (3000) to have headroom after filtering
  2. Apply filter_human_sc_genes() to remove nonsense genes (predicted,
     non-coding, antisense, IG variable, hemoglobin, metallothionein)
  3. Apply a minimum mean expression cutoff to drop near-zero genes
  4. Keep top 2500 remaining HVGs (ranked by seurat_v3 variance score)
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import scipy.sparse
import scanpy as sc
import scvi
import torch

# Import filter_human_sc_genes from sjanpy
sys.path.insert(0, str(Path("/home/users/chensj16/s/projects/sjanpy")))
from sjanpy.genecraft import filter_human_sc_genes


def to_dense(X):
    if scipy.sparse.issparse(X):
        return np.asarray(X.toarray(), dtype=np.float32)
    return np.array(X, dtype=np.float32)


def main():
    parser = argparse.ArgumentParser(description="Preprocess PBMC data with filtered gene selection")
    parser.add_argument("--n-hvgs-initial", type=int, default=3000,
                        help="Initial HVG count before filtering (default: 3000)")
    parser.add_argument("--n-hvgs-final", type=int, default=2500,
                        help="Final HVG count after filtering (default: 2500)")
    parser.add_argument("--min-mean", type=float, default=0.02,
                        help="Min mean expression on log-normalized scale (default: 0.02)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Output directory (default: <script_dir>/data)")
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
    # 90/10 train/test split on raw counts (same seed as original)
    # ------------------------------------------------------------------
    n = adata.n_obs
    perm = np.random.RandomState(args.seed).permutation(n)
    split = int(0.9 * n)
    train_idx, test_idx = perm[:split], perm[split:]

    adata_train = adata[train_idx].copy()
    adata_test = adata[test_idx].copy()

    # ------------------------------------------------------------------
    # Step 1: Select initial HVGs on training split (no leakage)
    # ------------------------------------------------------------------
    sc.pp.highly_variable_genes(
        adata_train, n_top_genes=args.n_hvgs_initial, flavor="seurat_v3"
    )
    n_initial = adata_train.var["highly_variable"].sum()
    print(f"Step 1: {n_initial} initial HVGs selected (seurat_v3)")

    # ------------------------------------------------------------------
    # Step 2: Apply filter_human_sc_genes (masks nonsense from HVG list)
    # ------------------------------------------------------------------
    adata_train = filter_human_sc_genes(
        adata_train,
        remove_predicted=True,
        remove_non_coding=True,
        remove_antisense=True,
        remove_ig_var=True,
        remove_hb=True,
        remove_metallothionein=True,
        remove_histone=False,
        remove_mt_encoded=False,
        remove_ribo=False,
        mask_hvg_only=True,
    )
    n_after_filter = adata_train.var["highly_variable"].sum()
    n_removed = n_initial - n_after_filter
    print(f"Step 2: {n_removed} nonsense genes masked, {n_after_filter} HVGs remain")

    # ------------------------------------------------------------------
    # Step 3: Apply min mean expression cutoff
    # We need to compute mean on normalized data to match the scale.
    # Temporarily normalize a copy to compute means.
    # ------------------------------------------------------------------
    adata_train_norm = adata_train.copy()
    sc.pp.normalize_total(adata_train_norm)
    sc.pp.log1p(adata_train_norm)
    gene_means = np.asarray(adata_train_norm.X.mean(axis=0)).flatten()

    low_expr_mask = gene_means < args.min_mean
    low_and_hvg = low_expr_mask & adata_train.var["highly_variable"].values
    adata_train.var.loc[low_and_hvg, "highly_variable"] = False
    n_low_removed = low_and_hvg.sum()
    n_after_mean = adata_train.var["highly_variable"].sum()
    print(f"Step 3: {n_low_removed} low-expression genes removed (mean < {args.min_mean}), "
          f"{n_after_mean} HVGs remain")

    # ------------------------------------------------------------------
    # Step 4: Keep top N by seurat_v3 variance ranking
    # ------------------------------------------------------------------
    if n_after_mean > args.n_hvgs_final:
        # seurat_v3 stores ranking info in 'highly_variable_rank'
        hvg_df = adata_train.var[adata_train.var["highly_variable"]].copy()
        hvg_df = hvg_df.sort_values("highly_variable_rank")
        keep_genes = hvg_df.index[:args.n_hvgs_final]
        # Mask genes not in top N
        adata_train.var["highly_variable"] = False
        adata_train.var.loc[keep_genes, "highly_variable"] = True
        print(f"Step 4: Kept top {args.n_hvgs_final} HVGs by variance rank")
    else:
        print(f"Step 4: Only {n_after_mean} HVGs remain (< {args.n_hvgs_final}), keeping all")

    # ------------------------------------------------------------------
    # Subset to final HVGs
    # ------------------------------------------------------------------
    hvg_mask = adata_train.var["highly_variable"]
    gene_names = list(adata.var_names[hvg_mask])
    n_final = len(gene_names)
    print(f"\nFinal gene set: {n_final} genes")

    adata_train = adata_train[:, hvg_mask].copy()
    adata_test = adata_test[:, hvg_mask].copy()

    # ------------------------------------------------------------------
    # Normalize each split independently
    # ------------------------------------------------------------------
    sc.pp.normalize_total(adata_train)
    sc.pp.log1p(adata_train)
    sc.pp.normalize_total(adata_test)
    sc.pp.log1p(adata_test)

    print(f"Train: {adata_train.n_obs} cells, Test: {adata_test.n_obs} cells, "
          f"Genes: {adata_train.n_vars}")

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------
    out = Path(args.output_dir) if args.output_dir else Path(__file__).resolve().parent / "data"
    out.mkdir(parents=True, exist_ok=True)

    train_ct_l1 = [cell_types_l1[i] for i in train_idx]
    test_ct_l1 = [cell_types_l1[i] for i in test_idx]
    train_ct_l2 = [cell_types_l2[i] for i in train_idx]
    test_ct_l2 = [cell_types_l2[i] for i in test_idx]
    train_donors = [donors[i] for i in train_idx]
    test_donors = [donors[i] for i in test_idx]

    # Per-cell QC metrics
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

    # Per-batch QC stats
    batch_qc_stats = {}
    for donor in donor_categories:
        mask = adata.obs["donor"] == donor
        means = []
        for col in qc_cols:
            val = float(adata.obs.loc[mask, col].mean())
            means.append(float(np.log1p(val)) if col in log_cols else val)
        batch_qc_stats[donor] = means

    metadata = {
        "hvg_mode": "train_only",
        "n_hvgs_initial": args.n_hvgs_initial,
        "n_hvgs_final": n_final,
        "min_mean": args.min_mean,
        "gene_filtering": "filter_human_sc_genes (predicted, non-coding, antisense, IG_var, Hb, MT1/2)",
        "seed": args.seed,
        "n_train": adata_train.n_obs,
        "n_test": adata_test.n_obs,
        "n_genes": n_final,
        "donor_categories": donor_categories,
        "batch_qc_stats": batch_qc_stats,
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

    print(f"\nSaved to {out}/")
    for k, v in metadata.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()

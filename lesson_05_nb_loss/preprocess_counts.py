"""Preprocess raw counts for NB loss training.

Loads the same h5ad, subsets to the same 2000 genes and 90/10 split
as the original preprocessing, but saves both log-normalized expression
and raw counts (needed by the NB decoder).

Output keys in train_counts.pt / test_counts.pt:
  X_log        - float32, log1p(normalize_total(counts))  (same as train.pt['X'])
  X_counts     - float32, raw integer counts for NB loss target
  log_library  - float32 shape (n_cells,), log(sum of raw counts + 1)
  donor        - list of donor labels
  cell_types   - list of coarse cell type labels
  cell_types_l2 - list of detailed cell type labels
"""

import json
from pathlib import Path

import numpy as np
import scipy.sparse
import scanpy as sc
import scvi
import torch

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed" / "train_only"
OUT_DIR = Path(__file__).resolve().parent / "data"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
N_HVGS = 2000


def to_dense(X):
    if scipy.sparse.issparse(X):
        return np.asarray(X.toarray(), dtype=np.float32)
    return np.array(X, dtype=np.float32)


def main():
    # ------------------------------------------------------------------
    # Load gene list from existing preprocessing
    # ------------------------------------------------------------------
    gene_names = (DATA_DIR / "gene_names.txt").read_text().strip().split("\n")
    assert len(gene_names) == N_HVGS, f"Expected {N_HVGS} genes, got {len(gene_names)}"
    print(f"Loaded {len(gene_names)} gene names from {DATA_DIR / 'gene_names.txt'}")

    # Load existing train.pt for verification
    existing_train = torch.load(DATA_DIR / "train.pt", weights_only=False)

    # ------------------------------------------------------------------
    # Load raw data (same as preprocess_data.py)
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
    # Reproduce the same 90/10 split
    # ------------------------------------------------------------------
    n = adata.n_obs
    perm = np.random.RandomState(SEED).permutation(n)
    split = int(0.9 * n)
    train_idx, test_idx = perm[:split], perm[split:]

    # ------------------------------------------------------------------
    # Subset to the same genes
    # ------------------------------------------------------------------
    gene_mask = adata.var_names.isin(gene_names)
    assert gene_mask.sum() == N_HVGS, (
        f"Only {gene_mask.sum()}/{N_HVGS} genes found in adata"
    )
    # Reorder to match gene_names.txt order
    adata_sub = adata[:, gene_names].copy()

    # ------------------------------------------------------------------
    # Extract raw counts
    # ------------------------------------------------------------------
    counts_train = to_dense(adata_sub[train_idx].X)
    counts_test = to_dense(adata_sub[test_idx].X)

    # Verify they are integer-valued
    assert np.allclose(counts_train, np.round(counts_train)), "Train counts are not integers"
    assert np.allclose(counts_test, np.round(counts_test)), "Test counts are not integers"
    print(f"Raw counts — train: {counts_train.shape}, test: {counts_test.shape}")

    # ------------------------------------------------------------------
    # Compute log-normalized expression (same transform as preprocess_data.py)
    # Normalize each split independently, same as original
    # ------------------------------------------------------------------
    adata_train = adata_sub[train_idx].copy()
    adata_test = adata_sub[test_idx].copy()

    sc.pp.normalize_total(adata_train)
    sc.pp.log1p(adata_train)
    sc.pp.normalize_total(adata_test)
    sc.pp.log1p(adata_test)

    X_log_train = to_dense(adata_train.X)
    X_log_test = to_dense(adata_test.X)

    # ------------------------------------------------------------------
    # Verify X_log matches existing train.pt['X']
    # ------------------------------------------------------------------
    existing_X = existing_train["X"].numpy()
    max_diff = np.abs(X_log_train - existing_X).max()
    mean_diff = np.abs(X_log_train - existing_X).mean()
    print(f"Verification vs existing train.pt['X']: max_diff={max_diff:.2e}, mean_diff={mean_diff:.2e}")
    assert max_diff < 1e-5, f"X_log does not match existing train.pt['X']! max_diff={max_diff}"
    print("PASSED: X_log matches existing train.pt['X']")

    # ------------------------------------------------------------------
    # Compute log_library = log(sum_of_raw_counts + 1) per cell
    # ------------------------------------------------------------------
    log_library_train = np.log(counts_train.sum(axis=1) + 1).astype(np.float32)
    log_library_test = np.log(counts_test.sum(axis=1) + 1).astype(np.float32)

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------
    train_ct_l1 = [cell_types_l1[i] for i in train_idx]
    test_ct_l1 = [cell_types_l1[i] for i in test_idx]
    train_ct_l2 = [cell_types_l2[i] for i in train_idx]
    test_ct_l2 = [cell_types_l2[i] for i in test_idx]
    train_donors = [donors[i] for i in train_idx]
    test_donors = [donors[i] for i in test_idx]

    torch.save({
        "X_log": torch.from_numpy(X_log_train),
        "X_counts": torch.from_numpy(counts_train),
        "log_library": torch.from_numpy(log_library_train),
        "donor": train_donors,
        "cell_types": train_ct_l1,
        "cell_types_l2": train_ct_l2,
    }, OUT_DIR / "train_counts.pt")

    torch.save({
        "X_log": torch.from_numpy(X_log_test),
        "X_counts": torch.from_numpy(counts_test),
        "log_library": torch.from_numpy(log_library_test),
        "donor": test_donors,
        "cell_types": test_ct_l1,
        "cell_types_l2": test_ct_l2,
    }, OUT_DIR / "test_counts.pt")

    metadata = {
        "n_train": len(train_idx),
        "n_test": len(test_idx),
        "n_genes": N_HVGS,
        "donor_categories": donor_categories,
        "seed": SEED,
    }
    (OUT_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

    print(f"\nSaved to {OUT_DIR}/")
    print(f"  train_counts.pt: {len(train_idx)} cells")
    print(f"  test_counts.pt:  {len(test_idx)} cells")
    print(f"  X_counts range: [{counts_train.min():.0f}, {counts_train.max():.0f}]")
    print(f"  log_library range: [{log_library_train.min():.2f}, {log_library_train.max():.2f}]")


if __name__ == "__main__":
    main()

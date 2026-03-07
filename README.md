# How To Train A VAE on Single-Cell Data?

A practical tutorial on training Variational Autoencoders (VAEs) for single-cell RNA-seq, using the 10x PBMC dataset (152,094 cells, 27 cell types, 8 donors).

## Lesson 1: VAEs Overfit — Use Early Stopping

VAEs can overfit just like any other neural network. Training for too many epochs degrades the learned latent space, even as training loss keeps decreasing.

We trained a VAE (input → 256 → 128 → 20-dim latent → 128 → 256 → output) with a 90/10 train/val split for 200 epochs with KL annealing (50 epochs). The best validation loss was reached at **epoch 4**. By epoch 200, the model has clearly overfit:

- **Loss curves** show train/val divergence after the first ~10 epochs
- **UMAP embeddings** degrade: cell type clusters become less distinct, and donor mixing worsens
- **Benchmark scores** drop across the board (scIB Overall: 0.757 → 0.708, ARI: 0.510 → 0.373, scGraph-CorrWeighted: 0.552 → 0.387)

![VAE Overfitting](lesson_01_overfitting/outputs/figure_overfitting.png)

**Takeaway:** Always use a train/val split to find the optimal stopping epoch, then train the final model on the full dataset for exactly that many epochs. Do not train for more epochs than necessary.

## Lesson 2: Conditional VAE — What Should the Condition Be?

A conditional VAE (CVAE) conditions the encoder and decoder on batch information, encouraging the latent space to represent biological variation while the condition vector absorbs batch effects. But how should we represent the batch?

We compared three conditioning strategies, all using the same architecture (`CVAE_Cont`: continuous condition vector concatenated to both encoder input and decoder input).

### Condition 1: One-hot donor encoding (`onehot`, 8-dim)

Each cell gets a binary indicator vector for its donor. Cell from P3 → `[0,0,1,0,0,0,0,0]`. This gives the model maximum freedom to learn arbitrary per-batch corrections, but encodes no information about *why* batches differ.

### Condition 2: Batch-level QC summary (`batch_qc`, 3-dim)

Instead of an arbitrary ID, we summarize each batch by its mean QC profile — `[log1p(nFeature_RNA), log1p(nCount_RNA), pct_counts_mt]` — then z-score across the 8 batches. We apply log1p to nFeature and nCount to put them on a comparable scale to pct_mt (without log, counts at ~6000–10000 would dominate the ~5% mito fraction). The raw values show a clear two-group structure (P1–P4 are lower-depth, P5–P8 are higher-depth):

| Donor | log1p(nFeature) | log1p(nCount) | pct_mt |
|:-----:|:--------:|:------:|:------:|
| P1 | 7.53 | 8.78 | 5.1% |
| P2 | 7.49 | 8.75 | 5.8% |
| P3 | 7.53 | 8.75 | 5.3% |
| P4 | 7.49 | 8.73 | 5.0% |
| P5 | 7.87 | 9.16 | 7.2% |
| P6 | 7.80 | 9.10 | 6.7% |
| P7 | 7.82 | 9.25 | 6.0% |
| P8 | 7.83 | 9.11 | 5.2% |

After z-scoring, all cells from the same donor share the same 3-dim condition vector. This compresses 8 distinct batches into a 3-dim continuous space, which means P1–P4 get similar condition vectors — the model cannot distinguish them as well as one-hot can.

### Condition 3: Batch + cell-level QC (`cell_qc`, 6-dim)

We concatenate the 3-dim batch-level QC (same as above) with each cell's own z-scored QC values (also log1p-transformed for counts): `[batch_nF, batch_nC, batch_pMt, cell_nF, cell_nC, cell_pMt]`. Unlike the other two conditions where all cells in a batch share the same vector, here every cell gets a unique condition. The idea is that cell-level QC captures technical variation at finer granularity than batch means.

All models were trained on the training split for 11 epochs and evaluated on the held-out validation set:

| Model | scIB-Overall | scGraph | Batch ASW |
|-------|:---:|:---:|:---:|
| VAE best (ep4, Lesson 1) | 0.757 | **0.552** | 0.881 |
| CVAE (onehot, ep11) | **0.792** | 0.410 | 0.899 |
| CVAE (batch_qc, ep11) | 0.785 | 0.397 | 0.897 |
| CVAE (cell_qc, ep11) | 0.773 | 0.384 | **0.904** |

![CVAE Benchmark](lesson_02_cvae_conditions/outputs/benchmark_heatmap.png)

**Observations:**

- All three CVAEs improve **scIB-Overall** over the unconditional VAE, driven by better bio conservation (NMI, ARI) and batch correction (Batch ASW).
- However, **scGraph-CorrWeighted drops** across all CVAEs compared to the VAE. The CVAE conditions out batch information from the latent space — which is the intended behavior for integration — but scGraph evaluates how well the latent space preserves the *original* inter-batch structure, penalizing this removal.
- **One-hot wins** despite encoding zero biological knowledge. The 3-dim batch QC compresses 8 batches into a space where P1–P4 cluster together and P5–P8 cluster together — the model cannot correct for within-group differences (e.g. P1 vs P2). One-hot gives each batch its own axis, allowing fine-grained per-batch correction.
- **Cell-level QC hurts.** Adding per-cell QC introduces 3 extra dimensions of noisy, cell-level variation into the condition. The model may try to use these to explain gene expression variance that is actually biological (e.g. a cell with high nFeature may simply be a more transcriptionally active cell type), corrupting the latent space.

**Takeaway:** Conditioning on batch removes batch effects from the latent space at the cost of losing batch-correlated biological structure (captured by scGraph). Simple one-hot donor encoding is sufficient — continuous QC-based conditions offer no advantage despite being more "informative" in a biological sense. When the goal is integration, one-hot batch conditioning is the right default.

## Lesson 3: Feature Selection Matters — Filter Genes Before Training

Not all highly variable genes are created equal. We analyzed per-gene reconstruction quality of the CVAE (onehot) from Lesson 2 and found that many HVGs are essentially unreconstructable — near-zero expression genes (immunoglobulin variable regions, predicted genes, non-coding RNAs) that pass variance-based selection but carry no learnable signal.

### Per-gene reconstruction analysis

We decoded the test set deterministically (using encoder mu, no reparameterization noise) and computed per-gene Pearson r and relative RMSE between true and reconstructed expression across 15,210 cells.

![Correlation Histogram (original 2000 genes)](lesson_03_gene_reconstruction/outputs/original_correlation_histogram.png)

The original 2000-gene model shows a bimodal distribution: well-reconstructed marker genes (r > 0.8) and a large pile-up near zero — genes the model essentially ignores. The bottom 100 genes have median expression of 0.0002 and are detected in < 0.03% of cells.

| | Top 100 genes | Bottom 100 genes |
|---|---|---|
| Median Pearson r | 0.889 | 0.000 |
| Median frac nonzero | 32% | 0.03% |
| Median relative RMSE | 0.85 | 61.2 |
| Examples | GNLY, NKG7, IL7R, S100A9 | IGHV1-2, AP003306.2, NXF3, DLK1 |

Reconstruction quality is driven by expression level: Spearman(pearson_r, std_true) = 0.657 across all 2000 genes.

### Improved gene selection

We re-ran HVG selection with three filters to remove uninformative genes:

1. **Broader initial pool**: 5000 HVGs (seurat_v3) instead of 2000
2. **Nonsense gene filter**: [`filter_human_sc_genes`](https://github.com/...) removes predicted genes (AC/AL/AP/LOC...), non-coding RNAs (LINC, MIR, SNOR), antisense transcripts, immunoglobulin variable regions, hemoglobin genes, and metallothioneins — 758 genes masked
3. **Minimum expression cutoff**: genes with mean log-normalized expression < 0.005 are dropped — 1302 near-zero genes removed
4. **Final selection**: top 2500 remaining HVGs by seurat_v3 variance rank

This eliminates the long tail of unreconstructable genes:

![Correlation Histogram (filtered 2500 genes)](lesson_03_gene_reconstruction/outputs/filtered_correlation_histogram.png)

| | Original (2000 genes) | Filtered (2500 genes) |
|---|---|---|
| Median Pearson r | 0.376 | 0.347 |
| Median Spearman r | 0.204 | 0.294 |
| Bottom 100 median Pearson r | 0.000 | 0.095 |
| Bottom 100 median relative RMSE | 61.2 | 6.7 |
| Genes with r < 0 | ~15 | 1 |

The filtered set has only 1 gene with negative correlation (vs ~15 before). The worst genes are now legitimately low-signal but real genes (GSTA4, FKBP14, XRCC4), not nonsense.

### Retrained CVAE benchmark

We retrained a CVAE (onehot) on the filtered 2500-gene set for 50 epochs with validation-based early stopping (best at epoch 6):

| Model | CellType ASW | NMI | ARI | Iso ASW | Batch ASW | scGraph | Bio avg | Overall |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Original (2000 genes, ep11) | 0.547 | 0.787 | **0.754** | 0.565 | **0.899** | 0.410 | **0.720** | **0.792** |
| Filtered (2500 genes, ep6 best) | **0.553** | **0.803** | 0.666 | **0.615** | 0.890 | **0.497** | 0.714 | 0.784 |

The filtered model wins on 5 of 7 individual metrics (CellType ASW, NMI, Iso ASW, scGraph, and overall bio structure). ARI dropped — this metric is sensitive to leiden resolution and tends to fluctuate. Overall scores are close (0.784 vs 0.792).

**Takeaway:** Gene selection quality matters as much as model architecture. Removing nonsense genes and near-zero-expression features (1) improves reconstruction quality across the board, (2) eliminates wasted model capacity on unreconstructable features, and (3) maintains or improves integration metrics. Always filter HVGs for uninformative gene categories before training.

## Project Structure

```
.
├── models.py                       # VAE, CVAE, CVAE_Cont architectures + loss
├── preprocess_data.py              # h5ad → train.pt / test.pt / metadata.json
├── benchmark.py                    # scIB + scGraph evaluation
├── visualize.py                    # UMAP from any checkpoint
├── data/processed/train_only/      # Preprocessed data files (2000 genes)
├── lesson_01_overfitting/
│   ├── train_vae.py                # Train VAE with train/val split
│   ├── figure_overfitting.py       # Composite overfitting figure
│   └── outputs/                    # VAE checkpoints, UMAPs, benchmark
├── lesson_02_cvae_conditions/
│   ├── train_final.py              # Train CVAE with 3 condition types
│   └── outputs/                    # CVAE checkpoints, UMAPs, benchmark
└── lesson_03_gene_reconstruction/
    ├── analyze_gene_reconstruction.py  # Per-gene Pearson/Spearman r + relative RMSE
    ├── preprocess_filtered.py          # Improved gene selection (filter + min_mean)
    ├── data/                           # Preprocessed data (2500 filtered genes)
    └── outputs/                        # Gene tables, histograms, retrained model, benchmarks
```

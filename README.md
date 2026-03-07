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

## Project Structure

```
.
├── models.py                       # VAE, CVAE, CVAE_Cont architectures + loss
├── preprocess_data.py              # h5ad → train.pt / test.pt / metadata.json
├── benchmark.py                    # scIB + scGraph evaluation
├── visualize.py                    # UMAP from any checkpoint
├── data/processed/train_only/      # Preprocessed data files
├── lesson_01_overfitting/
│   ├── train_vae.py                # Train VAE with train/val split
│   ├── figure_overfitting.py       # Composite overfitting figure
│   └── outputs/                    # VAE checkpoints, UMAPs, benchmark
└── lesson_02_cvae_conditions/
    ├── train_final.py              # Train CVAE with 3 condition types
    └── outputs/                    # CVAE checkpoints, UMAPs, benchmark
```

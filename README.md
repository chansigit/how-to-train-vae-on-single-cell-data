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

We compared three conditioning strategies, all using the same CVAE architecture (CVAE_Cont: continuous condition vector concatenated to both encoder input and decoder input):

| Condition type | Dim | Description |
|----------------|:---:|-------------|
| **onehot** | 8 | One-hot donor ID |
| **batch_qc** | 3 | Z-scored per-batch mean QC stats (nFeature_RNA, nCount_RNA, pct_counts_mt) |
| **cell_qc** | 6 | cat(batch_qc, z-scored per-cell QC) |

All models were trained on the training split for 11 epochs and evaluated on the held-out validation set:

| Model | scIB-Overall | scGraph | Batch ASW |
|-------|:---:|:---:|:---:|
| VAE best (ep4, Lesson 1) | 0.757 | **0.552** | 0.881 |
| CVAE (onehot, ep11) | **0.781** | 0.435 | 0.900 |
| CVAE (batch_qc, ep11) | 0.778 | 0.407 | 0.896 |
| CVAE (cell_qc, ep11) | 0.774 | 0.390 | **0.904** |

![CVAE Benchmark](lesson_02_cvae_conditions/outputs/benchmark_heatmap.png)

**Observations:**

- All three CVAEs improve **scIB-Overall** over the unconditional VAE, driven by better bio conservation (NMI, ARI) and batch correction (Batch ASW).
- However, **scGraph-CorrWeighted drops** across all CVAEs compared to the VAE. The CVAE conditions out batch information from the latent space — which is the intended behavior for integration — but scGraph evaluates how well the latent space preserves the *original* inter-batch structure, penalizing this removal.
- Among CVAEs, **one-hot conditioning is the simplest and best**. The 3-dim continuous batch QC summary loses discriminative power (8 batches compressed to 3 dims), and adding per-cell QC (6-dim) introduces noise that hurts bio conservation without helping batch correction.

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

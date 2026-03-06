# How To Train A VAE on Single-Cell Data?

A practical tutorial on training Variational Autoencoders (VAEs) for single-cell RNA-seq, using the 10x PBMC dataset (152,094 cells, 27 cell types, 8 donors).

## Lesson 1: VAEs Overfit — Use Early Stopping

VAEs can overfit just like any other neural network. Training for too many epochs degrades the learned latent space, even as training loss keeps decreasing.

We trained a VAE (input → 256 → 128 → 20-dim latent → 128 → 256 → output) with a 90/10 train/val split for 200 epochs with KL annealing (50 epochs). The best validation loss was reached at **epoch 4**. By epoch 200, the model has clearly overfit:

- **Loss curves** show train/val divergence after the first ~10 epochs
- **UMAP embeddings** degrade: cell type clusters become less distinct, and donor mixing worsens
- **Benchmark scores** drop across the board (scIB Overall: 0.757 → 0.708, ARI: 0.510 → 0.373, scGraph-CorrWeighted: 0.552 → 0.387)

![VAE Overfitting](data/processed/train_only/figure_overfitting.png)

**Takeaway:** Always use a train/val split to find the optimal stopping epoch, then train the final model on the full dataset for exactly that many epochs. Do not train for more epochs than necessary.

## Files

| File | Description |
|------|-------------|
| `preprocess_data.py` | Convert PBMC h5ad → train.pt / test.pt / metadata.json |
| `models.py` | VAE and CVAE architectures |
| `train_vae.py` | Train with train/val split (model selection) |
| `benchmark.py` | scIB + scGraph evaluation |
| `visualize.py` | UMAP visualization of latent space |
| `figure_overfitting.py` | Generate the composite overfitting figure |

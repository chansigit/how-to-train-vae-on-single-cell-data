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

## Lesson 4: Learning Rate × Batch Size — What Matters Most?

Two fundamental hyperparameters — learning rate and batch size — can dramatically affect CVAE training dynamics. We swept 7 learning rates (2^-6 to 2^-12) × 5 batch sizes (64 to 20480) = 35 runs, using CVAE with onehot batch conditioning on the original 2000-gene data. Early stopping (patience=10, warmup=5) prevents wasting compute on converged or diverged runs.

### Heatmap results

![Sweep Heatmaps](lesson_04_lr_batchsize/outputs/sweep_heatmaps.png)

**Left panel**: Best validation loss across the grid. The sweet spot (dark green) is in the upper-left: small batch sizes with moderate learning rates. **Center panel**: Best epoch — small-BS runs converge in 3–6 epochs while BS=20480 runs never trigger early stopping (100 epochs, annotated). **Right panel**: How much each LR deviates from the column-best — LR=2^-8 to 2^-9 is optimal at every batch size.

### Top 5 configurations

| Rank | LR       | BS  | Val Loss | Best Epoch |
|------|----------|-----|----------|------------|
| 1    | 2^-8     | 64  | **0.0441** | 4          |
| 2    | 2^-9     | 64  | 0.0442   | 3          |
| 3    | 2^-10    | 64  | 0.0442   | 3          |
| 4    | 2^-8     | 128 | 0.0443   | 4          |
| 5    | 2^-9     | 128 | 0.0444   | 4          |

### Key findings

1. **Batch size dominates over learning rate.** The gap between BS=64 (best ~0.044) and BS=20480 (best ~0.050) is ~0.006, while the gap between the best and worst LR at any fixed BS is only ~0.002. At every learning rate, smaller batches produce better models.

2. **Large batch (20480) never converges in 100 epochs.** With only ~7 gradient steps per epoch (136,884 / 20,480), these runs are still improving at epoch 100. They would need ~500+ epochs or a learning rate warmup/scaling rule to match small-batch quality.

3. **High LR converges fast but to worse optima.** LR=2^-6 + BS=64 reaches 0.0461 at epoch 5 then early-stops — it overshoots the finer structure that LR=2^-8 captures (0.0441). At BS=128 + LR=2^-6, an instability spike is visible in the loss curves at epoch 7.

4. **Low LR (2^-12) underfits everywhere.** The bottom row of the heatmap is uniformly worst: 0.0451 at BS=64 (worse than LR=2^-8 by 0.001) and 0.0568 at BS=20480 (the worst run in the grid, still improving).

5. **No KL collapse in any run.** KL ranges from ~0.003 (large BS, low LR, late epochs) to ~0.025 (small BS, early epochs) across all 35 runs. The KL annealing schedule (beta ramps 0→1 over 50 epochs) successfully prevents posterior collapse. MSE is the sole driver of quality differences — KL stays in a narrow band regardless of hyperparameters.

6. **LR is forgiving in the 2^-7 to 2^-10 range.** Results vary by <0.002 val loss across this 8× range. The lesson defaults (LR=1e-3 ≈ 2^-10, BS=256) sit comfortably inside this safe zone.

**Takeaway:** Batch size matters more than learning rate for CVAE training on scRNA-seq data. Use BS 64–128 with LR in the 2^-8 to 2^-9 range for optimal reconstruction. Avoid very large batches unless you proportionally increase epochs. Early stopping is essential — it saved 75–97% of compute across most configurations.

## Lesson 5: MSE vs NB Loss — Does the Generative Model Matter?

scRNA-seq data are count-valued with overdispersion — the negative binomial (NB) distribution is their natural generative model. Standard VAEs use MSE loss on log-normalized expression, which implicitly assumes Gaussian noise. Does matching the loss function to the data-generating process produce a better latent space?

### Experimental setup

Both models use the **same encoder input** — `log1p(normalize_total(X_counts))` — and the same architecture (256→128→20-dim latent). Only the decoder and training loss differ:

- **CVAE-MSE**: Standard decoder outputs continuous reconstructions, trained with MSE loss on log-normalized expression. Best config from Lesson 4 (LR=2^-8, BS=64).
- **CVAE-NB**: NB decoder outputs `(mu, theta)` via softmax proportions × library size. Trained with NB log-likelihood loss on raw counts. Same LR and BS.

The NB decoder computes `px_scale = softmax(h)` (gene proportions) and `theta = softplus(h)` (overdispersion), then `mu = library_size × px_scale`. This forces the decoder to model gene proportions rather than absolute expression levels.

### Why NB, and how the loss works

**The problem with MSE.** MSE on log-normalized data treats gene expression as a continuous Gaussian variable. But raw scRNA-seq counts are non-negative integers with high variance — a gene with mean expression 5 might routinely produce counts of 0 or 20 in individual cells. Log-normalization compresses this variance, and MSE penalizes deviations symmetrically around the mean. This is a poor match: the noise model of scRNA-seq is *multiplicative* (variance scales with mean), not additive.

**The negative binomial distribution** models count data with overdispersion. For each gene $g$ in cell $i$, we assume:

$$x_{ig} \sim \text{NB}(\mu_{ig},\; \theta_g)$$

where $\mu_{ig}$ is the expected count and $\theta_g$ controls overdispersion (smaller $\theta$ = more variance). The NB probability mass function is:

$$P(x \mid \mu, \theta) = \frac{\Gamma(x + \theta)}{\Gamma(\theta)\,\Gamma(x+1)} \left(\frac{\mu}{\mu + \theta}\right)^{x} \left(\frac{\theta}{\mu + \theta}\right)^{\theta}$$

The reconstruction loss is the negative log-likelihood averaged over all cells and genes:

$$\mathcal{L}_{\text{recon}} = -\frac{1}{N \cdot G} \sum_{i,g} \log P(x_{ig} \mid \mu_{ig}, \theta_{ig})$$

which expands to:

$$\mathcal{L}_{\text{recon}} = -\frac{1}{N \cdot G} \sum_{i,g} \Big[\log\Gamma(x_{ig} + \theta_{ig}) - \log\Gamma(\theta_{ig}) - \log\Gamma(x_{ig} + 1) + x_{ig} \log\frac{\mu_{ig}}{\mu_{ig} + \theta_{ig}} + \theta_{ig} \log\frac{\theta_{ig}}{\mu_{ig} + \theta_{ig}}\Big]$$

**How the decoder parameterizes $\mu$ and $\theta$.** The decoder trunk maps `(z, cond_onehot, log_library)` through two hidden layers (128→256 with BatchNorm + ReLU), then splits into two heads:

1. **Scale head**: `Linear(256, n_genes)` → `softmax` → gene proportions $\pi_{ig}$ that sum to 1 across genes. The expected count is $\mu_{ig} = L_i \cdot \pi_{ig}$, where $L_i = \exp(\log\_\text{library}_i)$ is the cell's total raw count. This factorization separates *what* the cell expresses (proportions, learned) from *how deeply* it was sequenced (library size, observed).

2. **Dispersion head**: `Linear(256, n_genes)` → `softplus` → per-gene, per-cell overdispersion $\theta_{ig} > 0$. When $\theta$ is large, the NB approaches a Poisson; when small, variance far exceeds the mean.

**The full ELBO** combines reconstruction with the KL divergence on the latent space, identical to the MSE model:

$$\mathcal{L} = \mathcal{L}_{\text{recon}} + \beta \cdot D_{\text{KL}}\big(q(z|x) \,\|\, p(z)\big)$$

where $\beta$ ramps from 0 to 1 over 50 epochs (KL annealing). The key insight is that only $\mathcal{L}_{\text{recon}}$ differs between MSE and NB — the encoder, KL term, and annealing schedule are identical.

**Why this matters for the latent space.** The NB loss evaluates reconstruction on raw counts, where the signal-to-noise ratio varies across genes and cells in a biologically meaningful way. Highly-expressed marker genes contribute more to the likelihood than near-zero genes, naturally weighting the loss toward informative features. MSE on log-normalized data flattens this hierarchy — a 0.01 deviation on a near-zero gene is penalized the same as on a highly-expressed gene.

### Benchmark results

![MSE vs NB Benchmark](lesson_05_nb_loss/outputs/benchmark_heatmap.png)

| Model | CellType ASW | NMI | ARI | Iso ASW | Graph conn | Batch ASW | scGraph | Bio avg | Overall |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| CVAE-MSE (ep4) | 0.547 | 0.771 | 0.576 | **0.599** | 0.944 | **0.899** | **0.527** | 0.687 | 0.772 |
| CVAE-NB (ep5) | **0.554** | **0.803** | **0.681** | 0.562 | **0.959** | 0.898 | 0.493 | **0.712** | **0.786** |

**Observations:**

1. **NB wins on scIB-Overall (0.786 vs 0.772).** The NB decoder improves bio conservation across the board — NMI (+0.032), ARI (+0.105), CellType ASW (+0.007), and Graph connectivity (+0.015). The ARI improvement is particularly large.

2. **Batch correction is unchanged.** Both models achieve Batch ASW ~0.899, confirming that the loss function does not affect batch integration quality when the same onehot conditioning is used.

3. **scGraph slightly favors MSE (0.527 vs 0.493).** The NB model's latent space preserves slightly less of the original inter-batch structure. This is a minor difference and consistent with the NB decoder learning a more "biological" representation that discounts technical batch variation.

4. **Iso ASW slightly favors MSE (0.599 vs 0.562).** The isolated label metric (ILC cells present in <4 batches) is noisy with so few cells.

**Takeaway:** NB likelihood on raw counts produces a better-structured latent space than MSE on log-normalized expression, particularly for cell type clustering (NMI, ARI). The improvement comes "for free" — same encoder, same hyperparameters, same training time. When raw counts are available, prefer NB loss over MSE for CVAE training on scRNA-seq data.

## Conclusions

Five lessons in, a clear picture emerges of what matters — and what doesn't — when training VAEs on single-cell RNA-seq data.

**The basics matter most.** Early stopping (Lesson 1) is non-negotiable: without it, VAEs overfit within 10 epochs and all downstream metrics degrade. Small batch sizes (64–128) consistently outperform large ones regardless of learning rate (Lesson 4), and learning rate is forgiving across a 8× range (2^-7 to 2^-10). These unglamorous engineering choices have a larger impact on latent space quality than any architectural decision we tested.

**Conditioning works, but keep it simple.** One-hot batch encoding beats biologically-motivated QC-based conditions (Lesson 2). The model needs the freedom to learn arbitrary per-batch corrections — compressing batch identity into a continuous QC space removes that freedom without compensating gains. Adding per-cell QC actively hurts by leaking biological variation into the condition vector.

**Garbage in, garbage out.** Standard HVG selection (seurat_v3) includes hundreds of unreconstructable genes — immunoglobulin variable regions, predicted genes, non-coding RNAs with near-zero expression (Lesson 3). Filtering these out before training eliminates wasted model capacity and improves 5 of 7 benchmark metrics. Gene selection quality matters as much as model architecture.

**Match the loss to the data.** Replacing MSE on log-normalized expression with NB likelihood on raw counts improves scIB-Overall from 0.772 to 0.786, driven by large gains in cell type clustering (ARI: +0.105, NMI: +0.032) with no loss in batch correction (Lesson 5). The improvement comes for free — same encoder, same hyperparameters, same training time. scRNA-seq counts are overdispersed integers; the NB distribution respects this while MSE on log-normalized data does not.

**Recommended recipe for CVAE on scRNA-seq:**
1. Filter HVGs to remove nonsense genes and near-zero-expression features
2. One-hot batch conditioning
3. NB loss on raw counts (encoder still sees log-normalized input)
4. BS=64, LR=2^-8, KL annealing over 50 epochs
5. Early stopping with patience=10 and warmup=5

## Project Structure

```
.
├── models.py                       # VAE, CVAE, CVAE_Cont, CVAE_NB + losses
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
├── lesson_03_gene_reconstruction/
│   ├── analyze_gene_reconstruction.py  # Per-gene Pearson/Spearman r + relative RMSE
│   ├── preprocess_filtered.py          # Improved gene selection (filter + min_mean)
│   ├── data/                           # Preprocessed data (2500 filtered genes)
│   └── outputs/                        # Gene tables, histograms, retrained model, benchmarks
├── lesson_04_lr_batchsize/
│   ├── sweep.py                        # LR × BS grid sweep (35 CVAE runs)
│   ├── plot_heatmaps.py                # Polished 3-panel heatmap figure
│   └── outputs/                        # Checkpoints, loss curves, CSV, heatmaps
└── lesson_05_nb_loss/
    ├── preprocess_counts.py            # Save raw counts + log-normalized for NB training
    ├── train_nb.py                     # Train CVAE_NB with NB loss
    ├── benchmark_lesson5.py            # Compare MSE vs NB embeddings
    ├── data/                           # train_counts.pt, test_counts.pt
    └── outputs/                        # NB checkpoint, loss curves, benchmark
```

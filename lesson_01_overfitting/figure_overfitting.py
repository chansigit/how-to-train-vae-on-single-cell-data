"""Publishable composite figure: VAE overfitting evidence.

Layout:
  Row 1 (a): Train/val loss curves
  Row 2 (b,c): Cell type UMAP — VAE Best vs VAE Last
  Row 3 (d,e): Donor UMAP — VAE Best vs VAE Last
  Row 4 (f): Benchmark heatmap
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import scanpy as sc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.image as mpimg
import seaborn as sns

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models import VAE

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
data_dir = Path(__file__).resolve().parent.parent / "data" / "processed" / "train_only"
out_dir = Path(__file__).resolve().parent / "outputs"
out_dir.mkdir(parents=True, exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
print("Loading data...")
train_data = torch.load(data_dir / "train.pt", weights_only=False)
test_data = torch.load(data_dir / "test.pt", weights_only=False)

X = torch.cat([train_data["X"], test_data["X"]], dim=0)
cell_types = train_data["cell_types_l2"] + test_data["cell_types_l2"]
donors = train_data["donor"] + test_data["donor"]

print(f"Total: {len(X)} cells")

# ---------------------------------------------------------------------------
# Encode with VAE best and VAE last
# ---------------------------------------------------------------------------
embeddings = {}
epoch_labels = {}
for name in ["vae_best", "vae_last"]:
    ckpt = torch.load(out_dir / f"{name}_model.pt", weights_only=False)
    model = VAE(ckpt["input_dim"], ckpt["latent_dim"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    epoch_labels[name] = ckpt["epoch"]

    all_mu = []
    with torch.no_grad():
        for i in range(0, len(X), 512):
            batch_x = X[i:i + 512].to(device)
            mu, _ = model.encoder(batch_x)
            all_mu.append(mu.cpu().numpy())
    embeddings[name] = np.concatenate(all_mu, axis=0)
    print(f"  {name} (epoch {ckpt['epoch']}): {embeddings[name].shape}")

# ---------------------------------------------------------------------------
# Compute UMAP for each
# ---------------------------------------------------------------------------
print("Computing UMAPs...")
umaps = {}
for name, latent in embeddings.items():
    adata = sc.AnnData(latent)
    adata.obs["Cell type"] = pd.Categorical(cell_types)
    adata.obs["Donor"] = pd.Categorical(donors)
    sc.pp.neighbors(adata, use_rep="X")
    sc.tl.umap(adata)
    umaps[name] = adata
    print(f"  {name} UMAP done")

# ---------------------------------------------------------------------------
# Load benchmark CSV
# ---------------------------------------------------------------------------
df_bench = pd.read_csv(out_dir / "benchmark_results.csv", index_col=0)
df_bench = df_bench.loc[["vae_best", "vae_last"]]

# ---------------------------------------------------------------------------
# Build figure
# ---------------------------------------------------------------------------
print("Building figure...")

fig = plt.figure(figsize=(14, 20))
gs = gridspec.GridSpec(
    4, 2,
    height_ratios=[0.8, 1.0, 1.0, 0.5],
    hspace=0.30, wspace=0.05,
    left=0.05, right=0.95, top=0.97, bottom=0.04,
)

# --- Row 1 (a): Loss curves (embed PNG) ---
ax_loss = fig.add_subplot(gs[0, :])
loss_img = mpimg.imread(str(out_dir / "vae_loss_curves.png"))
ax_loss.imshow(loss_img)
ax_loss.axis("off")

# --- Row 2 (b,c): Cell type UMAPs ---
ax_ct_best = fig.add_subplot(gs[1, 0])
ax_ct_last = fig.add_subplot(gs[1, 1])

ep_best = epoch_labels["vae_best"]
ep_last = epoch_labels["vae_last"]

sc.pl.umap(umaps["vae_best"], color="Cell type", ax=ax_ct_best, show=False,
           frameon=False, title=f"VAE Best (epoch {ep_best})",
           legend_loc="none", size=5)
ax_ct_best.set_aspect("equal")

sc.pl.umap(umaps["vae_last"], color="Cell type", ax=ax_ct_last, show=False,
           frameon=False, title=f"VAE Last (epoch {ep_last})",
           legend_loc="right margin", size=5)
ax_ct_last.set_aspect("equal")

# --- Row 3 (d,e): Donor UMAPs ---
ax_dn_best = fig.add_subplot(gs[2, 0])
ax_dn_last = fig.add_subplot(gs[2, 1])

sc.pl.umap(umaps["vae_best"], color="Donor", ax=ax_dn_best, show=False,
           frameon=False, title=f"VAE Best (epoch {ep_best})",
           legend_loc="none", size=5)
ax_dn_best.set_aspect("equal")

sc.pl.umap(umaps["vae_last"], color="Donor", ax=ax_dn_last, show=False,
           frameon=False, title=f"VAE Last (epoch {ep_last})",
           legend_loc="right margin", size=5)
ax_dn_last.set_aspect("equal")

# --- Row 4 (f): Benchmark heatmap ---
ax_hm = fig.add_subplot(gs[3, :])

display_names = {
    "vae_best": f"VAE Best (epoch {ep_best})",
    "vae_last": f"VAE Last (epoch {ep_last})",
}
df_plot = df_bench.rename(index=display_names).astype(float)

ax_hm.set_title("Benchmarking on validation set", fontsize=11, pad=8)
sns.heatmap(
    df_plot, annot=True, fmt=".3f", cmap="RdYlGn",
    ax=ax_hm, linewidths=0.5, linecolor="white",
    vmin=0.3, vmax=1.0,
    cbar_kws={"label": "Score", "shrink": 0.6},
    annot_kws={"fontsize": 9},
)
ax_hm.set_ylabel("")
ax_hm.set_xlabel("")
ax_hm.tick_params(axis="x", rotation=35, labelsize=9)
ax_hm.tick_params(axis="y", rotation=0, labelsize=10)

# --- Panel labels ---
panels = [
    (ax_loss, "a", -0.02, 1.05),
    (ax_ct_best, "b", -0.05, 1.06),
    (ax_ct_last, "c", -0.05, 1.06),
    (ax_dn_best, "d", -0.05, 1.06),
    (ax_dn_last, "e", -0.05, 1.06),
    (ax_hm, "f", -0.02, 1.20),
]
for ax, label, x, y in panels:
    ax.text(x, y, label, transform=ax.transAxes,
            fontsize=18, fontweight="bold", va="top")

# Row labels on the left
ax_ct_best.text(-0.12, 0.5, "Cell type", transform=ax_ct_best.transAxes,
                fontsize=13, fontweight="bold", va="center", rotation=90)
ax_dn_best.text(-0.12, 0.5, "Donor", transform=ax_dn_best.transAxes,
                fontsize=13, fontweight="bold", va="center", rotation=90)

# Save
for ext in ["png", "pdf"]:
    path = out_dir / f"figure_overfitting.{ext}"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    print(f"Saved {path}")
plt.close(fig)

print("Done.")

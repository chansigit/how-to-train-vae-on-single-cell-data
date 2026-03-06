"""Benchmark VAE/CVAE latent embeddings using scIB and scGraph metrics.

Evaluates latent (z) embeddings for each model checkpoint,
producing a results table (CSV) and heatmap (PNG + PDF).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import scanpy as sc
import scib.metrics
from scgraph_bench import scGraph
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from models import VAE, CVAE

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(description="Benchmark VAE/CVAE embeddings")
parser.add_argument("--data-dir", type=str, default="data/processed/train_only",
                    help="Directory with train.pt, test.pt, metadata.json, and checkpoints")
parser.add_argument("--split", choices=["train", "test", "all"], default="test",
                    help="Data split to evaluate on (default: test)")
args = parser.parse_args()

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
data_dir = Path(args.data_dir)
print(f"Loading data from {data_dir}/")

train_data = torch.load(data_dir / "train.pt", weights_only=False)
test_data = torch.load(data_dir / "test.pt", weights_only=False)
metadata = json.loads((data_dir / "metadata.json").read_text())

donor_categories = metadata["donor_categories"]
n_conditions = len(donor_categories)
cat_to_idx = {c: i for i, c in enumerate(donor_categories)}

if args.split == "train":
    X = train_data["X"]
    cell_types = train_data["cell_types_l2"]
    donors = train_data["donor"]
elif args.split == "test":
    X = test_data["X"]
    cell_types = test_data["cell_types_l2"]
    donors = test_data["donor"]
else:
    X = torch.cat([train_data["X"], test_data["X"]], dim=0)
    cell_types = train_data["cell_types_l2"] + test_data["cell_types_l2"]
    donors = train_data["donor"] + test_data["donor"]

print(f"Split: {args.split} | {len(X)} cells | "
      f"{len(set(cell_types))} cell types | {len(set(donors))} donors")

# ---------------------------------------------------------------------------
# Build AnnData
# ---------------------------------------------------------------------------
adata = sc.AnnData(X.numpy())
adata.obs["celltype"] = pd.Categorical(cell_types)
adata.obs["batch"] = pd.Categorical(donors)

# ---------------------------------------------------------------------------
# Encode with each checkpoint
# ---------------------------------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# Order: group best/last together per model type
checkpoint_names = ["vae_best", "vae_last", "cvae_best", "cvae_last"]
loaded_checkpoints = []

for name in checkpoint_names:
    path = data_dir / f"{name}_model.pt"
    if not path.exists():
        print(f"  WARNING: {path} not found, skipping")
        continue
    loaded_checkpoints.append(name)

    print(f"Encoding with {name}...")
    ckpt = torch.load(path, weights_only=False)
    model_type = ckpt["model_type"]
    input_dim = ckpt["input_dim"]
    latent_dim = ckpt["latent_dim"]
    n_cond = ckpt["n_conditions"]

    if model_type == "cvae":
        model = CVAE(input_dim, latent_dim, n_cond).to(device)
    else:
        model = VAE(input_dim, latent_dim).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    all_mu = []
    with torch.no_grad():
        for i in range(0, len(X), 512):
            batch_x = X[i:i + 512].to(device)
            if model_type == "cvae":
                batch_c = torch.tensor(
                    [cat_to_idx[c] for c in donors[i:i + 512]], dtype=torch.long
                ).to(device)
                cond_onehot = F.one_hot(batch_c, n_cond).float()
                enc_input = torch.cat([batch_x, cond_onehot], dim=1)
                mu, _ = model.encoder(enc_input)
            else:
                mu, _ = model.encoder(batch_x)
            all_mu.append(mu.cpu().numpy())

    adata.obsm[f"X_{name}"] = np.concatenate(all_mu, axis=0)

# ---------------------------------------------------------------------------
# Define embeddings to evaluate (latent z only, no UMAP, no PCA)
# ---------------------------------------------------------------------------
all_embeds = {}
for name in loaded_checkpoints:
    all_embeds[name] = f"X_{name}"

print(f"\nEvaluating {len(all_embeds)} embeddings: {list(all_embeds.keys())}")

# ---------------------------------------------------------------------------
# scIB metrics
# ---------------------------------------------------------------------------
print("\n--- scIB metrics ---")
scib_results = {}

for emb_name, obsm_key in all_embeds.items():
    print(f"  {emb_name}...", end=" ", flush=True)
    adata_eval = adata.copy()

    sc.pp.neighbors(adata_eval, use_rep=obsm_key)

    scib.metrics.cluster_optimal_resolution(
        adata_eval, label_key="celltype", cluster_key="leiden",
        resolutions=[0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0],
        verbose=False,
    )

    m = {}
    # Bio conservation
    m["scIB-CellType_ASW"] = scib.metrics.silhouette(
        adata_eval, label_key="celltype", embed=obsm_key)
    m["scIB-NMI"] = scib.metrics.nmi(
        adata_eval, cluster_key="leiden", label_key="celltype")
    m["scIB-ARI"] = scib.metrics.ari(
        adata_eval, cluster_key="leiden", label_key="celltype")
    m["scIB-Iso_ASW"] = scib.metrics.isolated_labels_asw(
        adata_eval, label_key="celltype", batch_key="batch", embed=obsm_key)
    m["scIB-Graph_conn"] = scib.metrics.graph_connectivity(
        adata_eval, label_key="celltype")

    # Batch correction
    m["scIB-Batch_ASW"] = scib.metrics.silhouette_batch(
        adata_eval, batch_key="batch", label_key="celltype", embed=obsm_key,
        verbose=False)

    scib_results[emb_name] = m
    print(f"ASW={m['scIB-CellType_ASW']:.3f} NMI={m['scIB-NMI']:.3f} ARI={m['scIB-ARI']:.3f}")

df_scib = pd.DataFrame(scib_results).T

# ---------------------------------------------------------------------------
# scGraph metrics
# ---------------------------------------------------------------------------
print("\n--- scGraph metrics ---")
obsm_list = list(all_embeds.values())
sg = scGraph(adata=adata, batch_key="batch", label_key="celltype",
             obsm_keys=obsm_list)
df_sg = sg.main()

# Map obsm keys back to display names and keep only Corr-Weighted
key_to_name = {v: k for k, v in all_embeds.items()}
df_sg.index = [key_to_name.get(k, k) for k in df_sg.index]
df_sg = df_sg[["Corr-Weighted"]].rename(columns={"Corr-Weighted": "scGraph-CorrWeighted"})

# ---------------------------------------------------------------------------
# Combine results
# ---------------------------------------------------------------------------
df = pd.concat([df_scib, df_sg], axis=1)

# Summary scores
bio_cols = ["scIB-CellType_ASW", "scIB-NMI", "scIB-ARI", "scIB-Iso_ASW", "scIB-Graph_conn"]
batch_cols = ["scIB-Batch_ASW"]
df["scIB-Bio_avg"] = df[bio_cols].mean(axis=1)
df["scIB-Batch_avg"] = df[batch_cols].mean(axis=1)
df["scIB-Overall"] = 0.6 * df["scIB-Bio_avg"] + 0.4 * df["scIB-Batch_avg"]

# Order rows: group best/last per model
row_order = [n for n in ["vae_best", "vae_last", "cvae_best", "cvae_last"] if n in df.index]
df = df.loc[row_order]

print("\n" + "=" * 120)
print("BENCHMARK RESULTS")
print("=" * 120)
print(df.round(4).to_string())

csv_path = data_dir / "benchmark_results.csv"
df.to_csv(csv_path)
print(f"\nTable saved to {csv_path}")

# ---------------------------------------------------------------------------
# Heatmap
# ---------------------------------------------------------------------------
df_plot = df.astype(float)

fig, ax = plt.subplots(figsize=(max(14, len(df_plot.columns) * 1.5), max(4, len(df_plot) * 0.8)))
sns.heatmap(
    df_plot, annot=True, fmt=".3f", cmap="RdYlGn",
    ax=ax, linewidths=0.5, linecolor="white",
    vmin=-0.2, vmax=1.0,
    cbar_kws={"label": "Score"},
)
ax.set_title("Embedding Quality Benchmark (scIB + scGraph)", fontsize=14, pad=12)
ax.set_ylabel("")
ax.set_xlabel("")
plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)
fig.tight_layout()

for ext in ["png", "pdf"]:
    path = data_dir / f"benchmark_heatmap.{ext}"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Heatmap saved to {path}")
plt.close(fig)

print("\nDone.")

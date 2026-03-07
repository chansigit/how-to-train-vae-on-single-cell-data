"""Benchmark VAE/CVAE latent embeddings using scIB and scGraph metrics.

Evaluates latent (z) embeddings for each model checkpoint,
producing a results table (CSV) and heatmap (PNG + PDF).

Auto-discovers *_model.pt files in --checkpoint-dir.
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

from models import VAE, CVAE, CVAE_Cont

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(description="Benchmark VAE/CVAE embeddings")
parser.add_argument("--data-dir", type=str, default="data/processed/train_only",
                    help="Directory with train.pt, test.pt, metadata.json")
parser.add_argument("--checkpoint-dir", type=str, default=None,
                    help="Directory containing *_model.pt checkpoints (default: data-dir)")
parser.add_argument("--output-dir", type=str, default=None,
                    help="Directory for CSV and heatmap output (default: checkpoint-dir)")
parser.add_argument("--split", choices=["train", "test", "all"], default="test",
                    help="Data split to evaluate on (default: test)")
args = parser.parse_args()

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
data_dir = Path(args.data_dir)
ckpt_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else data_dir
out_dir = Path(args.output_dir) if args.output_dir else ckpt_dir
out_dir.mkdir(parents=True, exist_ok=True)

print(f"Data: {data_dir}/  Checkpoints: {ckpt_dir}/  Output: {out_dir}/")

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
# Pre-compute condition vectors for all cond_types
# ---------------------------------------------------------------------------
# One-hot (8-dim)
cond_onehot_all = np.zeros((len(donors), n_conditions), dtype=np.float32)
for i, d in enumerate(donors):
    cond_onehot_all[i, cat_to_idx[d]] = 1.0

# Batch QC (3-dim, z-scored)
batch_qc_stats = metadata.get("batch_qc_stats", {})
if batch_qc_stats:
    raw_batch = np.array([batch_qc_stats[d] for d in donor_categories])
    batch_mean, batch_std = raw_batch.mean(axis=0), raw_batch.std(axis=0)
    batch_std[batch_std == 0] = 1.0
    normed_batch = {d: ((np.array(batch_qc_stats[d]) - batch_mean) / batch_std) for d in donor_categories}
    cond_batch_qc_all = np.array([normed_batch[d] for d in donors], dtype=np.float32)

    # Cell QC (6-dim = batch + cell)
    cell_qc_all = torch.cat([train_data.get("cell_qc", torch.zeros(0)),
                             test_data.get("cell_qc", torch.zeros(0))], dim=0)
    if args.split == "train":
        cell_qc_split = train_data.get("cell_qc", torch.zeros(0))
    elif args.split == "test":
        cell_qc_split = test_data.get("cell_qc", torch.zeros(0))
    else:
        cell_qc_split = cell_qc_all

    if cell_qc_split.numel() > 0:
        cell_qc_np = cell_qc_all.numpy()
        cell_mean, cell_std = cell_qc_np.mean(axis=0), cell_qc_np.std(axis=0)
        cell_std[cell_std == 0] = 1.0
        cell_part = ((cell_qc_split.numpy() - cell_mean) / cell_std).astype(np.float32)
        batch_part = np.array([normed_batch[d] for d in donors], dtype=np.float32)
        cond_cell_qc_all = np.concatenate([batch_part, cell_part], axis=1)
    else:
        cond_cell_qc_all = None
else:
    cond_batch_qc_all = None
    cond_cell_qc_all = None

# ---------------------------------------------------------------------------
# Build AnnData
# ---------------------------------------------------------------------------
adata = sc.AnnData(X.numpy())
adata.obs["celltype"] = pd.Categorical(cell_types)
adata.obs["batch"] = pd.Categorical(donors)

# ---------------------------------------------------------------------------
# Discover and encode with each checkpoint
# ---------------------------------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

ckpt_paths = sorted(ckpt_dir.glob("*_model.pt"))
if not ckpt_paths:
    raise FileNotFoundError(f"No *_model.pt files found in {ckpt_dir}")

loaded_checkpoints = []

for path in ckpt_paths:
    name = path.stem.replace("_model", "")  # e.g. "cvae_onehot_final"
    print(f"Encoding with {name}...")

    ckpt = torch.load(path, weights_only=False)
    model_type = ckpt["model_type"]
    cond_type = ckpt.get("cond_type")  # onehot / batch_qc / cell_qc / None
    input_dim = ckpt["input_dim"]
    latent_dim = ckpt["latent_dim"]
    cond_dim = ckpt.get("cond_dim", 0)
    n_cond = ckpt.get("n_conditions", 0)

    # Build model
    if model_type == "cvae" and cond_type is not None:
        model = CVAE_Cont(input_dim, latent_dim, cond_dim).to(device)
    elif model_type == "cvae":
        model = CVAE(input_dim, latent_dim, n_cond).to(device)
    else:
        model = VAE(input_dim, latent_dim).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # Select condition vector
    if model_type == "cvae" and cond_type == "onehot":
        cond_np = cond_onehot_all
    elif model_type == "cvae" and cond_type == "batch_qc":
        cond_np = cond_batch_qc_all
    elif model_type == "cvae" and cond_type == "cell_qc":
        cond_np = cond_cell_qc_all
    else:
        cond_np = None

    all_mu = []
    with torch.no_grad():
        for i in range(0, len(X), 512):
            batch_x = X[i:i + 512].to(device)

            if model_type == "cvae" and cond_type is None:
                # Old-style CVAE (integer indices → one-hot inside model)
                batch_c = torch.tensor(
                    [cat_to_idx[c] for c in donors[i:i + 512]], dtype=torch.long
                ).to(device)
                cond_oh = F.one_hot(batch_c, n_cond).float()
                enc_input = torch.cat([batch_x, cond_oh], dim=1)
                mu, _ = model.encoder(enc_input)
            elif cond_np is not None:
                # New-style CVAE_Cont (float condition vector)
                batch_c = torch.from_numpy(cond_np[i:i + 512]).to(device)
                enc_input = torch.cat([batch_x, batch_c], dim=1)
                mu, _ = model.encoder(enc_input)
            else:
                mu, _ = model.encoder(batch_x)
            all_mu.append(mu.cpu().numpy())

    adata.obsm[f"X_{name}"] = np.concatenate(all_mu, axis=0)
    loaded_checkpoints.append(name)

# ---------------------------------------------------------------------------
# Define embeddings to evaluate
# ---------------------------------------------------------------------------
all_embeds = {name: f"X_{name}" for name in loaded_checkpoints}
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

# ---------------------------------------------------------------------------
# Clean up row names for display
# ---------------------------------------------------------------------------
display_names = {}
for name in df.index:
    ckpt = torch.load(ckpt_dir / f"{name}_model.pt", weights_only=False, map_location="cpu")
    mt = ckpt.get("model_type", "vae")
    ct = ckpt.get("cond_type")
    ep = ckpt.get("epoch", "?")
    if mt == "cvae" and ct:
        display_names[name] = f"CVAE ({ct}, ep{ep})"
    elif mt == "cvae":
        display_names[name] = f"CVAE (ep{ep})"
    else:
        label = name.replace("_", " ").replace("vae ", "VAE ")
        display_names[name] = f"{label} (ep{ep})"
df = df.rename(index=display_names)

print("\n" + "=" * 120)
print("BENCHMARK RESULTS")
print("=" * 120)
print(df.round(4).to_string())

csv_path = out_dir / "benchmark_results.csv"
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
    path = out_dir / f"benchmark_heatmap.{ext}"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Heatmap saved to {path}")
plt.close(fig)

print("\nDone.")

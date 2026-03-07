"""Lesson 5: Benchmark MSE vs NB CVAE latent embeddings.

Loads the best MSE checkpoint (from Lesson 4) and the NB checkpoint,
encodes the test set with each, and computes scIB + scGraph metrics.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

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

from models import CVAE, CVAE_NB

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed" / "train_only"
NB_DATA_DIR = Path(__file__).resolve().parent / "data"
OUT_DIR = Path(__file__).resolve().parent / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MSE_CKPT = ROOT / "lesson_04_lr_batchsize" / "outputs" / "lr3.91e-03_bs64_best_model.pt"
NB_CKPT = OUT_DIR / "cvae_nb_best_model.pt"

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
print("Loading test data...")
test_data = torch.load(DATA_DIR / "test.pt", weights_only=False)
nb_test_data = torch.load(NB_DATA_DIR / "test_counts.pt", weights_only=False)
metadata = json.loads((DATA_DIR / "metadata.json").read_text())

X_log = test_data["X"]
cell_types = test_data["cell_types_l2"]
donors = test_data["donor"]

donor_categories = metadata["donor_categories"]
n_conditions = len(donor_categories)
cat_to_idx = {c: i for i, c in enumerate(donor_categories)}
cond_idx = torch.tensor([cat_to_idx[d] for d in donors], dtype=torch.long)

print(f"Test set: {len(X_log)} cells | {X_log.shape[1]} genes | "
      f"{len(set(cell_types))} cell types | {n_conditions} donors")

# ---------------------------------------------------------------------------
# Encode test set with each model
# ---------------------------------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")


def encode_with_model(model, X, cond, batch_size=512):
    """Encode X using model's encoder (mu only, no reparameterization)."""
    model.eval()
    all_mu = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            batch_x = X[i:i + batch_size].to(device)
            batch_c = cond[i:i + batch_size].to(device)
            cond_oh = F.one_hot(batch_c, model.n_conditions).float()
            enc_input = torch.cat([batch_x, cond_oh], dim=1)
            mu, _ = model.encoder(enc_input)
            all_mu.append(mu.cpu().numpy())
    return np.concatenate(all_mu, axis=0)


# --- MSE model ---
print(f"\nLoading MSE model from {MSE_CKPT}...")
mse_ckpt = torch.load(MSE_CKPT, weights_only=False, map_location=device)
mse_model = CVAE(
    mse_ckpt["input_dim"], mse_ckpt["latent_dim"], mse_ckpt["n_conditions"]
).to(device)
mse_model.load_state_dict(mse_ckpt["model_state_dict"])
print(f"  epoch={mse_ckpt['epoch']}, val_loss={mse_ckpt['val_loss']:.4f}")
z_mse = encode_with_model(mse_model, X_log, cond_idx)

# --- NB model ---
print(f"Loading NB model from {NB_CKPT}...")
nb_ckpt = torch.load(NB_CKPT, weights_only=False, map_location=device)
nb_model = CVAE_NB(
    nb_ckpt["input_dim"], nb_ckpt["latent_dim"], nb_ckpt["n_conditions"]
).to(device)
nb_model.load_state_dict(nb_ckpt["model_state_dict"])
print(f"  epoch={nb_ckpt['epoch']}, val_loss={nb_ckpt['val_loss']:.4f}")
z_nb = encode_with_model(nb_model, X_log, cond_idx)

# ---------------------------------------------------------------------------
# Build AnnData
# ---------------------------------------------------------------------------
adata = sc.AnnData(X_log.numpy())
adata.obs["celltype"] = pd.Categorical(cell_types)
adata.obs["batch"] = pd.Categorical(donors)
adata.obsm["X_mse"] = z_mse
adata.obsm["X_nb"] = z_nb

embeds = {"mse": "X_mse", "nb": "X_nb"}

# ---------------------------------------------------------------------------
# scIB metrics
# ---------------------------------------------------------------------------
print("\n--- scIB metrics ---")
scib_results = {}

for emb_name, obsm_key in embeds.items():
    print(f"  {emb_name}...", end=" ", flush=True)
    adata_eval = adata.copy()

    sc.pp.neighbors(adata_eval, use_rep=obsm_key)
    scib.metrics.cluster_optimal_resolution(
        adata_eval, label_key="celltype", cluster_key="leiden",
        resolutions=[0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0],
        verbose=False,
    )

    m = {}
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
    m["scIB-Batch_ASW"] = scib.metrics.silhouette_batch(
        adata_eval, batch_key="batch", label_key="celltype", embed=obsm_key,
        verbose=False)

    scib_results[emb_name] = m
    print(f"ASW={m['scIB-CellType_ASW']:.3f} NMI={m['scIB-NMI']:.3f} "
          f"ARI={m['scIB-ARI']:.3f} Batch_ASW={m['scIB-Batch_ASW']:.3f}")

df_scib = pd.DataFrame(scib_results).T

# ---------------------------------------------------------------------------
# scGraph metrics
# ---------------------------------------------------------------------------
print("\n--- scGraph metrics ---")
obsm_list = list(embeds.values())
sg = scGraph(adata=adata, batch_key="batch", label_key="celltype",
             obsm_keys=obsm_list)
df_sg = sg.main()

key_to_name = {v: k for k, v in embeds.items()}
df_sg.index = [key_to_name.get(k, k) for k in df_sg.index]
df_sg = df_sg[["Corr-Weighted"]].rename(
    columns={"Corr-Weighted": "scGraph-CorrWeighted"}
)

# ---------------------------------------------------------------------------
# Combine results
# ---------------------------------------------------------------------------
df = pd.concat([df_scib, df_sg], axis=1)

bio_cols = ["scIB-CellType_ASW", "scIB-NMI", "scIB-ARI",
            "scIB-Iso_ASW", "scIB-Graph_conn"]
batch_cols = ["scIB-Batch_ASW"]
df["scIB-Bio_avg"] = df[bio_cols].mean(axis=1)
df["scIB-Batch_avg"] = df[batch_cols].mean(axis=1)
df["scIB-Overall"] = 0.6 * df["scIB-Bio_avg"] + 0.4 * df["scIB-Batch_avg"]

# Rename rows for display
display_names = {
    "mse": f"CVAE-MSE (ep{mse_ckpt['epoch']})",
    "nb": f"CVAE-NB (ep{nb_ckpt['epoch']})",
}
df = df.rename(index=display_names)

print("\n" + "=" * 120)
print("BENCHMARK RESULTS")
print("=" * 120)
print(df.round(4).to_string())

csv_path = OUT_DIR / "benchmark_results.csv"
df.to_csv(csv_path)
print(f"\nTable saved to {csv_path}")

# ---------------------------------------------------------------------------
# Heatmap
# ---------------------------------------------------------------------------
df_plot = df.astype(float)

fig, ax = plt.subplots(
    figsize=(max(14, len(df_plot.columns) * 1.5), max(4, len(df_plot) * 0.8))
)
sns.heatmap(
    df_plot, annot=True, fmt=".3f", cmap="RdYlGn",
    ax=ax, linewidths=0.5, linecolor="white",
    vmin=-0.2, vmax=1.0,
    cbar_kws={"label": "Score"},
)
ax.set_title("Lesson 5: MSE vs NB Loss — Embedding Quality", fontsize=14, pad=12)
ax.set_ylabel("")
ax.set_xlabel("")
plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)
fig.tight_layout()

for ext in ["png", "pdf"]:
    path = OUT_DIR / f"benchmark_heatmap.{ext}"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Heatmap saved to {path}")
plt.close(fig)

print("\nDone.")

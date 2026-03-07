"""Plot polished heatmaps from sweep_results.csv."""

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np

OUT_DIR = Path(__file__).resolve().parent / "outputs"

LR_EXPONENTS = list(range(6, 13))
LR_VALUES = [2**-i for i in LR_EXPONENTS]
BS_VALUES = [64, 128, 512, 2048, 20480]

# Load CSV
results = []
with open(OUT_DIR / "sweep_results.csv") as f:
    for row in csv.DictReader(f):
        results.append({
            "lr": float(row["lr"]),
            "batch_size": int(row["batch_size"]),
            "best_val_loss": float(row["best_val_loss"]),
            "best_epoch": int(row["best_epoch"]),
            "stopped_early": row["stopped_early"] == "True",
            "total_epochs": int(row["total_epochs"]),
        })

lr_index = {lr: i for i, lr in enumerate(LR_VALUES)}
bs_index = {bs: i for i, bs in enumerate(BS_VALUES)}

val_grid = np.full((len(LR_VALUES), len(BS_VALUES)), np.nan)
epoch_grid = np.full((len(LR_VALUES), len(BS_VALUES)), np.nan)
stopped_grid = np.full((len(LR_VALUES), len(BS_VALUES)), False)

for r in results:
    i = lr_index[r["lr"]]
    j = bs_index[r["batch_size"]]
    val_grid[i, j] = r["best_val_loss"]
    epoch_grid[i, j] = r["best_epoch"]
    stopped_grid[i, j] = r["stopped_early"]

lr_labels = [f"$2^{{-{e}}}$" for e in LR_EXPONENTS]
bs_labels = [str(b) for b in BS_VALUES]

# -------------------------------------------------------------------------
# Figure: 3-panel — val loss, best epoch, total epochs (compute)
# -------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(20, 5.5))

# --- Panel 1: Best val loss ---
ax = axes[0]
vmin, vmax = np.nanmin(val_grid), np.nanmax(val_grid)
im = ax.imshow(val_grid, cmap="RdYlGn_r", aspect="auto", vmin=vmin, vmax=vmax)

# Annotate with values; bold the global best
best_i, best_j = np.unravel_index(np.nanargmin(val_grid), val_grid.shape)
for i in range(len(LR_VALUES)):
    for j in range(len(BS_VALUES)):
        v = val_grid[i, j]
        if np.isnan(v):
            continue
        weight = "bold" if (i == best_i and j == best_j) else "normal"
        # White text on dark cells, black on light cells
        norm_v = (v - vmin) / (vmax - vmin)
        color = "white" if norm_v > 0.65 else "black"
        ax.text(j, i, f"{v:.4f}", ha="center", va="center", fontsize=9,
                fontweight=weight, color=color)

ax.set_xticks(range(len(bs_labels)))
ax.set_xticklabels(bs_labels, fontsize=10)
ax.set_yticks(range(len(lr_labels)))
ax.set_yticklabels(lr_labels, fontsize=11)
ax.set_xlabel("Batch Size", fontsize=11)
ax.set_ylabel("Learning Rate", fontsize=11)
ax.set_title("Best Validation Loss", fontsize=13, fontweight="bold")
fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)

# --- Panel 2: Best epoch (convergence speed) ---
ax = axes[1]
vmin_e, vmax_e = np.nanmin(epoch_grid), np.nanmax(epoch_grid)
im2 = ax.imshow(epoch_grid, cmap="YlOrRd", aspect="auto", vmin=vmin_e, vmax=vmax_e)

for i in range(len(LR_VALUES)):
    for j in range(len(BS_VALUES)):
        v = epoch_grid[i, j]
        if np.isnan(v):
            continue
        norm_v = (v - vmin_e) / (vmax_e - vmin_e)
        color = "white" if norm_v > 0.65 else "black"
        label = f"{int(v)}"
        if not stopped_grid[i, j]:
            label += "\n(100)"  # ran full 100 epochs
        ax.text(j, i, label, ha="center", va="center", fontsize=9, color=color)

ax.set_xticks(range(len(bs_labels)))
ax.set_xticklabels(bs_labels, fontsize=10)
ax.set_yticks(range(len(lr_labels)))
ax.set_yticklabels(lr_labels, fontsize=11)
ax.set_xlabel("Batch Size", fontsize=11)
ax.set_ylabel("Learning Rate", fontsize=11)
ax.set_title("Best Epoch  (no-stop runs show total)", fontsize=13, fontweight="bold")
fig.colorbar(im2, ax=ax, shrink=0.8, pad=0.02)

# --- Panel 3: Val loss delta from best (per-BS column) ---
ax = axes[2]
# For each BS column, compute loss relative to the column-best
col_best = np.nanmin(val_grid, axis=0, keepdims=True)
delta_grid = val_grid - col_best  # how much worse than the best LR at this BS

vmax_d = np.nanmax(delta_grid)
im3 = ax.imshow(delta_grid, cmap="Oranges", aspect="auto", vmin=0, vmax=vmax_d)

for i in range(len(LR_VALUES)):
    for j in range(len(BS_VALUES)):
        v = delta_grid[i, j]
        if np.isnan(v):
            continue
        norm_v = v / vmax_d if vmax_d > 0 else 0
        color = "white" if norm_v > 0.65 else "black"
        if v < 0.0005:
            label = "best"
            weight = "bold"
        else:
            label = f"+{v:.4f}"
            weight = "normal"
        ax.text(j, i, label, ha="center", va="center", fontsize=9,
                fontweight=weight, color=color)

ax.set_xticks(range(len(bs_labels)))
ax.set_xticklabels(bs_labels, fontsize=10)
ax.set_yticks(range(len(lr_labels)))
ax.set_yticklabels(lr_labels, fontsize=11)
ax.set_xlabel("Batch Size", fontsize=11)
ax.set_ylabel("Learning Rate", fontsize=11)
ax.set_title("Val Loss vs Column-Best LR", fontsize=13, fontweight="bold")
fig.colorbar(im3, ax=ax, shrink=0.8, pad=0.02)

fig.suptitle("Lesson 4 — CVAE (onehot) LR × Batch Size Sweep", fontsize=15, fontweight="bold", y=1.03)
fig.tight_layout()
for ext in ["png", "pdf"]:
    fig.savefig(OUT_DIR / f"sweep_heatmaps.{ext}", dpi=150, bbox_inches="tight")
    print(f"Saved {OUT_DIR / f'sweep_heatmaps.{ext}'}")
plt.close(fig)

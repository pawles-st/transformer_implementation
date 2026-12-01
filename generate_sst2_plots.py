import subprocess
import io
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

git_dir = "/mnt/personal/pwr/neural2/list1"
out_dir = "/mnt/personal/pwr/neural2/list1/transformer_prezentacja"

# Load data from git commit
csv_summary = subprocess.check_output(
    ["git", "show", "9044ec2f323c526b84ec5e24c40c96ba48000e6d:results/grid_search_summary.csv"],
    cwd=git_dir
).decode("utf-8")
df_s = pd.read_csv(io.StringIO(csv_summary))

csv_epochs = subprocess.check_output(
    ["git", "show", "9044ec2f323c526b84ec5e24c40c96ba48000e6d:results/grid_search_epochs.csv"],
    cwd=git_dir
).decode("utf-8")
df_e = pd.read_csv(io.StringIO(csv_epochs))

# Global style
sns.set_theme(style="whitegrid")
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 14,
    "axes.labelsize": 16,
    "axes.titlesize": 18,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 13,
    "legend.title_fontsize": 14,
})

palette = {"transformer": "#2B6CB0", "lstm": "#C93B2B"}

# -------------------------------------------------------------
# 1. Pooling & Dropout Boxplot (sst2_pooling_dropout.png)
# -------------------------------------------------------------
df_pool = df_s[df_s["pooling"].isin(["mean", "max", "mean_max"])].copy()

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

sns.boxplot(
    data=df_pool, x="pooling", y="best_val_acc", hue="model_type",
    order=["mean", "max", "mean_max"], palette=palette, ax=ax1, width=0.55
)
ax1.set_title("Wpływ poolingu: Transformer vs LSTM", pad=12, fontsize=18)
ax1.set_xlabel("Wariant poolingu", labelpad=8, fontsize=16)
ax1.set_ylabel("Dokładność walidacyjna [%]", labelpad=8, fontsize=16)
ax1.tick_params(labelsize=14)
handles, _ = ax1.get_legend_handles_labels()
ax1.legend(handles, ["Transformer", "LSTM"], title="Architektura", loc="lower left", fontsize=13, title_fontsize=14)

sns.boxplot(
    data=df_pool, x="dropout", y="best_val_acc", hue="model_type",
    order=[0.0, 0.1, 0.25], palette=palette, ax=ax2, width=0.55
)
ax2.set_title("Wpływ dropoutu: Transformer vs LSTM", pad=12, fontsize=18)
ax2.set_xlabel("Współczynnik dropoutu", labelpad=8, fontsize=16)
ax2.set_ylabel("Dokładność walidacyjna [%]", labelpad=8, fontsize=16)
ax2.set_xticks([0, 1, 2])
ax2.set_xticklabels(["0,0", "0,1", "0,25"])
ax2.tick_params(labelsize=14)
handles2, _ = ax2.get_legend_handles_labels()
ax2.legend(handles2, ["Transformer", "LSTM"], title="Architektura", loc="lower left", fontsize=13, title_fontsize=14)

plt.tight_layout()
p1 = f"{out_dir}/sst2_pooling_dropout.png"
plt.savefig(p1, dpi=200)
plt.close()
print("Saved:", p1)

# -------------------------------------------------------------
# 2. Tokenizer Comparison Boxplot (sst2_tokenizery.png)
# -------------------------------------------------------------
fig, ax = plt.subplots(figsize=(12, 6))
df_s["tok_label"] = df_s["tokenizer"] + "_" + df_s["vocab_size"].astype(str)
tok_order = ["bpe_1000", "bpe_3000", "gpt2_50257"]
tok_display = ["BPE (1000)", "BPE (3000)", "GPT-2 (50 257)"]

sns.boxplot(
    data=df_s, x="tok_label", y="best_val_acc", hue="model_type",
    order=tok_order, palette=palette, ax=ax, width=0.5
)
ax.set_title("Wpływ tokenizera i rozmiaru słownika na dokładność walidacyjną", pad=14, fontsize=18)
ax.set_xlabel("Tokenizer i rozmiar słownika", labelpad=10, fontsize=16)
ax.set_ylabel("Dokładność walidacyjna [%]", labelpad=10, fontsize=16)
ax.set_xticks([0, 1, 2])
ax.set_xticklabels(tok_display, fontsize=15)
ax.tick_params(labelsize=14)
handles, _ = ax.get_legend_handles_labels()
ax.legend(handles, ["Transformer", "LSTM"], title="Architektura", loc="upper left", fontsize=14, title_fontsize=15)

plt.tight_layout()
p2 = f"{out_dir}/sst2_tokenizery.png"
plt.savefig(p2, dpi=200)
plt.close()
print("Saved:", p2)

# -------------------------------------------------------------
# 3. Overfitting Loss Curves (sst2_przeuczenie_loss.png)
# -------------------------------------------------------------
top_tf = [
    ("transformer_bpe_3000_mean_max_drop0.1", "mean_max, drop 0,1"),
    ("transformer_bpe_3000_max_drop0.1", "max, drop 0,1"),
    ("transformer_bpe_3000_mean_drop0.25", "mean, drop 0,25")
]
top_lstm = [
    ("lstm_bpe_3000_mean_max_drop0.1", "mean_max, drop 0,1"),
    ("lstm_bpe_3000_mean_drop0.1", "mean, drop 0,1"),
    ("lstm_bpe_3000_max_drop0.1", "max, drop 0,1")
]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
colors = ["#1F77B4", "#D97706", "#2CA02C"]

for (run, label), color in zip(top_tf, colors):
    sub = df_e[df_e["run_id"] == run]
    ax1.plot(sub["epoch"], sub["val_loss"], label=f"{label} (val)", color=color, linewidth=2.8, marker="o", markersize=6)
    ax1.plot(sub["epoch"], sub["train_loss"], linestyle="--", color=color, linewidth=2.2, alpha=0.85)

ax1.set_title("Transformer (Top 3 BPE 3000)\nVal Loss (ciągła) vs Train Loss (przerywana)", fontweight="bold", pad=12, fontsize=17)
ax1.set_xlabel("Epoka", fontweight="bold", labelpad=8, fontsize=16)
ax1.set_ylabel("Funkcja straty (Loss)", fontweight="bold", labelpad=8, fontsize=16)
ax1.tick_params(labelsize=14)
ax1.legend(loc="lower left", fontsize=12)

for (run, label), color in zip(top_lstm, colors):
    sub = df_e[df_e["run_id"] == run]
    ax2.plot(sub["epoch"], sub["val_loss"], label=f"{label} (val)", color=color, linewidth=2.8, marker="o", markersize=6)
    ax2.plot(sub["epoch"], sub["train_loss"], linestyle="--", color=color, linewidth=2.2, alpha=0.85)

ax2.set_title("LSTM (Top 3 BPE 3000)\nVal Loss (ciągła) vs Train Loss (przerywana)", fontweight="bold", pad=12, fontsize=17)
ax2.set_xlabel("Epoka", fontweight="bold", labelpad=8, fontsize=16)
ax2.set_ylabel("Funkcja straty (Loss)", fontweight="bold", labelpad=8, fontsize=16)
ax2.tick_params(labelsize=14)
ax2.legend(loc="lower left", fontsize=12)

plt.tight_layout()
p3 = f"{out_dir}/sst2_przeuczenie_loss.png"
plt.savefig(p3, dpi=200)
plt.close()
print("Saved:", p3)

# -------------------------------------------------------------
# 4. Pareto Frontier (sst2_pareto.png)
# -------------------------------------------------------------
pts = df_s[["avg_throughput_sps", "best_val_acc"]].values
is_pareto = np.ones(pts.shape[0], dtype=bool)
for i, c in enumerate(pts):
    if is_pareto[i]:
        is_pareto[is_pareto] = np.logical_not((pts[is_pareto, 0] <= c[0]) & (pts[is_pareto, 1] < c[1]))
        is_pareto[i] = True

df_s["is_pareto"] = is_pareto

fig, ax = plt.subplots(figsize=(13, 7))

markers = {"bpe_1000": "o", "bpe_3000": "X", "gpt2_50257": "s"}

# Plot non-pareto (faded)
for tok, marker in markers.items():
    for model, col in [("transformer", "#2B6CB0"), ("lstm", "#C93B2B")]:
        sub = df_s[(~df_s["is_pareto"]) & (df_s["tok_label"] == tok) & (df_s["model_type"] == model)]
        ax.scatter(sub["avg_throughput_sps"], sub["best_val_acc"], color=col, marker=marker, alpha=0.22, s=90)

# Plot pareto (bold, prominent)
for tok, marker in markers.items():
    for model, col in [("transformer", "#2B6CB0"), ("lstm", "#C93B2B")]:
        sub = df_s[(df_s["is_pareto"]) & (df_s["tok_label"] == tok) & (df_s["model_type"] == model)]
        if len(sub) > 0:
            ax.scatter(sub["avg_throughput_sps"], sub["best_val_acc"], color=col, marker=marker, s=240, linewidths=2.5, edgecolors="black" if marker=="o" else col)

ax.set_title("Porównanie Transformer vs LSTM: Front Pareto", fontweight="bold", pad=14, fontsize=18)
ax.set_xlabel("Przepustowość [próbki/s] — więcej = szybciej", fontweight="bold", labelpad=10, fontsize=16)
ax.set_ylabel("Dokładność walidacyjna [%]", fontweight="bold", labelpad=10, fontsize=16)
ax.tick_params(labelsize=14)

from matplotlib.lines import Line2D
legend_elements = [
    Line2D([0], [0], marker="o", color="w", markerfacecolor="#C93B2B", markersize=12, label="LSTM"),
    Line2D([0], [0], marker="o", color="w", markerfacecolor="#2B6CB0", markersize=12, label="Transformer"),
    Line2D([0], [0], color="w", label=""),
    Line2D([0], [0], marker="o", color="w", markerfacecolor="gray", markersize=11, label="BPE 1000"),
    Line2D([0], [0], marker="X", color="w", markerfacecolor="gray", markeredgecolor="gray", markersize=12, label="BPE 3000"),
    Line2D([0], [0], marker="s", color="w", markerfacecolor="gray", markersize=11, label="GPT-2 50k"),
]
ax.legend(handles=legend_elements, loc="upper right", fontsize=13, framealpha=0.95)

plt.tight_layout()
p4 = f"{out_dir}/sst2_pareto.png"
plt.savefig(p4, dpi=200)
plt.close()
print("Saved:", p4)

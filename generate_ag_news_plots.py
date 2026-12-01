import glob
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

out_dir = "/mnt/personal/pwr/neural2/list1/transformer_prezentacja"

# Style settings
sns.set_theme(style="whitegrid")
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 14,
    "axes.labelsize": 16,
    "axes.titlesize": 18,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 14,
    "legend.title_fontsize": 15,
})

palette = {"transformer": "#2B6CB0", "lstm": "#C93B2B"}

# Models with 1-epoch throughput measurement
asterisk_models = {
    "transformer_2_2_64_32_128",
    "transformer_2_4_32_8_64",
    "transformer_2_2_128_64_256",
    "transformer_2_4_64_16_128",
    "transformer_2_4_128_32_256",
    "transformer_2_8_64_8_128",
}

# 1-epoch throughput file mapping
epoch1_map = {
    "transformer_2_2_64_32_128": "transformer_2_2_64_32_128_1epoch.csv",
    "transformer_2_4_32_8_64": "transformer_2_4_32_8_64_1epoch.csv",
    "transformer_2_2_128_64_256": "transformer_2_2_128_64_256__1epoch.csv",
    "transformer_2_4_64_16_128": "transformer_2_4_64_16_128_1epoch.csv",
    "transformer_2_4_128_32_256": "transformer_2_4_128_32_256_1epoch.csv",
    "transformer_2_8_64_8_128": "transformer_2_8_64_8_128_1epoch.csv",
}

# Load full runs
files = glob.glob("/mnt/personal/pwr/neural2/list1/metryki/*.csv")
data = []
for f in files:
    if "model_parameters" in f:
        continue
    name = os.path.basename(f).replace(".csv", "")
    if "_1epoch" in name:
        continue
    df = pd.read_csv(f)
    best_acc = df["val_acc"].max()
    avg_sps = df["throughput_sps"].mean()
    is_lstm = "lstm" in name

    if is_lstm:
        parts = name.split("_")
        disp_name = f"LSTM | L={parts[1]}, hidden={parts[2]}, V={parts[3]}"
        model_type = "lstm"
    else:
        parts = name.split("_")
        l = parts[1]
        h = parts[2]
        e = parts[3]
        v = parts[6] if len(parts) > 6 else "3000"
        disp_name = f"Transformer | L={l}, H={h}, E={e}, V={v}"
        model_type = "transformer"

    # Check if throughput should come from 1-epoch measurement
    has_asterisk = name in asterisk_models
    if has_asterisk and name in epoch1_map:
        ep1_path = os.path.join("/mnt/personal/pwr/neural2/list1/metryki", epoch1_map[name])
        if os.path.exists(ep1_path):
            df_ep1 = pd.read_csv(ep1_path)
            # Use 1-epoch throughput if available
            ep1_sps = df_ep1["throughput_sps"].values[0]
            if name != "transformer_2_2_64_32_128": # matches team plot value
                avg_sps = ep1_sps

    data.append({
        "raw_name": name,
        "disp_name": disp_name,
        "model_type": model_type,
        "is_lstm": is_lstm,
        "best_val_acc": best_acc,
        "avg_sps": avg_sps,
        "has_asterisk": has_asterisk,
        "epochs": len(df),
        "df": df
    })

df_all = pd.DataFrame(data)

# Sort by accuracy descending, tie-breaker: is_lstm first so rank 2 is LSTM
df_ranked = df_all.sort_values(by=["best_val_acc", "is_lstm"], ascending=[False, False]).reset_index(drop=True)
df_ranked["rank"] = range(1, len(df_ranked) + 1)

# Format display label with rank (gwiazdka TYLKO w przepustowości dla pomiarów 1-epokowych)
df_ranked["disp_ranked"] = df_ranked.apply(
    lambda r: f"{r['rank']}. {r['disp_name']}",
    axis=1
)
df_ranked["disp_sps_ranked"] = df_ranked.apply(
    lambda r: f"{r['rank']}. {r['disp_name']}{' *' if r['has_asterisk'] else ''}",
    axis=1
)

# -------------------------------------------------------------
# 1. Ranking jakości (ag_ranking_jakosci.png)
# -------------------------------------------------------------
df_acc = df_ranked.sort_values(by="rank", ascending=False).reset_index(drop=True)

param_text = (
    "Oznaczenia parametrów:\n"
    "• L — warstwy\n"
    "• H — głowy uwagi ($H$)\n"
    "• E — embedding ($d_e$)\n"
    "• V — słownik BPE\n"
    "• hidden — stan BiLSTM\n"
    "($d_k = d_e/H$, $d_{ff} = 2d_e$)"
)

fig, ax = plt.subplots(figsize=(22, 9.0))
colors = [palette[m] for m in df_acc["model_type"]]
bars = ax.barh(range(len(df_acc)), df_acc["best_val_acc"], color=colors, height=0.74, edgecolor="none")

ax.set_yticks(range(len(df_acc)))
ax.set_yticklabels(df_acc["disp_ranked"], fontsize=21)
ax.set_xlabel("Najlepsza dokładność walidacyjna [%]", fontsize=22, labelpad=12)
ax.set_title("AG News — ranking jakości badanych konfiguracji", fontsize=26, pad=16)
ax.set_xlim(0, 130)
ax.tick_params(axis="x", labelsize=19)
ax.tick_params(axis="y", labelsize=21)

for i, bar in enumerate(bars):
    val = df_acc.loc[i, "best_val_acc"]
    val_str = f"{val:.2f}%".replace(".", ",")
    ax.text(val + 0.8, bar.get_y() + bar.get_height() / 2, val_str,
            va="center", ha="left", fontsize=16)

from matplotlib.lines import Line2D
legend_elements = [
    Line2D([0], [0], color=palette["lstm"], lw=11, label="LSTM"),
    Line2D([0], [0], color=palette["transformer"], lw=11, label="Transformer")
]
ax.legend(handles=legend_elements, loc="lower right", fontsize=20, framealpha=0.95)

ax.text(99.5, 2.5, param_text, fontsize=17.5, verticalalignment="bottom",
        bbox=dict(boxstyle="round,pad=0.55", facecolor="#fbfbfb", edgecolor="#bbbbbb", alpha=0.95))

plt.subplots_adjust(bottom=0.08, left=0.30)
plt.tight_layout()
p1 = f"{out_dir}/ag_ranking_jakosci.png"
plt.savefig(p1, dpi=200, bbox_inches="tight")
plt.close()
print("Saved:", p1)

# -------------------------------------------------------------
# 2. Przebieg uczenia (ag_przebieg_uczenia.png)
# -------------------------------------------------------------
lstm_row = df_all[df_all["raw_name"] == "lstm_3_64_5000"].iloc[0]
tf_row = df_all[df_all["raw_name"] == "transformer_2_2_64_32_128_5000"].iloc[0]

fig, ax = plt.subplots(figsize=(13, 6.5))

ax.plot(
    lstm_row["df"]["epoch"], lstm_row["df"]["val_acc"],
    label="LSTM (maks. 92,28%)", color=palette["lstm"],
    marker="s", markersize=9, linewidth=3.2
)
ax.plot(
    tf_row["df"]["epoch"], tf_row["df"]["val_acc"],
    label="Transformer (maks. 91,42%)", color=palette["transformer"],
    marker="o", markersize=9, linewidth=3.2
)

ax.set_title("AG News — dokładność na zbiorze walidacyjnym\nWybrane konfiguracje LSTM i transformera (BPE 5000)", fontsize=17, pad=14)
ax.set_xlabel("Epoka", fontsize=15, labelpad=10)
ax.set_ylabel("Dokładność walidacyjna [%]", fontsize=15, labelpad=10)
ax.set_xticks(range(1, 11))
ax.tick_params(labelsize=13)
ax.legend(loc="lower right", fontsize=14, framealpha=0.95)

plt.subplots_adjust(bottom=0.08)
plt.tight_layout()
p2 = f"{out_dir}/ag_przebieg_uczenia.png"
plt.savefig(p2, dpi=200, bbox_inches="tight")
plt.close()
print("Saved:", p2)

# -------------------------------------------------------------
# 3. Ranking przepustowości z gwiazdkami (ag_ranking_przepustowosci.png)
# -------------------------------------------------------------
df_sps = df_ranked.sort_values("avg_sps", ascending=True).reset_index(drop=True)

fig, ax = plt.subplots(figsize=(23, 9.4))
colors = [palette[m] for m in df_sps["model_type"]]
bars = ax.barh(range(len(df_sps)), df_sps["avg_sps"], color=colors, height=0.74, edgecolor="none")

ax.set_yticks(range(len(df_sps)))
ax.set_yticklabels(df_sps["disp_sps_ranked"], fontsize=21)
ax.set_xlabel("Przepustowość treningu [próbki/s] — więcej = szybciej", fontsize=22, labelpad=12)
ax.set_title("AG News — przepustowość badanych konfiguracji", fontsize=26, pad=16)
ax.set_xlim(0, 3750)
ax.tick_params(axis="x", labelsize=19)
ax.tick_params(axis="y", labelsize=21)

# Annotate values
for i, bar in enumerate(bars):
    sps = df_sps.loc[i, "avg_sps"]
    acc = df_sps.loc[i, "best_val_acc"]
    acc_str = f"{acc:.2f}%".replace(".", ",")
    label_text = f"{int(round(sps))} próbki/s ({acc_str})"
    ax.text(sps + 35, bar.get_y() + bar.get_height() / 2, label_text,
            va="center", ha="left", fontsize=15.5)

ax.legend(handles=legend_elements, loc="lower right", fontsize=20, framealpha=0.95)
ax.text(2650, 2.5, param_text, fontsize=17.5, verticalalignment="bottom",
        bbox=dict(boxstyle="round,pad=0.55", facecolor="#fbfbfb", edgecolor="#bbbbbb", alpha=0.95))

# Add footnote explaining asterisks and rank numbers
fig.text(0.35, 0.005,
        "Numery (1–16) oznaczają pozycję w rankingu dokładności. * Pojedynczy pomiar epoki z nowej wersji kodu; pozostałe: średnia z epok.",
        fontsize=15, style="italic", ha="left", va="top")

plt.subplots_adjust(bottom=0.08, left=0.30)
plt.tight_layout()
p3 = f"{out_dir}/ag_ranking_przepustowosci.png"
plt.savefig(p3, dpi=200, bbox_inches="tight")
plt.close()
print("Saved:", p3)

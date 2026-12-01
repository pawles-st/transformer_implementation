import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from classifier import Classifier

out_dir = "/mnt/personal/pwr/neural2/list1/transformer_prezentacja"

# Load SST-2 best model
model = Classifier(num_layers=2, d_e=64, d_k=16, d_v=16, d_ff=128, h=4)
model.head = torch.nn.Linear(128, 2)
state = torch.load("/mnt/personal/pwr/neural2/list1/data/SST-2/best_model.pt", map_location="cpu")
model.load_state_dict(state)
model.eval()

sentence = "remains utterly satisfied to remain the same throughout"
tokens, mask = model.tokeniser.encode(sentence)
emb = model.embedder(tokens)
pos_emb = model.positional_encoder(emb)

# Extract raw tokens for display
raw_tokens = [model.tokeniser.tokenizer.id_to_token(id) for id in tokens[0].tolist()]
# Clean tokens for aesthetic plotting: replace leading G with space or empty
display_tokens = [t.replace("Ġ", "") for t in raw_tokens]

print("Display tokens:", display_tokens)

attn_mask = torch.zeros(mask.shape, dtype=pos_emb.dtype, device=pos_emb.device)
attn_mask = attn_mask.masked_fill(~mask.bool(), float("-inf")).unsqueeze(1)

# Extract attention maps for each layer and head
x = pos_emb
attention_maps = {}

for l_idx, layer in enumerate(model.encoder.encoder_layers):
    attention_maps[l_idx] = []
    # Compute multi-head attention
    for h_idx, head in enumerate(layer.multi_head.heads):
        Q = x @ head.Wq
        K = x @ head.Wk
        V = x @ head.Wv
        scores = (Q @ K.transpose(1, 2)) * (head.d_k ** -0.5) + attn_mask
        A = torch.softmax(scores, dim=-1).squeeze(0)  # shape (seq_len, seq_len)
        A_np = A.detach().cpu().numpy()
        attention_maps[l_idx].append(A_np)

    # Forward layer through MHA + FFN to feed next layer
    m_h = layer.multi_head(x, mask=mask)
    m_h = layer.layer_norm1(m_h + x)
    y = layer.FFN(m_h)
    x = layer.layer_norm2(y + m_h)

# -------------------------------------------------------------
# Generate High-Resolution Heatmaps
# -------------------------------------------------------------
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 13,
})

for l_idx in range(2):
    for h_idx in range(4):
        A_np = attention_maps[l_idx][h_idx]

        fig, ax = plt.subplots(figsize=(8, 7.5))
        
        im = ax.imshow(A_np, cmap="viridis", aspect="auto", vmin=0, vmax=1)
        
        ax.set_xticks(range(len(display_tokens)))
        ax.set_yticks(range(len(display_tokens)))
        ax.set_xticklabels(display_tokens, rotation=45, ha="right", fontsize=13, fontweight="bold")
        ax.set_yticklabels(display_tokens, fontsize=13, fontweight="bold")
        
        ax.set_title(f"Warstwa {l_idx + 1} — Głowa {h_idx + 1}", fontsize=17, fontweight="bold", pad=12)
        
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=12)
        cbar.set_label("Waga uwagi (Attention weight)", fontsize=13, fontweight="bold", labelpad=8)
        
        plt.tight_layout()
        fname = f"{out_dir}/heatmap_layer{l_idx + 1}_head{h_idx + 1}_hr.png"
        plt.savefig(fname, dpi=250, bbox_inches="tight")
        plt.close()
        print("Saved:", fname)

print("All heatmaps generated successfully!")

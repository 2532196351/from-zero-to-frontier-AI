"""Fig 9.2 — MLA (Multi-head Latent Attention): KV 矩阵低秩投影."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from style import setup, PALETTE, save_pub

setup()
fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))

# Panel a: Standard MHA KV cache layout
ax = axes[0]
ax.set_xlim(0, 12); ax.set_ylim(0, 7); ax.axis("off")
ax.set_title("(a) 标准 MHA: KV cache = n × h × d_k (per layer)",
             fontsize=11, fontweight="bold")

# n tokens × 8 heads, each head d_k
n_tokens = 6
h = 8
for i in range(n_tokens):
    for head in range(h):
        rect = Rectangle((1 + head * 1.1, 6 - i * 0.7), 1.0, 0.6,
                         facecolor=PALETTE["WAVE2"], alpha=0.7,
                         edgecolor=PALETTE["INK"], lw=0.3)
        ax.add_patch(rect)
        if i == 0:
            ax.text(1 + head * 1.1 + 0.5, 6.7, f"H{head+1}", ha="center",
                    fontsize=7, color=PALETTE["INK"])
ax.text(0.5, 4.5, "tokens →\n(rows)",
        rotation=90, ha="center", va="center", fontsize=8,
        color=PALETTE["MUTED"], style="italic")
ax.text(6, 1.7, "总 KV cache = n × h × d_k × 2 (K+V)\n"
                "Llama-3-70B n=8192: 50 GB / batch",
        ha="center", fontsize=10, color=PALETTE["WARN"], fontweight="bold")

# Panel b: MLA - shared low-rank latent
ax = axes[1]
ax.set_xlim(0, 12); ax.set_ylim(0, 7); ax.axis("off")
ax.set_title("(b) MLA: 共享低秩 latent c_KV (per layer)",
             fontsize=11, fontweight="bold")

# n tokens × low-rank d_c latent
for i in range(n_tokens):
    rect = Rectangle((1, 6 - i * 0.7), 3.5, 0.6,
                     facecolor=PALETTE["ACCENT"], alpha=0.85,
                     edgecolor=PALETTE["INK"], lw=0.3)
    ax.add_patch(rect)
ax.text(2.75, 6.7, "c_KV (compressed)", ha="center",
        fontsize=8, color=PALETTE["INK"], fontweight="bold")

# Up-projection arrows
ax.annotate("", xy=(8, 4.5), xytext=(4.5, 4.5),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["INK"], lw=1))
ax.text(6.0, 4.8, "up-project\n(W_UK, W_UV)\n按 head 重建",
        ha="center", fontsize=8, color=PALETTE["INK"], style="italic")

# Reconstructed heads (smaller, more compact representation)
for head in range(h):
    rect = Rectangle((7.5 + head * 0.55, 4.0), 0.5, 1.0,
                     facecolor=PALETTE["WAVE2"], alpha=0.6,
                     edgecolor=PALETTE["INK"], lw=0.3)
    ax.add_patch(rect)
ax.text(9.7, 5.4, "8 heads K/V\n(临时重建,\n不缓存)",
        ha="center", fontsize=7.5, color=PALETTE["INK"], style="italic")

ax.text(6, 1.7,
        "总 KV cache = n × d_c × 1 (只存 c_KV)\n"
        "DeepSeek-V2 d_c=512: 节省 93% KV 内存",
        ha="center", fontsize=10, color=PALETTE["SUCCESS"], fontweight="bold")

fig.suptitle("Fig 9.2 | MLA: 把 multi-head KV 压成一个低秩 latent，推理时再投影回去",
             fontsize=12, fontweight="bold", y=1.01)
plt.tight_layout()
save_pub(fig, "fig_9_2_mla")
print("saved fig_9_2_mla")

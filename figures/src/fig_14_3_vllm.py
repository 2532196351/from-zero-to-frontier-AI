"""Fig 14.3 — vLLM PagedAttention 内存管理."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from style import setup, PALETTE, save_pub

setup()
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Panel a: naive KV cache (continuous allocation, fragmented)
ax = axes[0]
ax.set_xlim(0, 12); ax.set_ylim(0, 7); ax.axis("off")
ax.set_title("(a) Naive: 连续预分配 → 内存碎片化",
             fontsize=11, fontweight="bold")

# memory blocks
np.random.seed(3)
requests = [("Req A", 3, PALETTE["WAVE2"]),
            ("Req B", 5, PALETTE["WAVE3"]),
            ("Req C", 2, PALETTE["ACCENT"])]

# Each request has reserved max_len but only uses part
y = 5
for name, used, col in requests:
    # max_len = 8 blocks, used = used blocks
    for k in range(8):
        rect = Rectangle((1 + k * 1.2, y), 1.0, 0.5,
                         facecolor=col if k < used else "#EEEEEE",
                         alpha=0.85 if k < used else 0.4,
                         edgecolor=PALETTE["INK"], lw=0.3)
        ax.add_patch(rect)
    ax.text(0.5, y + 0.25, name, ha="right", va="center",
            fontsize=9, color=col, fontweight="bold")
    y -= 1.2

ax.text(6, 0.8, "浪费: 预留 max_len 但实际用 < max\n"
                "GPU 内存利用率 < 30%",
        ha="center", fontsize=9.5, color=PALETTE["WARN"],
        fontweight="bold", style="italic")

# Panel b: PagedAttention
ax = axes[1]
ax.set_xlim(0, 12); ax.set_ylim(0, 7); ax.axis("off")
ax.set_title("(b) PagedAttention: 按 token block 动态分配",
             fontsize=11, fontweight="bold")

# Block pool (left)
ax.text(0.5, 6.2, "Block Pool", fontsize=9.5,
        color=PALETTE["INK"], fontweight="bold")
for i in range(4):
    for j in range(6):
        idx = i * 6 + j
        # assign blocks: Req A: 0-2, Req B: 3-7, Req C: 8-9, free: 10-15
        if idx < 3:
            col = PALETTE["WAVE2"]; alpha = 0.85
        elif idx < 8:
            col = PALETTE["WAVE3"]; alpha = 0.85
        elif idx < 10:
            col = PALETTE["ACCENT"]; alpha = 0.85
        else:
            col = "#EEEEEE"; alpha = 0.5
        rect = Rectangle((0.4 + j * 0.55, 5.5 - i * 0.55), 0.5, 0.5,
                         facecolor=col, alpha=alpha,
                         edgecolor=PALETTE["INK"], lw=0.3)
        ax.add_patch(rect)
        ax.text(0.65 + j * 0.55, 5.75 - i * 0.55, str(idx),
                ha="center", va="center", fontsize=6, color="white")

# Logical block table (right) - each request has a list of physical blocks
ax.text(5.5, 6.2, "Block Tables (per request)", fontsize=9.5,
        color=PALETTE["INK"], fontweight="bold")
req_labels = [("Req A", [0, 1, 2], PALETTE["WAVE2"]),
              ("Req B", [3, 4, 5, 6, 7], PALETTE["WAVE3"]),
              ("Req C", [8, 9], PALETTE["ACCENT"])]
for i, (name, blocks, col) in enumerate(req_labels):
    y = 5.5 - i * 0.7
    ax.text(5.6, y, f"{name}:", ha="left", fontsize=10,
            color=col, fontweight="bold")
    for j, b in enumerate(blocks):
        rect = Rectangle((6.7 + j * 0.6, y - 0.2), 0.5, 0.4,
                         facecolor=col, alpha=0.85,
                         edgecolor=PALETTE["INK"], lw=0.3)
        ax.add_patch(rect)
        ax.text(6.95 + j * 0.6, y, str(b), ha="center", va="center",
                fontsize=7, color="white", fontweight="bold")

ax.text(6, 1.5, "✓ 按需分配 block (~16 token)\n"
                "✓ 共享 prefix (system prompt)\n"
                "✓ GPU 内存利用率 > 90%\n"
                "✓ 吞吐 24× 提升 (Kwon 2023)",
        ha="center", fontsize=9.5, color=PALETTE["SUCCESS"],
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3",
                  facecolor=PALETTE["BOX_INTU"],
                  edgecolor=PALETTE["SUCCESS"], lw=1))

fig.suptitle("Fig 14.3 | PagedAttention：把虚拟内存思想搬到 LLM KV cache",
             fontsize=12, fontweight="bold", y=1.02)
plt.tight_layout()
save_pub(fig, "fig_14_3_vllm")
print("saved fig_14_3_vllm")

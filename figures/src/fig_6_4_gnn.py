"""Fig 6.4 — GNN 消息传递三种 variant: GCN / GraphSAGE / GAT."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch
from style import setup, PALETTE, save_pub

setup()
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

def draw_graph(ax, weights, weight_label, title):
    ax.set_xlim(-3, 3); ax.set_ylim(-3, 3)
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(title, fontsize=11, fontweight="bold")
    # central node v
    cx, cy = 0, 0
    ax.add_patch(Circle((cx, cy), 0.4, facecolor=PALETTE["PRIMARY"],
                        edgecolor=PALETTE["INK"], lw=1))
    ax.text(cx, cy, "v", ha="center", va="center", color="white",
            fontsize=12, fontweight="bold")
    # 5 neighbors
    n = 5
    for i in range(n):
        ang = i * 2*np.pi/n + np.pi/2
        nx, ny = 2.2*np.cos(ang), 2.2*np.sin(ang)
        ax.add_patch(Circle((nx, ny), 0.3, facecolor=PALETTE["WAVE2"],
                            edgecolor=PALETTE["INK"], lw=0.6))
        ax.text(nx, ny, f"u{i+1}", ha="center", va="center", color="white",
                fontsize=8.5, fontweight="bold")
        # edge with weight
        w = weights[i]
        ax.plot([cx, nx], [cy, ny], color=PALETTE["MUTED"],
                lw=0.5 + w*4, alpha=0.6)
        # weight label on edge
        mx, my = (cx+nx)/2, (cy+ny)/2
        ax.text(mx + 0.18, my + 0.18, f"{weight_label}{i+1}={w:.2f}",
                fontsize=7, color=PALETTE["WARN"], fontweight="bold")

# (a) GCN: spectral normalized average
weights_gcn = np.full(5, 1/np.sqrt(5*5))
draw_graph(axes[0], weights_gcn, "α",
           "(a) GCN: 谱归一化平均\nα = 1/√(d_v·d_u)")

# (b) GraphSAGE: mean (or LSTM, max) aggregator
weights_sage = np.full(5, 0.2)
draw_graph(axes[1], weights_sage, "α",
           "(b) GraphSAGE: 邻居采样 + 平均/Pool/LSTM\nα = 1/|N(v)|")

# (c) GAT: learned attention weights
np.random.seed(0)
attn_weights = np.array([0.42, 0.10, 0.28, 0.08, 0.12])  # softmax-like
draw_graph(axes[2], attn_weights, "α",
           "(c) GAT: 自学注意力权重\nα = softmax(LeakyReLU(a^T [Wh_v ‖ Wh_u]))")

# Bottom unified formula
fig.text(0.5, -0.03,
         "统一形式：h_v^{(l+1)} = σ(Σ_{u∈N(v)} α_{v,u} · W^{(l)} h_u^{(l)})",
         ha="center", va="top", fontsize=11,
         color=PALETTE["INK"], fontweight="bold",
         bbox=dict(boxstyle="round,pad=0.4",
                   facecolor=PALETTE["BOX_THM"],
                   edgecolor=PALETTE["INK"], linewidth=0.5))

fig.suptitle("Fig 6.4 | GNN 消息传递三种 variant：差别在权重 α 怎么算",
             fontsize=12, fontweight="bold", y=1.02)
plt.tight_layout()
save_pub(fig, "fig_6_4_gnn")
print("saved fig_6_4_gnn")

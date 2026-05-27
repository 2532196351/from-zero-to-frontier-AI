"""Fig 10.5 — 多智能体协作拓扑：Hub-spoke / Peer / Hierarchical."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch
from style import setup, PALETTE, save_pub

setup()
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

def draw_agents(ax, kind, title):
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
    ax.set_title(title, fontsize=11, fontweight="bold")

    if kind == "hub":
        # Hub at center, 5 spokes
        ax.add_patch(Circle((5, 5), 0.7, facecolor=PALETTE["PRIMARY"],
                            edgecolor=PALETTE["INK"], lw=0.8))
        ax.text(5, 5, "Orchestrator", ha="center", va="center",
                color="white", fontsize=8.5, fontweight="bold")
        roles = ["Researcher", "Coder", "Critic", "Writer", "Validator"]
        for i, role in enumerate(roles):
            ang = np.pi/2 - 2 * np.pi * i / 5
            x, y = 5 + 3.5 * np.cos(ang), 5 + 3.5 * np.sin(ang)
            ax.add_patch(Circle((x, y), 0.6, facecolor=PALETTE["WAVE2"],
                                edgecolor=PALETTE["INK"], lw=0.6))
            ax.text(x, y, role, ha="center", va="center",
                    color="white", fontsize=8, fontweight="bold")
            # arrows bidirectional
            ax.annotate("", xy=(x - np.cos(ang)*0.7, y - np.sin(ang)*0.7),
                        xytext=(5 + np.cos(ang)*0.7, 5 + np.sin(ang)*0.7),
                        arrowprops=dict(arrowstyle="<|-|>", color=PALETTE["MUTED"], lw=1))
    elif kind == "peer":
        roles = ["Agent A", "Agent B", "Agent C", "Agent D", "Agent E"]
        positions = []
        for i, role in enumerate(roles):
            ang = np.pi/2 - 2 * np.pi * i / 5
            x, y = 5 + 3.0 * np.cos(ang), 5 + 3.0 * np.sin(ang)
            positions.append((x, y, role))
            ax.add_patch(Circle((x, y), 0.6, facecolor=PALETTE["ACCENT"],
                                edgecolor=PALETTE["INK"], lw=0.6))
            ax.text(x, y, role, ha="center", va="center",
                    color="white", fontsize=8, fontweight="bold")
        # all-pairs edges
        for i in range(len(positions)):
            for j in range(i+1, len(positions)):
                x1, y1, _ = positions[i]
                x2, y2, _ = positions[j]
                ax.plot([x1, x2], [y1, y2], color=PALETTE["MUTED"], lw=0.5, alpha=0.5)
    elif kind == "hier":
        # Top-level Manager
        ax.add_patch(Circle((5, 8.5), 0.6, facecolor=PALETTE["PRIMARY"],
                            edgecolor=PALETTE["INK"], lw=0.6))
        ax.text(5, 8.5, "Manager", ha="center", va="center",
                color="white", fontsize=8, fontweight="bold")
        # 2 lieutenants
        for i, lt in enumerate(["L1", "L2"]):
            lx = 3 + i * 4
            ax.add_patch(Circle((lx, 5.5), 0.5, facecolor=PALETTE["WAVE2"],
                                edgecolor=PALETTE["INK"], lw=0.6))
            ax.text(lx, 5.5, lt, ha="center", va="center",
                    color="white", fontsize=8, fontweight="bold")
            ax.annotate("", xy=(lx, 6.0), xytext=(5, 8.0),
                        arrowprops=dict(arrowstyle="-|>", color=PALETTE["MUTED"], lw=1))
            # 2 workers each
            for j in range(2):
                wx = lx - 1 + j * 2
                wy = 2.5
                ax.add_patch(Circle((wx, wy), 0.45, facecolor=PALETTE["ACCENT"],
                                    edgecolor=PALETTE["INK"], lw=0.6))
                ax.text(wx, wy, f"W", ha="center", va="center",
                        color="white", fontsize=7.5, fontweight="bold")
                ax.annotate("", xy=(wx, wy + 0.45), xytext=(lx, 5.0),
                            arrowprops=dict(arrowstyle="-|>", color=PALETTE["MUTED"], lw=0.8))

draw_agents(axes[0], "hub", "(a) Hub-and-Spoke\n中心 orchestrator 分发任务")
draw_agents(axes[1], "peer", "(b) Peer-to-Peer\n平等讨论，无中心")
draw_agents(axes[2], "hier", "(c) Hierarchical\n多层管理，任务下放")

# Bottom
fig.text(0.5, -0.02,
         "适用：(a) 任务明确可分解（Claude Code, AutoGPT）；"
         "(b) 创意/辩论（多 LLM 讨论）；(c) 大型项目分层管理（一些企业 agent 系统）。",
         ha="center", va="top", fontsize=10,
         color=PALETTE["INK"], style="italic")

fig.suptitle("Fig 10.5 | 多智能体协作的三种典型拓扑",
             fontsize=12, fontweight="bold", y=1.02)
plt.tight_layout()
save_pub(fig, "fig_10_5_multiagent")
print("saved fig_10_5_multiagent")

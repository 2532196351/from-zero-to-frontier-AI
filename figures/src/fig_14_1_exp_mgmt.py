"""Fig 14.1 — ML 实验管理工作流."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from style import setup, PALETTE, save_pub

setup()
fig, ax = plt.subplots(figsize=(14, 6.5))
ax.set_xlim(0, 14); ax.set_ylim(0, 6.5); ax.axis("off")

stages = [
    ("代码 + 配置", "Git commit hash\n+ Hydra/OmegaConf", PALETTE["WAVE2"]),
    ("超参网格", "W&B Sweep /\nOptuna / Ray Tune", PALETTE["PRIMARY"]),
    ("训练 jobs", "Slurm / Kubernetes\nDocker 容器", PALETTE["WAVE3"]),
    ("日志 + Metrics", "W&B / MLflow /\nTensorBoard", PALETTE["ACCENT"]),
    ("Artifact 仓库", "权重 / 数据集 /\n评测结果", PALETTE["WARN"]),
    ("可复现性", "随机种子 + 环境 +\n数据版本锁定", PALETTE["SUCCESS"]),
]

W = 2.0
gap = 0.18
total_w = len(stages) * W + (len(stages)-1) * gap
x0 = (14 - total_w) / 2
y = 2.8
for i, (name, sub, col) in enumerate(stages):
    x = x0 + i * (W + gap)
    bb = FancyBboxPatch((x, y), W, 2.0,
                        boxstyle="round,pad=0.04,rounding_size=0.12",
                        facecolor=col, alpha=0.92,
                        edgecolor=PALETTE["INK"], lw=0.6)
    ax.add_patch(bb)
    ax.text(x + W/2, y + 1.55, name, ha="center", va="center",
            color="white", fontsize=10, fontweight="bold")
    ax.text(x + W/2, y + 0.8, sub, ha="center", va="center",
            color="white", fontsize=8, style="italic")
    if i < len(stages) - 1:
        ax.annotate("", xy=(x + W + gap, y + 1.0), xytext=(x + W, y + 1.0),
                    arrowprops=dict(arrowstyle="-|>", color=PALETTE["INK"], lw=1.2))

# Closing loop (feedback)
ax.annotate("", xy=(x0 + W/2, y - 0.15), xytext=(x0 + 5*(W+gap) + W/2, y - 0.15),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["MUTED"], lw=1.2,
                            ls="--",
                            connectionstyle="arc3,rad=-0.2"))
ax.text(7, 1.4, "下一轮迭代", ha="center", fontsize=10,
        color=PALETTE["MUTED"], fontweight="bold", style="italic")

# Top: principles
ax.text(0.4, 6.0, "Fig 14.1 | ML 实验管理：可复现是底线，可对比是目标",
        ha="left", va="bottom", fontsize=12, fontweight="bold")
ax.text(0.4, 5.7,
        "工业级要求：任何一次实验都能被同事在 1 周后完全复现 (code + data + env + seed)。",
        ha="left", va="bottom", fontsize=9.5,
        color=PALETTE["MUTED"], style="italic")

# Bottom takeaway
ax.text(7, 0.5,
        "▎没有实验管理 → 调参像盲人摸象 → 90% 时间花在'我上次是怎么训的'",
        ha="center", fontsize=10, color=PALETTE["WARN"], style="italic",
        fontweight="bold")

plt.tight_layout()
save_pub(fig, "fig_14_1_exp_mgmt")
print("saved fig_14_1_exp_mgmt")

"""Fig 1.4 — AI 系统生命周期：8 阶段闭环 + 监控反馈."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
from style import setup, PALETTE, save_pub

setup()

fig, ax = plt.subplots(figsize=(11, 7.5))

# Circular layout: 8 stages around the clock
stages = [
    ("问题定义",   "明确目标 · KPI · 失败成本", PALETTE["WAVE1"]),
    ("数据采集",   "源头 · 法律 · 标注协议",    PALETTE["WAVE2"]),
    ("数据治理",   "清洗 · 去重 · 偏差审查",    PALETTE["WAVE2"]),
    ("建模训练",   "架构 · 损失 · 优化 · 调参",  PALETTE["PRIMARY"]),
    ("评测验证",   "测试集 · 鲁棒 · 公平 · 校准", PALETTE["WAVE3"]),
    ("部署上线",   "服务化 · KV cache · A/B",   PALETTE["ACCENT"]),
    ("监控运营",   "漂移 · 延迟 · 用户反馈",    PALETTE["WARN"]),
    ("迭代再训", "下线 · 数据增量 · 重训",   PALETTE["SUCCESS"]),
]

n = len(stages)
R = 2.6
cx, cy = 0, 0
angles = np.linspace(np.pi/2, np.pi/2 - 2*np.pi, n, endpoint=False)

positions = []
for ang in angles:
    x = cx + R * np.cos(ang)
    y = cy + R * np.sin(ang)
    positions.append((x, y))

# Boxes for stages
for (x, y), (name, sub, col) in zip(positions, stages):
    bb = FancyBboxPatch((x - 0.95, y - 0.42), 1.9, 0.84,
                        boxstyle="round,pad=0.04,rounding_size=0.14",
                        facecolor=col, edgecolor=PALETTE["INK"],
                        linewidth=0.8, alpha=0.92)
    ax.add_patch(bb)
    ax.text(x, y + 0.12, name,
            ha="center", va="center",
            fontsize=10.5, fontweight="bold", color="white")
    ax.text(x, y - 0.18, sub,
            ha="center", va="center",
            fontsize=8.2, color="white", alpha=0.95)

# Clockwise arrows between adjacent stages
for i in range(n):
    (x1, y1) = positions[i]
    (x2, y2) = positions[(i + 1) % n]
    # midpoint-based curved arrow toward center? use arc connection
    arr = FancyArrowPatch((x1, y1), (x2, y2),
                          connectionstyle="arc3,rad=-0.22",
                          arrowstyle="-|>", mutation_scale=14,
                          color=PALETTE["INK"], linewidth=1.0,
                          alpha=0.8, shrinkA=20, shrinkB=20)
    ax.add_patch(arr)

# Central concept: feedback loop hub
hub = Circle((0, 0), 0.85, facecolor=PALETTE["BOX_INTU"],
             edgecolor=PALETTE["SUCCESS"], linewidth=1.4)
ax.add_patch(hub)
ax.text(0, 0.15, "持续学习", ha="center", va="center",
        fontsize=11, fontweight="bold", color=PALETTE["SUCCESS"])
ax.text(0, -0.15, "feedback loop", ha="center", va="center",
        fontsize=8, color=PALETTE["SUCCESS"], style="italic")

# Feedback dashed arrows from "监控运营" back to "数据采集" and "数据治理"
mon_x, mon_y = positions[6]
data_x, data_y = positions[1]
gov_x, gov_y = positions[2]

ax.annotate("", xy=(data_x + 0.4, data_y + 0.4),
            xytext=(mon_x - 0.4, mon_y - 0.4),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["WARN"],
                            lw=1.2, linestyle=(0, (4, 2)),
                            shrinkA=10, shrinkB=10,
                            connectionstyle="arc3,rad=0.55"))
ax.text(-2.6, -0.3, "线上故障\n回流再训练",
        ha="center", va="center",
        fontsize=8.5, color=PALETTE["WARN"], style="italic")

# Safety / governance ring (outer dashed ring)
guard = Circle((0, 0), R + 0.85,
               facecolor="none", edgecolor=PALETTE["MUTED"],
               linewidth=1.0, linestyle=(0, (3, 3)))
ax.add_patch(guard)
ax.text(0, R + 0.85 + 0.2, "安全 · 治理 · 合规 · 隐私 — 必须包络所有阶段",
        ha="center", va="bottom",
        fontsize=9, color=PALETTE["MUTED"], fontweight="bold")

# title
ax.text(-3.6, 4.0, "Fig 1.4 | AI 系统不是线性流水线，而是闭环",
        ha="left", va="top",
        fontsize=12, fontweight="bold", color=PALETTE["INK"])
ax.text(-3.6, 3.65,
        "8 个核心阶段 + 中心持续学习反馈 + 外层治理包络。\n"
        "实线 = 前向推进；虚线 = 监控触发的回流。",
        ha="left", va="top",
        fontsize=9, color=PALETTE["MUTED"], style="italic")

ax.set_xlim(-4.0, 4.0)
ax.set_ylim(-3.8, 4.2)
ax.set_aspect("equal")
ax.axis("off")

plt.tight_layout()
save_pub(fig, "fig_1_4_lifecycle")
print("saved fig_1_4_lifecycle")

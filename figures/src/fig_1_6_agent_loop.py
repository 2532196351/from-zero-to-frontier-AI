"""Fig 1.6 — 智能体闭环：感知 → 规划 → 行动 → 反思 + LLM 大脑 + 工具 + 记忆."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
from style import setup, PALETTE, save_pub

setup()

fig, ax = plt.subplots(figsize=(11.5, 7))

# Center: LLM brain
brain_x, brain_y = 0, 0
brain = FancyBboxPatch((brain_x - 1.2, brain_y - 0.8), 2.4, 1.6,
                       boxstyle="round,pad=0.05,rounding_size=0.18",
                       facecolor=PALETTE["PRIMARY"], edgecolor=PALETTE["INK"],
                       linewidth=1.0)
ax.add_patch(brain)
ax.text(brain_x, brain_y + 0.18, "LLM",
        ha="center", va="center",
        fontsize=18, fontweight="bold", color="white")
ax.text(brain_x, brain_y - 0.32, "推理 / 规划核心",
        ha="center", va="center",
        fontsize=9.5, color="white")

# Four loop stages around the LLM
stages = [
    dict(name="① 感知 Perceive",
         pos=(-3.8, 1.8), sub="读取环境状态\n（文本/图像/API 返回）",
         color=PALETTE["WAVE2"]),
    dict(name="② 规划 Plan",
         pos=(3.8, 1.8), sub="拆解任务 + ReAct\nchain-of-thought",
         color=PALETTE["WAVE3"]),
    dict(name="③ 行动 Act",
         pos=(3.8, -1.8), sub="调用工具 / 写代码 /\n生成回复 / 操作环境",
         color=PALETTE["ACCENT"]),
    dict(name="④ 反思 Reflect",
         pos=(-3.8, -1.8), sub="评估结果 / 记忆 /\n更新策略（Reflexion）",
         color=PALETTE["SUCCESS"]),
]

for s in stages:
    x, y = s["pos"]
    bb = FancyBboxPatch((x - 1.4, y - 0.65), 2.8, 1.3,
                        boxstyle="round,pad=0.04,rounding_size=0.14",
                        facecolor=s["color"], edgecolor=PALETTE["INK"],
                        linewidth=0.8, alpha=0.92)
    ax.add_patch(bb)
    ax.text(x, y + 0.22, s["name"],
            ha="center", va="center",
            fontsize=11, fontweight="bold", color="white")
    ax.text(x, y - 0.25, s["sub"],
            ha="center", va="center",
            fontsize=8.5, color="white")

# Loop arrows (clockwise: perceive -> plan -> act -> reflect -> perceive)
loop_order = [0, 1, 2, 3, 0]
for i in range(4):
    a = stages[loop_order[i]]["pos"]
    b = stages[loop_order[i+1]]["pos"]
    # offset to avoid touching boxes
    arr = FancyArrowPatch(a, b,
                          connectionstyle="arc3,rad=0.28",
                          arrowstyle="-|>", mutation_scale=14,
                          color=PALETTE["INK"], linewidth=1.1,
                          shrinkA=25, shrinkB=25,
                          alpha=0.7)
    ax.add_patch(arr)

# Each stage also connects to LLM (radial)
for s in stages:
    x, y = s["pos"]
    arr = FancyArrowPatch((brain_x + (1.0 if x>0 else -1.0), brain_y + (0.5 if y>0 else -0.5)),
                          (x - (1.0 if x>0 else -1.0)*0.6,
                           y - (0.4 if y>0 else -0.4)*0.6),
                          arrowstyle="<|-", mutation_scale=10,
                          color=s["color"], linewidth=0.9,
                          alpha=0.5)
    ax.add_patch(arr)

# Side panels: Tools & Memory
# Tools (top)
tools_box = FancyBboxPatch((-1.5, 2.7), 3.0, 0.95,
                           boxstyle="round,pad=0.05,rounding_size=0.12",
                           facecolor=PALETTE["BOX_THM"], edgecolor=PALETTE["WARN"],
                           linewidth=1.2)
ax.add_patch(tools_box)
ax.text(0, 3.45, "外部工具集",
        ha="center", va="center", fontsize=10.5,
        fontweight="bold", color=PALETTE["WARN"])
ax.text(0, 3.05, "搜索 · 代码执行 · 数据库 · API · 其他 Agent",
        ha="center", va="center", fontsize=9, color=PALETTE["INK"])

# Memory (bottom)
mem_box = FancyBboxPatch((-1.5, -3.65), 3.0, 0.95,
                          boxstyle="round,pad=0.05,rounding_size=0.12",
                          facecolor=PALETTE["BOX_DIVE"], edgecolor="#6A4C93",
                          linewidth=1.2)
ax.add_patch(mem_box)
ax.text(0, -2.9, "记忆系统",
        ha="center", va="center", fontsize=10.5,
        fontweight="bold", color="#6A4C93")
ax.text(0, -3.3, "短期：上下文窗口   长期：向量数据库 + 知识图谱",
        ha="center", va="center", fontsize=9, color=PALETTE["INK"])

# Connect tools <-> brain
ax.annotate("", xy=(0, 0.8), xytext=(0, 2.7),
            arrowprops=dict(arrowstyle="<|-|>", color=PALETTE["WARN"],
                            lw=1.1, alpha=0.7))
ax.annotate("", xy=(0, -0.8), xytext=(0, -2.7),
            arrowprops=dict(arrowstyle="<|-|>", color="#6A4C93",
                            lw=1.1, alpha=0.7))

# Outer "环境" envelope
from matplotlib.patches import Rectangle
env_box = Rectangle((-5.5, -4.0), 11, 7.7,
                    facecolor="none", edgecolor=PALETTE["MUTED"],
                    linewidth=0.8, linestyle=(0, (5, 4)))
ax.add_patch(env_box)
ax.text(-5.4, 3.55, "环境 Environment", ha="left", va="bottom",
        fontsize=9.5, color=PALETTE["MUTED"], fontweight="bold",
        style="italic")

# title
ax.text(-5.5, 4.0, "Fig 1.6 | 智能体 = LLM 大脑 + 感知-规划-行动-反思闭环 + 工具 + 记忆",
        ha="left", va="bottom",
        fontsize=11.5, fontweight="bold", color=PALETTE["INK"])

ax.set_xlim(-6, 6)
ax.set_ylim(-4.3, 4.4)
ax.set_aspect("equal")
ax.axis("off")

plt.tight_layout()
save_pub(fig, "fig_1_6_agent_loop")
print("saved fig_1_6_agent_loop")

"""Fig 10.4 — ReAct vs Plan-and-Solve vs Reflexion 三种 agent 范式对比."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from style import setup, PALETTE, save_pub

setup()
fig, axes = plt.subplots(1, 3, figsize=(15, 6))

def loop(ax, steps, title, color):
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
    ax.set_title(title, fontsize=11, fontweight="bold", color=color)
    n = len(steps)
    R = 3.5; cx, cy = 5, 5
    # arrange steps on a circle
    for i, (name, sub) in enumerate(steps):
        ang = np.pi/2 - 2 * np.pi * i / n
        x, y = cx + R * np.cos(ang), cy + R * np.sin(ang)
        bb = FancyBboxPatch((x - 1.0, y - 0.55), 2.0, 1.1,
                            boxstyle="round,pad=0.04,rounding_size=0.12",
                            facecolor=color, alpha=0.92,
                            edgecolor=PALETTE["INK"], lw=0.6)
        ax.add_patch(bb)
        ax.text(x, y + 0.18, name, ha="center", va="center",
                color="white", fontsize=9, fontweight="bold")
        ax.text(x, y - 0.22, sub, ha="center", va="center",
                color="white", fontsize=7.5, style="italic")
    # arrows
    for i in range(n):
        ang_a = np.pi/2 - 2 * np.pi * i / n
        ang_b = np.pi/2 - 2 * np.pi * (i + 1) / n
        xa, ya = cx + R * np.cos(ang_a), cy + R * np.sin(ang_a)
        xb, yb = cx + R * np.cos(ang_b), cy + R * np.sin(ang_b)
        arr = FancyArrowPatch((xa, ya), (xb, yb),
                              connectionstyle="arc3,rad=-0.3",
                              arrowstyle="-|>", mutation_scale=12,
                              color=PALETTE["INK"], lw=0.9,
                              shrinkA=25, shrinkB=25, alpha=0.6)
        ax.add_patch(arr)

loop(axes[0], [
    ("Thought", "推理"),
    ("Action", "调用 tool"),
    ("Observation", "观察结果"),
], "(a) ReAct (Yao 2022)\nReason + Act 交错", PALETTE["PRIMARY"])

loop(axes[1], [
    ("Plan", "完整计划"),
    ("Step 1", "执行子任务"),
    ("Step 2", "执行子任务"),
    ("Step N", "执行子任务"),
    ("Synthesize", "整合输出"),
], "(b) Plan-and-Solve (Wang 2023)\n先规划再执行", PALETTE["ACCENT"])

loop(axes[2], [
    ("Attempt", "做一次"),
    ("Self-eval", "自评"),
    ("Reflect", "总结教训"),
    ("Retry", "重做"),
], "(c) Reflexion (Shinn 2023)\n失败-反思-重试", PALETTE["SUCCESS"])

# Bottom comparison
fig.text(0.5, -0.02,
         "适用场景：(a) 工具密集型短链 (3-10 步)；(b) 已知任务可分解的长链；(c) 试错型任务 (数学/代码 unit test)。",
         ha="center", va="top", fontsize=10,
         color=PALETTE["INK"], style="italic")

fig.suptitle("Fig 10.4 | 三种 agent 范式：先思考方式 → 决定架构",
             fontsize=12, fontweight="bold", y=1.02)
plt.tight_layout()
save_pub(fig, "fig_10_4_agent_loop")
print("saved fig_10_4_agent_loop")

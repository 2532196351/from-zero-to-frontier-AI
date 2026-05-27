"""Fig 8.7 — 推理模型训练流程：CoT generate → 自动奖励 → RL 优化 (o1 / DeepSeek-R1 style)."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from style import setup, PALETTE, save_pub

setup()

fig, ax = plt.subplots(figsize=(13.5, 7))

# Stage boxes laid out as flowchart
def stage(x, y, w, h, name, sub, color):
    bb = FancyBboxPatch((x, y), w, h,
                        boxstyle="round,pad=0.04,rounding_size=0.12",
                        facecolor=color, edgecolor=PALETTE["INK"],
                        linewidth=0.7, alpha=0.92)
    ax.add_patch(bb)
    ax.text(x + w/2, y + h - 0.25, name,
            ha="center", va="center",
            fontsize=10.5, fontweight="bold", color="white")
    ax.text(x + w/2, y + 0.22, sub,
            ha="center", va="center",
            fontsize=8.3, color="white", style="italic")

# input prompt pool
stage(0.4, 4.5, 2.4, 1.3, "Prompts",
      "数学/代码/逻辑题\n(可自动验证答案)", PALETTE["WAVE2"])

# Policy generates CoT + answer
stage(3.4, 4.5, 2.6, 1.3, "Policy π_θ",
      "生成 CoT + answer\n(采样 K 个)", PALETTE["PRIMARY"])

# Verifier scores
stage(6.6, 4.5, 2.6, 1.3, "Verifier",
      "正确答案 check\n(规则 / unit test)", PALETTE["SUCCESS"])

# Reward
stage(9.8, 4.5, 2.4, 1.3, "Reward",
      "r = 1 (对) / 0 (错)\n+ format penalty",
      PALETTE["ACCENT"])

# GRPO / RLOO update
stage(6.6, 2.2, 2.6, 1.3, "GRPO / RLOO",
      "policy gradient\n(无 value 网络)",
      PALETTE["WARN"])

# Updated Policy back
stage(3.4, 2.2, 2.6, 1.3, "Updated Policy",
      "更新参数",
      PALETTE["PRIMARY"])

# Arrows
def arrow(x1, y1, x2, y2, color, label=None, style="-|>"):
    arr = FancyArrowPatch((x1, y1), (x2, y2),
                          arrowstyle=style, mutation_scale=12,
                          color=color, linewidth=1.2)
    ax.add_patch(arr)
    if label:
        ax.text((x1 + x2)/2, (y1 + y2)/2 + 0.15, label,
                ha="center", va="center", fontsize=8.5,
                color=color, style="italic")

arrow(2.8, 5.15, 3.4, 5.15, PALETTE["INK"])
arrow(6.0, 5.15, 6.6, 5.15, PALETTE["INK"], "(CoT, ans)")
arrow(9.2, 5.15, 9.8, 5.15, PALETTE["INK"])

# reward → GRPO
arrow(11, 4.5, 9.2, 3.5, PALETTE["ACCENT"], "reward",
      style="-|>")

# GRPO → updated policy
arrow(6.6, 2.85, 6.0, 2.85, PALETTE["WARN"])

# Updated policy → Policy (loop back)
arrow(4.7, 3.5, 4.7, 4.5, PALETTE["PRIMARY"], "next iteration")

# Emergent self-reflection (callout)
ax.text(7, 0.7,
        "▎涌现：在足够多 RL iterations 后，模型自发学会\n"
        "'wait, let me re-check...' / 'I think there's an error in my reasoning above...'\n"
        "这就是 o1 / DeepSeek-R1 / o3 等 reasoning model 的核心训练 recipe。",
        ha="center", va="center", fontsize=9.5,
        color=PALETTE["INK"],
        bbox=dict(boxstyle="round,pad=0.4",
                  facecolor=PALETTE["BOX_INTU"],
                  edgecolor=PALETTE["SUCCESS"], linewidth=1))

# Title
ax.text(0.4, 6.5, "Fig 8.7 | 推理模型 (Reasoning LLM) 训练流程：RL on verifiable tasks",
        ha="left", va="bottom", fontsize=12, fontweight="bold",
        color=PALETTE["INK"])
ax.text(0.4, 6.25,
        "关键：奖励来自'答案是否正确'(可自动验证)，而非来自 RM (人类偏好) —— 完全去除了人类标注瓶颈。",
        ha="left", va="bottom", fontsize=9,
        color=PALETTE["MUTED"], style="italic")

ax.set_xlim(0, 13)
ax.set_ylim(0, 6.8)
ax.axis("off")
plt.tight_layout()
save_pub(fig, "fig_8_7_reasoning")
print("saved fig_8_7_reasoning")

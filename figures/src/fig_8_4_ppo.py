"""Fig 8.4 — RLHF PPO 三模型对话：Policy + Value + Reward + (frozen) Reference."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from style import setup, PALETTE, save_pub

setup()

fig, ax = plt.subplots(figsize=(13.5, 7.2))

# Models laid out as 4 boxes
def model_box(x, y, w, h, name, sub, role, color, trainable=True):
    bb = FancyBboxPatch((x, y), w, h,
                        boxstyle="round,pad=0.04,rounding_size=0.14",
                        facecolor=color, edgecolor=PALETTE["INK"],
                        linewidth=0.8, alpha=0.92)
    ax.add_patch(bb)
    ax.text(x + w/2, y + h - 0.3, name,
            ha="center", va="center",
            fontsize=11, fontweight="bold", color="white")
    ax.text(x + w/2, y + h - 0.6, sub,
            ha="center", va="center",
            fontsize=8.5, color="white", style="italic")
    ax.text(x + w/2, y + 0.18, role,
            ha="center", va="center",
            fontsize=8, color="white")
    if not trainable:
        ax.text(x + w - 0.15, y + h - 0.18, "[锁定]",
                ha="right", va="top", fontsize=10, color="white")

# Policy (top-left, trainable)
model_box(1.0, 4.5, 2.8, 2.0, "Policy 策略 π",
          "from SFT model", "生成 response", PALETTE["PRIMARY"])

# Reference (bottom-left, frozen)
model_box(1.0, 1.8, 2.8, 2.0, "Reference 参考 π_ref",
          "frozen SFT model", "KL 锚点 (防漂)",
          PALETTE["MUTED"], trainable=False)

# Value (top-middle, trainable)
model_box(5.2, 4.5, 2.8, 2.0, "Value 价值 V",
          "scalar head", "估算 expected return",
          PALETTE["WAVE3"])

# Reward (top-right, frozen)
model_box(9.4, 4.5, 2.8, 2.0, "Reward Model RM",
          "from human pref", "对 response 评分",
          PALETTE["ACCENT"], trainable=False)

# Output collection
model_box(5.2, 1.8, 2.8, 2.0, "Rollouts",
          "prompt → response", "(state, action, reward)",
          PALETTE["WAVE2"])

# PPO loss aggregator
model_box(9.4, 1.8, 2.8, 2.0, "PPO Loss",
          "clipped surrogate", "+ KL penalty + V loss",
          PALETTE["WARN"])

# Arrows
# prompts -> policy
ax.annotate("prompts", xy=(1.0, 5.5), xytext=(-0.2, 5.5),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["INK"], lw=1.2),
            fontsize=9, color=PALETTE["INK"], fontweight="bold",
            ha="right", va="center")

# policy -> rollout
ax.annotate("", xy=(5.2, 2.8), xytext=(2.4, 4.5),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["PRIMARY"],
                            lw=1.2, connectionstyle="arc3,rad=0.2"))
ax.text(3.5, 3.7, "采样 response", ha="center", va="center",
        fontsize=8, color=PALETTE["PRIMARY"], style="italic")

# rollout -> RM (scoring)
ax.annotate("", xy=(9.4, 2.8), xytext=(8.0, 2.8),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["ACCENT"], lw=1.2))
ax.text(8.7, 3.1, "评分", ha="center", va="center",
        fontsize=8.5, color=PALETTE["ACCENT"], style="italic")

# RM -> reward path -> PPO loss (downward arrow)
ax.annotate("", xy=(10.8, 3.8), xytext=(10.8, 4.5),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["ACCENT"], lw=1.2))
ax.text(11.4, 4.2, "scalar r", ha="left", va="center",
        fontsize=8.5, color=PALETTE["ACCENT"], style="italic", fontweight="bold")

# Value -> PPO loss
ax.annotate("", xy=(10.5, 3.8), xytext=(8.0, 5.3),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["WAVE3"], lw=1.2,
                            connectionstyle="arc3,rad=0.25"))
ax.text(9.4, 4.8, "V(s)", ha="center", va="center",
        fontsize=8, color=PALETTE["WAVE3"], style="italic")

# Policy KL to Reference
ax.annotate("", xy=(2.4, 3.8), xytext=(2.4, 4.5),
            arrowprops=dict(arrowstyle="<|-|>", color=PALETTE["MUTED"], lw=1.0))
ax.text(2.0, 4.15, "KL", ha="center", va="center",
        fontsize=9, color=PALETTE["MUTED"], fontweight="bold")

# PPO loss back to Policy & Value (training signal)
ax.annotate("", xy=(3.8, 5.0), xytext=(9.4, 2.4),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["WARN"], lw=1.4,
                            connectionstyle="arc3,rad=-0.4"))
ax.text(6.5, 6.7, "gradient (训练 Policy + Value)",
        ha="center", va="center", fontsize=9,
        color=PALETTE["WARN"], fontweight="bold")

# Title
ax.text(0.5, 7.0, "Fig 8.4 | RLHF (PPO) 训练流水线：3 个模型 + 1 个 frozen 参考",
        ha="left", va="bottom", fontsize=12, fontweight="bold",
        color=PALETTE["INK"])
ax.text(0.5, 6.8, "[锁定] = 不训练；Policy 与 Value 同时学；KL penalty 防止 Policy 离 SFT 太远 (生成漂移)。",
        ha="left", va="bottom", fontsize=9,
        color=PALETTE["MUTED"], style="italic")

# Bottom warning
warning = (
    "⚠ 训练时显存占用 ≈ 4 个 7B 模型 = 30GB+，是 SFT 的 4 倍。\n"
    "  这是 DPO (§Fig 8.5) 出现的核心动机 —— 用闭式解去掉 Reward Model 与 Value 网络。"
)
ax.text(7, 0.5, warning, ha="center", va="center",
        fontsize=9.3, color=PALETTE["WARN"],
        bbox=dict(boxstyle="round,pad=0.4",
                  facecolor=PALETTE["BOX_WARN"],
                  edgecolor=PALETTE["WARN"], linewidth=1))

ax.set_xlim(-1.5, 13)
ax.set_ylim(0, 7.2)
ax.axis("off")
plt.tight_layout()
save_pub(fig, "fig_8_4_ppo")
print("saved fig_8_4_ppo")

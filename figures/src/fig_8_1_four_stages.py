"""Fig 8.1 — 大模型训练 4 阶段总览：Pretrain → SFT → RM → RLHF (+ optional RL post-training)."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from style import setup, PALETTE, save_pub

setup()

fig, ax = plt.subplots(figsize=(14, 6.5))

stages = [
    dict(name="① 预训练\nPretraining",
         data="互联网海量文本\n10T+ tokens",
         goal="学世界知识 + 语言",
         method="next-token loss",
         cost="¥¥¥¥ (90% 总成本)",
         color=PALETTE["WAVE2"]),
    dict(name="② 监督微调\nSFT",
         data="高质量指令对\n~10k-1M 条",
         goal="学交互形式",
         method="prompt-completion CE",
         cost="¥¥",
         color=PALETTE["PRIMARY"]),
    dict(name="③ 奖励模型\nReward Model",
         data="人类偏好对\n~50k-500k 对",
         goal="学人类喜好",
         method="Bradley-Terry loss",
         cost="¥¥",
         color=PALETTE["WAVE3"]),
    dict(name="④ 偏好对齐\nRLHF / DPO",
         data="RM 评分 + prompts",
         goal="把偏好融入策略",
         method="PPO / DPO / KTO",
         cost="¥¥¥",
         color=PALETTE["ACCENT"]),
    dict(name="⑤ 推理后训练\nReasoning RL",
         data="可验证任务\n(数学/代码)",
         goal="自动化思维链",
         method="GRPO / outcome RM",
         cost="¥¥¥¥",
         color=PALETTE["SUCCESS"]),
]

n = len(stages)
W = 2.3
gap = 0.4
total_w = n * W + (n - 1) * gap
x0 = (14 - total_w) / 2

for i, s in enumerate(stages):
    x = x0 + i * (W + gap)
    y = 2.0

    # main box
    bb = FancyBboxPatch((x, y), W, 3.3,
                        boxstyle="round,pad=0.04,rounding_size=0.14",
                        facecolor=s["color"], edgecolor=PALETTE["INK"],
                        linewidth=0.8, alpha=0.92)
    ax.add_patch(bb)

    # name (top)
    ax.text(x + W/2, y + 3.05, s["name"],
            ha="center", va="center",
            fontsize=11, fontweight="bold", color="white")

    # split into sub-rows: data / goal / method / cost
    rows = [
        ("数据", s["data"]),
        ("目标", s["goal"]),
        ("方法", s["method"]),
        ("成本", s["cost"]),
    ]
    for j, (label, content) in enumerate(rows):
        y_row = y + 2.4 - j * 0.55
        ax.text(x + 0.18, y_row, f"{label}:",
                ha="left", va="center",
                fontsize=8.5, color="white", style="italic")
        ax.text(x + 0.78, y_row, content,
                ha="left", va="center",
                fontsize=8, color="white", fontweight="bold")

    # arrow to next
    if i < n - 1:
        ax.annotate("", xy=(x + W + gap, y + 1.5), xytext=(x + W, y + 1.5),
                    arrowprops=dict(arrowstyle="-|>", color=PALETTE["INK"],
                                    lw=1.5))

# Bottom timeline: when each stage became standard
timeline = [
    (x0 + 0 * (W + gap) + W/2, "2018-\nGPT 系列"),
    (x0 + 1 * (W + gap) + W/2, "2021-\nInstructGPT"),
    (x0 + 2 * (W + gap) + W/2, "2022-\nRLHF"),
    (x0 + 3 * (W + gap) + W/2, "2023-\nDPO 简化"),
    (x0 + 4 * (W + gap) + W/2, "2024-\no1, DeepSeek-R1"),
]
for x_t, label in timeline:
    ax.text(x_t, 1.55, label, ha="center", va="top",
            fontsize=8, color=PALETTE["MUTED"], style="italic")

# Top title
ax.text(0.5, 5.95, "Fig 8.1 | 大模型训练的 5 个阶段：每阶段解决前一阶段的局限",
        ha="left", va="bottom", fontsize=12, fontweight="bold",
        color=PALETTE["INK"])
ax.text(0.5, 5.7,
        "①预训练学到了语言但不会跟随指令；②SFT 学到跟随但不知优劣；"
        "③RM 编码了人类偏好；④RLHF 把偏好嵌入策略；⑤推理 RL 解锁可验证任务的自主推理。",
        ha="left", va="bottom", fontsize=9.5,
        color=PALETTE["MUTED"], style="italic")

# Bottom takeaway
ax.text(7, 0.55,
        "▎多数 LLM 团队的资源分配：90% 算力在 ①，5% 在 ④，5% 在 ②③⑤。\n"
        "数据质量在 ②③⑤ 比数据数量更关键 (Less is More for Alignment, LIMA 2023)。",
        ha="center", va="center", fontsize=9.5,
        color=PALETTE["INK"],
        bbox=dict(boxstyle="round,pad=0.4",
                  facecolor=PALETTE["BOX_INTU"],
                  edgecolor=PALETTE["SUCCESS"], linewidth=1))

ax.set_xlim(0, 14)
ax.set_ylim(0, 6.4)
ax.axis("off")
plt.tight_layout()
save_pub(fig, "fig_8_1_four_stages")
print("saved fig_8_1_four_stages")

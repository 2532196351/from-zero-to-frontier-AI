"""Fig 8.3 — SFT 数据格式 + prompt/completion loss mask."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from style import setup, PALETTE, save_pub

setup()

fig, ax = plt.subplots(figsize=(13.5, 6.5))

# Example: chat template
tokens = ["<|sys|>", "你是", "助手", "。", "<|user|>",
          "什么", "是", "线", "性", "回", "归", "?",
          "<|assistant|>", "线", "性", "回", "归", "是",
          "找", "一条", "直", "线", "。", "<|end|>"]

# 0 = system, 1 = user prompt, 2 = assistant completion (only this is trained on)
roles = [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
         2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2]
loss_mask = [0 if r != 2 else 1 for r in roles]
# end token is also masked typically
loss_mask[-1] = 0
loss_mask[12] = 0  # <|assistant|> tag itself usually not trained on

# row 1: tokens
y_tok = 4.5
ax.text(0.5, y_tok + 0.85, "Tokens →", ha="right", va="center",
        fontsize=10, color=PALETTE["INK"], fontweight="bold")
role_colors = [PALETTE["MUTED"], PALETTE["WAVE2"], PALETTE["PRIMARY"]]
role_names = ["system", "user (prompt)", "assistant (completion)"]
x_start = 1.0
W = 0.55
for i, (tok, role) in enumerate(zip(tokens, roles)):
    x = x_start + i * (W + 0.03)
    bb = FancyBboxPatch((x, y_tok), W, 0.85,
                        boxstyle="round,pad=0.02,rounding_size=0.05",
                        facecolor=role_colors[role],
                        edgecolor=PALETTE["INK"], linewidth=0.4, alpha=0.92)
    ax.add_patch(bb)
    ax.text(x + W/2, y_tok + 0.42, tok, ha="center", va="center",
            fontsize=7.5, color="white", fontweight="bold")

# row 2: loss mask (1 = compute loss here)
y_mask = 3.0
ax.text(0.5, y_mask + 0.35, "Loss mask →", ha="right", va="center",
        fontsize=10, color=PALETTE["INK"], fontweight="bold")
for i, m in enumerate(loss_mask):
    x = x_start + i * (W + 0.03)
    col = PALETTE["SUCCESS"] if m else PALETTE["MUTED"]
    bb = FancyBboxPatch((x, y_mask), W, 0.6,
                        boxstyle="round,pad=0.02,rounding_size=0.05",
                        facecolor=col, edgecolor=PALETTE["INK"],
                        linewidth=0.4, alpha=0.85)
    ax.add_patch(bb)
    ax.text(x + W/2, y_mask + 0.3, str(m), ha="center", va="center",
            fontsize=9, color="white", fontweight="bold")

# legend for roles
for i, (col, name) in enumerate(zip(role_colors, role_names)):
    bb = FancyBboxPatch((1.0 + i * 4.0, 1.6), 0.4, 0.4,
                        boxstyle="round,pad=0.01,rounding_size=0.04",
                        facecolor=col, edgecolor=PALETTE["INK"],
                        linewidth=0.3, alpha=0.92)
    ax.add_patch(bb)
    ax.text(1.5 + i * 4.0, 1.78, name, ha="left", va="center",
            fontsize=9, color=PALETTE["INK"])

# bottom explanation
ax.text(0.5, 5.7,
        "Fig 8.3 | SFT 的损失掩码 —— 只在 assistant 段计算 loss，prompt 段不参与梯度",
        ha="left", va="bottom", fontsize=12, fontweight="bold",
        color=PALETTE["INK"])
ax.text(0.5, 5.4,
        "为什么？避免模型把 prompt 也『学进去』：你希望它学的是「给定 user 问题 → 产生好的 answer」，"
        "而不是「能复述 user 问题」。",
        ha="left", va="bottom", fontsize=9,
        color=PALETTE["MUTED"], style="italic")

# Key takeaways at bottom
takeaways = (
    "SFT 数据格式要点：\n"
    "(1) 使用 chat template（每模型不同，如 Llama-3, Qwen, ChatML）；\n"
    "(2) 高质量 instruction-completion pairs > 多样的低质量；\n"
    "(3) 数据多样性：覆盖单轮 / 多轮 / 代码 / 数学 / 拒答场景；\n"
    "(4) Token 数典型：10k-1M 条 (LIMA 1k, OpenHermes 1M)。"
)
ax.text(7, 0.55, takeaways,
        ha="center", va="center", fontsize=9.3,
        color=PALETTE["INK"],
        bbox=dict(boxstyle="round,pad=0.4",
                  facecolor=PALETTE["BOX_EX"],
                  edgecolor=PALETTE["WARN"], linewidth=1))

ax.set_xlim(0, 16)
ax.set_ylim(0, 6.2)
ax.axis("off")
plt.tight_layout()
save_pub(fig, "fig_8_3_sft_mask")
print("saved fig_8_3_sft_mask")

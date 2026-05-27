"""Fig 12.1 — 四类生成模型概览：架构 / 目标 / 样本质量 / 速度对比."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from style import setup, PALETTE, save_pub

setup()

fig, ax = plt.subplots(figsize=(14, 7))

families = [
    dict(name="VAE\n变分自编码器",
         arch="Encoder → z → Decoder",
         loss="ELBO = -log p(x|z) + KL(q‖p)",
         quality="样本糊 (mode covering)",
         speed="快 1 步",
         likelihood="近似",
         color=PALETTE["WAVE2"]),
    dict(name="GAN\n对抗生成网络",
         arch="G ↔ D minimax",
         loss="V(G, D) = E[log D(x)] + E[log(1−D(G(z)))]",
         quality="样本锐 (但 mode collapse)",
         speed="快 1 步",
         likelihood="无",
         color=PALETTE["WARN"]),
    dict(name="Normalizing\nFlow",
         arch="x ↔ z 可逆变换链",
         loss="log p(x) = log p(z) + log|det J|",
         quality="中等",
         speed="慢 (逐层)",
         likelihood="精确",
         color=PALETTE["PRIMARY"]),
    dict(name="Diffusion\n扩散模型",
         arch="正向加噪 → 反向去噪",
         loss="ELBO = ε prediction loss",
         quality="顶级 (SOTA)",
         speed="慢 1000 步 → 蒸馏到 1 步",
         likelihood="近似",
         color=PALETTE["ACCENT"]),
]

# top row: cards
W = 3.2
gap = 0.3
total_w = len(families) * W + (len(families)-1) * gap
x0 = (14 - total_w) / 2

for i, f in enumerate(families):
    x = x0 + i * (W + gap)
    y = 1.8

    # main card
    bb = FancyBboxPatch((x, y), W, 4.4,
                        boxstyle="round,pad=0.04,rounding_size=0.15",
                        facecolor=f["color"], edgecolor=PALETTE["INK"],
                        linewidth=0.8, alpha=0.92)
    ax.add_patch(bb)

    # name
    ax.text(x + W/2, y + 4.05, f["name"], ha="center", va="center",
            fontsize=11.5, fontweight="bold", color="white")

    rows = [
        ("架构", f["arch"]),
        ("目标", f["loss"]),
        ("质量", f["quality"]),
        ("速度", f["speed"]),
        ("似然", f["likelihood"]),
    ]
    for j, (lab, content) in enumerate(rows):
        yy = y + 3.4 - j * 0.65
        ax.text(x + 0.18, yy + 0.18, lab + ":", ha="left", va="center",
                fontsize=8.5, color="white", style="italic")
        ax.text(x + 0.18, yy - 0.13, content, ha="left", va="center",
                fontsize=8, color="white", fontweight="bold")

# Bottom: trade-off triangle
ax.text(0.5, 6.7, "Fig 12.1 | 四大类生成模型：架构、损失、质量、速度的权衡",
        ha="left", va="bottom", fontsize=12, fontweight="bold",
        color=PALETTE["INK"])
ax.text(0.5, 6.45,
        "三选二定律：样本质量、训练稳定、采样速度，无法同时最优。Diffusion 通过蒸馏 (Fig 12.6) 试图突破。",
        ha="left", va="bottom", fontsize=9,
        color=PALETTE["MUTED"], style="italic")

ax.text(7, 0.8,
        "▎选型指南：（1）需要精确似然 (异常检测) → Flow；（2）实时生成 (游戏) → GAN/蒸馏 Diffusion；\n"
        "（3）高质量图/视频/分子 → Diffusion；（4）压缩 + 表征学习 → VAE。",
        ha="center", va="center", fontsize=9.3,
        color=PALETTE["INK"],
        bbox=dict(boxstyle="round,pad=0.4",
                  facecolor=PALETTE["BOX_INTU"],
                  edgecolor=PALETTE["SUCCESS"], linewidth=1))

ax.set_xlim(0, 14)
ax.set_ylim(0, 7)
ax.axis("off")
plt.tight_layout()
save_pub(fig, "fig_12_1_four_families")
print("saved fig_12_1_four_families")

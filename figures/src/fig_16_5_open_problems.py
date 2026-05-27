"""Fig 16.5 — 未来 10 年 7 大开放问题地图."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from style import setup, PALETTE, save_pub

setup()
fig, ax = plt.subplots(figsize=(14, 8))
ax.set_xlim(0, 14); ax.set_ylim(0, 8); ax.axis("off")

problems = [
    dict(name="① 效率",
         desc="同等能力 → 算力/能耗 ×100 降",
         tech="MoE / 量化 / 蒸馏 / 新架构 (Mamba)",
         color=PALETTE["WAVE2"]),
    dict(name="② 可靠性",
         desc="幻觉率从 10% 降到 0.1%",
         tech="检索增强 / 校准 / 自一致性 / SAE",
         color=PALETTE["WARN"]),
    dict(name="③ 可解释性",
         desc="从黑盒到机制可见",
         tech="Mechanistic interpretability / SAE / Circuit analysis",
         color=PALETTE["ACCENT"]),
    dict(name="④ 世界模型",
         desc="物理直觉 + 反事实推理",
         tech="World Model / JEPA / Physics-informed",
         color=PALETTE["PRIMARY"]),
    dict(name="⑤ 具身智能",
         desc="跨过 sim-to-real gap",
         tech="基础策略模型 + 域随机化 + 跨模态预训练",
         color=PALETTE["WAVE3"]),
    dict(name="⑥ 持续学习",
         desc="不灾难性遗忘",
         tech="EWC / Replay / Sparse experts / Memory augment",
         color=PALETTE["SUCCESS"]),
    dict(name="⑦ 对齐与治理",
         desc="可扩展监督 + 全球治理",
         tech="Constitutional AI / 可解释 + 红队 + 国际协议",
         color=PALETTE["WAVE1"]),
]

# 2x4 grid (last empty)
cols = 4
for i, p in enumerate(problems):
    row = i // cols; col = i % cols
    x = 0.4 + col * 3.45
    y = 5.2 - row * 3.0
    bb = FancyBboxPatch((x, y), 3.25, 2.6,
                        boxstyle="round,pad=0.04,rounding_size=0.12",
                        facecolor=p["color"], alpha=0.92,
                        edgecolor=PALETTE["INK"], lw=0.7)
    ax.add_patch(bb)
    ax.text(x + 3.25/2, y + 2.2, p["name"],
            ha="center", va="center",
            fontsize=12, fontweight="bold", color="white")
    ax.text(x + 3.25/2, y + 1.5, p["desc"],
            ha="center", va="center",
            fontsize=9, color="white", style="italic")
    ax.text(x + 3.25/2, y + 0.5, "技术方向:",
            ha="center", va="center",
            fontsize=8.5, color="white", fontweight="bold")
    ax.text(x + 3.25/2, y + 0.15, p["tech"],
            ha="center", va="center",
            fontsize=7.5, color="white", style="italic")

# Title
ax.text(0.4, 7.6, "Fig 16.5 | 未来 10 年 7 大开放问题：你的研究方向地图",
        ha="left", va="bottom", fontsize=12.5, fontweight="bold",
        color=PALETTE["INK"])
ax.text(0.4, 7.3,
        "这些问题中任意一个有突破，AI 都会再上一个台阶。建议每位读者选一个深耕。",
        ha="left", va="bottom", fontsize=9.5,
        color=PALETTE["MUTED"], style="italic")

# Bottom
ax.text(7, 0.4,
        "Kobe 的方向 (微电子 / MLSys / AI-chip)：核心位置在 ① 效率 + ⑤ 具身硬件协同 + 横跨所有 6 个的 systems 工程",
        ha="center", fontsize=10, color=PALETTE["SUCCESS"],
        fontweight="bold", style="italic",
        bbox=dict(boxstyle="round,pad=0.3",
                  facecolor=PALETTE["BOX_INTU"],
                  edgecolor=PALETTE["SUCCESS"], lw=1))

plt.tight_layout()
save_pub(fig, "fig_16_5_open_problems")
print("saved fig_16_5_open_problems")

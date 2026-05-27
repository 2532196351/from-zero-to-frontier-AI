"""Fig 11.6 — 多模态评测维度图谱."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from style import setup, PALETTE, save_pub

setup()
fig, ax = plt.subplots(figsize=(14, 7.5))
ax.set_xlim(0, 14); ax.set_ylim(0, 7.5); ax.axis("off")

dimensions = [
    dict(name="感知 (Perception)", subs=[
        "ImageNet (零样本)", "POPE (幻觉)",
        "MME (综合感知)", "VQA"
    ], color=PALETTE["WAVE2"]),
    dict(name="推理 (Reasoning)", subs=[
        "MMBench", "MMMU (大学题)",
        "MathVista (视觉数学)", "ScienceQA"
    ], color=PALETTE["PRIMARY"]),
    dict(name="生成质量 (Generation)", subs=[
        "FID / IS (图像)", "CLIP-score (对齐)",
        "T2V-CompBench (视频)", "人类评测 (Arena)"
    ], color=PALETTE["ACCENT"]),
    dict(name="对齐与安全 (Safety)", subs=[
        "HallucinationBench",
        "NSFW / Bias 检测",
        "版权水印检测", "Deepfake 检测"
    ], color=PALETTE["WARN"]),
    dict(name="长视频 / 复杂场景", subs=[
        "Video-MME (长视频 QA)",
        "EgoSchema (自我中心)",
        "Charades-STA (时序定位)"
    ], color=PALETTE["WAVE3"]),
    dict(name="多语言多模态", subs=[
        "Multi30K (跨语言图说)",
        "XM3600 (36 语)",
        "MTVQA (多语 VQA)"
    ], color=PALETTE["SUCCESS"]),
]

# 2x3 grid layout
for i, d in enumerate(dimensions):
    row = i // 3; col = i % 3
    x = 0.4 + col * 4.55
    y = 5.5 - row * 2.8
    # main box
    bb = FancyBboxPatch((x, y), 4.3, 2.3,
                        boxstyle="round,pad=0.04,rounding_size=0.12",
                        facecolor=d["color"], alpha=0.18,
                        edgecolor=d["color"], lw=2)
    ax.add_patch(bb)
    ax.text(x + 4.3/2, y + 2.0, d["name"],
            ha="center", va="center",
            fontsize=11, fontweight="bold", color=d["color"])
    for j, sub in enumerate(d["subs"]):
        ax.text(x + 0.2, y + 1.45 - j * 0.32, "• " + sub,
                ha="left", va="center",
                fontsize=9, color=PALETTE["INK"])

# Title
ax.text(0.4, 7.2, "Fig 11.6 | 多模态评测六大维度：单一指标永远不够",
        ha="left", va="bottom", fontsize=12, fontweight="bold",
        color=PALETTE["INK"])
ax.text(0.4, 6.95,
        "现代多模态模型必须在所有 6 个维度都达标，单一 benchmark (如 MMLU 类) 不能代表实际能力。",
        ha="left", va="bottom", fontsize=9,
        color=PALETTE["MUTED"], style="italic")

# Bottom warning
ax.text(7, 0.3,
        "⚠ 当代多模态评测的 3 大陷阱: 数据泄漏 / 评测题面太简单 / 人类偏好 ≠ 任务正确性",
        ha="center", va="center", fontsize=10,
        color=PALETTE["WARN"], fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3",
                  facecolor=PALETTE["BOX_WARN"],
                  edgecolor=PALETTE["WARN"], lw=1))

plt.tight_layout()
save_pub(fig, "fig_11_6_mm_eval")
print("saved fig_11_6_mm_eval")

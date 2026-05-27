"""Fig 1.2 — AI⊃ML⊃NN⊃DL⊃FM⊃LLM concept containment, with Multimodal & Agent as orthogonal extensions."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, FancyArrowPatch
from style import setup, PALETTE, save_pub

setup()

fig, ax = plt.subplots(figsize=(10.5, 6.8))

# concentric containment circles (each one inside the previous)
levels = [
    dict(name="AI 人工智能",       en="Artificial Intelligence",  r=4.0, color="#D5DCE6"),
    dict(name="ML 机器学习",       en="Machine Learning",          r=3.3, color="#B7C8DD"),
    dict(name="NN 神经网络",       en="Neural Networks",           r=2.7, color="#9BB4D2"),
    dict(name="DL 深度学习",       en="Deep Learning",             r=2.1, color="#7EA0C6"),
    dict(name="基础模型",           en="Foundation Models",         r=1.5, color="#5E89BB"),
    dict(name="LLM",               en="Large Language Models",      r=0.9, color="#1E5C97"),
]

# left side: containment circles
cx, cy = -2.6, 0
for lv in levels:
    c = Circle((cx, cy), lv["r"],
               facecolor=lv["color"], edgecolor=PALETTE["INK"],
               linewidth=0.8, alpha=0.85)
    ax.add_patch(c)
    # label near top of ring
    yoff = lv["r"] - 0.32
    txtcolor = "white" if lv["r"] <= 2.1 else PALETTE["INK"]
    ax.text(cx, cy + yoff, lv["name"],
            ha="center", va="center",
            fontsize=10 if lv["r"] > 1.5 else 9,
            fontweight="bold", color=txtcolor)

# Multimodal and Agent: shown as overlapping ellipses on right
from matplotlib.patches import Ellipse

# multimodal (overlaps LLM and DL on right)
mm = Ellipse((1.6, 1.4), 4.2, 2.4, angle=15,
             facecolor=PALETTE["ACCENT"], alpha=0.30,
             edgecolor=PALETTE["ACCENT"], linewidth=1.5)
ax.add_patch(mm)
ax.text(2.4, 2.5, "多模态模型\n(Vision+Text+Audio)",
        ha="center", va="center",
        fontsize=10, fontweight="bold",
        color=PALETTE["ACCENT"])

# Agent (overlaps everything as a wrapper)
ag = Ellipse((1.6, -1.4), 4.6, 2.6, angle=-15,
             facecolor=PALETTE["SUCCESS"], alpha=0.30,
             edgecolor=PALETTE["SUCCESS"], linewidth=1.5)
ax.add_patch(ag)
ax.text(2.4, -2.5, "智能体系统\n(Tool+Memory+Plan)",
        ha="center", va="center",
        fontsize=10, fontweight="bold",
        color=PALETTE["SUCCESS"])

# pointer arrows from concept set to where multimodal/agent attach
ax.annotate("", xy=(-0.5, 1.0), xytext=(1.2, 1.6),
            arrowprops=dict(arrowstyle="->", color=PALETTE["ACCENT"], lw=1.3))
ax.annotate("", xy=(-0.5, -1.0), xytext=(1.2, -1.6),
            arrowprops=dict(arrowstyle="->", color=PALETTE["SUCCESS"], lw=1.3))

# right side legend explanation
text_lines = [
    ("严格包含关系（外圈包含内圈）", PALETTE["PRIMARY"], 11, "bold"),
    ("AI > ML > NN > DL > FM > LLM", PALETTE["INK"], 11.5, "bold"),
    ("(\">\" 读作\"包含\")", PALETTE["MUTED"], 8.5, "normal"),
    ("", None, 8, "normal"),
    ("正交扩展（不属于严格层级）", PALETTE["ACCENT"], 11, "bold"),
    ("多模态：把视觉/听觉接入 LLM", PALETTE["INK"], 9.5, "normal"),
    ("智能体：把 LLM 包成感知-行动闭环", PALETTE["INK"], 9.5, "normal"),
]
y_text = 3.7
for txt, col, sz, w in text_lines:
    if txt:
        ax.text(5.4, y_text, txt, ha="left", va="top",
                fontsize=sz, fontweight=w, color=col or PALETTE["INK"])
    y_text -= 0.55

# bottom caption
ax.text(0, -4.4,
        "Fig 1.2 | 同心圆显示严格的概念包含层级；多模态和智能体是跨层的扩展架构，\n"
        "不是 LLM 的'下一级'，而是依赖 LLM 推理能力的应用范式。",
        ha="center", va="top", fontsize=9, color=PALETTE["MUTED"],
        style="italic")

ax.set_xlim(-7, 10)
ax.set_ylim(-5, 5)
ax.set_aspect("equal")
ax.axis("off")

plt.tight_layout()
save_pub(fig, "fig_1_2_concept_tree")
print("saved fig_1_2_concept_tree")

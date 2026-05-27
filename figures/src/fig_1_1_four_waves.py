"""Fig 1.1 — AI 四次浪潮时间线 (1950 → 2026)."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from style import setup, PALETTE, save_pub

setup()

fig, ax = plt.subplots(figsize=(11.5, 5.2))

waves = [
    dict(name="第一次：符号主义",
         span=(1956, 1986), peak=1968,
         tech="逻辑演绎 · 专家系统 · Cyc",
         winter="1974, 1987 寒冬",
         lesson="脆弱：规则无法穷尽",
         color=PALETTE["WAVE1"],
         name_y=1.08, tech_y=-0.18, lesson_y=-0.46),
    dict(name="第二次：统计学习",
         span=(1986, 2012), peak=2000,
         tech="SVM · 核方法 · 概率图模型",
         winter="特征工程瓶颈",
         lesson="浅层：特征受限于人手",
         color=PALETTE["WAVE2"],
         name_y=1.08, tech_y=-0.18, lesson_y=-0.46),
    dict(name="第三次：深度学习",
         span=(2010, 2021), peak=2015,
         tech="CNN · RNN · Word2Vec · Transformer",
         winter="算力 + 数据爆炸",
         lesson="算力驱动 > 算法驱动",
         color=PALETTE["WAVE3"],
         name_y=1.18, tech_y=-0.32, lesson_y=-0.60),
    dict(name="第四次：基础模型 / 智能体",
         span=(2020, 2028), peak=2024,
         tech="LLM · 多模态 · RAG · Agent",
         winter="（进行中）",
         lesson="幻觉 · 对齐 · 治理新挑战",
         color=PALETTE["WAVE4"],
         name_y=1.32, tech_y=-0.18, lesson_y=-0.46),
]

x = np.linspace(1950, 2027, 1500)

def hump(x, center, width, height):
    """Smooth gaussian-like hump representing one wave's intensity."""
    return height * np.exp(-((x - center) / width) ** 2)

# stack waves as filled areas
for w in waves:
    start, end = w["span"]
    center = (start + end) / 2
    width = (end - start) / 2.2
    height = 1.0
    y = hump(x, center, width, height)
    mask = (x >= start - 3) & (x <= end + 2)
    ax.fill_between(x[mask], 0, y[mask],
                    color=w["color"], alpha=0.55,
                    edgecolor=w["color"], linewidth=1.3)
    # peak label
    ax.text(w["peak"], w["name_y"], w["name"],
            ha="center", va="bottom",
            fontsize=10, fontweight="bold",
            color=w["color"])
    # tech below baseline
    ax.text(w["peak"], w["tech_y"], w["tech"],
            ha="center", va="top",
            fontsize=8.5, color=PALETTE["INK"])
    # lesson at very bottom in italic
    ax.text(w["peak"], w["lesson_y"], "教训：" + w["lesson"],
            ha="center", va="top",
            fontsize=7.6, color=PALETTE["MUTED"], style="italic")

# Winter markers
winters = [(1974, "AI Winter I"), (1987, "AI Winter II"), (2012, "ImageNet\n→ DL 革命"),
           (2017, "Transformer"), (2022, "ChatGPT")]
for year, label in winters:
    ax.axvline(year, ymin=0.05, ymax=0.9, color=PALETTE["MUTED"],
               linewidth=0.6, linestyle=":", alpha=0.7)
    ax.text(year, 1.32, label, ha="center", va="bottom",
            fontsize=7.4, color=PALETTE["MUTED"],
            rotation=0)

# Baseline timeline
ax.axhline(0, color=PALETTE["INK"], linewidth=1.2, zorder=5)
years_ticks = np.arange(1950, 2030, 10)
for yt in years_ticks:
    ax.plot([yt, yt], [-0.02, 0.02], color=PALETTE["INK"], linewidth=0.8, zorder=6)
    ax.text(yt, -0.06, str(yt), ha="center", va="top",
            fontsize=8, color=PALETTE["INK"])

# Big arrow showing "今天"
ax.annotate("我们在这里",
            xy=(2026, 0.0), xytext=(2026, 0.55),
            ha="center", fontsize=9, fontweight="bold",
            color=PALETTE["ACCENT"],
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["ACCENT"],
                            lw=1.6))

ax.set_xlim(1948, 2032)
ax.set_ylim(-0.8, 1.65)
ax.set_xticks([])
ax.set_yticks([])
for s in ax.spines.values():
    s.set_visible(False)

# Title
ax.text(1949, 1.48, "AI 四次浪潮：每次都由一个核心假设驱动，每次都因该假设的局限而进入冬天",
        fontsize=10.5, fontweight="bold", color=PALETTE["INK"])

plt.tight_layout()
save_pub(fig, "fig_1_1_four_waves")
print("saved fig_1_1_four_waves")

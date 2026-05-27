"""Fig 16.1 — 各行业 AI 渗透度时间线 (2015-2030)."""
import numpy as np
import matplotlib.pyplot as plt
from style import setup, PALETTE, save_pub

setup()
fig, ax = plt.subplots(figsize=(14, 7))

years = np.arange(2015, 2031)
N = len(years)
t = np.arange(N) / N

# sigmoid-like penetration curves
def s(years_to_50, max_pen=1.0, slope=0.5):
    yrs = years - (2015 + years_to_50)
    return max_pen / (1 + np.exp(-slope * yrs))

industries = [
    ("搜索 / 推荐 / 广告",   s(2, 0.95, 1.0), PALETTE["WAVE2"]),
    ("代码 / 知识工作",     s(7, 0.85, 0.9), PALETTE["PRIMARY"]),
    ("内容创作 (图/视频/音)", s(9, 0.80, 0.8), PALETTE["WAVE3"]),
    ("客服 / 销售",         s(8, 0.75, 0.8), PALETTE["ACCENT"]),
    ("教育 / 个性化辅导",    s(10, 0.65, 0.6), PALETTE["WAVE1"]),
    ("医疗诊断辅助",        s(12, 0.55, 0.5), PALETTE["WARN"]),
    ("法律文档 / 合规",     s(13, 0.50, 0.5), PALETTE["MUTED"]),
    ("机器人 / 自动驾驶",   s(14, 0.45, 0.45), PALETTE["SUCCESS"]),
]
for name, vals, col in industries:
    ax.plot(years, vals, lw=2.5, color=col, label=name)
    ax.fill_between(years, 0, vals, color=col, alpha=0.1)

ax.axvline(2026, color=PALETTE["INK"], lw=1.5, ls="--", alpha=0.6)
ax.text(2026.2, 0.05, "现在", fontsize=9, fontweight="bold",
        color=PALETTE["INK"])
ax.axhline(0.5, color=PALETTE["MUTED"], lw=0.8, ls=":", alpha=0.5)
ax.text(2030, 0.55, "50% 渗透", fontsize=8.5, color=PALETTE["MUTED"],
        style="italic")

ax.set_xlabel("年份"); ax.set_ylabel("AI 渗透度")
ax.set_xlim(2015, 2030); ax.set_ylim(0, 1.0)
ax.set_title("Fig 16.1 | 各行业 AI 渗透度时间线 (估计)",
             fontsize=12, fontweight="bold")
ax.legend(loc="upper left", fontsize=9, ncol=2)
ax.grid(True, color=PALETTE["GRID"], alpha=0.4, lw=0.3)
ax.spines["right"].set_visible(False)
ax.spines["top"].set_visible(False)

ax.text(2022.5, -0.13,
        "▎规律：低风险信息处理类先被替代；高风险领域受监管制约渗透更慢；机器人/自动驾驶需物理验证最慢。",
        ha="center", va="top", fontsize=9.5,
        color=PALETTE["INK"], style="italic")

plt.tight_layout()
save_pub(fig, "fig_16_1_penetration")
print("saved fig_16_1_penetration")

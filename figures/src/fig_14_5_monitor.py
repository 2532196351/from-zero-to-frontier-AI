"""Fig 14.5 — 模型监控仪表盘：延迟 / 漂移 / KPI / 用户反馈."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from style import setup, PALETTE, save_pub

setup()
fig = plt.figure(figsize=(14, 7))
gs = fig.add_gridspec(2, 3, hspace=0.45, wspace=0.3)
np.random.seed(3)

# Latency P50/P95/P99
ax = fig.add_subplot(gs[0, 0])
T = 100; t = np.arange(T)
p50 = 50 + 5*np.sin(t/8) + 2*np.random.randn(T)
p95 = 120 + 15*np.sin(t/8) + 8*np.random.randn(T)
p99 = 250 + 40*np.sin(t/8) + 20*np.random.randn(T)
p99[60:65] += 200  # spike
ax.plot(t, p50, color=PALETTE["SUCCESS"], label="P50", lw=1.5)
ax.plot(t, p95, color=PALETTE["WARN"], label="P95", lw=1.5)
ax.plot(t, p99, color=PALETTE["WAVE1"], label="P99", lw=1.5)
ax.axhline(300, color=PALETTE["WARN"], lw=0.8, ls="--", alpha=0.5)
ax.set_title("延迟监控", fontsize=10.5, fontweight="bold")
ax.set_ylabel("ms")
ax.legend(fontsize=7.5, loc="upper left")
ax.spines["right"].set_visible(False); ax.spines["top"].set_visible(False)

# PSI / drift
ax = fig.add_subplot(gs[0, 1])
psi = 0.05 + 0.001 * t + 0.01 * np.cumsum(np.random.randn(T)) * 0.1
ax.plot(t, np.abs(psi), color=PALETTE["PRIMARY"], lw=2)
ax.axhline(0.2, color=PALETTE["WARN"], lw=0.8, ls="--",
           label="警戒线 0.2")
ax.fill_between(t, 0, np.abs(psi), color=PALETTE["PRIMARY"], alpha=0.15)
ax.set_title("数据漂移 PSI", fontsize=10.5, fontweight="bold")
ax.set_ylabel("PSI")
ax.legend(fontsize=7.5)
ax.spines["right"].set_visible(False); ax.spines["top"].set_visible(False)

# Business KPI
ax = fig.add_subplot(gs[0, 2])
ctr = 0.05 + 0.005 * np.sin(t/12) + 0.002 * np.random.randn(T)
ax.plot(t, ctr, color=PALETTE["SUCCESS"], lw=2)
ax.fill_between(t, 0.045, ctr, where=(ctr > 0.045),
                color=PALETTE["SUCCESS"], alpha=0.2)
ax.set_title("业务 KPI (CTR)", fontsize=10.5, fontweight="bold")
ax.set_ylabel("CTR")
ax.spines["right"].set_visible(False); ax.spines["top"].set_visible(False)

# Error rate
ax = fig.add_subplot(gs[1, 0])
err = 0.01 + 0.002 * np.random.rand(T)
err[70:75] += 0.05
ax.plot(t, err, color=PALETTE["WARN"], lw=1.5)
ax.fill_between(t, 0, err, color=PALETTE["WARN"], alpha=0.2)
ax.set_title("错误率", fontsize=10.5, fontweight="bold")
ax.set_ylabel("Error %")
ax.spines["right"].set_visible(False); ax.spines["top"].set_visible(False)

# Cost per request
ax = fig.add_subplot(gs[1, 1])
cost = 0.001 + 0.0005 * np.sin(t/15) + 0.0001 * np.random.randn(T)
ax.plot(t, cost * 1000, color=PALETTE["ACCENT"], lw=2)
ax.set_title("单次请求成本 (¢)", fontsize=10.5, fontweight="bold")
ax.set_ylabel("Cents")
ax.spines["right"].set_visible(False); ax.spines["top"].set_visible(False)

# User feedback (thumbs up/down)
ax = fig.add_subplot(gs[1, 2])
up = 80 + 5 * np.sin(t/10) + 2 * np.random.randn(T)
down = 100 - up
ax.fill_between(t, 0, up, color=PALETTE["SUCCESS"], alpha=0.6, label="[+]")
ax.fill_between(t, up, 100, color=PALETTE["WARN"], alpha=0.6, label="[-]")
ax.set_title("用户反馈分布", fontsize=10.5, fontweight="bold")
ax.set_ylabel("%")
ax.legend(fontsize=7.5, loc="lower right")
ax.spines["right"].set_visible(False); ax.spines["top"].set_visible(False)

fig.suptitle("Fig 14.5 | 生产 AI 系统监控：延迟 + 漂移 + KPI + 错误 + 成本 + 反馈",
             fontsize=12, fontweight="bold", y=1.02)
fig.text(0.5, -0.02,
         "任何指标超阈值 → 自动告警 → 回滚或调查。"
         "PSI > 0.2 = 数据漂移严重 → 触发再训练。",
         ha="center", va="top", fontsize=10,
         color=PALETTE["INK"], style="italic")
plt.tight_layout()
save_pub(fig, "fig_14_5_monitor")
print("saved fig_14_5_monitor")

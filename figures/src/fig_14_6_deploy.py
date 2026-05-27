"""Fig 14.6 — A/B / Canary / Shadow / Blue-Green 部署对比."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from style import setup, PALETTE, save_pub

setup()
fig, axes = plt.subplots(2, 2, figsize=(14, 8))

def deploy_box(ax, title, scheme, color):
    ax.set_xlim(0, 10); ax.set_ylim(0, 7); ax.axis("off")
    ax.set_title(title, fontsize=11, fontweight="bold", color=color)
    # users
    ax.add_patch(FancyBboxPatch((0.5, 3), 1.6, 1.2,
                  boxstyle="round,pad=0.04,rounding_size=0.1",
                  facecolor=PALETTE["WAVE2"], alpha=0.92,
                  edgecolor=PALETTE["INK"], lw=0.5))
    ax.text(1.3, 3.6, "Users", ha="center", va="center",
            color="white", fontsize=10, fontweight="bold")
    # router
    ax.add_patch(FancyBboxPatch((3.0, 3), 1.4, 1.2,
                  boxstyle="round,pad=0.04,rounding_size=0.1",
                  facecolor=PALETTE["PRIMARY"], alpha=0.92,
                  edgecolor=PALETTE["INK"], lw=0.5))
    ax.text(3.7, 3.6, "Router", ha="center", va="center",
            color="white", fontsize=9.5, fontweight="bold")
    # old model
    ax.add_patch(FancyBboxPatch((5.5, 4.5), 2.0, 1.2,
                  boxstyle="round,pad=0.04,rounding_size=0.1",
                  facecolor=PALETTE["MUTED"], alpha=0.92,
                  edgecolor=PALETTE["INK"], lw=0.5))
    ax.text(6.5, 5.1, "Model v1", ha="center", va="center",
            color="white", fontsize=10, fontweight="bold")
    # new model
    ax.add_patch(FancyBboxPatch((5.5, 1.8), 2.0, 1.2,
                  boxstyle="round,pad=0.04,rounding_size=0.1",
                  facecolor=color, alpha=0.92,
                  edgecolor=PALETTE["INK"], lw=0.5))
    ax.text(6.5, 2.4, "Model v2", ha="center", va="center",
            color="white", fontsize=10, fontweight="bold")
    # arrows
    ax.annotate("", xy=(3.0, 3.6), xytext=(2.1, 3.6),
                arrowprops=dict(arrowstyle="-|>", color=PALETTE["INK"], lw=1))

    if scheme == "ab":
        ax.annotate("", xy=(5.5, 5.0), xytext=(4.4, 4.0),
                    arrowprops=dict(arrowstyle="-|>", color=PALETTE["MUTED"], lw=1.5))
        ax.text(4.9, 4.7, "50%", fontsize=8, color=PALETTE["MUTED"])
        ax.annotate("", xy=(5.5, 2.4), xytext=(4.4, 3.3),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=1.5))
        ax.text(4.9, 2.6, "50%", fontsize=8, color=color)
        ax.text(5, 0.8, "对比指标：v2 vs v1 → 决定是否推全",
                ha="center", fontsize=9, color=PALETTE["INK"], style="italic")
    elif scheme == "canary":
        ax.annotate("", xy=(5.5, 5.0), xytext=(4.4, 4.0),
                    arrowprops=dict(arrowstyle="-|>", color=PALETTE["MUTED"], lw=2.5))
        ax.text(4.9, 4.7, "95%", fontsize=9, color=PALETTE["MUTED"], fontweight="bold")
        ax.annotate("", xy=(5.5, 2.4), xytext=(4.4, 3.3),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=1))
        ax.text(4.9, 2.6, "5%", fontsize=8, color=color, fontweight="bold")
        ax.text(5, 0.8, "小流量验证 → 没问题逐步增大",
                ha="center", fontsize=9, color=PALETTE["INK"], style="italic")
    elif scheme == "shadow":
        ax.annotate("", xy=(5.5, 5.0), xytext=(4.4, 4.0),
                    arrowprops=dict(arrowstyle="-|>", color=PALETTE["MUTED"], lw=2.5))
        ax.text(4.9, 4.7, "100%", fontsize=9, color=PALETTE["MUTED"], fontweight="bold")
        ax.annotate("", xy=(5.5, 2.4), xytext=(4.4, 3.3),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=1, ls="--"))
        ax.text(4.9, 2.6, "复制\n不返回", fontsize=8, color=color, style="italic")
        ax.text(5, 0.8, "v2 接收所有请求但结果丢弃 → 评估性能",
                ha="center", fontsize=9, color=PALETTE["INK"], style="italic")
    elif scheme == "bg":
        ax.annotate("", xy=(5.5, 5.0), xytext=(4.4, 4.0),
                    arrowprops=dict(arrowstyle="-|>", color=PALETTE["MUTED"], lw=2.5))
        ax.text(4.9, 4.7, "100%", fontsize=9, color=PALETTE["MUTED"], fontweight="bold")
        ax.annotate("", xy=(5.5, 2.4), xytext=(4.4, 3.3),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=1.5, ls=":"))
        ax.text(4.9, 2.6, "待激活", fontsize=8, color=color, fontweight="bold")
        ax.text(5, 0.8, "一键切换：流量瞬时全转到 v2\n失败立即切回",
                ha="center", fontsize=9, color=PALETTE["INK"], style="italic")

deploy_box(axes[0, 0], "(a) A/B Test", "ab", PALETTE["PRIMARY"])
deploy_box(axes[0, 1], "(b) Canary", "canary", PALETTE["ACCENT"])
deploy_box(axes[1, 0], "(c) Shadow", "shadow", PALETTE["WAVE3"])
deploy_box(axes[1, 1], "(d) Blue-Green", "bg", PALETTE["SUCCESS"])

fig.suptitle("Fig 14.6 | 四种部署策略：风险 vs 信息收集量的权衡",
             fontsize=12, fontweight="bold", y=1.01)
plt.tight_layout()
save_pub(fig, "fig_14_6_deploy")
print("saved fig_14_6_deploy")

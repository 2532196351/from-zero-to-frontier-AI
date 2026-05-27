"""Fig 4.4 — 贝叶斯网络示例：医疗诊断 DAG."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
from style import setup, PALETTE, save_pub

setup()
fig, ax = plt.subplots(figsize=(14, 7))
ax.set_xlim(0, 14); ax.set_ylim(0, 7); ax.axis("off")

nodes = {
    "Smoker":   (2, 5.5, PALETTE["WAVE1"]),
    "Pollution": (5.5, 5.5, PALETTE["WAVE1"]),
    "Genetics":  (9, 5.5, PALETTE["WAVE1"]),
    "LungCancer": (5, 3.5, PALETTE["WARN"]),
    "Bronchitis": (2, 3.5, PALETTE["WARN"]),
    "Asthma":    (9, 3.5, PALETTE["WARN"]),
    "XRay":      (3, 1.5, PALETTE["SUCCESS"]),
    "Dyspnea":   (6, 1.5, PALETTE["SUCCESS"]),
    "Cough":     (10, 1.5, PALETTE["SUCCESS"]),
}

# draw nodes
for name, (x, y, col) in nodes.items():
    ax.add_patch(Circle((x, y), 0.7, facecolor=col, alpha=0.92,
                        edgecolor=PALETTE["INK"], lw=0.8))
    ax.text(x, y, name, ha="center", va="center", color="white",
            fontsize=9, fontweight="bold")

# edges (Parent → Child)
edges = [
    ("Smoker", "LungCancer"), ("Smoker", "Bronchitis"),
    ("Pollution", "LungCancer"), ("Pollution", "Asthma"),
    ("Genetics", "LungCancer"), ("Genetics", "Asthma"),
    ("LungCancer", "XRay"), ("LungCancer", "Dyspnea"),
    ("Bronchitis", "Cough"), ("Bronchitis", "Dyspnea"),
    ("Asthma", "Dyspnea"), ("Asthma", "Cough"),
]

for parent, child in edges:
    p = nodes[parent]; c = nodes[child]
    arr = FancyArrowPatch((p[0], p[1] - 0.7), (c[0], c[1] + 0.7),
                          arrowstyle="-|>", mutation_scale=10,
                          color=PALETTE["INK"], lw=0.7, alpha=0.7,
                          shrinkA=5, shrinkB=5)
    ax.add_patch(arr)

# layer labels
ax.text(13.0, 5.5, "Causes\n(原因)", ha="center", va="center",
        fontsize=10, color=PALETTE["WAVE1"], fontweight="bold")
ax.text(13.0, 3.5, "Diseases\n(疾病)", ha="center", va="center",
        fontsize=10, color=PALETTE["WARN"], fontweight="bold")
ax.text(13.0, 1.5, "Symptoms\n(症状)", ha="center", va="center",
        fontsize=10, color=PALETTE["SUCCESS"], fontweight="bold")

# Title
ax.text(0.5, 6.7, "Fig 4.4 | 贝叶斯网络：用 DAG 表达条件独立结构",
        ha="left", va="bottom", fontsize=12, fontweight="bold",
        color=PALETTE["INK"])
ax.text(0.5, 6.45,
        "节点 = 随机变量；有向边 = 因果依赖；可推断 P(LungCancer | Smoker, XRay) 等任意后验。",
        ha="left", va="bottom", fontsize=9,
        color=PALETTE["MUTED"], style="italic")

# Bottom takeaway
ax.text(7, 0.3,
        "▎贝叶斯网络在小数据 + 强先验 + 需可解释决策路径的场景（医疗 / 司法 / 金融审查）仍不可替代。",
        ha="center", va="center", fontsize=9.5,
        color=PALETTE["INK"], style="italic",
        bbox=dict(boxstyle="round,pad=0.3",
                  facecolor=PALETTE["BOX_INTU"],
                  edgecolor=PALETTE["SUCCESS"], lw=0.8))

plt.tight_layout()
save_pub(fig, "fig_4_4_bayes_net")
print("saved fig_4_4_bayes_net")

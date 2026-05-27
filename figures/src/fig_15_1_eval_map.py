"""Fig 15.1 — 评测维度地图：准确 / 鲁棒 / 公平 / 校准 / 安全 / 可解释."""
import numpy as np
import matplotlib.pyplot as plt
from style import setup, PALETTE, save_pub

setup()
fig, ax = plt.subplots(figsize=(11, 9), subplot_kw=dict(projection="polar"))

dims = ["准确性\nAccuracy", "鲁棒性\nRobustness",
        "公平性\nFairness", "校准度\nCalibration",
        "可解释\nInterpretability", "隐私\nPrivacy",
        "安全\nSafety", "事实性\nFactuality"]
N = len(dims)
angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
angles += angles[:1]

# 3 models: GPT-4-class, Llama-3-class, Phi-3-class
models = [
    ("GPT-4-class (闭源)", [0.92, 0.85, 0.7, 0.75, 0.4, 0.65, 0.88, 0.75], PALETTE["PRIMARY"]),
    ("Llama-3-class (开源)", [0.85, 0.7, 0.65, 0.65, 0.55, 0.8, 0.7, 0.65], PALETTE["ACCENT"]),
    ("Phi-3 (小模型)", [0.7, 0.55, 0.6, 0.55, 0.7, 0.9, 0.6, 0.55], PALETTE["SUCCESS"]),
]
for name, scores, col in models:
    v = scores + scores[:1]
    ax.plot(angles, v, color=col, lw=2.2, label=name)
    ax.fill(angles, v, color=col, alpha=0.13)

ax.set_xticks(angles[:-1])
ax.set_xticklabels(dims, fontsize=10.5, color=PALETTE["INK"])
ax.set_ylim(0, 1.0)
ax.set_yticks([0.25, 0.5, 0.75, 1.0])
ax.set_yticklabels(["0.25", "0.5", "0.75", "1.0"], fontsize=8)
ax.set_title("Fig 15.1 | 评测 8 维度地图：单一指标永远不够 (准确 ↑ ≠ 安全 / 公平 / 校准 ↑)",
             fontsize=12, fontweight="bold", color=PALETTE["INK"], pad=30)
ax.legend(loc="upper right", bbox_to_anchor=(1.25, 1.05), fontsize=9.5)

plt.tight_layout()
save_pub(fig, "fig_15_1_eval_map")
print("saved fig_15_1_eval_map")

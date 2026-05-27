"""Fig 10.3 — RAG 评测维度雷达图 + 失败模式归因."""
import numpy as np
import matplotlib.pyplot as plt
from style import setup, PALETTE, save_pub

setup()
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

# Left: radar of RAG evaluation dimensions
ax = axes[0]
ax.remove()
ax = fig.add_subplot(1, 2, 1, projection="polar")

dims = ["检索召回\nRecall@K", "检索精度\nPrecision",
        "引用准确\nFaithfulness", "幻觉率\n(↓)",
        "回答相关\nRelevance", "端到端\nAccuracy"]
N = len(dims)
angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
angles += angles[:1]

# Two systems compared
systems = [
    ("Naive RAG", [0.65, 0.55, 0.6, 0.3, 0.7, 0.6], PALETTE["WAVE2"]),
    ("Production RAG\n(+rerank +metadata)", [0.85, 0.78, 0.88, 0.7, 0.85, 0.82], PALETTE["PRIMARY"]),
]
# note: for hallucination, lower is better — invert visually
for name, scores, col in systems:
    vals = scores + scores[:1]
    ax.plot(angles, vals, color=col, lw=2, label=name)
    ax.fill(angles, vals, color=col, alpha=0.18)

ax.set_xticks(angles[:-1])
ax.set_xticklabels(dims, fontsize=9)
ax.set_ylim(0, 1.0)
ax.set_yticks([0.25, 0.5, 0.75, 1.0])
ax.set_yticklabels(["0.25", "0.5", "0.75", "1.0"], fontsize=7)
ax.set_title("(a) RAG 评测雷达：Naive vs Production",
             fontsize=11, fontweight="bold", pad=20)
ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.0), fontsize=8.5)

# Right: failure mode attribution
ax = axes[1]
modes = ["检索召回失败\n(没找到)", "检索排序差\n(找到但排后)",
         "引用错误\n(用了无关 chunk)", "Chunk 太小\n(语义破坏)",
         "Chunk 太大\n(噪声多)", "Embedding 不匹配", "Prompt 格式问题"]
percent = [22, 18, 16, 12, 10, 12, 10]
colors = [PALETTE["WARN"], PALETTE["WARN"], PALETTE["ACCENT"],
          PALETTE["WAVE2"], PALETTE["WAVE2"], PALETTE["PRIMARY"], PALETTE["MUTED"]]
y_pos = np.arange(len(modes))[::-1]

ax.barh(y_pos, percent, color=colors, alpha=0.85,
        edgecolor=PALETTE["INK"], lw=0.4)
for y, p in zip(y_pos, percent):
    ax.text(p + 0.5, y, f"{p}%", va="center", fontsize=9,
            color=PALETTE["INK"], fontweight="bold")
ax.set_yticks(y_pos)
ax.set_yticklabels(modes, fontsize=9)
ax.set_xlabel("RAG 失败案例归因分布 (%)")
ax.set_title("(b) RAG 失败案例归因：80% 在检索阶段",
             fontsize=11, fontweight="bold")
ax.set_xlim(0, 30)
ax.spines["right"].set_visible(False)
ax.spines["top"].set_visible(False)

fig.suptitle("Fig 10.3 | RAG 评测：检索质量 > 生成质量",
             fontsize=12, fontweight="bold", y=1.02)
plt.tight_layout()
save_pub(fig, "fig_10_3_rag_eval")
print("saved fig_10_3_rag_eval")

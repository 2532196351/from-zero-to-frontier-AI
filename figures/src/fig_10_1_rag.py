"""Fig 10.1 — RAG 标准架构：query → embed → retrieve → rerank → augment → generate."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from style import setup, PALETTE, save_pub

setup()
fig, ax = plt.subplots(figsize=(14, 7))

ax.set_xlim(0, 14); ax.set_ylim(0, 7); ax.axis("off")

# Top row: query path
def box(x, y, w, h, name, sub, col, txt_color="white"):
    bb = FancyBboxPatch((x, y), w, h,
                        boxstyle="round,pad=0.04,rounding_size=0.12",
                        facecolor=col, alpha=0.92,
                        edgecolor=PALETTE["INK"], lw=0.8)
    ax.add_patch(bb)
    ax.text(x + w/2, y + h - 0.28, name, ha="center", va="center",
            fontsize=10, fontweight="bold", color=txt_color)
    ax.text(x + w/2, y + 0.22, sub, ha="center", va="center",
            fontsize=7.8, color=txt_color, style="italic")

# offline ingestion (top track)
ax.text(0.3, 6.7, "离线: 知识库索引", fontsize=10, fontweight="bold",
        color=PALETTE["MUTED"])
box(0.4, 5.5, 1.9, 1.0, "Documents", "PDF/网页/数据库", PALETTE["WAVE2"])
box(2.6, 5.5, 1.9, 1.0, "Chunking", "切成 300-1000 token", PALETTE["WAVE2"])
box(4.8, 5.5, 1.9, 1.0, "Embedding", "bge/M3-E/Qwen-emb", PALETTE["PRIMARY"])
box(7.0, 5.5, 1.9, 1.0, "Vector DB", "Faiss/Milvus/Qdrant", PALETTE["PRIMARY"])

# arrows
for x in [2.3, 4.5, 6.7]:
    ax.annotate("", xy=(x + 0.3, 6.0), xytext=(x, 6.0),
                arrowprops=dict(arrowstyle="-|>", color=PALETTE["MUTED"], lw=1))

# online query path
ax.text(0.3, 4.0, "在线: 查询处理", fontsize=10, fontweight="bold",
        color=PALETTE["MUTED"])
box(0.4, 2.7, 1.9, 1.0, "User Query", "用户问题", PALETTE["ACCENT"])
box(2.6, 2.7, 1.9, 1.0, "Query\nEmbedding", "同一模型 encode", PALETTE["PRIMARY"])
box(4.8, 2.7, 1.9, 1.0, "Retrieve\nTop-K", "向量近邻搜索", PALETTE["WAVE3"])
box(7.0, 2.7, 1.9, 1.0, "Rerank", "Cross-encoder/Cohere", PALETTE["WAVE3"])
box(9.2, 2.7, 1.9, 1.0, "Augment\nPrompt", "插入 context", PALETTE["WARN"])
box(11.4, 2.7, 1.9, 1.0, "LLM\nGenerate", "GPT/Claude/Qwen", PALETTE["SUCCESS"])

for x in [2.3, 4.5, 6.7, 8.9, 11.1]:
    ax.annotate("", xy=(x + 0.3, 3.2), xytext=(x, 3.2),
                arrowprops=dict(arrowstyle="-|>", color=PALETTE["INK"], lw=1.2))

# arrow from Vector DB down to Retrieve
ax.annotate("", xy=(5.7, 3.7), xytext=(7.95, 5.5),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["MUTED"],
                            lw=1.0, alpha=0.7, connectionstyle="arc3,rad=-0.2"))
ax.text(7.5, 4.5, "近邻查询", ha="center", va="center",
        fontsize=8, color=PALETTE["MUTED"], style="italic")

# Output: response with citations
box(11.4, 0.8, 1.9, 1.0, "Response\n+ Citations", "回答 + 来源标注",
    PALETTE["SUCCESS"])
ax.annotate("", xy=(12.35, 1.8), xytext=(12.35, 2.7),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["SUCCESS"], lw=1.2))

# Title
ax.text(0.4, 7.4, "Fig 10.1 | RAG 标准架构：离线索引 + 在线检索 → 生成",
        ha="left", va="bottom", fontsize=12, fontweight="bold",
        color=PALETTE["INK"])
ax.text(0.4, 7.15,
        "关键设计点：(1) chunk 大小；(2) embedding 模型选择；(3) rerank 是否必要；(4) prompt 模板；(5) 引用追溯。",
        ha="left", va="bottom", fontsize=9,
        color=PALETTE["MUTED"], style="italic")

plt.tight_layout()
save_pub(fig, "fig_10_1_rag")
print("saved fig_10_1_rag")

"""Fig 10.2 — 向量数据库选型矩阵."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from style import setup, PALETTE, save_pub

setup()
fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))

# Left: scatter of databases by latency vs scale
ax = axes[0]
dbs = [
    ("Faiss (单机)", 1, 10, "M", PALETTE["WAVE1"]),
    ("Milvus", 30, 1000, "L", PALETTE["PRIMARY"]),
    ("Qdrant", 25, 500, "L", PALETTE["ACCENT"]),
    ("Weaviate", 35, 300, "M", PALETTE["WAVE2"]),
    ("Pinecone", 50, 10000, "XL", PALETTE["WAVE3"]),
    ("pgvector", 80, 100, "S", PALETTE["WARN"]),
    ("Chroma", 20, 50, "S", PALETTE["SUCCESS"]),
    ("Elasticsearch", 100, 5000, "L", PALETTE["MUTED"]),
]

for name, lat, scale, _, col in dbs:
    ax.scatter([lat], [scale], s=200, c=[col], alpha=0.8,
               edgecolors=PALETTE["INK"], linewidths=0.6, zorder=5)
    ax.annotate(name, xy=(lat, scale), xytext=(lat*1.15, scale*1.05),
                fontsize=8.5, color=col, fontweight="bold")

ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("查询延迟 P95 (ms)")
ax.set_ylabel("规模 (百万向量)")
ax.set_title("(a) 主流向量数据库的延迟 vs 规模",
             fontsize=11, fontweight="bold")
ax.grid(True, color=PALETTE["GRID"], alpha=0.4, lw=0.3, which="both")
ax.spines["right"].set_visible(False)
ax.spines["top"].set_visible(False)

# Right: feature matrix
ax = axes[1]
ax.set_xlim(0, 10); ax.set_ylim(0, 8); ax.axis("off")
ax.set_title("(b) 选型决策矩阵",
             fontsize=11, fontweight="bold")

scenarios = [
    ("场景", "推荐方案", "理由", PALETTE["INK"]),
    ("个人项目 / Demo", "Chroma / Faiss", "免运维，pip 安装即用", PALETTE["SUCCESS"]),
    ("已有 PostgreSQL", "pgvector", "复用现有 DB，简化运维", PALETTE["WARN"]),
    ("中规模生产 (< 1B)", "Qdrant / Milvus", "开源 + 性能均衡", PALETTE["PRIMARY"]),
    ("超大规模 (> 1B)", "Milvus / Pinecone", "分布式 + 自动扩展", PALETTE["ACCENT"]),
    ("混合 BM25 + 向量", "Elasticsearch / OpenSearch", "全文 + 向量统一", PALETTE["WAVE2"]),
    ("Serverless / 零运维", "Pinecone / Turbopuffer", "云服务，按量付费", PALETTE["WAVE3"]),
]
for i, (scen, rec, reason, col) in enumerate(scenarios):
    y = 7.3 - i * 1.0
    fw = "bold" if i == 0 else "normal"
    fs = 10 if i == 0 else 9
    ax.text(0.3, y, scen, fontsize=fs, fontweight=fw, color=col)
    ax.text(3.3, y, rec, fontsize=fs, fontweight=fw, color=col)
    ax.text(6.0, y, reason, fontsize=fs, fontweight=fw, color=col)
    if i == 0:
        ax.plot([0, 10], [y - 0.3, y - 0.3], color=PALETTE["INK"], lw=0.5)

fig.suptitle("Fig 10.2 | 向量数据库选型：先问规模 + 延迟 + 已有栈",
             fontsize=12, fontweight="bold", y=1.02)
plt.tight_layout()
save_pub(fig, "fig_10_2_vectordb")
print("saved fig_10_2_vectordb")

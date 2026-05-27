"""Fig 10.6 — 企业 RAG 部署架构：数据接入 + 权限 + 审计 + 监控."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from style import setup, PALETTE, save_pub

setup()
fig, ax = plt.subplots(figsize=(14, 7.5))
ax.set_xlim(0, 14); ax.set_ylim(0, 8); ax.axis("off")

# Layer 1: Data sources (bottom)
sources = ["Confluence", "Sharepoint", "Notion", "Salesforce", "Slack", "DB / Files"]
for i, name in enumerate(sources):
    x = 0.4 + i * 2.25
    bb = FancyBboxPatch((x, 0.4), 1.8, 0.8,
                        boxstyle="round,pad=0.03,rounding_size=0.08",
                        facecolor=PALETTE["WAVE2"], alpha=0.92,
                        edgecolor=PALETTE["INK"], lw=0.5)
    ax.add_patch(bb)
    ax.text(x + 0.9, 0.8, name, ha="center", va="center",
            color="white", fontsize=8.5, fontweight="bold")
ax.text(0.3, 1.4, "数据源 (异构、需要 connector)",
        fontsize=9, color=PALETTE["MUTED"], style="italic", fontweight="bold")

# Layer 2: ETL + permission ACL
bb = FancyBboxPatch((0.4, 2.0), 13.4, 0.9,
                    boxstyle="round,pad=0.03,rounding_size=0.1",
                    facecolor=PALETTE["WARN"], alpha=0.85,
                    edgecolor=PALETTE["INK"], lw=0.5)
ax.add_patch(bb)
ax.text(7, 2.65, "ETL + 权限注入 (ACL)：每个 chunk 标注 owner/role/sensitivity",
        ha="center", va="center", color="white", fontsize=10.5, fontweight="bold")
ax.text(7, 2.2, "→ 检索时按用户权限过滤 (Row-Level Security)",
        ha="center", va="center", color="white", fontsize=8.5, style="italic")

# Layer 3: Embedding + Vector DB
bb = FancyBboxPatch((0.4, 3.2), 6.5, 1.1,
                    boxstyle="round,pad=0.03,rounding_size=0.1",
                    facecolor=PALETTE["PRIMARY"], alpha=0.92,
                    edgecolor=PALETTE["INK"], lw=0.5)
ax.add_patch(bb)
ax.text(3.65, 3.95, "Embedding + Vector DB",
        ha="center", va="center", color="white", fontsize=11, fontweight="bold")
ax.text(3.65, 3.5, "增量更新 / 多租户 / 加密存储",
        ha="center", va="center", color="white", fontsize=8.5, style="italic")

bb = FancyBboxPatch((7.1, 3.2), 6.7, 1.1,
                    boxstyle="round,pad=0.03,rounding_size=0.1",
                    facecolor=PALETTE["WAVE3"], alpha=0.92,
                    edgecolor=PALETTE["INK"], lw=0.5)
ax.add_patch(bb)
ax.text(10.45, 3.95, "Retrieval + Rerank Service",
        ha="center", va="center", color="white", fontsize=11, fontweight="bold")
ax.text(10.45, 3.5, "Hybrid (BM25 + Dense) / 引用追溯",
        ha="center", va="center", color="white", fontsize=8.5, style="italic")

# Layer 4: LLM Gateway
bb = FancyBboxPatch((0.4, 4.5), 13.4, 1.0,
                    boxstyle="round,pad=0.03,rounding_size=0.1",
                    facecolor=PALETTE["ACCENT"], alpha=0.92,
                    edgecolor=PALETTE["INK"], lw=0.5)
ax.add_patch(bb)
ax.text(7, 5.2, "LLM Gateway",
        ha="center", va="center", color="white", fontsize=11.5, fontweight="bold")
ax.text(7, 4.75, "多模型路由 (Claude/GPT/Qwen) + Prompt 模板 + 限速 + 成本控制",
        ha="center", va="center", color="white", fontsize=8.5, style="italic")

# Layer 5: Observability + Governance
obs_items = [
    (0.4, "审计日志\n(每次查询留痕)"),
    (3.0, "监控告警\n(延迟/质量/成本)"),
    (5.6, "幻觉检测\n(引用对齐校验)"),
    (8.2, "用户反馈\n(thumbs up/down)"),
    (10.8, "DLP 防泄漏\n(敏感词过滤)"),
]
for x, txt in obs_items:
    bb = FancyBboxPatch((x, 5.7), 2.3, 0.85,
                        boxstyle="round,pad=0.03,rounding_size=0.08",
                        facecolor=PALETTE["SUCCESS"], alpha=0.85,
                        edgecolor=PALETTE["INK"], lw=0.4)
    ax.add_patch(bb)
    ax.text(x + 1.15, 6.12, txt, ha="center", va="center",
            color="white", fontsize=8, fontweight="bold")

# User
ax.add_patch(FancyBboxPatch((5.5, 6.95), 3.0, 0.7,
              boxstyle="round,pad=0.03,rounding_size=0.08",
              facecolor=PALETTE["INK"], alpha=0.9))
ax.text(7, 7.3, "User → Chat / API", ha="center", va="center",
        color="white", fontsize=10, fontweight="bold")

# Arrows
for x in [1.55, 3.85, 6.15, 8.45, 10.75]:
    ax.annotate("", xy=(x + 0.7, 2.0), xytext=(x + 0.7, 1.25),
                arrowprops=dict(arrowstyle="-|>", color=PALETTE["MUTED"], lw=0.8))

# Title
ax.text(0.3, 7.85,
        "Fig 10.6 | 企业 RAG 部署：远不止『做个 demo』，权限+审计+治理 = 80% 工作量",
        ha="left", va="bottom", fontsize=12, fontweight="bold",
        color=PALETTE["INK"])

plt.tight_layout()
save_pub(fig, "fig_10_6_enterprise")
print("saved fig_10_6_enterprise")

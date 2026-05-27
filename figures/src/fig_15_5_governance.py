"""Fig 15.5 — 监管合规矩阵: EU vs US vs CN vs UK."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from style import setup, PALETTE, save_pub

setup()
fig, ax = plt.subplots(figsize=(14, 7.5))
ax.set_xlim(0, 14); ax.set_ylim(0, 7.5); ax.axis("off")

countries = [
    dict(name="EU European Union", short="EU",
         frameworks="EU AI Act (2024)",
         approach="Risk-based",
         key="禁止 + 高风险 + 透明义务",
         strict="★★★★★ 最严",
         color=PALETTE["PRIMARY"]),
    dict(name="US United States", short="US",
         frameworks="NIST AI RMF + 各州法案",
         approach="行业自律 + 部分立法",
         key="加州 SB-1047、Exec Order 14110",
         strict="★★★ 中",
         color=PALETTE["WAVE2"]),
    dict(name="CN China", short="CN",
         frameworks="生成式 AI 管理办法 (2023)",
         approach="许可证 + 内容审查",
         key="算法备案、合成内容标识",
         strict="★★★★ 严",
         color=PALETTE["WAVE3"]),
    dict(name="UK UK", short="UK",
         frameworks="Pro-innovation framework",
         approach="部门监管，统一原则",
         key="AISI 评测，无新立法",
         strict="★★ 宽松",
         color=PALETTE["SUCCESS"]),
]

for i, c in enumerate(countries):
    x = 0.4 + (i % 2) * 7.0
    y = 4.5 - (i // 2) * 3.3
    bb = FancyBboxPatch((x, y), 6.6, 2.6,
                        boxstyle="round,pad=0.04,rounding_size=0.12",
                        facecolor=c["color"], alpha=0.18,
                        edgecolor=c["color"], lw=2)
    ax.add_patch(bb)
    # title
    ax.text(x + 0.3, y + 2.2, c["name"],
            ha="left", va="center",
            fontsize=12, fontweight="bold", color=c["color"])
    # rows
    rows = [
        ("框架", c["frameworks"]),
        ("路径", c["approach"]),
        ("关键", c["key"]),
        ("严格度", c["strict"]),
    ]
    for j, (lab, content) in enumerate(rows):
        yj = y + 1.7 - j * 0.45
        ax.text(x + 0.3, yj, lab + "：", fontsize=9.5,
                fontweight="bold", color=PALETTE["INK"])
        ax.text(x + 1.4, yj, content, fontsize=9.5,
                color=PALETTE["INK"])

# Title
ax.text(0.4, 7.2, "Fig 15.5 | 全球 AI 监管：四国路径分化，多管辖合规是企业必修课",
        ha="left", va="bottom", fontsize=12, fontweight="bold",
        color=PALETTE["INK"])
ax.text(0.4, 6.95,
        "做跨境 AI 产品 (如 NEXUS 国际化) 必须同时合规 4 套规则——这是当代 AI 工程师的新挑战。",
        ha="left", va="bottom", fontsize=9.5,
        color=PALETTE["MUTED"], style="italic")

# Bottom
ax.text(7, 0.5,
        "▎共同趋势：高风险场景 (医疗 / 司法 / 招聘) 都需 → 算法透明 / 偏见审计 / 用户告知 / 申诉机制",
        ha="center", fontsize=10, color=PALETTE["INK"], style="italic",
        bbox=dict(boxstyle="round,pad=0.3",
                  facecolor=PALETTE["BOX_INTU"],
                  edgecolor=PALETTE["SUCCESS"], lw=1))

plt.tight_layout()
save_pub(fig, "fig_15_5_governance")
print("saved fig_15_5_governance")

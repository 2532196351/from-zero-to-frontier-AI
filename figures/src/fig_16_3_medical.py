"""Fig 16.3 — 医疗 AI 五环：读 / 测 / 诊 / 治 / 监."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
from style import setup, PALETTE, save_pub

setup()
fig, ax = plt.subplots(figsize=(11, 9))
ax.set_xlim(-5, 5); ax.set_ylim(-5, 5)
ax.set_aspect("equal"); ax.axis("off")

stages = [
    ("① 读\nRead", "影像 / 病历 / 化验单解析",
     "VLM, OCR, NER", PALETTE["WAVE2"]),
    ("② 测\nMeasure", "病灶分割 / 量化 / 风险评分",
     "CNN, U-Net, Vision LLM", PALETTE["PRIMARY"]),
    ("③ 诊\nDiagnose", "鉴别诊断 / 病因推理",
     "LLM + 知识库 + RAG", PALETTE["ACCENT"]),
    ("④ 治\nTreat", "治疗方案 / 药物推荐",
     "决策支持 + Reasoning LLM", PALETTE["WARN"]),
    ("⑤ 监\nMonitor", "随访 / 副作用预警",
     "时序模型 + 多模态", PALETTE["SUCCESS"]),
]

R = 3.2
n = len(stages)
angles = np.linspace(np.pi/2, np.pi/2 - 2*np.pi, n, endpoint=False)
positions = [(R * np.cos(a), R * np.sin(a)) for a in angles]

for (x, y), s in zip(positions, stages):
    bb = FancyBboxPatch((x - 1.1, y - 0.7), 2.2, 1.4,
                        boxstyle="round,pad=0.04,rounding_size=0.14",
                        facecolor=s[3], alpha=0.92,
                        edgecolor=PALETTE["INK"], lw=0.7)
    ax.add_patch(bb)
    ax.text(x, y + 0.32, s[0], ha="center", va="center",
            color="white", fontsize=11, fontweight="bold")
    ax.text(x, y - 0.05, s[1], ha="center", va="center",
            color="white", fontsize=7.8, style="italic")
    ax.text(x, y - 0.45, s[2], ha="center", va="center",
            color="white", fontsize=7.5)

# arrows
for i in range(n):
    a = positions[i]
    b = positions[(i + 1) % n]
    arr = FancyArrowPatch(a, b,
                          connectionstyle="arc3,rad=-0.25",
                          arrowstyle="-|>", mutation_scale=14,
                          color=PALETTE["INK"], lw=1.1,
                          shrinkA=28, shrinkB=28, alpha=0.7)
    ax.add_patch(arr)

# center
ax.add_patch(Circle((0, 0), 1.0, facecolor=PALETTE["BOX_INTU"],
                    edgecolor=PALETTE["SUCCESS"], lw=1.4))
ax.text(0, 0.15, "NEXUS", ha="center", va="center",
        fontsize=12, fontweight="bold", color=PALETTE["SUCCESS"])
ax.text(0, -0.15, "医疗 AI 系统", ha="center", va="center",
        fontsize=8.5, color=PALETTE["SUCCESS"], style="italic")
ax.text(0, -0.5, "Kobe's project", ha="center", va="center",
        fontsize=7, color=PALETTE["MUTED"], style="italic")

# outer safety ring
ax.add_patch(Circle((0, 0), R + 1.5, facecolor="none",
                    edgecolor=PALETTE["MUTED"], lw=1, ls=(0, (3, 3))))
ax.text(0, R + 1.7, "合规层：监管 / 隐私 / 知情同意 / 审计 / 告知",
        ha="center", va="bottom",
        fontsize=10, color=PALETTE["MUTED"], fontweight="bold")

# Title
ax.text(-4.7, 4.6, "Fig 16.3 | 医疗 AI 五环：从'读病历'到'监随访'，每环都需要专门 AI 系统",
        ha="left", va="top",
        fontsize=12, fontweight="bold", color=PALETTE["INK"])

plt.tight_layout()
save_pub(fig, "fig_16_3_medical")
print("saved fig_16_3_medical")

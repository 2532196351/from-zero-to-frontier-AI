"""Fig 9.5 — 长上下文工程图谱：5 层技术栈."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from style import setup, PALETTE, save_pub

setup()
fig, ax = plt.subplots(figsize=(14, 7.5))
ax.set_xlim(0, 14); ax.set_ylim(0, 8); ax.axis("off")

layers = [
    dict(name="位置编码", title="Position Encoding",
         techs=["RoPE (LLaMA, Qwen)", "ALiBi (BLOOM)", "YaRN/NTK-aware scaling", "Position Interpolation"],
         color=PALETTE["WAVE2"]),
    dict(name="Attention 算子", title="Attention Computation",
         techs=["FlashAttention 1/2/3 (IO-aware tiling)", "Sliding Window (Mistral)",
                "Linear Attention (Performer)", "Ring Attention (跨 GPU)"],
         color=PALETTE["PRIMARY"]),
    dict(name="KV 缓存", title="KV Cache Optimization",
         techs=["MLA (DeepSeek)", "MQA (PaLM)", "GQA (Llama-2)",
                "PagedAttention (vLLM)", "KV quantization"],
         color=PALETTE["WAVE3"]),
    dict(name="训练策略", title="Training Strategy",
         techs=["Long-doc 训练数据", "Curriculum: 短→长", "Context Parallelism"],
         color=PALETTE["ACCENT"]),
    dict(name="推理服务", title="Inference Serving",
         techs=["PagedAttention (vLLM)", "Continuous Batching (TGI)",
                "Speculative Decoding", "RAG (offload to retrieval)"],
         color=PALETTE["SUCCESS"]),
]

# Draw stacked horizontal layers
for i, lay in enumerate(layers):
    y = 6.6 - i * 1.25
    # main panel
    bb = FancyBboxPatch((0.4, y), 13.2, 1.0,
                        boxstyle="round,pad=0.04,rounding_size=0.12",
                        facecolor=lay["color"], alpha=0.18,
                        edgecolor=lay["color"], lw=1.8)
    ax.add_patch(bb)
    # left label
    ax.text(1.2, y + 0.5, lay["name"], ha="center", va="center",
            fontsize=11.5, fontweight="bold", color=lay["color"])
    ax.text(1.2, y + 0.18, lay["title"], ha="center", va="center",
            fontsize=8, color=lay["color"], style="italic")
    # tech badges
    for j, tech in enumerate(lay["techs"]):
        x_t = 2.8 + j * 2.6
        if x_t + 2.3 > 13.5:
            continue
        bb_t = FancyBboxPatch((x_t, y + 0.2), 2.4, 0.6,
                              boxstyle="round,pad=0.02,rounding_size=0.08",
                              facecolor=lay["color"], alpha=0.85,
                              edgecolor=PALETTE["INK"], lw=0.3)
        ax.add_patch(bb_t)
        ax.text(x_t + 1.2, y + 0.5, tech, ha="center", va="center",
                color="white", fontsize=8, fontweight="bold")

# Title
ax.text(0.4, 7.65, "Fig 9.5 | 长上下文是系统工程：5 层技术栈全部要协同",
        ha="left", va="bottom", fontsize=12, fontweight="bold",
        color=PALETTE["INK"])
ax.text(0.4, 7.4,
        "GPT-4 128k / Claude 200k / Gemini 1M / Magic 100M：每一层都需要持续优化才能撑起。",
        ha="left", va="bottom", fontsize=9,
        color=PALETTE["MUTED"], style="italic")

# bottom note
ax.text(7, 0.4,
        "⚠ 长上下文 ≠ 长上下文理解。Liu 2024 \"Lost in the Middle\" 显示中段位置回忆率显著低。",
        ha="center", va="center", fontsize=9.5,
        color=PALETTE["WARN"], fontweight="bold", style="italic")

plt.tight_layout()
save_pub(fig, "fig_9_5_long_context")
print("saved fig_9_5_long_context")

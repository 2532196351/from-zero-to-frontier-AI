"""Fig 5.2 — 主流激活函数曲线 + 梯度曲线对比."""
import numpy as np
import matplotlib.pyplot as plt
from style import setup, PALETTE, save_pub

setup()

def sigmoid(x): return 1 / (1 + np.exp(-x))
def tanh(x): return np.tanh(x)
def relu(x): return np.maximum(0, x)
def gelu(x): return 0.5 * x * (1 + np.tanh(np.sqrt(2/np.pi)*(x + 0.044715*x**3)))
def silu(x): return x * sigmoid(x)
def swiglu(x): return silu(x)  # simplified

acts = [
    ("Sigmoid", sigmoid, lambda x: sigmoid(x)*(1-sigmoid(x)), PALETTE["WAVE1"]),
    ("Tanh", tanh, lambda x: 1 - tanh(x)**2, PALETTE["WAVE2"]),
    ("ReLU", relu, lambda x: (x > 0).astype(float), PALETTE["WARN"]),
    ("GELU", gelu, lambda x: (gelu(x+1e-4) - gelu(x-1e-4))/(2e-4), PALETTE["PRIMARY"]),
    ("SiLU/Swish", silu, lambda x: sigmoid(x) + x*sigmoid(x)*(1-sigmoid(x)), PALETTE["ACCENT"]),
]

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
x = np.linspace(-5, 5, 400)

# Left: activations
ax = axes[0]
for name, f, _, col in acts:
    ax.plot(x, f(x), color=col, lw=2, label=name)
ax.axhline(0, color=PALETTE["INK"], lw=0.4)
ax.axvline(0, color=PALETTE["INK"], lw=0.4)
ax.set_xlabel("input z")
ax.set_ylabel("σ(z)")
ax.set_title("(a) 5 种主流激活函数",
             fontsize=11, fontweight="bold")
ax.legend(loc="lower right", fontsize=9)
ax.grid(True, color=PALETTE["GRID"], alpha=0.4, lw=0.3)
ax.set_ylim(-1.2, 5)
ax.spines["right"].set_visible(False)
ax.spines["top"].set_visible(False)

# Right: gradients
ax = axes[1]
for name, _, df, col in acts:
    ax.plot(x, df(x), color=col, lw=2, label=name)
ax.axhline(0, color=PALETTE["INK"], lw=0.4)
ax.axvline(0, color=PALETTE["INK"], lw=0.4)
ax.set_xlabel("input z")
ax.set_ylabel("σ'(z)  (梯度)")
ax.set_title("(b) 梯度曲线：决定能否训得深",
             fontsize=11, fontweight="bold")
ax.legend(loc="upper right", fontsize=9)
ax.grid(True, color=PALETTE["GRID"], alpha=0.4, lw=0.3)
ax.set_ylim(-0.2, 1.3)
ax.spines["right"].set_visible(False)
ax.spines["top"].set_visible(False)

# Annotations
ax.annotate("Sigmoid 饱和\n梯度消失",
            xy=(4, 0.02), xytext=(2, 0.6),
            fontsize=9, color=PALETTE["WARN"], fontweight="bold",
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["WARN"], lw=1))
ax.annotate("ReLU 死亡神经元 (x<0)",
            xy=(-3, 0), xytext=(-4.5, 0.5),
            fontsize=8, color=PALETTE["MUTED"],
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["MUTED"], lw=0.8))

fig.suptitle("Fig 5.2 | 激活函数与其梯度：Sigmoid → Tanh → ReLU → GELU → SiLU 的演进",
             fontsize=12, fontweight="bold", y=1.02)
plt.tight_layout()
save_pub(fig, "fig_5_2_activations")
print("saved fig_5_2_activations")

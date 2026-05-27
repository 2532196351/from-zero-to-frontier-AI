"""Fig 5.3 — Xavier / He 初始化对前向激活方差的影响."""
import numpy as np
import matplotlib.pyplot as plt
from style import setup, PALETTE, save_pub

setup()
np.random.seed(42)

# Simulate: forward through 20-layer MLP with different init
n_layers = 20
n = 256
x = np.random.randn(n)

configs = [
    ("Tiny init  σ=0.01", 0.01, PALETTE["WARN"], "tanh"),
    ("Large init σ=1.0", 1.0, PALETTE["WAVE1"], "tanh"),
    ("Xavier (tanh)", np.sqrt(1/n), PALETTE["PRIMARY"], "tanh"),
    ("He (ReLU)", np.sqrt(2/n), PALETTE["SUCCESS"], "relu"),
]

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Panel a: layer variance evolution
ax = axes[0]
for name, scale, col, act_name in configs:
    np.random.seed(42)
    activation = np.copy(x)
    variances = [np.var(activation)]
    for L in range(n_layers):
        W = np.random.randn(n, n) * scale
        z = activation @ W
        if act_name == "tanh":
            activation = np.tanh(z)
        else:
            activation = np.maximum(0, z)
        variances.append(np.var(activation))
    ax.plot(range(n_layers + 1), variances, marker="o", markersize=4,
            color=col, lw=1.5, label=name)
ax.set_yscale("log")
ax.axhline(1.0, color=PALETTE["MUTED"], lw=0.8, ls="--", label="理想 var=1")
ax.set_xlabel("层数")
ax.set_ylabel("激活方差")
ax.set_title("(a) 前向激活方差随层数演化（20 层）",
             fontsize=11, fontweight="bold")
ax.legend(loc="lower right", fontsize=9)
ax.grid(True, color=PALETTE["GRID"], alpha=0.5, lw=0.3, which="both")
ax.spines["right"].set_visible(False)
ax.spines["top"].set_visible(False)

# Panel b: rule of thumb
ax = axes[1]
ax.set_xlim(0, 10); ax.set_ylim(0, 6); ax.axis("off")
ax.set_title("(b) 初始化规则简表",
             fontsize=11, fontweight="bold")

rules = [
    ("Xavier / Glorot",
     "σ² = 2 / (fan_in + fan_out)",
     "适合：tanh, sigmoid (对称激活)",
     PALETTE["PRIMARY"]),
    ("He / Kaiming",
     "σ² = 2 / fan_in",
     "适合：ReLU, GELU (单侧激活)",
     PALETTE["SUCCESS"]),
    ("LeCun",
     "σ² = 1 / fan_in",
     "适合：SELU",
     PALETTE["WAVE2"]),
    ("Orthogonal",
     "Q from SVD(rand matrix)",
     "适合：RNN, 残差网络深层",
     PALETTE["ACCENT"]),
]
for i, (name, formula, advice, col) in enumerate(rules):
    y = 5.3 - i * 1.25
    ax.text(0.4, y, name, fontsize=11, fontweight="bold", color=col)
    ax.text(0.4, y - 0.35, formula, fontsize=9.5,
            color=PALETTE["INK"], fontfamily="monospace")
    ax.text(0.4, y - 0.65, advice, fontsize=8.5,
            color=PALETTE["MUTED"], style="italic")

fig.suptitle("Fig 5.3 | 初始化决定深层网络能否训得起来",
             fontsize=12, fontweight="bold", y=1.02)
plt.tight_layout()
save_pub(fig, "fig_5_3_init")
print("saved fig_5_3_init")

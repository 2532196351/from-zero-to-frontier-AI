"""Fig 11.3 — Diffusion 正向加噪 + 反向去噪过程动画截帧."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from style import setup, PALETTE, save_pub

setup()
fig, ax = plt.subplots(figsize=(14, 6.5))
ax.set_xlim(0, 14); ax.set_ylim(0, 6.5); ax.axis("off")

# Generate progressive noise levels
np.random.seed(7)
n_frames = 7
frame_titles = ["t=0\n清晰图", "t=200", "t=500", "t=1000\n纯噪声",
                "t=1000\n反向开始", "t=500", "t=0\n生成完成"]

# Synthetic "image" data
def make_img(noise_level):
    base = np.zeros((20, 20))
    # add some structure (a "smiley" shape)
    for y in range(20):
        for x in range(20):
            dx, dy = x - 10, y - 10
            r = np.sqrt(dx*dx + dy*dy)
            if r < 6:
                base[y, x] = 0.6
    # eyes
    base[7, 7] = 0.2; base[7, 12] = 0.2
    # mouth
    base[14, 8:13] = 0.2
    img = base + noise_level * np.random.randn(20, 20)
    img = np.clip(img, 0, 1)
    return img

# noise schedule
levels = [0, 0.15, 0.4, 0.9, 0.9, 0.4, 0.05]

# draw
x_positions = np.linspace(0.6, 13.0, n_frames)
y_img = 3.0
img_size = 1.5
for i, (lvl, x, title) in enumerate(zip(levels, x_positions, frame_titles)):
    img = make_img(lvl)
    ax.imshow(img, extent=(x, x + img_size, y_img, y_img + img_size),
              cmap="gray", vmin=0, vmax=1, aspect="auto")
    # frame
    rect = Rectangle((x, y_img), img_size, img_size,
                     facecolor="none", edgecolor=PALETTE["INK"], lw=0.6)
    ax.add_patch(rect)
    ax.text(x + img_size/2, y_img - 0.3, title,
            ha="center", va="top", fontsize=8.5,
            color=PALETTE["INK"], fontweight="bold")

# forward arrows (top)
for i in range(3):
    a = x_positions[i] + img_size
    b = x_positions[i+1]
    ax.annotate("", xy=(b - 0.05, y_img + img_size + 0.4),
                xytext=(a + 0.05, y_img + img_size + 0.4),
                arrowprops=dict(arrowstyle="-|>", color=PALETTE["WARN"], lw=1.3))
ax.text(x_positions[1] + img_size, y_img + img_size + 0.7,
        "正向加噪 (固定，无参数)", ha="center", fontsize=10,
        color=PALETTE["WARN"], fontweight="bold")

# reverse arrows (bottom)
for i in range(4, 6):
    a = x_positions[i] + img_size
    b = x_positions[i+1]
    ax.annotate("", xy=(b - 0.05, y_img + img_size + 0.4),
                xytext=(a + 0.05, y_img + img_size + 0.4),
                arrowprops=dict(arrowstyle="-|>", color=PALETTE["PRIMARY"], lw=1.3))
ax.text(x_positions[5] + img_size, y_img + img_size + 0.7,
        "反向去噪 (学神经网络 ε_θ)", ha="center", fontsize=10,
        color=PALETTE["PRIMARY"], fontweight="bold")

# bridge between t=1000 frames
ax.annotate("", xy=(x_positions[4] - 0.05, y_img + img_size/2),
            xytext=(x_positions[3] + img_size + 0.05, y_img + img_size/2),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["INK"], lw=1.5,
                            connectionstyle="arc3,rad=-0.4"))
ax.text(x_positions[3] + img_size + 0.4, y_img + img_size + 1.5,
        "采样起点", fontsize=8.5, color=PALETTE["INK"], style="italic")

# Title
ax.text(0.4, 5.8, "Fig 11.3 | Diffusion 正向 (加噪) + 反向 (去噪)",
        ha="left", va="bottom", fontsize=12, fontweight="bold",
        color=PALETTE["INK"])
ax.text(0.4, 5.5,
        "训练时学习反向 transition；采样时从纯噪声 t=T 开始逐步去噪到 t=0。",
        ha="left", va="bottom", fontsize=9,
        color=PALETTE["MUTED"], style="italic")

# bottom takeaway
ax.text(7, 0.6,
        "▎训练 = MSE 预测每步加进去的噪声 ε。采样 = 网络反复预测 ε 并减去，迭代 T 次。",
        ha="center", fontsize=9.5, color=PALETTE["INK"], style="italic",
        bbox=dict(boxstyle="round,pad=0.35",
                  facecolor=PALETTE["BOX_INTU"],
                  edgecolor=PALETTE["SUCCESS"], lw=1))

plt.tight_layout()
save_pub(fig, "fig_11_3_diffusion_frames")
print("saved fig_11_3_diffusion_frames")

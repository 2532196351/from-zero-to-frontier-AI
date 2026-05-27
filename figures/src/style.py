"""Shared style for all textbook figures.

Imports: from style import setup, PALETTE, save_pub
"""
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from pathlib import Path

PALETTE = {
    "INK":     "#1F2933",
    "PAPER":   "#FAFAF8",
    "PRIMARY": "#1E5C97",
    "ACCENT":  "#C6692B",
    "SUCCESS": "#2F855A",
    "WARN":    "#B45309",
    "MUTED":   "#8A94A6",
    "BOX_DEF":  "#E8F0F8",
    "BOX_THM":  "#F4ECE0",
    "BOX_DIVE": "#EDE7F6",
    "BOX_INTU": "#E6F4EA",
    "BOX_EX":   "#FFF8E1",
    "BOX_HIST": "#F5E6E8",
    "BOX_WARN": "#FBE9E7",
    "GRID":     "#E5E7EB",
    # four-wave colors for Chapter 1 use
    "WAVE1":  "#7A6F9B",  # symbolic
    "WAVE2":  "#3F8EAB",  # statistical
    "WAVE3":  "#C6692B",  # deep learning
    "WAVE4":  "#2F855A",  # foundation models
}

FIGDIR = Path(__file__).resolve().parent.parent  # figures/
PNGDIR = FIGDIR / "png"
SVGDIR = FIGDIR / "svg"
PNGDIR.mkdir(exist_ok=True)
SVGDIR.mkdir(exist_ok=True)

def setup():
    """Apply the textbook's global matplotlib rc."""
    # Pick the best available CJK font
    available = {f.name for f in fm.fontManager.ttflist}
    cjk_pref = ["Hiragino Sans GB", "Source Han Sans CN",
                "Noto Sans CJK SC", "Songti SC", "PingFang SC",
                "STHeiti", "Heiti TC", "Microsoft YaHei",
                "SimHei", "PingFang HK", "Arial Unicode MS"]
    cjk = next((n for n in cjk_pref if n in available), "Arial Unicode MS")

    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [cjk, "Helvetica Neue", "Arial",
                            "DejaVu Sans", "sans-serif"],
        "axes.unicode_minus": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "legend.frameon": False,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.7,
        "axes.edgecolor": PALETTE["INK"],
        "axes.labelcolor": PALETTE["INK"],
        "xtick.color": PALETTE["INK"],
        "ytick.color": PALETTE["INK"],
        "text.color": PALETTE["INK"],
        "figure.facecolor": PALETTE["PAPER"],
        "axes.facecolor": PALETTE["PAPER"],
        "savefig.facecolor": PALETTE["PAPER"],
        "savefig.edgecolor": "none",
        "savefig.dpi": 300,
        "figure.dpi": 110,
    })
    return cjk

def save_pub(fig, name, dpi=300, transparent=False):
    """Save figure as PNG + SVG into figures/png and figures/svg."""
    fig.savefig(PNGDIR / f"{name}.png",
                dpi=dpi, bbox_inches="tight",
                facecolor=PALETTE["PAPER"] if not transparent else "none")
    fig.savefig(SVGDIR / f"{name}.svg",
                bbox_inches="tight",
                facecolor=PALETTE["PAPER"] if not transparent else "none")
    return PNGDIR / f"{name}.png"

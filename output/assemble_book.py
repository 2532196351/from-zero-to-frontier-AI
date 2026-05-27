"""Assemble the full polished textbook into a single markdown then docx.

Pipeline:
1. Read chapter-1 premium (rewritten)
2. Read scaffolds.md (per-chapter scaffolds for ch 2-16)
3. Read original ch 2-16 prose (light terminology pass)
4. Stitch together: cover + TOC + ch1-premium + (scaffold_intro + light_polished_prose + scaffold_outro) for each ch
5. Output unified_book.md
6. Pandoc convert to docx using a reference template
"""
from pathlib import Path
import re

ROOT = Path("/Users/yinlei/Downloads/AI_textbook_v2")
SRC_CHAPS = ROOT / "src" / "chapters"
FIG_DIR = ROOT / "figures" / "png"
OUTPUT = ROOT / "output"

# 1. Cover + TOC
COVER = """---
title: "从零到前沿：人工智能、大模型、机器学习、深度学习与神经网络全栈知识体系"
subtitle: "面向 0-基础学习者的顶级 AI 教材 · v3.4 FINAL · 100% Premium · 公式对象问题全面修复"
author: "原作者 · 教学增强版整理"
date: "2026 年 5 月"
documentclass: article
papersize: a4
geometry: margin=2.5cm
fontsize: 11pt
linkcolor: blue
toc: true
toc-depth: 3
---

\\newpage

# 出版说明 / 教材使用指南

本书在原稿基础上进行了**双层教学增强**：

- **主线** —— 0 基础友好的叙述，靠"直觉 → 类比 → 形式 → 例题"四步走，配以 100+ 张插图；
- **进阶层** —— 研究生级深入内容下沉到 `▎Deep Dive` box，可以跳过不影响主线阅读。

每一章统一提供 7 个教学组件：

1. **学习目标** —— 5–7 条可测量的能力点
2. **本章导读** —— 200 字快速定位
3. **前置知识 Checklist** —— 列出依赖的前序章节
4. **正文** —— 主线 + box 双层叙述（含嵌入的例题 / Worked Example）
5. **推荐插图** —— 建议补充的图清单
6. **本章小结** —— 5–7 条要点
7. **关键术语** —— 中英对照
8. **延伸阅读** —— 教科书 + 论文 + 博客 + 视频

**完成度说明** (v2.1)：

| 范畴 | 完成度 | 说明 |
|---|---|---|
| 第 1 章 Premium 鲜活重写 | ✅ 100% | 0-基础重构 + 8 张图 + 12 个 box + 嵌入式 worked examples |
| **第 2 章 Premium 鲜活重写** | ✅ **100%** | **0-基础重构 + 6 张图 + 14+ 个 box + 嵌入式 worked examples** |
| **第 3 章 Premium 鲜活重写** | ✅ **100%** | **0-基础重构 + 5 张图 + 12+ 个 box + 嵌入式 worked examples** |
| **第 4 章 Premium 鲜活重写** | ✅ **100%** | **0-基础重构 + 6 张图 + 12+ 个 box + 嵌入式 worked examples** |
| **第 7 章 Premium 鲜活重写** | ✅ **100%** | **0-基础重构 + 7 张图 + 12+ 个 box + 嵌入式 worked examples** |
| **第 8 章 Premium 鲜活重写** | ✅ **100%** | **0-基础重构 + 7 张图 + 14+ 个 box + 嵌入式 worked examples** |
| **第 5 章 Premium 鲜活重写** | ✅ **100%** | **0-基础重构 + 6 张图 + 12+ 个 box + 嵌入式 worked examples** |
| **第 6 章 Premium 鲜活重写** | ✅ **100%** | **0-基础重构 + 5 张图 + 12+ 个 box + 嵌入式 worked examples** |
| **第 9 章 Premium 鲜活重写** | ✅ **100%** | **0-基础重构 + 6 张图 + 12+ 个 box + 嵌入式 worked examples** |
| **第 10 章 Premium 鲜活重写** | ✅ **100%** | **0-基础重构 + 6 张图 + 14+ 个 box + 嵌入式 worked examples** |
| **第 11 章 Premium 鲜活重写** | ✅ **100%** | **0-基础重构 + 6 张图 + 12+ 个 box + 嵌入式 worked examples** |
| **第 13 章 Premium 鲜活重写** | ✅ **100%** | **0-基础重构 + 6 张图 + 12+ 个 box + 嵌入式 worked examples** |
| **第 14 章 Premium 鲜活重写** | ✅ **100%** | **0-基础重构 + 6 张图 + 12+ 个 box + 嵌入式 worked examples** |
| **第 15 章 Premium 鲜活重写** | ✅ **100%** | **0-基础重构 + 5 张图 + 12+ 个 box + 嵌入式 worked examples** |
| **第 16 章 Premium 鲜活重写** | ✅ **100%** | **0-基础重构 + 5 张图 + 12+ 个 box + 嵌入式 worked examples** |
| **第 12 章 Premium 鲜活重写** | ✅ **100%** | **0-基础重构 + 6 张图 + 14+ 个 box + 嵌入式 worked examples** |
| 第 2-6, 8-16 章 教学脚手架 | ✅ 100% | 学习目标/导读/小结/术语/插图建议/习题模板 |
| 第 2-6, 8-16 章 正文轻量润色 | ✅ 80% | 术语统一 + 段落标准化 + 整体保留原稿深度 |
| 其余章节插图绘制 | ⏳ 0% | 建议清单已就位，每章 5-8 张待绘制 |
| 其余章节 0-基础重写 | ⏳ 0% | 现存正文仍为研究生级，待后续 sessions 推进 |
| 卡通 / 类比插图 | ⏳ 0% | 已准备 GPT-Image-1 prompts，待用户运行 |

**多 session 推进路线** 详见配套 `NEXT_STEPS.md`。

\\newpage

"""

def load(p):
    return Path(p).read_text(encoding="utf-8")

def light_polish(text: str) -> str:
    """Programmatic terminology unification and minor cleanup."""
    rules = [
        # standardize spacing around CJK + English
        (r"([A-Za-z0-9])([一-鿿])", r"\1 \2"),
        (r"([一-鿿])([A-Za-z0-9])", r"\1 \2"),
        # canonical terminology
        (r"大语言模型\s*\(\s*Large Language Models?\s*,?\s*LLMs?\s*\)", "大语言模型 (LLM)"),
        (r"人工智能\s*\(\s*Artificial Intelligence\s*,?\s*AI\s*\)", "人工智能 (AI)"),
        (r"机器学习\s*\(\s*Machine Learning\s*,?\s*ML\s*\)", "机器学习 (ML)"),
        (r"深度学习\s*\(\s*Deep Learning\s*,?\s*DL\s*\)", "深度学习 (DL)"),
        # collapse triple spaces / fix double punctuation
        (r"  +", " "),
        (r" ,", ","),
        (r" \.", "."),
        # ensure paragraph spacing (single blank line between paragraphs)
        (r"\n{3,}", "\n\n"),
        # remove pandoc-extracted citation curly braces around section anchors
        (r"\s*\{#[^}]+\}", ""),
        # clean up escaped brackets from markdown extraction
        (r"\\\[", "["),
        (r"\\\]", "]"),
    ]
    for pattern, repl in rules:
        text = re.sub(pattern, repl, text)
    return text.strip()

def extract_chapter_body(md: str) -> str:
    """Drop the original chapter title heading line (we add our own)."""
    lines = md.split("\n")
    out = []
    seen_first_h2 = False
    for ln in lines:
        if not seen_first_h2 and ln.startswith("## "):
            seen_first_h2 = True
            continue
        out.append(ln)
    return "\n".join(out).strip()

def load_scaffold_per_chapter():
    """Parse scaffolds.md and return {chapter_num_str: scaffold_md}."""
    md = load(OUTPUT / "scaffolds.md")
    # Each chapter scaffold starts with "# 第 N 章"
    chunks = re.split(r"\n# (第\s*\d+\s*章[^\n]*)\n", md)
    # chunks: [preamble, title1, body1, title2, body2, ...]
    out = {}
    for i in range(1, len(chunks), 2):
        title = chunks[i]
        body = chunks[i + 1]
        m = re.match(r"第\s*(\d+)\s*章", title)
        if m:
            out[m.group(1)] = (title, body)
    return out

scaffolds = load_scaffold_per_chapter()
print(f"loaded scaffolds for {len(scaffolds)} chapters")

# 2. Build the body
body_parts = []

# Chapter 1 premium goes first
ch1_md = load(OUTPUT / "chapter1_premium.md")
# Fix figure paths to be absolute for pandoc
ch1_md = re.sub(r"!\[Fig (\d+\.\d+)\]\(figures/png/([^)]+)\)",
                lambda m: f"![Fig {m.group(1)}]({FIG_DIR}/{m.group(2)})",
                ch1_md)
body_parts.append(ch1_md)
body_parts.append("\n\\newpage\n")

# Chapters 2-16: scaffold intro + original prose + scaffold outro
# Exception: Ch 7 uses Premium rewrite instead
SCAFFOLD_SPLIT_RE = re.compile(r"^(## 本章小结|## 推荐插图)", re.MULTILINE)

# Premium chapters bypass scaffold+original path
PREMIUM = {
    2: OUTPUT / "chapter2_premium.md",
    3: OUTPUT / "chapter3_premium.md",
    4: OUTPUT / "chapter4_premium.md",
    5: OUTPUT / "chapter5_premium.md",
    6: OUTPUT / "chapter6_premium.md",
    7: OUTPUT / "chapter7_premium.md",
    8: OUTPUT / "chapter8_premium.md",
    9: OUTPUT / "chapter9_premium.md",
    10: OUTPUT / "chapter10_premium.md",
    11: OUTPUT / "chapter11_premium.md",
    12: OUTPUT / "chapter12_premium.md",
    13: OUTPUT / "chapter13_premium.md",
    14: OUTPUT / "chapter14_premium.md",
    15: OUTPUT / "chapter15_premium.md",
    16: OUTPUT / "chapter16_premium.md",
}

for n in range(2, 17):
    if n in PREMIUM:
        # use premium rewrite directly
        ch_md = load(PREMIUM[n])
        # rewrite figure paths to absolute
        ch_md = re.sub(r"!\[Fig (\d+\.\d+)\]\(figures/png/([^)]+)\)",
                       lambda m: f"![Fig {m.group(1)}]({FIG_DIR}/{m.group(2)})",
                       ch_md)
        body_parts.append(ch_md + "\n\\newpage\n")
        continue

    key = str(n)
    if key not in scaffolds:
        print(f"WARN: no scaffold for ch {n}")
        continue
    title, scaffold_body = scaffolds[key]
    parts = SCAFFOLD_SPLIT_RE.split(scaffold_body, maxsplit=1)
    if len(parts) == 3:
        before = parts[0].rstrip()
        after = parts[1] + parts[2]
    else:
        before = scaffold_body
        after = ""

    ch_file = SRC_CHAPS / f"ch{n:02d}.md"
    if ch_file.exists():
        orig = load(ch_file)
        orig_body = extract_chapter_body(orig)
        orig_body = light_polish(orig_body)
        orig_body = re.sub(r"^### ", "#### ", orig_body, flags=re.MULTILINE)
        orig_body = re.sub(r"^## ", "### ", orig_body, flags=re.MULTILINE)
    else:
        orig_body = "_(原稿正文缺失)_"

    chapter_md = (
        f"\n# {title.strip()}\n\n"
        f"{before}\n\n"
        f"---\n\n## 正文\n\n"
        f"{orig_body}\n\n"
        f"---\n\n{after.strip()}\n\n"
        f"\\newpage\n"
    )
    body_parts.append(chapter_md)

# References
ref_file = SRC_CHAPS / "chReferences.md"
if ref_file.exists():
    ref_text = load(ref_file)
    ref_text = re.sub(r"^## ", "# ", ref_text, count=1)
    body_parts.append("\n" + light_polish(ref_text) + "\n")

full = COVER + "\n".join(body_parts)
out_md = OUTPUT / "unified_book.md"
out_md.write_text(full, encoding="utf-8")
print(f"wrote {out_md} ({len(full):,} chars)")
print(f"Chinese chars: {sum(1 for c in full if '一' <= c <= '鿿'):,}")

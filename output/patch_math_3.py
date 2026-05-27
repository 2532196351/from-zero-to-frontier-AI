"""Unwrap math that's too short (single Greek/Latin letter without operators).
Reason: WPS renders single-letter $...$ as inline embedded equation objects,
which look like images. Single letters should be plain Unicode text.

Keep wrapped:
- $x_t$, $\theta_t$ — has subscript
- $V^π$ — has superscript
- $x + y$ — has operator
- $\nabla L$ — has LaTeX command
- $X \in \mathbb{R}$ — has math operators

Unwrap:
- $ε$ → ε
- $π$ → π
- $H$ → H
- $D$ → D (but only when no subscript/op)
"""
import re
from pathlib import Path

# Pattern: $X$ where X is exactly 1 char and it's a letter/Greek (no _, ^, \, etc.)
# Match $<one_letter>$
PAT_SHORT_MATH = re.compile(
    r"\$([a-zA-Zα-ωΑ-Ω])\$"
)

def unwrap(text):
    """Unwrap single-letter math blocks."""
    def replace(m):
        return m.group(1)
    return PAT_SHORT_MATH.sub(replace, text)

# Also unwrap patterns like $X$ inside table cells if they're just single letters
# Already covered by PAT_SHORT_MATH

files = sorted(Path(".").glob("chapter*_premium.md"))
total = 0
for f in files:
    orig = f.read_text(encoding="utf-8")
    new = unwrap(orig)
    if new != orig:
        f.write_text(new, encoding="utf-8")
        delta = orig.count("$") - new.count("$")
        print(f"  {f.name}: -{delta//2} unwrapped (single-letter math removed)")
        total += delta // 2

print(f"\nTotal: {total} single-letter math blocks unwrapped")

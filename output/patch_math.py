"""Patch chapter MD files: wrap plain-text math notation in $...$ delimiters
so pandoc renders them as proper OMML math in docx.

Conservative — preserves code blocks, existing $...$ math, and word-style identifiers.
"""
import re
from pathlib import Path

# Greek letter set (lower + upper) that should be considered math variables
GREEK = set("αβγδεζηθικλμνξοπρστυφχψωΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ")

def mask_protected(text):
    """Replace code blocks / inline code / existing math with placeholders."""
    placeholders = []
    def stash(m):
        placeholders.append(m.group(0))
        return f"\x00MASK{len(placeholders)-1}\x00"
    text = re.sub(r"```.*?```", stash, text, flags=re.DOTALL)
    text = re.sub(r"`[^`\n]+`", stash, text)
    text = re.sub(r"\$\$.*?\$\$", stash, text, flags=re.DOTALL)
    text = re.sub(r"\$[^\$\n]+\$", stash, text)
    return text, placeholders

def restore(text, placeholders):
    def unstash(m):
        return placeholders[int(m.group(1))]
    return re.sub(r"\x00MASK(\d+)\x00", unstash, text)

# Patterns of math fragments to wrap
# Pattern 1: variable with subscript - e.g. x_t, h_t, s_{t+1}, V_{k+1}
PAT_SUB = re.compile(
    r"(?<![A-Za-z0-9_])"           # not preceded by alphanumeric (avoid id_var)
    r"([A-Za-zα-ωΑ-Ω])"             # single Latin or Greek letter
    r"(_(?:\{[a-zA-Z0-9+\-*' ,]+\}|[a-zA-Z0-9'+\-]))"  # subscript
    r"(?![A-Za-z0-9_])"             # not followed by alphanumeric (avoid id_var)
)

# Pattern 2: variable with superscript - e.g. V^π, Q^*, A^π
PAT_SUP = re.compile(
    r"(?<![A-Za-z0-9_])"
    r"([A-Za-zα-ωΑ-Ω])"
    r"(\^(?:\{[a-zA-Z0-9+\-*'π ,]+\}|[a-zA-Z0-9*+\-πθλ']))"
    r"(?![A-Za-z0-9_])"
)

# Pattern 3: variable with both sub + sup (e.g. V^π(s))
# Actually subsumed by sub/sup patterns

def wrap_math(text):
    """Apply math wrapping to a chunk of text (without protected regions)."""

    def wrap_sub(m):
        var, sub = m.group(1), m.group(2)
        return f"${var}{sub}$"

    def wrap_sup(m):
        var, sup = m.group(1), m.group(2)
        return f"${var}{sup}$"

    # First pass: handle ^ then _
    text = PAT_SUP.sub(wrap_sup, text)
    text = PAT_SUB.sub(wrap_sub, text)

    # Merge adjacent math blocks separated only by whitespace or ()(s, a)/ (s, a)
    # E.g. "$V^π$ (s, a)" → keep separated (don't risk parsing wrong)
    # Actually for "V^π(s)" we get "$V^π$(s)" — close enough, looks OK in docx
    # But sometimes V_{k+1}(s) is meant as variable with subscript applied to args:
    # "$V_{k+1}$(s)" — also fine

    return text

# Process all chapter files
files = sorted(Path(".").glob("chapter*_premium.md"))
total_wraps = 0
for f in files:
    orig = f.read_text(encoding="utf-8")
    masked, ph = mask_protected(orig)
    new = wrap_math(masked)
    new = restore(new, ph)
    # Count: how many new $...$ added?
    n_orig = orig.count("$")
    n_new = new.count("$")
    delta = (n_new - n_orig) // 2
    if delta > 0:
        f.write_text(new, encoding="utf-8")
        print(f"  {f.name}: +{delta} math wraps")
        total_wraps += delta

print(f"\nTotal: {total_wraps} math fragments wrapped across {len(files)} files")

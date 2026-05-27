"""Second-pass math wrapper:
1. Wrap multi-char subscripted identifiers (d_model, x_new, p_data) in $...$ with \text{}.
2. Wrap standalone Greek letters in $...$.
3. Merge adjacent inline math fragments.
"""
import re
from pathlib import Path

GREEK = set("αβγδεζηθικλμνξοπρστυφχψωΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ")

def mask_protected(text):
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

# Pattern: var_multichar where multichar > 1 alpha chars
# Match: a-zA-Z then _ then [a-zA-Z]{2+}, with word boundaries
PAT_LONG_SUB = re.compile(
    r"(?<![A-Za-z0-9_$])"
    r"([A-Za-z])_([a-zA-Z][a-zA-Z0-9]{1,})"
    r"(?![A-Za-z0-9_])"
)
def wrap_long_sub(m):
    var, sub = m.group(1), m.group(2)
    # use \text{...} for multi-char subscript
    return f"${var}_\\text{{{sub}}}$"

# Pattern: standalone Greek letter
# Match a Greek letter that is NOT preceded/followed by another letter or already-math
def is_greek(ch):
    return ch in GREEK

def wrap_greek(text):
    out = []
    i = 0
    while i < len(text):
        ch = text[i]
        if ch in GREEK:
            # Check context
            prev = text[i-1] if i > 0 else ""
            nxt = text[i+1] if i+1 < len(text) else ""
            # don't wrap if already inside math, or followed by _/^/letter (would be part of var)
            if prev in "$\\":  # part of escape or already-math
                out.append(ch); i += 1; continue
            if nxt in "_^":  # part of subscripted var (handled by other passes)
                out.append(ch); i += 1; continue
            # safe to wrap
            out.append(f"${ch}$")
            i += 1
        else:
            out.append(ch); i += 1
    return "".join(out)

# Merge adjacent $...$$...$ blocks into one
PAT_ADJACENT = re.compile(r"\$([^\$\n]+)\$\s*\$([^\$\n]+)\$")

def merge_adjacent(text):
    # Run twice for cascading
    for _ in range(3):
        new = PAT_ADJACENT.sub(lambda m: f"${m.group(1)} {m.group(2)}$", text)
        if new == text:
            break
        text = new
    return text

# Apply
files = sorted(Path(".").glob("chapter*_premium.md"))
total = 0
for f in files:
    orig = f.read_text(encoding="utf-8")
    masked, ph = mask_protected(orig)
    # Step 1: wrap multi-char subscripts
    masked = PAT_LONG_SUB.sub(wrap_long_sub, masked)
    # Step 2: wrap standalone Greek
    masked = wrap_greek(masked)
    # Step 3: merge adjacent
    masked = merge_adjacent(masked)
    new = restore(masked, ph)
    n_orig = orig.count("$")
    n_new = new.count("$")
    delta = (n_new - n_orig) // 2
    if delta > 0:
        f.write_text(new, encoding="utf-8")
        print(f"  {f.name}: +{delta} math wraps")
        total += delta

print(f"\nTotal: {total} additional wraps")

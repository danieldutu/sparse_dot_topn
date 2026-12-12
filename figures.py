"""Draw the four figures from metrics.json with Python and librsvg."""

import json
import subprocess
import sys
from html import escape
from pathlib import Path
from statistics import median

D = json.loads(Path(sys.argv[1]).read_text())
out = Path(sys.argv[2])
out.mkdir(exist_ok=True)
ink, muted, rule = "#112d46", "#415c73", "#cddbe4"
teal, sea = "#007366", "#d8f4ec"
red, rose = "#b14222", "#ffebe2"
blue, sky = "#2259a0", "#e2edff"
gray = "#eef3f6"


def box(x, y, w, h, fill, r=0):
    items.append(
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}"/>'
    )


def line(x, y, x2, y2, c=rule, w=1, dash=""):
    items.append(
        f'<path d="M{x} {y}L{x2} {y2}" stroke="{c}" stroke-width="{w}" stroke-dasharray="{dash or "none"}"/>'
    )


def t(x, y, s, size=18, c=ink, b=False, align="start", mono=False, spacing=0):
    font = "Menlo, monospace" if mono else "Helvetica Neue, Arial, sans-serif"
    items.append(
        f'<text x="{x}" y="{y}" fill="{c}" font-family="{font}" font-size="{size}" font-weight="{700 if b else 400}" letter-spacing="{spacing}" text-anchor="{align}">{escape(str(s))}</text>'
    )


def begin(n, tag, title, h):
    global items
    items = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="{h}" viewBox="0 0 1000 {h}">'
    ]
    box(0, 0, 1000, h, "#fbfcfe")
    box(0, 0, 7, h, teal)
    t(36, 35, f"FIG. 0{n}   /   " + tag, 15, teal, True, spacing=1.6)
    t(963, 35, "SPARSE MATRIX PRODUCTS", 14, muted, True, "end", spacing=1.5)
    t(36, 78, title, 31, ink, True)


def save(name):
    svg = "".join(items) + "</svg>"
    subprocess.run(
        ["rsvg-convert", "-z", "2", "-o", str(out / (name + ".png"))],
        input=svg.encode(),
        check=True,
    )
    if "--preview" in sys.argv:
        subprocess.run(
            ["rsvg-convert", "-z", "0.78", "-o", str(out / (name + "-small.png"))],
            input=svg.encode(),
            check=True,
        )




def pct(x):
    if abs(x) < 0.05:
        return "≈0%"
    return f"{x:.1f}%".replace("-", "−")


def dot(x, y, r, c):
    items.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}"/>')


def stats(key):
    pairs = D["wheel"]["cases"][key]["paired_ms"]
    gain = [100 * (1 - b[0] / a[0]) for a, b in pairs]
    return median(a[0] for a, b in pairs), median(b[0] for a, b in pairs), gain


begin(
    1, "ONE ROW   /   k = 2", "Sizing can stop before the winning column appears.", 327
)
for j, (name, values) in enumerate(
    [
        ("Column", [7, 7, 3, 5]),
        ("Distinct so far", [1, 1, 2, "skip"]),
        ("Contribution", ["+2", "+1", "+4", "+9"]),
    ]
):
    y = 105 + j * 55
    t(36, y + 29, name, 20, ink, True)
    for i, val in enumerate(values):
        x = 222 + i * 99
        bg, fg = (gray, ink)
        if j == 1:
            bg, fg = [(sea, teal), (sea, teal), (teal, "white"), ("#f0f3f6", muted)][i]
        elif j == 2:
            bg, fg = (blue, "white") if i == 3 else (sky, blue)
        box(x, y, 91, 42, bg, 5)
        t(x + 45, y + 28, val, 21, fg, True, "middle", True)
    t(
        664,
        y + 28,
        ["Visit order", "Reserve two slots", "Column 5 wins"][j],
        20,
        [muted, teal, blue][j],
        True,
    )
line(514, 152, 514, 209, teal, 2, "4 3")
line(35, 276, 958, 276)
t(
    36,
    307,
    "Column 7 appears twice and scores 3. Scoring visits all four entries and keeps column 5 (9) and column 3 (4).",
    17,
    muted,
)
save("example")

begin(2, "SYNTHETIC INPUTS   /   k = 100", "Longer lists leave more work to skip.", 440)
for x, name, c in [(36, "Base", blue), (146, "Patch", teal)]:
    box(x, 104, 19, 12, c, 2)
    t(x + 28, 117, name, 17, c, True)
t(958, 117, "Whole-call CPU time   /   median in ms", 17, muted, True, "end")
for x, name, align in [
    (36, "Entries per B row", "start"),
    (721, "Base", "end"),
    (836, "Patch", "end"),
    (960, "Saved¹", "end"),
]:
    t(x, 161, name, 17, muted, True, align)
for i in range(5):
    x = 222 + i * 100
    line(x, 176, x, 376)
    t(x, 161, i * 20, 15, muted, False, "middle", True)
for i, n in enumerate([2, 16, 128, 1024, 4096]):
    a, b, g = stats(f"degree{n}/100/None")
    y = 195 + i * 41
    t(37, y + 7, f"{n:,}", 19, ink, True, mono=True)
    for x, val, c, dy in [(721, a, blue, -12), (836, b, teal, 2)]:
        box(222, y + dy, 5 * val, 10, c, 1)
        t(x, y + 7, f"{val:.3f}", 18, c, True, "end", True)
    t(
        960,
        y + 7,
        pct(median(g)),
        18,
        teal if median(g) > 1 else muted,
        True,
        "end",
        True,
    )
line(36, 386, 958, 386)
t(
    36,
    417,
    "¹ Median of 12 paired savings. Each call multiplies 512 query rows with 12 entries each against 8,192 columns.",
    17,
    muted,
)
save("scaling")

begin(
    3, "PUBLIC TF-IDF INPUTS", "Savings depend on the input and the requested k.", 616
)
t(
    36,
    113,
    "CPU time saved per call    /    1,000 queries    /    one thread    /    no threshold",
    18,
    muted,
)
for x, name, align in [
    (36, "Input", "start"),
    (296, "k", "end"),
    (957, "Median", "end"),
]:
    t(x, 158, name, 17, muted, True, align)


def axis(v):
    return 405 + 11 * v


for v in [0, 10, 20, 30, 40]:
    x = axis(v)
    line(x, 174, x, 549, ink if not v else rule, 1.4 if not v else 1)
    t(x, 158, f"{v}%", 16, muted, False, "middle", True)
for i, (key, name) in enumerate(
    [
        ("crossref-word", "Crossref"),
        ("crossref-char", "Crossref"),
        ("wikidata-word", "Wikidata"),
        ("wikidata-char", "Wikidata"),
    ]
):
    y = 191 + 96 * i
    c = teal if i % 2 else blue
    t(36, y + 19, name, 20, ink, True)
    t(36, y + 45, "Character bigrams" if i % 2 else "Words", 17, c)
    for j, k in enumerate([10, 100, 1000]):
        h = y + j * 27
        _, _, g = stats(f"{key}/{k}/None")
        m = median(g)
        t(296, h + 6, f"{k:,}", 17, ink, False, "end", True)
        line(axis(min(g)), h, axis(max(g)), h, c, 2)
        for v in g:
            dot(axis(v), h, 2.4, c)
        dot(axis(m), h, 7, "white")
        dot(axis(m), h, 5.5, c)
        t(957, h + 6, pct(m), 18, red if m < 0 else c, True, "end", True)
    if i < 3:
        line(35, y + 75, 961, y + 75)
line(36, 558, 958, 558)
t(
    36,
    590,
    "Small dots show all 12 paired savings. Large dots mark medians. Values to the left of zero mean a slower call.",
    17,
    muted,
)
save("corpora")

begin(
    4, "WORD FEATURES   /   1,000 QUERIES", "How often does a row reach the cap?", 403
)
t(
    36,
    114,
    "Rows reaching k distinct columns, structural visits skipped and whole-call CPU savings",
    18,
    muted,
)
for x, name, align in [
    (36, "Input", "start"),
    (226, "k", "end"),
    (263, "Rows reaching k", "start"),
    (797, "Visits skipped", "end"),
    (950, "CPU saved", "end"),
]:
    t(x, 158, name, 17, muted, True, align)
line(35, 171, 959, 171)
for i, (label, name) in enumerate([("crossref", "Crossref"), ("wikidata", "Wikidata")]):
    for j, k in enumerate([10, 100, 1000]):
        h = 194 + i * 98 + j * 29
        key = f"{label}-word/{k}/None"
        visits = D["verified"][key]["visits"]
        n = visits["saturated"]
        skipped = 100 * (1 - visits["prefix"] / visits["full"])
        m = median(stats(key)[2])
        if j == 1:
            t(36, h + 6, name, 19, ink, True)
        t(226, h + 6, f"{k:,}", 17, ink, False, "end", True)
        box(263, h - 8, 292, 15, gray, 3)
        box(263, h - 8, 292 * n / 1000, 15, blue, 2)
        t(619, h + 6, n, 17, blue, True, "end", True)
        t(797, h + 6, pct(skipped), 18, ink, False, "end", True)
        t(950, h + 6, pct(m), 18, teal if m > 0 else red, True, "end", True)
    if i == 0:
        line(35, 272, 959, 272)
line(35, 370, 959, 370)
t(
    36,
    393,
    "Visit counts come from replaying the sizing loop. The CPU measurements include all scoring and selection.",
    17,
    muted,
)
save("visits")

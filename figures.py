"""Draw the four figures from metrics.json with Python and librsvg."""

import json
import math
import subprocess
import sys
from html import escape
from pathlib import Path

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


def matrix(x, y, a):
    h, w = len(a) * 41, len(a[0]) * 47
    for i, row in enumerate(a):
        for j, z in enumerate(row):
            col = rose if z == "−1" else (gray if z == 0 else sky)
            if x > 450:
                col = [rose, sea][i]
            box(x + j * 47 + 1, y + i * 41 + 1, 44, 38, col, 4)
            c = (
                [red, teal][i]
                if x > 450
                else (red if z == "−1" else (ink if z else muted))
            )
            t(x + 23 + j * 47, y + 28 + i * 41, z, 23, c, True, "middle", True)
    for x0, d in [(x - 5, 6), (x + w + 4, -6)]:
        line(x0, y - 3, x0, y + h + 2, ink, 2)
        for y0 in (y - 3, y + h + 2):
            line(x0, y0, x0 + d, y0, ink, 2)


begin(1, "COUNTEREXAMPLE", "Both sums cancel. Row 1 starts at offset zero.", 320)
matrix(48, 148, [[1, "−1", 0], [0, 0, 1]])
t(226, 198, "×", 35, muted, False, "middle")
matrix(264, 128, [[1, 2], [1, 2], [3, 4]])
t(399, 198, "=", 35, muted, False, "middle")
matrix(455, 148, [[0, 0], [3, 4]])
line(593, 111, 593, 261)
for y, c, label, v in [
    (134, red, "Structural offsets", "[0, 2, 4]"),
    (210, teal, "Correct CSR offsets", "[0, 0, 2]"),
]:
    t(633, y, label, 19, c, True)
    t(633, y + 33, "indptr = " + v, 24, ink, False, "start", True)
t(
    36,
    296,
    "The first row subtracts identical rows of B. Only the second row contributes stored entries.",
    18,
    muted,
)
save("example")

begin(2, "OPENMP LAYOUT", "Pack surviving entries after all workers finish.", 355)
for i in range(9):
    t(271 + i * 60, 119, i, 16, muted, False, "middle", True)
t(38, 119, "Buffer slot", 16, muted, True)
t(38, 160, "After writes", 21, ink, True)
t(38, 185, "Reserved slots", 17, muted)
t(38, 255, "After packing", 21, ink, True)
t(38, 280, "Visible entries", 17, muted)
for i in range(7):
    x = 271 + (i + (1 if i < 3 else 2)) * 60
    end = 271 + i * 60
    c = teal if i < 3 else blue
    line(x, 188, end, 232, c, 1.8)
    items.append(f'<path d="M{end} 232l7 -10l5 7z" fill="{c}"/>')
for y, vals in [(135, "-111-2222"), (235, "1112222..")]:
    for j, key in enumerate(vals):
        bg, c, label = {
            "-": (rose, red, "gap"),
            ".": (gray, muted, "·"),
            "1": (sea, teal, "R1"),
            "2": (sky, blue, "R2"),
        }[key]
        box(243 + 60 * j, y, 56, 49, bg, 4)
        t(271 + 60 * j, y + 31, label, 19, c, True, "middle", True)
    t(803, y + 30, "[0,1,5,9]" if y == 135 else "[0,0,3,7]", 19, ink, True, mono=True)
t(804, 119, "indptr", 16, muted, True, mono=True)
t(
    38,
    327,
    "Row 0 vanishes. Row 1 loses one entry. Row 2 moves two slots left and overlaps its old range.",
    18,
    muted,
)
save("packing")

begin(3, "EXHAUSTIVE CHECK", "Every row pointer matches the dense reference.", 400)
data = D["base_counts"]
fixed = D["exact"]["sp_matmul"]
for x, label in [
    (36, "Cancelled cells"),
    (249, "Products"),
    (385, "Products with wrong offsets on base"),
    (942, "After fix"),
]:
    t(x, 127, label, 17, muted, True, "end" if x == 942 else "start")
line(36, 141, 962, 141)
for i, k in enumerate(["0", "1", "2", "4"]):
    old, good = data[k]
    new, total = fixed[k]
    assert new == 0 and old + good == total
    y = 172 + 41 * i
    t(45, y, k, 20, ink, True, mono=True)
    t(327, y, f"{total:,}", 19, ink, False, "end", True)
    box(386, y - 15, 357, 16, gray, 3)
    box(386, y - 15, 357 * old / 1440, 16, red, 3)
    t(817, y, f"{old:,}", 19, red if old else muted, True, "end", True)
    t(942, y, f"{new:,}", 19, teal, True, "end", True)
line(36, 310, 962, 310)
assert sum(data["3"]) == sum(fixed["3"]) == 0
total = sum(sum(pair) for pair in data.values())
before = sum(pair[0] for pair in data.values())
after = sum(pair[0] for pair in fixed.values())
assert (total, before, after) == (6561, 1984, 0)
for x, v, c in [
    (45, "Total", ink),
    (327, f"{total:,}", ink),
    (817, f"{before:,}", red),
    (942, f"{after:,}", teal),
]:
    t(x, 341, v, 22, c, True, "start" if x == 45 else "end", True)
t(
    36,
    380,
    "All pairs of 2 × 2 matrices with entries in {−1, 0, 1}. No pair cancels exactly three cells.",
    18,
    muted,
)
save("exhaustive")

begin(4, "TIMING CONTROLS", "How much does the elapsed time change?", 516)
series = [
    ("trial1", teal, "Patch / base   ·   run 1"),
    ("trial2", blue, "Patch / base   ·   run 2"),
    ("aa", muted, "Base / base   ·   control"),
]
for x, (_, c, label) in zip([39, 337, 642], series):
    line(x, 116, x + 34, 116, c, 3)
    items.append(f'<circle cx="{x + 17}" cy="116" r="6" fill="{c}"/>')
    t(x + 47, 122, label, 18, c, True)
rows = ["short1", "short4", "medium1", "medium4", "long1", "long4"]


def ratio(v):
    return math.log2(v)


span = max(
    0.5,
    max(
        abs(ratio(q))
        for name, _, _ in series
        for key in rows
        for q in D[name][key]["quartiles"]
    ),
)
span = math.ceil(2 * span) / 2


def pos(v):
    return 598 + ratio(v) * 342 / span


for i in [-2, -1, 0, 1, 2]:
    x = 598 + i * 171
    line(x, 151, x, 431, ink if i == 0 else rule, 1.3, "4 4" if i == 0 else "")
    t(x, 458, f"{2 ** (i * span / 2):.2f}×", 16, ink, i == 0, "middle", True)
for i, key in enumerate(rows):
    y = 175 + 46 * i
    t(39, y + 6, key[:-1].capitalize(), 18, ink, True)
    t(135, y + 6, "1 thread" if key[-1] == "1" else "4 threads", 17, muted)
    for j, (name, c, _) in enumerate(series):
        rec = D[name][key]
        lo, hi = map(pos, rec["quartiles"])
        mid = pos(rec["median_ratio"])
        z = y + (j - 1) * 11
        line(lo, z, hi, z, c, 3)
        items.append(
            f'<circle cx="{mid}" cy="{z}" r="5" stroke="white" fill="{c}" stroke-width="1"/>'
        )
    if i in (1, 3):
        line(38, y + 23, 954, y + 23)
t(
    38,
    496,
    "Median and middle 50% of 20 paired wall-time ratios per series. Log scale. Values above 1× take longer.",
    17,
    muted,
)
save("controls")

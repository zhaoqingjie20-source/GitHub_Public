"""Supplementary Fig. 1. Separate the ten-year change on retained forest
from the pooled whole-grid GEDI contrast. Run with Python from any directory.
Reads the three supplied aggregate tables and only writes the two figure files.
"""

from pathlib import Path
import pandas as pd
import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import fontManager
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

BASE = Path(__file__).resolve().parents[1]
DATA, DEST = BASE / "source/supplementary", BASE / "Figures"
DEST.mkdir(exist_ok=True)
WIDTH, HEIGHT = 183.0, 128.0
INK, SUB, GRID = "#172F3B", "#405868", "#DCE4E6"
BLUE, TEAL = "#385D95", "#08786D"
font = next(
    name
    for name in ["Arial", "Liberation Sans", "DejaVu Sans"]
    if name in {f.name for f in fontManager.ttflist}
)
mpl.rcParams.update(
    {
        "font.family": font,
        "font.size": 7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.linewidth": 0.6,
        "axes.edgecolor": SUB,
        "axes.labelcolor": INK,
        "axes.labelsize": 7,
        "xtick.labelsize": 6.7,
        "xtick.color": SUB,
        "xtick.major.size": 2.4,
        "xtick.major.pad": 2.7,
        "xtick.major.width": 0.55,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.spines.left": False,
        "axes.axisbelow": True,
        "text.color": INK,
        "savefig.facecolor": "white",
    }
)

A = (
    pd.read_csv(DATA / "Carbon_on_restricted_pairs.csv")
    .query("metric == 'change'")
    .set_index("support")
)
B = (
    pd.read_csv(DATA / "L4B_cross_section.csv")
    .query("metric == 'difference'")
    .set_index("sample")
)
SW = (
    pd.read_csv(DATA / "L4B_weight_sensitivity.csv")
    .query("method == 'all_15' and metric == 'gedi'")
    .set_index("method")
)
assert len(A) == 5 and len(B) == 3 and len(SW) == 1
assert A.offset.eq(0).all() and B.offset.eq(0).all()
assert (
    A.loc["L4B coverage", "n_pairs"]
    == B.loc["primary", "n_pairs"]
    == SW.loc["all_15", "n_pairs"]
)
assert B.loc["primary", "n_pa"] == SW.loc["all_15", "n_pa"]
cols = ["n_pa", "n_pairs", "estimate", "low", "high"]
B = pd.concat([B[cols], SW.rename(columns={"lo": "low", "hi": "high"})[cols]])
AT = {
    "all": "All matched pairs",
    "gpp": "Pairs with GPP",
    "gedi": "Pairs with FHD",
    "L4B coverage": "Pairs with GEDI L4B",
    "joint": "Common sample",
}
BT = {
    "primary": "Standard GEDI filters",
    "QF2": "Quality flag 2 only",
    "cover90": "Coverage ≥90%",
    "all_15": "15-covariate calibration",
}

fig = plt.figure(figsize=(WIDTH / 25.4, HEIGHT / 25.4), dpi=600, facecolor="white")


def text(x, y, label, size=7.0, bold=False, c=INK, align="left"):
    fig.text(
        x / WIDTH,
        1.0 - y / HEIGHT,
        label,
        ha=align,
        va="center",
        size=size,
        color=c,
        weight="bold" if bold else "normal",
    )


def rule(y):
    fig.add_artist(
        Line2D(
            [2 / WIDTH, 181 / WIDTH],
            [1 - y / HEIGHT] * 2,
            lw=0.53,
            color=GRID,
            transform=fig.transFigure,
        )
    )


def decimal(x):
    return f"{x:.2f}".replace("-", "−")


def panel(
    top, letter, title, source, tab, labels, color, tint, limits, ticks, axis, header
):
    text(1.7, top, letter, 8.5, True)
    text(7.4, top, title, 7.65, True)
    text(181, top, source, 7.2, True, color, "right")
    y0, dy = top + 11, 7.95
    n = len(labels)
    for x, word, ha in [
        (2.3, "Sample", "left"),
        (48, "Areas", "right"),
        (66, "Pairs", "right"),
        (162, "Estimate [95% interval]", "center"),
    ]:
        text(x, top + 7.1, word, 6.65, True, SUB, ha)
    text(104.8, top + 7.1, header, 6.8, True, color, "center")
    rule(y0)
    ax = fig.add_axes(
        [71 / WIDTH, 1.0 - (y0 + n * dy) / HEIGHT, 67.6 / WIDTH, n * dy / HEIGHT],
        facecolor="none",
    )
    ax.set_xlim(limits)
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_yticks([])
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{v:g}".replace("-", "−") for v in ticks])
    ax.set_xlabel(axis, labelpad=4.0)
    for t in ticks:
        ax.axvline(
            t,
            lw=0.8 if t == 0 else 0.42,
            color=SUB if t == 0 else GRID,
            ls=(0, (3, 2.3)) if t == 0 else "-",
            zorder=1,
        )
    for i, (key, label) in enumerate(labels.items()):
        row = tab.loc[key]
        x, lo, hi = row.estimate, row.low, row.high
        assert limits[0] < lo < x < hi < limits[1]
        if i == 0 or i % 2 == 0:
            fig.add_artist(
                Rectangle(
                    (2 / WIDTH, 1 - (y0 + (i + 1) * dy) / HEIGHT),
                    179 / WIDTH,
                    dy / HEIGHT,
                    facecolor=tint if i == 0 else "#F5F8F9",
                    lw=0,
                    transform=fig.transFigure,
                    zorder=-1,
                )
            )
        y = y0 + (i + 0.5) * dy
        text(2.3, y, label, 7.0, i == 0)
        text(48, y, f"{int(row.n_pa):,}", 7.0, False, SUB, "right")
        text(66, y, f"{int(row.n_pairs):,}", 7.0, False, SUB, "right")
        text(
            162,
            y,
            f"{decimal(x)}  [{decimal(lo)}, {decimal(hi)}]",
            6.95,
            i == 0,
            color if i == 0 else INK,
            "center",
        )
        ax.hlines(i, lo, hi, lw=1.15, color=color, zorder=2)
        ax.plot(
            x,
            i,
            marker="o" if letter == "a" else "D",
            ms=4.8 if letter == "a" else 4.3,
            mfc=color if i == 0 else "white",
            mec=color,
            mew=1,
            zorder=3,
        )
    rule(y0 + n * dy)


panel(
    3.8,
    "a",
    "Change in the carbon-density gap from 2015 to 2024",
    "CCI Biomass v7.0",
    A,
    AT,
    BLUE,
    "#EAF1F9",
    (-3.2, 0.20),
    [-3, -2.5, -2, -1.5, -1, -0.5, 0],
    "Change in gap (Mg C per ha of retained forest)",
    "2015–2024 change",
)
panel(
    72.4,
    "b",
    "Carbon-density gap across observations pooled over 2019–2023",
    "GEDI L4B v2.1",
    B,
    BT,
    TEAL,
    "#E3F3EF",
    (-0.45, 7.45),
    list(range(8)),
    "Protected minus control (Mg C per valid grid ha)",
    "Pooled gap",
)
pdf = DEST / "Supp_Fig_1.pdf"
fig.savefig(
    pdf,
    format="pdf",
    dpi=600,
    metadata={
        "Title": "Carbon-density changes and pooled GEDI estimates",
        "CreationDate": None, "Creator": None, "Producer": None,
    },
)
fig.savefig(DEST / "Supp_Fig_1.svg", format="svg", metadata={"Date": None, "Creator": None})
plt.close(fig)
import pymupdf as fitz

with fitz.open(pdf) as doc:
    p = doc[0]
    assert all(
        (p.rect + (-0.1, -0.1, 0.1, 0.1)).contains(fitz.Rect(word[:4]))
        for word in p.get_text("words")
    )
    p.get_pixmap(dpi=600, alpha=False).save(DEST / "Supp_Fig_1.png")
print(
    f"{WIDTH:g} × {HEIGHT:g} mm. {len(A)} change rows, {len(B)} pooled contrast rows."
)

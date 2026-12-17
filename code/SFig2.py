"""Render Supplementary Fig. 2 from counts of matched areas and pairs."""

from pathlib import Path
import pandas as pd
import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import Rectangle, Polygon


def render(src, out):
    out.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(src).set_index(["sample", "min_pairs"])
    mpl.rcParams.update(
        {
            "font.family": "Arial"
            if any(f.name == "Arial" for f in fm.fontManager.ttflist)
            else "Liberation Sans" if any(f.name == "Liberation Sans" for f in fm.fontManager.ttflist) else "DejaVu Sans",
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "font.size": 8.2,
        }
    )
    W, H = 183, 116
    text, muted, green, blue, orange = (
        "#172F3B",
        "#415968",
        "#08786D",
        "#385D95",
        "#A64E1A",
    )
    f = plt.figure(figsize=(W / 25.4, H / 25.4))
    a = f.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(H, 0))
    a.axis("off")

    def link(x, y, u, v, arrow=False):
        a.plot([x, u], [y, v], color=muted, lw=0.85, solid_capstyle="butt", zorder=1)
        if arrow:
            pts = (
                [(u, v), (u - 1, v - 2.25), (u + 1, v - 2.25)]
                if v != y
                else [(u, v), (u - 2.25, v - 1), (u - 2.25, v + 1)]
            )
            a.add_patch(
                Polygon(pts, closed=True, facecolor=muted, edgecolor="none", zorder=2)
            )

    def node(x, y, w, title, desc, sample, n, col, bg):
        row = data.loc[(sample, n)]
        a.add_patch(
            Rectangle((x - w / 2, y - 13), w, 26, lw=0.75, edgecolor=col, facecolor=bg)
        )
        common = dict(ha="center", va="center")
        a.text(x, y - 7.2, title, weight="bold", color=col, fontsize=9.15, **common)
        a.text(x, y, desc, color=muted, fontsize=8.15, **common)
        a.text(
            x,
            y + 7.15,
            f"{int(row.n_pa):,} areas, {int(row.n_pairs):,} pairs",
            color=text,
            weight="bold",
            fontsize=8.65,
            **common,
        )

    node(
        91.5,
        14,
        97,
        "Forest loss and aboveground carbon",
        "All matched 1-km cells",
        "carbon",
        1,
        green,
        "#E5F3EF",
    )
    link(91.5, 27, 91.5, 35.5)
    link(29.5, 35.5, 153.5, 35.5)
    for x in [29.5, 91.5, 153.5]:
        link(x, 35.5, x, 44, True)
    node(
        29.5,
        57,
        56.6,
        "Productivity (GPP)",
        "≥5 pairs with ≥20 shared years",
        "gpp",
        5,
        blue,
        "#F1F6FB",
    )
    node(
        91.5,
        57,
        56.6,
        "Canopy structure (FHD)",
        "≥5 pairs with ≥50% coverage",
        "gedi",
        5,
        blue,
        "#F1F6FB",
    )
    node(
        153.5,
        57,
        56.6,
        "Split-sample test",
        "≥40 carbon pairs per area",
        "carbon",
        40,
        orange,
        "#FEF5ED",
    )
    link(29.5, 70, 29.5, 79.5)
    link(91.5, 70, 91.5, 79.5)
    link(29.5, 79.5, 91.5, 79.5)
    link(60.5, 79.5, 60.5, 89, True)
    node(
        60.5,
        102,
        94,
        "Common sample for all six outcomes",
        "≥5 pairs meeting both GPP and FHD criteria",
        "joint",
        5,
        green,
        "#E5F3EF",
    )
    link(107.5, 102, 125.2, 102, True)
    node(
        153.5,
        102,
        56.6,
        "Split-sample test",
        "≥40 common pairs per area",
        "joint",
        40,
        orange,
        "#FEF5ED",
    )
    f.savefig(
        out / "Supp_Fig_2.pdf",
        metadata={
            "Title": "Supplementary Figure 2",
            "Creator": None, "Producer": None, "CreationDate": None,
        },
    )
    f.savefig(out / "Supp_Fig_2.png", dpi=600, metadata={"Software": None})
    f.savefig(out / "Supp_Fig_2.svg", format="svg", metadata={"Date": None, "Creator": None})
    plt.close(f)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    render(root / "source/supplementary/SFig2.csv", root / "Figures")

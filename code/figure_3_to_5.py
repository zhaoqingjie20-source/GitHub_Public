"""Draw Figures 3–5 from the published area contrasts and aggregate results.

Run python figure_3_to_5.py --data source/main --out Figures
The script requires Python 3.10+, numpy, pandas, matplotlib and PyMuPDF.
Arial is preferred. Liberation Sans and DejaVu Sans are fallbacks.
"""

from argparse import ArgumentParser
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import fontManager
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import NullLocator
import numpy as np
import pandas as pd
import pymupdf


W = 183  # layout reference in mm
WIDTH_MM = 178
INK, SUB, ZERO, GRID = "#172F3B", "#405868", "#718795", "#DCE4E6"
TEAL, DEEP, BLUE, OCHRE = "#08786D", "#095D58", "#385D95", "#B65A20"
LABELS = {
    "amount": "Carbon amount",
    "density": "Carbon density",
    "change": "Density change",
    "gpp": "Mean annual GPP",
    "cv": "Relative GPP variability",
    "fhd": "Foliage height diversity",
}
GROUP = dict(zip(LABELS, ["carbon"] * 3 + ["gpp"] * 2 + ["gedi"]))
SIZE = {"carbon": 1768, "gpp": 938, "gedi": 1029}
FONT = next(
    x
    for x in ["Arial", "Liberation Sans", "DejaVu Sans"]
    if x in {f.name for f in fontManager.ttflist}
)
# DejaVu Sans has wider glyphs than Arial at the same nominal size.
FONT_SCALE = 0.92 if FONT == "DejaVu Sans" else 1
mpl.rcParams.update(
    {
        "font.family": FONT,
        "font.size": 6.8,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "pdf.compression": 7,
        "svg.hashsalt": "forest-attributes",
        "text.color": INK,
        "mathtext.fontset": "custom",
        "mathtext.rm": FONT,
        "mathtext.it": FONT + ":italic",
        "mathtext.bf": FONT + ":bold",
        "mathtext.cal": FONT,
        "mathtext.sf": FONT,
        "mathtext.tt": FONT,
        "axes.labelsize": 6.8 * FONT_SCALE,
        "axes.labelpad": 3,
        "axes.linewidth": 0.56,
        "axes.edgecolor": SUB,
        "axes.labelcolor": INK,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.axisbelow": True,
        "lines.solid_capstyle": "round",
        "xtick.color": SUB,
        "ytick.color": SUB,
        "xtick.labelsize": 6.4,
        "ytick.labelsize": 6.4,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "xtick.major.width": 0.52,
        "ytick.major.width": 0.52,
        "xtick.major.pad": 2.2,
        "ytick.major.pad": 2.2,
        "legend.frameon": False,
        "savefig.facecolor": "white",
    }
)


def inputs(folder):
    def read(stem):
        return pd.read_csv(folder / (stem + ".csv"))

    sites = {c: read("sites_" + c) for c in SIZE} if (folder / "sites_carbon.csv").is_file() else {}
    assoc = read("Fig3_Fig4_correlations")
    pred = read("Fig4_predictions")
    ranks = read("Fig5a_coverage").set_index("target")
    splits = read("Fig5b_directions")
    summary = read("Fig5b_summary")
    assert (assoc.x == "loss").all() and not assoc.adjusted.any()
    assert all((table.offset == 0).all() for table in (assoc, pred, ranks, summary))
    main = assoc[assoc.cohort != "joint"].set_index("target")
    shared = assoc[assoc.cohort == "joint"].set_index("target")
    rf, ridge = [pred[pred.model == key].set_index("target") for key in ("rf", "ridge")]
    assert (shared.n_pa == 621).all() and (shared.n_pairs == 28633).all()
    assert (pred.km == 200).all() and (pred.predictions == pred.n_pa * 20).all()
    np.testing.assert_allclose(
        pred.both, 100 * (1 - (1 - pred.added / 100) * (1 - pred.env / 100)), atol=1e-7
    )
    for df in (main, shared, rf, ridge, ranks):
        assert df.index.is_unique and set(df.index) == set(LABELS)
    for target, cohort in GROUP.items():
        if not sites:
            assert ranks.at[target, "n_pa"] == SIZE[cohort]
            continue
        points = sites[cohort]
        assert (
            len(points) == SIZE[cohort]
            and np.isfinite(points[["loss", target]]).all().all()
        )
        for table in (main, rf, ridge, ranks):
            assert table.loc[target, "cohort"] == cohort and table.loc[
                target, "n_pa"
            ] == len(points)
        rho = points.loss.rank().corr(points[target].rank())
        np.testing.assert_allclose(rho, main.at[target, "rho"], atol=1e-8)
        row = ranks.loc[target]
        k = (len(points) + 4) // 5
        assert row.loss_cut_ties == row.target_cut_ties == 1 and k == row.quota
        top_loss = points.loss.nlargest(k).index
        top_target = points[target].sort_values(ascending=(target == "cv")).index[:k]
        hits = len(top_target.intersection(top_loss))
        assert hits == row.hits and k - hits == row.miss
        np.testing.assert_allclose(
            [100 * hits / k, 100 * k / len(points)], [row.coverage, row.expected_pct]
        )
    assert len(summary) == 1 and len(splits) == 40
    s = summary.iloc[0]
    assert s.n_pa == 551 and s.quota == 111
    assert not splits.duplicated(["rep", "select_half"]).any()
    assert splits.groupby("select_half").size().to_dict() == {"A": 20, "B": 20}
    np.testing.assert_allclose(splits.by_density - splits.by_loss, splits.difference)
    np.testing.assert_allclose(
        [splits.by_loss.mean(), splits.by_density.mean(), splits.difference.mean()],
        [s.loss_mean, s.density_mean, s.difference],
    )
    return sites, main, shared, rf, ridge, ranks, splits, s


def fmt(value, digits=2, signed=False):
    return format(value, ("+" if signed else "") + f".{digits}f").replace("-", "−")


def bounds(lo, hi, digits=2):
    return f"[{fmt(lo, digits)}, {fmt(hi, digits)}]"


def reference(a, vertical=True):
    (a.axvline if vertical else a.axhline)(
        0, color=ZERO, ls=(0, (3, 2.4)), lw=0.75, zorder=1
    )


def interval(a, mid, lo, hi, y, color, diamond=False, size=4.1):
    assert a.get_xlim()[0] < lo <= mid <= hi < a.get_xlim()[1]
    a.hlines(y, lo, hi, colors=color, lw=1, zorder=2)
    a.plot(
        mid,
        y,
        marker="D" if diamond else "o",
        mec=color,
        mew=0.9,
        mfc="white" if diamond else color,
        ms=size,
        lw=0,
        zorder=3,
    )


class Plate:
    """Page coordinates are in mm, measured from the top left."""

    def __init__(self, height):
        self.h = height
        self.fig = plt.figure(
            figsize=(WIDTH_MM / 25.4, height * WIDTH_MM / W / 25.4), dpi=300
        )

    def ax(self, x, y, w, h):
        return self.fig.add_axes((x / W, 1 - (y + h) / self.h, w / W, h / self.h))

    def text(self, x, y, label, color=INK, size=6.8, bold=False, align="left", **kw):
        self.fig.text(
            x / W,
            1 - y / self.h,
            label,
            ha=align,
            va="center",
            fontsize=size * FONT_SCALE,
            weight="bold" if bold else "normal",
            color=color,
            **kw,
        )

    def title(self, x, y, letter, label):
        self.text(x, y, letter, size=8.3, bold=True)
        self.text(x + 5, y, label, size=7.15, bold=True)

    def line(self, x, y, xx, yy, color=GRID, width=0.6, **kw):
        self.fig.add_artist(
            Line2D(
                [x / W, xx / W],
                [1 - y / self.h, 1 - yy / self.h],
                lw=width,
                c=color,
                transform=self.fig.transFigure,
                **kw,
            )
        )

    def box(self, x, y, w, h, color):
        self.fig.add_artist(
            Rectangle(
                (x / W, 1 - (y + h) / self.h),
                w / W,
                h / self.h,
                fc=color,
                ec="none",
                transform=self.fig.transFigure,
                zorder=-1,
            )
        )

    def key(self, x, y, label, color, diamond=False, line=True):
        if line:
            self.line(x - 2, y, x + 2, y, color, 0.9)
        self.line(
            x,
            y,
            x,
            y,
            color,
            0.01,
            marker="D" if diamond else "o",
            markersize=4,
            markerfacecolor="white" if diamond else color,
            markeredgecolor=color,
            markeredgewidth=0.9,
        )
        self.text(x + 3.3, y, label, size=6.65)

    def forest(self, x, y, w, h, keys, limits, ticks, xlabel="", bands=False):
        a = self.ax(x, y, w, h)
        a.set(xlim=limits, xticks=ticks, ylim=(len(keys) - 0.5, -0.5), xlabel=xlabel)
        a.set_yticks(range(len(keys)), [LABELS[k] for k in keys], size=6.7)
        a.spines.left.set_visible(False)
        a.tick_params(left=False, axis="y", pad=5)
        if bands:
            for i in range(0, len(keys), 2):
                a.axhspan(i - 0.5, i + 0.5, fc="#F3F7F7", lw=0, zorder=-3)
        a.grid(True, axis="x", c=GRID, lw=0.45)
        if limits[0] < 0:
            reference(a)
        return a

    def save(self, n, folder):
        stem = folder / f"Fig_{n}"
        self.fig.savefig(stem.with_suffix(".svg"), dpi=600, metadata={"Date": None, "Creator": None})
        self.fig.savefig(
            stem.with_suffix(".pdf"),
            dpi=600,
            metadata={
                "Title": f"Figure {n}",
                "Creator": None,
                "Producer": None,
                "CreationDate": None,
            },
        )
        plt.close(self.fig)
        with pymupdf.open(stem.with_suffix(".pdf")) as doc:
            p = doc[0]
            assert len(doc) == 1 and p.get_text().strip()
            p.get_pixmap(dpi=600, alpha=False).save(stem.with_suffix(".png"))
        print(f"Figure {n}: {WIDTH_MM} x {self.h * WIDTH_MM / W:.2f} mm, {FONT}")


def figure3(folder, sites, main, shared):
    page = Plate(169)
    carbon_unit = " (Mg C ha$^{-1}$)"
    panels = [
        (
            "Carbon amount in 2024",
            "Amount difference" + carbon_unit,
            (-85, 73),
            [-80, -40, 0, 40],
        ),
        (
            "Carbon density in 2024",
            "Density difference" + carbon_unit,
            (-85, 73),
            [-80, -40, 0, 40],
        ),
        (
            "Density change, 2015–2024",
            "Difference in change" + carbon_unit,
            (-59, 26),
            [-50, -30, -10, 0, 10, 20],
        ),
        (
            "Mean annual GPP",
            "GPP difference (g C m$^{-2}$ yr$^{-1}$)",
            (-420, 985),
            [-400, 0, 400, 800],
        ),
        (
            "Relative GPP variability",
            "Variability difference\n(percentage points)",
            (-2.4, 4.1),
            [-2, -1, 0, 1, 2, 3, 4],
        ),
        (
            "Foliage height diversity",
            "FHD difference",
            (-0.52, 0.78),
            [-0.4, -0.2, 0, 0.2, 0.4, 0.6],
        ),
    ]
    for i, (target, (title, ylabel, lim, ticks)) in enumerate(zip(LABELS, panels)):
        x = (i % 3) * 61
        y = (i // 3) * 45
        group = sites[GROUP[target]]
        page.title(x + 1, y + 2.7, "abcdef"[i], title)
        page.text(x + 59, y + 2.7, f"n = {len(group):,}", SUB, 6.45, align="right")
        a = page.ax(x + 15.0, y + 7.6, 44, 30.4)
        a.set_xscale("asinh", linear_width=0.75)
        xt = [-40, -10, -3, -1, 0, 1, 3, 10, 30]
        a.set_xticks(xt, [fmt(v, 0) for v in xt])
        a.xaxis.set_minor_locator(NullLocator())
        a.set(xlim=(-52, 36), ylim=lim, yticks=ticks, ylabel=ylabel)
        assert (
            group.loss.between(*a.get_xlim()).all()
            and group[target].between(*lim).all()
        )
        reference(a)
        reference(a, False)
        a.scatter(
            group.loss,
            group[target],
            s=3.85,
            lw=0,
            c=TEAL,
            alpha=0.29 if i < 3 else 0.36,
            zorder=2,
        )
    page.text(
        W / 2,
        91.5,
        "Forest loss in controls minus loss in protected areas (percentage points)",
        size=6.95,
        align="center",
    )
    page.title(1, 99.5, "g", "Association with lower forest loss")
    page.key(76, 99.5, "Target-specific sample", TEAL)
    page.key(125, 99.5, "Common sample (621 areas)", BLUE, True)
    a = page.forest(
        35.5,
        110,
        68,
        47.5,
        LABELS,
        (-0.22, 0.42),
        np.arange(-2, 5) / 10,
        "Spearman rank correlation",
        True,
    )
    for j, (data, label, color) in enumerate(
        [(main, "Target-specific", TEAL), (shared, "Common", BLUE)]
    ):
        x = 123 + j * 39
        page.text(x, 106.5, label + "  ρ [95% interval]", INK, 6.5, True, "center")
        for i, target in enumerate(LABELS):
            r = data.loc[target]
            interval(
                a,
                r.rho,
                r.rho_lo,
                r.rho_hi,
                i + (-0.19 if j == 0 else 0.19),
                color,
                bool(j),
                3.65,
            )
            ym = 110 + (i + 0.5) * 47.5 / 6
            page.text(
                x,
                ym,
                fmt(r.rho, 3) + "  " + bounds(r.rho_lo, r.rho_hi, 3),
                DEEP if j == 0 else BLUE,
                6.55,
                align="center",
            )
            if j:
                page.line(106, ym + 47.5 / 12, 181, ym + 47.5 / 12, width=0.44)
    page.save(3, folder)


def figure4(folder, main, rf, ridge):
    page = Plate(169)
    page.title(1, 2.7, "a", "Association with lower forest loss")
    page.key(72, 2.7, "Across China", TEAL)
    page.key(109, 2.7, "Ranks centred within ecoregions", BLUE, True)
    a = page.forest(
        35.5,
        9,
        99,
        32.4,
        LABELS,
        (-0.19, 0.42),
        np.arange(-1, 5) / 10,
        "Rank correlation",
        True,
    )
    for j, (field, name, color) in enumerate(
        [("rho", "National", TEAL), ("within", "Centred", BLUE)]
    ):
        page.text(148 + j * 22, 7, name, INK, 6.55, True, "center")
        for i, target in enumerate(LABELS):
            r = main.loc[target]
            mid = r.rho if j == 0 else r.r_within
            interval(
                a,
                mid,
                r[field + "_lo"],
                r[field + "_hi"],
                i + (-0.205 if j == 0 else 0.205),
                color,
                bool(j),
                3.3,
            )
            page.text(
                148 + j * 22,
                9 + (i + 0.5) * 32.4 / 6,
                fmt(mid, 3),
                DEEP if j == 0 else BLUE,
                6.6,
                align="center",
            )

    page.title(
        1, 55.5, "b", "Random forest reduction in mean squared error at 200 km (%)"
    )
    colors = [
        "#E7AD81",
        "#F4D6BF",
        "#FAEEE3",
        "#EEF2F2",
        "#DEEFEB",
        "#ACDBCE",
        "#6DBEAD",
    ]
    cuts = [-5, -2, -0.5, 0.5, 2, 5]
    page.text(111.2, 53.7, "Higher error", OCHRE, 6.35, align="right")
    for k, color in enumerate(colors):
        page.box(114 + k * 5.75, 52.4, 5.75, 2.6, color)
    page.text(157, 53.7, "Lower error", DEEP, 6.35)
    for k, v in enumerate(cuts):
        page.text(
            114 + (k + 1) * 5.75,
            57.2,
            str(v).replace("-", "−"),
            SUB,
            6.15,
            align="center",
        )
    page.box(35.5, 60.0, 104.1, 5.0, "#DBEFEB")
    page.box(146.2, 60.0, 34.9, 5.0, "#DFE8F6")
    page.text(87.55, 62.5, "Reference: training mean", DEEP, 6.85, True, "center")
    page.text(163.65, 62.5, "Reference: environment", BLUE, 6.65, True, "center")
    page.line(142.9, 60, 142.9, 122.3, ZERO, 0.55)
    for j, (x, field, label) in enumerate(
        zip(
            [52.5, 87.55, 122.6, 163.65],
            ["loss", "env", "both", "added"],
            ["Loss alone", "Environment", "Environment + loss", "Added value of loss"],
        )
    ):
        page.text(x, 67.6, label, INK, 6.8, True, "center")
        for i, target in enumerate(LABELS):
            r = rf.loc[target]
            y = 74.5 + i * 8.75
            if not j:
                page.text(32.8, y, LABELS[target], size=6.7, align="right")
            value = r[field]
            lo, hi = r[field + "_lo"], r[field + "_hi"]
            assert lo < value < hi
            page.box(
                x - (17.45 if j == 3 else 17.0),
                y - 4,
                (34.9 if j == 3 else 34.0),
                8,
                colors[np.searchsorted(cuts, value, side="right")],
            )
            page.text(x, y - 1.52, fmt(value, signed=True), INK, 7.05, True, "center")
            page.text(x, y + 1.55, bounds(lo, hi), INK, 6.32, align="center")

    page.title(1, 127.5, "c", "Combined model versus the training mean at 200 km")
    page.key(100, 127.5, "Random forest", TEAL)
    page.key(140, 127.5, "Ridge regression", BLUE, True)
    keys = [key for key in LABELS if key != "gpp"]
    left = page.forest(
        35.5, 133, 81.5, 25.2, keys, (-24, 13), [-20, -15, -10, -5, 0, 5, 10]
    )
    right = page.forest(130, 133, 50.5, 25.2, ["gpp"], (-169, 10), [-150, -100, -50, 0])
    right.set_yticks([])
    page.text(
        155,
        134,
        "Mean annual GPP",
        INK,
        6.5,
        True,
        "center",
        bbox=dict(facecolor="white", edgecolor="none", pad=0.45),
    )
    page.line(123.5, 133, 123.5, 161.5)
    for j, (data, color) in enumerate([(rf, TEAL), (ridge, BLUE)]):
        for i, target in enumerate(keys + ["gpp"]):
            r = data.loc[target]
            small = target == "gpp"
            y = (-0.12 if j == 0 else 0.12) if small else i + (-0.2 if j == 0 else 0.2)
            interval(
                right if small else left,
                r.both,
                r.both_lo,
                r.both_hi,
                y,
                color,
                bool(j),
                4.1 if small else 3.3,
            )
    page.text(
        107.5, 166, "Reduction in mean squared error (%)", size=6.8, align="center"
    )
    page.save(4, folder)


def stack(values, center):
    """Separate near-coincident points vertically without changing the estimates."""
    points = []
    for x in sorted(values):
        for j in [0, 1, -1, 2, -2, 3, -3]:
            y = center + j * 0.154
            if all(abs(x - xx) > 0.30 or abs(y - yy) > 0.147 for xx, yy in points):
                points.append((x, y))
                break
        else:
            raise ValueError("No room for the next split result")
    return zip(*points)


def figure5(folder, ranks, splits, s):
    page = Plate(155)
    page.title(
        1,
        2.7,
        "a",
        "Overlap between the top fifth for lower forest loss and each target’s top fifth",
    )
    page.line(126, 2.7, 131, 2.7, SUB, 0.85, ls=(0, (3, 2)))
    page.text(133, 2.7, "Random selection (about 20%)", SUB, 6.55)
    a = page.forest(
        35.5,
        13,
        80.5,
        53.4,
        LABELS,
        (0, 54),
        np.arange(0, 51, 10),
        "Share of the target list recovered (%)",
    )
    for i, target in enumerate(LABELS):
        r = ranks.loc[target]
        a.barh(i, r.coverage, height=0.6, fc="#C9E8E1", ec="none")
        a.vlines(r.expected_pct, i - 0.5, i + 0.5, lw=0.85, color=SUB, ls=(0, (3, 2)))
        interval(a, r.coverage, r.lo, r.hi, i, DEEP, size=4.3)
        y = 13 + (i + 0.5) * 53.4 / 6
        fields = [
            (127, "Overlap", fmt(r.coverage, 1) + "%"),
            (144.7, "List size", r.quota),
            (160.5, "Shared", r.hits),
            (175.3, "Missed", r.miss),
        ]
        for x, field, value in fields:
            if i == 0:
                page.text(x, 10.3, field, INK, 6.6, True, "center")
            shared = field == "Shared"
            page.text(x, y, str(value), DEEP if shared else INK, 6.95, shared, "center")
        page.line(120, y + 4.45, 182, y + 4.45, GRID, 0.45)

    page.title(1, 82, "b", "Carbon density in held-out cells")
    page.key(14.5, 89, "Mean across 40 evaluations", INK, True, False)
    a = page.ax(14.5, 96, 72.5, 47)
    a.set(
        xlim=(-0.35, 1.35),
        ylim=(0, 17.5),
        yticks=[0, 4, 8, 12, 16],
        ylabel="Density advantage (Mg C ha$^{-1}$)",
    )
    a.set_xticks(
        [0, 1], ["Selected by loss advantage", "Selected by density advantage"]
    )
    a.grid(True, axis="y", c=GRID, lw=0.45)
    for row in splits.itertuples():
        assert 0 < row.by_loss < row.by_density < 17.5
        a.plot(
            [0, 1], [row.by_loss, row.by_density], lw=0.6, color="#829CA5", alpha=0.39
        )
        a.scatter(
            [0, 1],
            [row.by_loss, row.by_density],
            s=9,
            fc=[TEAL, BLUE],
            lw=0,
            zorder=3,
            alpha=0.67,
        )
    for k, (v, color) in enumerate([(s.loss_mean, DEEP), (s.density_mean, BLUE)]):
        a.plot(k, v, ms=5.7, marker="D", mec=color, mfc="white", mew=1.1, zorder=4)
        a.annotate(
            fmt(v),
            (k, v),
            xytext=(16 if k else -15, 0),
            textcoords="offset points",
            ha="center",
            va="center",
            color=INK,
            weight="bold",
            size=7,
        )
    page.text(
        50.5, 152, "111 of 551 protected areas per list", SUB, 6.65, align="center"
    )

    page.title(95, 82, "c", "Difference between selection rules")
    page.text(100, 89, "Density selection minus forest loss selection", SUB, 6.65)
    a = page.ax(100, 96, 80, 47)
    a.set(
        ylim=(-0.95, 2.65),
        xlim=(0, 13),
        xticks=np.arange(0, 13, 2),
        yticks=[],
        xlabel="Difference in density advantage (Mg C ha$^{-1}$)",
    )
    a.spines.left.set_visible(False)
    a.grid(True, axis="x", c=GRID, lw=0.45)
    reference(a)
    for half, marker, color, y in [("A", "o", TEAL, 1.96), ("B", "s", BLUE, 0.89)]:
        vals = splits.loc[splits.select_half == half, "difference"]
        assert vals.between(0, 13).all()
        a.scatter(
            *stack(vals, y),
            marker=marker,
            s=15,
            fc=color,
            ec="white",
            lw=0.45,
            zorder=3,
        )
        other = "B" if half == "A" else "A"
        a.text(0.4, y, f"Select on {half}, evaluate on {other}", va="center", size=6.55)
    a.axhline(0.265, color=GRID, lw=0.65)
    interval(a, s.difference, s.lo, s.hi, -0.28, INK, True, 5.2)
    a.text(0.4, -0.28, "Mean and 95% interval", va="center", size=6.55, weight="bold")
    a.text(
        s.difference,
        -0.70,
        fmt(s.difference) + "  " + bounds(s.lo, s.hi),
        ha="center",
        va="center",
        size=6.8,
        weight="bold",
    )
    page.save(5, folder)


def run():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("source/main"))
    parser.add_argument("--out", type=Path, default=Path("Figures"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    sites, main, shared, rf, ridge, ranks, splits, s = inputs(args.data)
    if sites:
        figure3(args.out, sites, main, shared)
    figure4(args.out, main, rf, ridge)
    figure5(args.out, ranks, splits, s)


if __name__ == "__main__":
    run()

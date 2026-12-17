"""Draw Figures 1 and 2, using the supplied composite artwork for the map."""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl

mpl.use("Agg")
import matplotlib._mathtext as _mt

# Keep unit exponents legible after insertion at 169 mm in the manuscript.
_mt.SHRINK_FACTOR = 0.84
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

import pymupdf as fitz

B = Path(__file__).resolve().parents[1]
S = B / "source/main"
F = B / "Figures"
F.mkdir(exist_ok=True, parents=True)


def get(n):
    return pd.read_csv(S / (n + ".csv"))


ink = "#172F3B"
sub = "#405868"
grey = "#718795"
light = "#DCE4E6"
faint = "#F1F5F5"
teal = "#08786D"
pale = "#C9E8E1"
deep = "#095D58"
ochre = "#B65A20"
sand = "#F0D1B6"
blue = "#385D95"
sky = "#DEE8F4"
from matplotlib.font_manager import fontManager

font = next(
    name
    for name in ["Arial", "Liberation Sans", "DejaVu Sans"]
    if name in {f.name for f in fontManager.ttflist}
)
mpl.rcParams.update(
    {
        "mathtext.fontset": "custom",
        "mathtext.rm": font,
        "mathtext.it": font + ":italic",
        "mathtext.bf": font + ":bold",
        "mathtext.cal": font,
        "mathtext.sf": font,
        "mathtext.tt": font,
        "font.family": font,
        "svg.fonttype": "none",
        "svg.hashsalt": "forest-attributes",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 6.7,
        "axes.labelsize": 6.8,
        "axes.labelpad": 3,
        "axes.titleweight": "bold",
        "axes.linewidth": 0.56,
        "axes.edgecolor": sub,
        "axes.labelcolor": ink,
        "xtick.color": sub,
        "ytick.color": sub,
        "xtick.labelsize": 6.3,
        "ytick.labelsize": 6.3,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.major.width": 0.52,
        "ytick.major.width": 0.52,
        "xtick.major.pad": 2.4,
        "ytick.major.pad": 2.4,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "text.color": ink,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "savefig.facecolor": "white",
        "pdf.compression": 7,
    }
)
M = 25.4
width = 183


def page(h):
    f = plt.figure(figsize=(width / M, h / M), dpi=300)
    f.mm = h
    return f


def ax(f, x, y, w, h):
    return f.add_axes((x / width, 1 - (y + h) / f.mm, w / width, h / f.mm))


def tx(f, x, y, s, col=ink, size=6.8, b=False, a="left", **kw):
    return f.text(
        x / width,
        1 - y / f.mm,
        s,
        ha=a,
        va="center",
        fontsize=size,
        weight="bold" if b else "normal",
        color=col,
        **kw,
    )


def ln(f, x, y, u, v, c=light, lw=0.6, **kw):
    f.add_artist(
        Line2D(
            [x / width, u / width],
            [1 - y / f.mm, 1 - v / f.mm],
            lw=lw,
            c=c,
            transform=f.transFigure,
            **kw,
        )
    )


def box(f, x, y, w, h, c):
    f.add_artist(
        Rectangle(
            (x / width, 1 - (y + h) / f.mm),
            w / width,
            h / f.mm,
            fc=c,
            ec="none",
            transform=f.transFigure,
            zorder=-1,
        )
    )


def head(f, x, y, l, t):
    tx(f, x, y, l, ink, 8, True)
    tx(f, x + 5, y, t, ink, 7, True)


def grid(a, axis="y"):
    a.grid(True, axis=axis, c=light, lw=0.45)


def mark(f, x, y, text, c, m="o", open=False, withline=True):
    if withline:
        ln(f, x - 2, y, x + 2, y, c, 0.85)
    ln(
        f,
        x,
        y,
        x,
        y,
        c,
        0.01,
        marker=m,
        markersize=4,
        markerfacecolor="white" if open else c,
        markeredgecolor=c,
        markeredgewidth=0.85,
    )
    tx(f, x + 3.3, y, text, ink, 6.5)


def num(x, d=2, sign=False):
    return format(x, ("+" if sign else "") + "." + str(d) + "f").replace("-", "−")


def clean(a, which="left"):
    a.spines[which].set_visible(False)
    a.tick_params(**{which: False})


def err(a, x, lo, hi, y, c=teal, m="o", open=False, ms=4.7):
    a.hlines(y, lo, hi, colors=c, lw=1.02, zorder=2)
    a.plot(
        x,
        y,
        marker=m,
        mec=c,
        mew=0.9,
        mfc="white" if open else c,
        ms=ms,
        lw=0,
        zorder=3,
    )


def zero(a, vert=True, at=0, c=grey):
    (a.axvline if vert else a.axhline)(at, color=c, ls=(0, (3, 2.4)), lw=0.72, zorder=1)


def exp(f, n, overlay=None):
    """Keep the panel layout fixed when scaling to the two-column page width."""
    import io, re

    if overlay:
        x, y, w, h = overlay
        panel = ax(f, x, y, w, h)
        panel.imshow(
            plt.imread(S / "Fig1a_map.png"), interpolation="none", aspect="auto"
        )
        panel.set_axis_off()
    stem = f"Fig_{n}"
    meta = {"Title": f"Figure {n}", "CreationDate": None, "ModDate": None}
    pdf = io.BytesIO()
    f.savefig(pdf, format="pdf", dpi=600, metadata=meta)
    with fitz.open(stream=pdf.getvalue(), filetype="pdf") as raw, fitz.open() as doc:
        page = doc.new_page(width=178 * 72 / M, height=178 * f.mm / width * 72 / M)
        page.show_pdf_page(page.rect, raw, 0)
        doc.save(F / (stem + ".pdf"), garbage=4, deflate=True, no_new_id=True)
        page.get_pixmap(dpi=600, alpha=False).save(F / (stem + ".png"))
    svg = io.StringIO()
    f.savefig(svg, format="svg", dpi=600, metadata={"Date": None, "Creator": None})
    s = svg.getvalue()
    s = re.sub(
        r'<svg (.*?)width="[^"]+" height="[^"]+"',
        lambda m: f'<svg {m.group(1)}width="178mm" height="{178 * f.mm / width:.6f}mm"',
        s,
        count=1,
    )
    (F / (stem + ".svg")).write_text(s, encoding="utf-8")
    plt.close(f)
    print(f"Figure {n} saved")


def cap(a, labels):
    a.set_xticks(range(len(labels)), labels)


def fig1():
    f = page(165)
    head(f, 1, 2.7, "a", "Matched forests in China")
    mark(f, 84.5, 2.7, "1,768 protected areas", teal, withline=False)
    head(f, 130, 2.7, "b", "Persistent forest loss")
    df = get("sites_carbon")
    r = get("Fig1bc_loss").set_index("metric")
    mt = get("Fig1d_matching").set_index("metric")
    a = ax(f, 143, 12, 38, 75.5)
    from scipy.stats import gaussian_kde

    for i, (field, col, m) in enumerate(
        [("T_loss", teal, "o"), ("C_loss", ochre, "s")]
    ):
        y = df[field].to_numpy()
        u = np.arcsinh(y / 0.45)
        v = gaussian_kde(u)(u)
        x = i + (((np.arange(len(y)) * 0.618033988749895) % 1) * 2 - 1) * (
            0.045 + 0.286 * v / v.max()
        )
        a.scatter(x, y, color=col, s=2.15, lw=0, alpha=0.27)
        row = r.loc[field]
        a.errorbar(
            i,
            row.estimate,
            yerr=[[row.estimate - row.low], [row.high - row.estimate]],
            marker=m,
            ms=4.7,
            mec=ink,
            mfc="white",
            mew=0.95,
            color=ink,
            elinewidth=0.95,
            capsize=2.65,
        )
        tx(
            f,
            152.5 + i * 19,
            96.4,
            num(row.estimate, 3) + "%",
            ink,
            6.7,
            True,
            "center",
        )
    a.set_yscale("asinh", linear_width=0.45)
    a.set_yticks(
        [0, 0.25, 0.5, 1, 2, 4, 8, 16, 32],
        ["0", "0.25", "0.5", "1", "2", "4", "8", "16", "32"],
    )
    a.yaxis.set_minor_locator(NullLocator())
    a.set(ylim=(-0.04, 54), xlim=(-0.5, 1.5), ylabel="Loss of baseline forest (%)")
    cap(a, ["Protected", "Control"])
    grid(a)
    head(f, 1, 104.5, "c", "Loss difference across protected areas")
    head(f, 102, 104.5, "d", "Matching on baseline forest cover")
    a = ax(f, 14, 113, 80, 40)
    bins = np.arange(-46, 28.01, 0.5)
    x = df.loss.to_numpy()
    neg = x[x < 0]
    pos = x[x > 0]
    ties = (x == 0).sum()
    for data, col in [(neg, ochre), (pos, teal)]:
        k, b = np.histogram(data, bins)
        assert k.sum() == len(data)
        a.bar(b[:-1] + 0.25, k, 0.47, fc=col, ec="none", align="center")
    a.set(
        xlim=(-47, 29),
        xticks=np.arange(-40, 26, 10),
        ylabel="Protected areas",
        xlabel="Loss in controls minus loss in protected areas (percentage points)",
    )
    if ties:
        a.vlines(0, 0, ties, lw=1.2, color=ink)
    for data, col in [(neg, ochre), (pos, teal)]:
        a.vlines(
            data,
            -0.012,
            0,
            transform=a.get_xaxis_transform(),
            clip_on=False,
            lw=0.43,
            color=col,
            zorder=5,
        )
    a.set_ylim(0, a.get_ylim()[1] * 1.07)
    grid(a)
    tx(f, 16, 116, "Higher loss", ochre, 6.5, True)
    tx(f, 16, 120.5, f"{len(neg):,} areas", sub, 6.5)
    tx(f, 91, 116, "Lower loss", deep, 6.5, True, "right")
    tx(f, 91, 120.5, f"{len(pos):,} areas", sub, 6.5, False, "right")
    if ties:
        tx(f, 16, 126, f"{ties} tied", sub, 6.5)
    tx(f, 91, 127.5, "Mean and 95% interval", ink, 6.2, False, "right")
    z = ax(f, 66.8, 130.7, 24, 5.5)
    m = r.loc["loss"]
    err(z, m.estimate, m.low, m.high, 0, ink, "D", ms=3.5)
    z.set(xlim=(0.65, 1.24), xticks=[0.7, 0.9, 1.1], ylim=(-0.6, 0.6), yticks=[])
    clean(z)
    z.tick_params(labelsize=6.1)
    a = ax(f, 111, 113, 68, 40)
    a.set(
        xlim=(-0.62, 1.62),
        ylim=(0, 2.26),
        ylabel="Loss difference (percentage points)",
        yticks=[0, 0.5, 1, 1.5, 2],
    )
    a.plot([0, 1], mt.loc[["before", "loss"]].estimate, c=grey, lw=1)
    for k, (name, co) in enumerate([("before", grey), ("loss", teal)]):
        v = mt.loc[name]
        a.errorbar(
            k,
            v.estimate,
            yerr=[[v.estimate - v.low], [v.high - v.estimate]],
            ms=5.45,
            fmt="o",
            color=co,
            lw=1.2,
            capsize=3.4,
        )
        a.text(
            k,
            v.high + 0.11,
            num(v.estimate, 3),
            ha="center",
            va="bottom",
            color=ink,
            weight="bold",
            size=6.8,
        )
    cap(a, ["Cover excluded", "Cover included"])
    grid(a)
    tx(
        f,
        145,
        161.8,
        "1,711 areas with the same protected cells",
        sub,
        6.45,
        False,
        "center",
    )
    exp(f, 1, (0.3, 7.8, 126, 90))


def trajectory_counts():
    """Partition areas with less persistent loss by the signs of the two gaps."""
    summary = get("Fig2d_counts").set_index("group")["n_pa"]
    totals = summary.loc[["narrower", "wider", "positive_to_nonpositive",
                          "nonpositive_to_positive", "nonpositive_both"]].to_numpy()
    assert totals.sum() == summary.lower_loss and totals[:2].sum() == summary.positive_both
    assert totals[:3].sum() == summary.positive_start
    assert totals[3:].sum() == summary.nonpositive_start
    if not (S / "sites_carbon.csv").exists():
        return totals
    pts = get("sites_carbon")
    assert len(pts) == 1768 and np.isfinite(pts.to_numpy()).all()
    less = pts[pts.loss > 0]
    end = less.density
    start = end - less.change
    assert (end != 0).all() and (start != 0).all()
    positive = (start > 0) & (end > 0)
    counts = np.array([
        (positive & (less.change < 0)).sum(),
        (positive & (less.change > 0)).sum(),
        ((start > 0) & (end < 0)).sum(),
        ((start < 0) & (end > 0)).sum(),
        ((start < 0) & (end < 0)).sum(),
    ])
    assert counts.sum() == len(less)
    assert np.array_equal(counts, [446, 268, 148, 74, 398])
    np.testing.assert_array_equal(counts, totals)
    return counts


def ribbon(f, x0, x1, y0, y1, height, color):
    """Constant-thickness band in a count diagram, measured in millimetres."""
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path as Curve

    dx = (x1 - x0) * 0.48
    verts = [
        (x0, y0), (x0 + dx, y0), (x1 - dx, y1), (x1, y1),
        (x1, y1 + height), (x1 - dx, y1 + height),
        (x0 + dx, y0 + height), (x0, y0 + height), (x0, y0),
    ]
    codes = [1, 4, 4, 4, 2, 4, 4, 4, 79]
    path = Curve([(u / width, 1 - v / f.mm) for u, v in verts], codes)
    f.add_artist(PathPatch(
        path, transform=f.transFigure, fc=color, ec="none", zorder=-2
    ))


def pathways(f):
    narrow, wide, lost, gained, below = trajectory_counts()
    above = narrow + wide
    starts = [above + lost, gained + below]
    totals = [above, lost, gained, below]
    height = 0.017
    start_top = [115.4, 132.8]
    end_top = [113.4, 128.15, 133.8, 136.8]
    for i, (n, lab, col) in enumerate(zip(
        starts, ["Higher", "Lower"], [teal, ochre]
    )):
        y = start_top[i] + 0.5 * n * height
        tx(f, 4, y, lab, ink, 6.85)
        tx(f, 32, y, f"{n:,}", col, 7.45, True, "right")
        box(f, 34.3, start_top[i], 1.55, n * height, col)
    labels = ["Higher at both dates", "Higher to lower", "Lower to higher", "Lower at both dates"]
    origins = [start_top[0], start_top[0] + above * height,
               start_top[1], start_top[1] + gained * height]
    for i, (n, top, dest, lab) in enumerate(zip(totals, origins, end_top, labels)):
        col = teal if i in (0, 2) else ochre
        ribbon(f, 35.85, 68, top, dest, n * height,
               "#96D1C2" if i in (0, 2) else "#F1C49C")
        box(f, 68, dest, 1.55, n * height, col)
        y = dest + n * height / 2
        tx(f, 71.7, y, lab, ink, 6.6)
        tx(f, 102, y, f"{n:,}", col, 7.45, True, "right")
    box(f, 104.5, end_top[0], 1.55, above * height, teal)
    for i, (n, lab, dest) in enumerate(zip(
        [narrow, wide], ["Narrower", "Wider"], [113.5, 126.0]
    )):
        start = end_top[0] + (narrow * height if i else 0)
        col = blue if i == 0 else teal
        ribbon(f, 106.05, 141.3, start, dest, n * height,
               "#AEC4E3" if i == 0 else "#96D1C2")
        box(f, 141.3, dest, 1.55, n * height, col)
        y = dest + n * height / 2
        tx(f, 145.5, y, lab, ink, 6.85)
        tx(f, 177, y, f"{n:,}", col, 7.45, True, "right")
    tx(f, 4, 109.5, "Density in 2015", ink, 6.75, True)
    tx(f, 68, 109.5, "Density in 2024", ink, 6.75, True)
    tx(f, 141.3, 109.5, "Change in advantage", ink, 6.75, True)
    tx(f, 108, 138.5, "Density is relative to matched controls.", sub, 6.5)


def fig2():
    f = page(145)
    v = get("Fig2c_carbon").set_index("metric")
    d = get("Fig2c_shares").iloc[0]
    head(f, 1, 2.7, "a", "Aboveground carbon density")
    head(f, 94, 2.7, "b", "Carbon density in protected areas minus controls")
    g = get("Fig2ab_annual")
    assert len(g) == 30 and not g.duplicated(["series", "year"]).any()
    for i in range(2):
        a = ax(f, 14.7 + 92 * i, 13, 73, 44.5)
        for name, col, mark0 in (
            [("Protected", teal, "o"), ("Control", ochre, "s")]
            if not i
            else [("Difference", blue, "o")]
        ):
            t = g[g.series == name].sort_values("year")
            y = t.estimate.to_numpy()
            x = t.year.to_numpy()
            a.fill_between(
                x, t.low.to_numpy(), t.high.to_numpy(), color=col, alpha=0.135, lw=0
            )
            a.plot(
                x,
                y,
                c=col,
                lw=1.38,
                marker=mark0,
                mfc=col,
                mec="white",
                mew=0.55,
                ms=4.2,
            )
            for k in (0, -1):
                a.annotate(
                    num(y[k]),
                    (x[k], y[k]),
                    xytext=(0, 7 if name != "Control" else -7.6),
                    textcoords="offset points",
                    ha="center",
                    va="center",
                    color=ink,
                    weight="bold",
                    size=6.6,
                )
        a.set_xticks(range(2015, 2025))
        a.tick_params(axis="x", labelsize=6.15)
        a.set_xlim(2014.52, 2024.48)
        if not i:
            a.set(
                ylabel="Carbon density (Mg C ha$^{-1}$)",
                ylim=(36.95, 50.4),
                yticks=[38, 40, 42, 44, 46, 48, 50],
            )
        else:
            a.set(
                ylabel="Density difference (Mg C ha$^{-1}$)",
                ylim=(0, 5.56),
                yticks=[0, 1, 2, 3, 4, 5],
            )
        grid(a)
    mark(f, 17, 8.25, "Protected", teal)
    mark(f, 40, 8.25, "Matched control", ochre, "s")
    tx(
        f,
        106.7,
        8.25,
        "2015–2024 change    "
        + num(v.loc["change"].estimate, 2)
        + "  [" + num(v.loc["change"].low) + ", " + num(v.loc["change"].high) + "] Mg C ha$^{-1}$",
        sub,
        6.5,
    )
    head(f, 1, 67.25, "c", "Contributions to the 2024 carbon difference per hectare of baseline forest")
    a = ax(f, 26.5, 71.5, 103, 18.3)
    a.set(xlim=(0, 3.6), xticks=np.arange(8)/2,
          ylim=(-0.5, 2.5), xlabel="Protected minus control (Mg C per ha of baseline forest)")
    np.testing.assert_allclose(
        [v.loc[k].estimate for k in ["area_term", "density_term", "amount"]],
        [d.area, d.density, d.amount],
    )
    np.testing.assert_allclose(d.area + d.density, d.amount)
    np.testing.assert_allclose(100 * d.density / d.amount, d.share_pct)
    a.set_yticks(
        [2, 1, 0],
        [f"Area ({100 - d.share_pct:.0f}%)", f"Density ({d.share_pct:.0f}%)", "Total"],
    )
    clean(a)
    grid(a, "x")
    tx(f, 154.5, 67.25, "Estimate  [95% interval]", ink, 6.7, True, "center")
    for i, (term, c, bg) in enumerate([
        ("area_term", ochre, "#F4CCA9"),
        ("density_term", teal, "#A4D6CA"),
        ("amount", blue, "#C1D4EE"),
    ]):
        row = v.loc[term]
        a.barh(2-i, row.estimate, height=0.67, color=bg, zorder=1)
        err(a, row.estimate, row.low, row.high, 2-i, c,
            m="D" if i == 2 else "o", ms=4.15)
        txt = num(row.estimate) + "  [" + num(row.low) + ", " + num(row.high) + "]"
        tx(f, 154.5, 71.5 + 6.1*(i+0.5), txt, ink, 6.85, False, "center")
    head(f, 1, 103.5, "d", "Carbon density in 1,334 protected areas with lower persistent forest loss")
    pathways(f)
    exp(f, 2)


if __name__ == "__main__":
    if (S / "Fig1a_map.png").is_file() and (S / "sites_carbon.csv").is_file():
        fig1()
    fig2()

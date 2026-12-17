"""Subsamples, alternative estimands and the separate GEDI L4B comparison."""

from base import *
import S13_coverage


def ci(z):
    lo, hi = np.quantile(z[1:], [0.025, 0.975])
    return dict(estimate=z[0], low=lo, high=hi)


def estimated_series(pa, names):
    _, draws0 = mean_ci(pa, names)
    return pd.DataFrame(np.vstack([pa[names].mean(), draws0]), columns=names)


def weights(d):
    """Aggregate eligible pairs four ways before estimating changes and trends."""
    tmp = d[["pa_id", "mass", "T_ret_ha", "C_ret_ha"]].copy()
    tmp["n"] = 1
    for year in years:
        tmp[f"u{year}"] = d[f"d{year}"]
        tmp[f"w{year}"] = d[f"d{year}"] * d.mass
        for s in "TC":
            tmp[f"{s}{year}"] = d[f"{s}_d_{year}"] * d[s + "_ret_ha"]
    p = tmp.groupby("pa_id").sum()
    for year in years:
        p[f"d{year}"] = p[f"w{year}"] / p.mass
    names = list(p)
    p = blocks(p.reset_index(), "carbon").assign(pairs=p.n.to_numpy())
    rows = []
    for cutoff in [1, 5, 10, 20, 40, 100]:
        sub = p[p.n >= cutoff]
        a = estimated_series(sub, names)

        def series(s):
            return a[[s + str(t) for t in years]].to_numpy()

        ways = {
            "equal_PA": series("d"),
            "equal_pairs": series("u") / a.n.values[:, None],
            "frozen_mass": series("w") / a.mass.values[:, None],
            "pooled_area": series("T") / a.T_ret_ha.values[:, None]
            - series("C") / a.C_ret_ha.values[:, None],
        }
        for mode, x in ways.items():
            meta = dict(
                endpoint=2024,
                min_pairs=cutoff,
                n_pa=len(sub),
                n_pairs=int(sub.n.sum()),
                blocks=sub.block.nunique(),
                weight=mode,
            )
            for start in [2015, 2022]:
                z = x[:, start - 2015 :]
                t = np.arange(start, 2025, dtype=float)
                t -= t.mean()
                j = dict(**meta, period=f"{start}-2024", years=len(t))
                rows.append(dict(**j, metric="change", **ci(z[:, -1] - z[:, 0])))
                rows.append(dict(**j, metric="OLS", **ci(z @ (t / (t @ t)))))
    save(pd.DataFrame(rows), "aux_weight_and_minimum_pairs")


def purity(d):
    """Purity thresholds compare filtered and unfiltered footprints on identical pairs."""
    m = d.merge(pd.read_parquet(data / "purity.parquet"), on="pair_id", validate="1:1")
    rows = []
    for cutoff in [0, 90, 99]:
        for minimum in [0, 50, 90] if cutoff == 0 else [50, 90]:
            h = m[np.rint(m[f"ha_{cutoff}"] * 100) >= minimum * 100].copy()
            cols = []
            for name, j in [("selected", cutoff), ("same_pairs_whole", 0)]:
                for year in [2015, 2022, 2024]:
                    col = f"{name}_{year}"
                    h[col] = h[f"d{year}_{j}"]
                    cols.append(col)
            p = blocks(summary(h, cols), f"purity{cutoff}_{minimum}")
            z = estimated_series(p, cols)
            for start, end in [(2015, 2022), (2015, 2024), (2022, 2024)]:
                for kind in ["selected", "same_pairs_whole"]:
                    z[f"{kind}_{start}_{end}"] = (
                        z[f"{kind}_{end}"] - z[f"{kind}_{start}"]
                    )
                z[f"filter_effect_{start}_{end}"] = (
                    z[f"selected_{start}_{end}"] - z[f"same_pairs_whole_{start}_{end}"]
                )
            for k in z:
                rows.append(
                    dict(
                        endpoint=2024,
                        min_100m_retained_fraction=cutoff / 100,
                        min_1km_retained_ha_after_filter=minimum,
                        n_pa=len(p),
                        n_pairs=len(h),
                        blocks=p.block.nunique(),
                        metric=k,
                        **ci(z[k]),
                    )
                )
    save(pd.DataFrame(rows), "aux_purity")


def alternative(d):
    x = d.merge(
        pd.read_parquet(data / "alternative_match.parquet"),
        on="pair_id",
        validate="1:1",
    )
    x["before"] = x.alt_control_loss - x.T_loss
    x["shift"] = x.loss - x.before
    names = ["before", "loss", "shift"]
    p = blocks(summary(x, names), "alternative")
    save(mean_ci(p, names)[0].assign(cohort="same_grids"), "Fig1d_matching")


def tilt(x, m):
    """Positive calibration weights solving the balance equations."""
    a = np.zeros(x.shape[1])
    for i in range(35):
        eta = x @ a
        w = np.exp(eta - eta.max()) * m
        w = w / w.sum()
        f = x.T @ w
        if abs(f).max() < 1e-10:
            return w
        h = x.T @ (w[:, None] * x)
        a -= np.linalg.lstsq(h, f, rcond=1.0e-12)[0]
    raise ArithmeticError("No calibration solution")


def calibrate(p):
    t, c = [p[[a + "_" + k for k in cov]].to_numpy() for a in "TC"]
    x = (t - c) / np.sqrt((t.var(axis=0, ddof=1) + c.var(axis=0, ddof=1)) * 0.5)
    y = p.gedi.to_numpy(float)
    M, ix = draws(p)
    rows = []
    for lab, idx in [
        ("equal", []),
        ("population", [cov.index("Population_log1p")]),
        ("all_15", list(range(len(cov)))),
    ]:
        z = np.ascontiguousarray(x[:, idx])
        w = tilt(z, np.ones(len(p))) if idx else np.full(len(p), 1 / len(p))
        if idx:
            sims = np.array([tilt(z, m[ix]) @ y for m in M])
        else:
            _, sims = mean_ci(p, ["gedi"])
        lo, hi = np.quantile(sims, [0.025, 0.975])
        rows.append(
            dict(
                method=lab,
                n_pa=len(p),
                n_pairs=p.pairs.sum(),
                blocks=M.shape[1],
                max_abs_smd=abs(w @ x).max(),
                eff_areas=1 / (w @ w),
                max_relative_weight=w.max() * len(p),
                metric="gedi",
                estimate=w @ y,
                lo=lo,
                hi=hi,
            )
        )
    save(pd.DataFrame(rows), "L4B_weight_sensitivity")


def restricted(d):
    """Cross-sectional L4B estimates are distinct from FHD and CCI changes."""

    def support(z, tag, sample):
        cols = ["loss", "d2015", "density", "change"]
        p = blocks(summary(z, cols), tag)
        return mean_ci(p, cols)[0].assign(support=sample)

    cross = [support(d, "carbon", "all")]
    g = d.merge(pd.read_parquet(data / "l4b.parquet"), on="pair_id", validate="1:1")
    output = []
    for lab, s, mincov in [
        ("primary", "main", 0.50),
        ("QF2", "high", 0.50),
        ("cover90", "main", 0.90),
    ]:
        a = cut(g[(g[s + "_T_cov"] >= mincov) & (g[s + "_C_cov"] >= mincov)])
        a["gedi"] = a[s + "_T_gedi"] - a[s + "_C_gedi"]
        cols = ["gedi", s + "_T_gedi", s + "_C_gedi"]
        p = blocks(
            summary(a, cols + [side + "_" + v for side in "TC" for v in cov]), lab
        )
        means = mean_ci(p, cols)[0]
        means["metric"] = ["difference", "protected", "control"]
        output.append(means.assign(sample=lab))
        if lab == "primary":
            cross.append(support(a, lab, "L4B coverage"))
            calibrate(p)
    for tag in ["gpp", "gedi", "joint"]:
        valid = cut(pd.read_parquet(workdir / f"{tag}_eligible.parquet", columns=keys))
        cross.append(support(d.merge(valid, on=keys, validate="1:1"), tag, tag))
    save(pd.concat(output), "L4B_cross_section")
    save(pd.concat(cross), "Carbon_on_restricted_pairs")


def flow(x):
    rows = []
    for tag, thresholds in [
        ("carbon", [1, 40]),
        ("gpp", [1, 5]),
        ("gedi", [1, 5]),
        ("joint", [1, 5, 40]),
    ]:
        d = pd.read_parquet(workdir / f"{tag}_eligible.parquet", columns=keys)
        for k in thresholds:
            h = cut(d, k)
            rows.append((tag, k, h.pa_id.nunique(), len(h)))
            if tag == "joint" and k == 5:
                joint = h
    restricted = x[x.historical]
    rows.append(
        (
            "historical_overlap",
            0,
            len(set(joint.pa_id) & set(restricted.pa_id)),
            len(set(joint.pair_id) & set(restricted.pair_id)),
        )
    )
    save(
        pd.DataFrame(rows, columns=["sample", "min_pairs", "n_pa", "n_pairs"]), "SFig2"
    )


def main():
    x = pd.read_parquet(data / "pairs.parquet")
    d = pd.read_parquet(workdir / "carbon_eligible.parquet")
    h = x[keys + ["eco", "T_pa_type"] + [s + "_" + c for s in "TC" for c in cov]]
    d = d.merge(h, on=keys, validate="1:1")
    alternative(d)
    weights(d)
    purity(d)
    flow(x)
    save(S13_coverage.run(root), "S13_coverage")
    restricted(d)


if __name__ == "__main__":
    main()

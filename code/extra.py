"""Paired correlations, decomposition and sample sensitivity for the carbon series."""

from base import *
from stats import bootcorr
from scipy.stats import rankdata, spearmanr


def q(a):
    return np.quantile(a, [0.025, 0.975])


def go():
    grp = []

    dec = []
    pc = []
    differ = []

    classes = []
    for label in tasks:
        d = pd.read_parquet(workdir / (label + "_eligible.parquet"))
        p = pd.read_parquet(workdir / (label + "_pa.parquet"))
        for n in [1, 3, 5, 10, 20, 40]:
            x = cut(d, n)
            names = ["loss"] + tasks[label]
            if "density" in names:
                names += ["d2015"]
            w = x.mass / x.mass.groupby(x.pa_id).transform("sum")
            m = x[names].mul(w, axis=0).groupby(x.pa_id).sum()
            if len(m) == len(p) and len(x) == p.pairs.sum():
                np.testing.assert_allclose(m.values, p[names].values, atol=1e-8)
            for k in names:
                grp.append(
                    dict(
                        cohort=label,
                        min_pairs=n,
                        n_pa=len(m),
                        n_pairs=len(x),
                        target=k,
                        mean=m[k].mean(),
                        rho_with_loss=spearmanr(m.loss, m[k]).statistic
                        if k != "loss"
                        else np.nan,
                    )
                )
        if "density" not in p:
            continue
        p["post22"] = p.d2024 - p.d2022
        p["early"] = p.d2022 - p.d2015
        for s in "TC":
            p[s + "_change"] = p[s + "_d_2024"] - p[s + "_d_2015"]
            p[s + "_post22"] = p[s + "_d_2024"] - p[s + "_d_2022"]
        names = [
            "area_term",
            "density_term",
            "amount",
            "post22",
            "early",
            "T_change",
            "C_change",
            "T_post22",
            "C_post22",
            "change",
            "d2015",
        ]
        ci, tr = mean_ci(p, names)
        differ.append(ci.assign(cohort=label))
        ratio = 100 * tr[:, 1] / tr[:, 2]
        dec.append(
            dict(
                cohort=label,
                n_pa=len(p),
                n_pairs=p.pairs.sum(),
                amount=p.amount.mean(),
                area=p.area_term.mean(),
                density=p.density_term.mean(),
                share_pct=100 * p.density_term.mean() / p.amount.mean(),
                lo=q(ratio)[0],
                hi=q(ratio)[1],
                nonpositive_denominator=int((tr[:, 2] <= 0).sum()),
                narrow_pct=-p.change.mean() / p.d2015.mean() * 100,
            )
        )
        for k in ["fraction", "loss"]:
            a = np.sign(p[k].where(abs(p[k]) > 1e-10, 0))
            g = np.sign(p.density.where(abs(p.density) > 1e-10, 0))
            for i in [1, 0, -1]:
                for j in [1, 0, -1]:
                    m = (a == i) & (g == j)
                    classes.append(
                        dict(
                            cohort=label,
                            exposure=k,
                            sign=i,
                            density_sign=j,
                            n_pa=m.sum(),
                            amount_higher=(m & (p.amount > 0)).sum(),
                            density_gap_decreased=(m & (p.change < 0)).sum(),
                        )
                    )
        for off in [0, 0.5]:
            M, b = draws(p, off)
            M = np.vstack([np.ones((1, M.shape[1]), dtype=np.int64), M])
            z = []
            for k in ["density", "change"]:
                r = np.array([rankdata(p.loss), rankdata(p[k])])
                z.append(
                    bootcorr(
                        np.argsort(r, axis=1),
                        r,
                        pd.factorize(p.eco)[0].astype(np.int64),
                        M,
                        b,
                        False,
                    )[:, 0]
                )
            for name, r in [
                ("signed", z[0] - z[1]),
                ("absolute", abs(z[0]) - abs(z[1])),
            ]:
                lo, hi = q(r[1:])
                pc.append(
                    dict(
                        cohort=label,
                        n_pa=len(p),
                        n_pairs=p.pairs.sum(),
                        offset=off,
                        blocks=M.shape[1],
                        comparison=name,
                        rho_density=z[0][0],
                        rho_change=z[1][0],
                        delta_rho=r[0],
                        lo=lo,
                        hi=hi,
                    )
                )
    for nm, v in [
        ("threshold", grp),
        ("classes", classes),
        ("shares", dec),
        ("paired", pc),
        ("contrasts", pd.concat(differ)),
    ]:
        save(pd.DataFrame(v), "aux_" + nm)
    a = pd.read_parquet(workdir / "carbon_eligible.parquet")
    cols = keys + ["eco", "T_pa_type", "T_valid_ha", "C_valid_ha"]
    a = a.merge(
        pd.read_parquet(data / "pairs.parquet", columns=cols), on=keys, validate="1:1"
    )
    a = a.loc[(a.T_valid_ha >= 95) & (a.C_valid_ha >= 95)]
    outcomes = ["loss", "d2015", "density", "change", "amount"]
    z = blocks(summary(a, outcomes), "valid95")
    save(mean_ci(z, outcomes)[0], "aux_coverage95")


if __name__ == "__main__":
    go()

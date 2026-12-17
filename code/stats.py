"""Equal-PA statistics. Each spatial resample recomputes midranks with exact ties."""

from base import *
import sys
from numba import njit
from scipy.stats import rankdata


@njit
def midrank(idx, group, counts):
    y = np.zeros(len(idx))
    n = 0
    a = 0
    while a < len(idx):
        b = a + 1
        while b < len(idx) and group[idx[b]] == group[idx[a]]:
            b += 1
        m = 0
        for i in range(a, b):
            m += counts[idx[i]]
        x = n + (1 + m) * 0.5
        for i in range(a, b):
            y[idx[i]] = x
        n += m
        a = b
    return y


@njit
def bootcorr(orders, grp, region, mult, block, part):
    n = len(region)
    z = np.full((len(mult), 2), np.nan)
    for b in range(len(mult)):
        w = mult[b, block]
        x = midrank(orders[0], grp[0], w)
        y = midrank(orders[1], grp[1], w)
        sx = np.zeros(n + 1)
        sy = np.zeros(n + 1)
        sw = np.zeros(n + 1)
        mx = 0.0
        my = 0.0
        for i in range(n):
            sx[region[i]] += x[i] * w[i]
            sy[region[i]] += y[i] * w[i]
            sw[region[i]] += w[i]
            mx += x[i] * w[i]
            my += y[i] * w[i]
        mx /= w.sum()
        my /= w.sum()
        if part:
            u = midrank(orders[2], grp[2], w)
            v = midrank(orders[3], grp[3], w)
            u -= mx
            v -= my
            uu = uv = vv = xu = xv = yu = yv = 0.0
            for i in range(n):
                uu += w[i] * u[i] ** 2
                vv += w[i] * v[i] ** 2
                uv += w[i] * u[i] * v[i]
                xu += w[i] * u[i] * x[i]
                xv += w[i] * v[i] * x[i]
                yu += w[i] * u[i] * y[i]
                yv += w[i] * v[i] * y[i]
            det = uu * vv - uv**2
            if det <= 0:
                continue
            x -= u * ((vv * xu - uv * xv) / det) + v * ((uu * xv - uv * xu) / det)
            y -= u * ((vv * yu - uv * yv) / det) + v * ((uu * yv - uv * yu) / det)
        xx = xy = yy = cxx = cxy = cyy = 0.0
        for i in range(n):
            if w[i] == 0:
                continue
            j = region[i]
            a = x[i] - mx
            d = y[i] - my
            r = x[i] - sx[j] / sw[j]
            t = y[i] - sy[j] / sw[j]
            xx += w[i] * a * a
            xy += w[i] * a * d
            yy += w[i] * d * d
            cxx += w[i] * r * r
            cxy += w[i] * r * t
            cyy += w[i] * t * t
        if xx * yy > 0:
            z[b, 0] = xy / np.sqrt(xx * yy)
        if not part and cxx * cyy > 0:
            z[b, 1] = cxy / np.sqrt(cxx * cyy)
    return z


def assoc(p, x, y, M, b, partial=False):
    cols = [x, y] + (["d2015", "initialmean"] if partial else [])
    rank = np.array([rankdata(p[c].values) for c in cols])
    reg = pd.factorize(p.eco)[0].astype(np.int64)
    allm = np.concatenate([np.ones((1, M.shape[1]), dtype=np.int64), M])
    z = bootcorr(np.argsort(rank, axis=1), rank, reg, allm, b, partial)
    if not partial:
        assert np.isclose(np.corrcoef(rank)[0, 1], z[0, 0], equal_nan=True)
    else:
        X = np.vstack([np.ones(len(p)), rank[2:]]).T
        R = rank[:2].T - X @ np.linalg.lstsq(X, rank[:2].T, rcond=None)[0]
        assert np.isclose(np.corrcoef(R.T)[0, 1], z[0, 0])
    row = dict(
        x=x,
        y=y,
        adjusted=partial,
        n_pa=len(p),
        n_pairs=int(p.pairs.sum()),
        blocks=M.shape[1],
        regions=p.eco.nunique(),
        rho=z[0, 0],
        r_within=z[0, 1],
    )
    for j, label in enumerate(["rho", "within"]):
        if j and partial:
            continue
        good = z[1:, j]
        good = good[np.isfinite(good)]
        row[label + "_draws"] = len(good)
        if len(good) > 9500 and M.shape[1] >= 5:
            row[label + "_lo"], row[label + "_hi"] = np.quantile(good, [0.025, 0.975])
    return row


def top(p, key, k):
    score = p[key].to_numpy() * (-1 if key == "cv" else 1)
    ids = np.lexsort((p.pa_id.to_numpy(str), -score))
    t = np.zeros(len(p), bool)
    t[ids[:k]] = True
    return t, int((score == score[ids[k - 1]]).sum())


def ranking(p, t, M, b):
    k = int(np.ceil(0.2 * len(p)))
    f, nt = top(p, "loss", k)
    h, nh = top(p, t, k)
    common = f & h
    num = M @ np.bincount(b, weights=common.astype(float), minlength=M.shape[1])
    den = M @ np.bincount(b, weights=h.astype(float), minlength=M.shape[1])
    lo, hi = np.quantile(100 * num[den > 0] / den[den > 0], [0.025, 0.975])
    return (
        dict(
            target=t,
            n_pa=len(p),
            n_pairs=p.pairs.sum(),
            blocks=M.shape[1],
            quota=k,
            hits=common.sum(),
            miss=k - common.sum(),
            coverage=100 * common.sum() / k,
            lo=lo,
            hi=hi,
            expected_pct=100 * k / len(p),
            expected_hits=k * k / len(p),
            loss_cut_ties=nt,
            target_cut_ties=nh,
            priority="low" if t == "cv" else "high",
        ),
        f,
        h,
    )


def run(label):
    p = pd.read_parquet(workdir / (label + "_pa.parquet"))
    classic = label in ["carbon", "gpp", "gedi", "joint"]
    cols = [
        c
        for c in p
        if c not in ["block", "block_shift", "pa_id", "type", "eco", "pairs"] + env
    ]
    outcomes = [
        t for t in ("amount", "density", "change", "fhd", "gpp", "sd", "cv") if t in p
    ]
    corr = [("loss", t, False) for t in outcomes]
    if "density" in p:
        corr += [("loss", "fraction", False)]
        if "fhd" in p:
            corr += [("fhd", t, False) for t in ["density", "change"]] + [
                ("fhd", "change", True)
            ]
    members = p[["pa_id"]].copy()
    estimates = []
    trends = []
    correlations = []
    lists = []
    local = []
    for off in [0.0, 0.5]:
        E, B = mean_ci(p, cols, off)
        estimates.append(E)
        M, b = draws(p, off)
        if "density" in p:
            X = [cols.index("d" + str(y)) for y in years]
            A = np.vstack([p[["d" + str(y) for y in years]].mean().to_numpy(), B[:, X]])
            for n in [10, 9, 8, 7]:
                time = np.arange(n) - (n - 1) / 2
                ols = A[:, :n] @ time / np.dot(time, time)
                sen = np.median(
                    np.column_stack(
                        [
                            (A[:, j] - A[:, i]) / (j - i)
                            for i in range(n)
                            for j in range(i + 1, n)
                        ]
                    ),
                    axis=1,
                )
                for kind, V in [("OLS", ols), ("Theil-Sen", sen)]:
                    lo, hi = np.quantile(V[1:], [0.025, 0.975])
                    trends.append(
                        dict(
                            year_end=2014 + n,
                            method=kind,
                            offset=off,
                            n_pa=len(p),
                            n_pairs=p.pairs.sum(),
                            estimate=V[0],
                            lo=lo,
                            hi=hi,
                        )
                    )

        for x, t, adj in corr:
            row = assoc(p, x, t, M, b, adj)
            correlations.append(dict(offset=off, **row))
        for t in outcomes:
            if t == "sd":
                continue
            row, f, h = ranking(p, t, M, b)
            lists.append(dict(offset=off, **row))
            members["loss_top"] = f
            members[t + "_top"] = h
        if classic:
            for eco, g in p.groupby("eco"):
                if len(g) < 30:
                    continue
                mm, bb = draws(g, off)
                for t in outcomes:
                    row = assoc(g, "loss", t, mm, bb)
                    local.append(dict(eco=eco, offset=off, **row))
    if len(members.columns) > 1:
        members.to_csv(workdir / (label + "_membership.csv"), index=False)
    for name, r in [
        ("means", pd.concat(estimates)),
        ("trends", trends),
        ("assoc", correlations),
        ("lists", lists),
        ("regional", local),
    ]:
        if len(r):
            save(pd.DataFrame(r).assign(cohort=label), label + "_" + name)


if __name__ == "__main__":
    for label in sys.argv[1:]:
        run(label)

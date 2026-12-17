"""Within-area spatial halves. Reselect both lists in shared spatial resamples."""

from base import *
from numba import njit


@njit
def contrast(M, ix, orders, target, k):
    out = np.zeros(len(M))
    for j in range(len(M)):
        w = M[j, ix]
        if w.sum() < k:
            out[j] = np.nan
            continue
        for r in range(len(orders)):
            for col in range(2):
                count = 0
                total = 0.0
                for pos in orders[r, col]:
                    c = min(w[pos], k - count)
                    total += c * target[r, pos]
                    count += c
                    if count == k:
                        break
                out[j] += total * (2 * col - 1)
        out[j] /= len(orders) * k
    return out


def run(label):
    d = cut(pd.read_parquet(workdir / (label + "_eligible.parquet")), 40).sort_values(
        ["pa_id", "pair_id"]
    )
    p = pd.read_parquet(workdir / (label + "_pa.parquet")).set_index("pa_id")

    ids, ix = np.unique(d.pa_id.to_numpy(str), return_inverse=True)
    p = p.loc[ids].reset_index()
    n = len(p)
    k = int(np.ceil(n * 0.20))
    names = ["loss", "density"]
    counts = np.bincount(ix)
    assert counts.min() >= 40 and d.pair_id.is_unique

    w = d.mass.to_numpy()
    halves_in = pd.read_parquet(
        data / "design" / (label + "_halves.parquet")
    ).sort_values(keys)
    assert np.array_equal(halves_in[keys].values, d[keys].values)
    orders = []
    test = []
    rows = []
    halves = []
    for r in range(20):
        h = halves_in["B_" + str(r)].to_numpy(bool)
        assert np.array_equal(np.bincount(ix[~h]), counts // 2)
        m = []
        for half in [False, True]:
            sub = h == half
            c = np.bincount(ix[sub], minlength=n)
            assert c.min() >= 20
            wt = w * sub
            sm = np.bincount(ix, weights=wt)
            z = np.array(
                [np.bincount(ix, weights=wt * d[v].to_numpy()) / sm for v in names]
            )
            halves.append(
                pd.DataFrame(
                    dict(
                        pa_id=ids,
                        rep=r,
                        half="AB"[int(half)],
                        pairs=c,
                        loss=z[0],
                        density=z[1],
                    )
                )
            )
            m.append(z)
        for side in (0, 1):
            o = np.array([np.lexsort((ids, -j)) for j in m[side]])
            t = m[1 - side][1]
            test.append(t)
            orders.append(o)
            a, b = t[o[0, :k]].mean(), t[o[1, :k]].mean()
            rows.append(
                dict(
                    cohort=label,
                    rep=r,
                    select_half="AB"[side],
                    n_pa=n,
                    quota=k,
                    by_loss=a,
                    by_density=b,
                    difference=b - a,
                )
            )

    pd.concat(halves).to_csv(workdir / (label + "_halves.csv"), index=False)
    z = pd.DataFrame(rows)

    save(z, label + "_directions")
    out = []
    for off in [0, 0.5]:
        M, inv = draws(p, off)
        draws1 = contrast(M, inv, np.array(orders), np.array(test), k)
        assert np.isfinite(draws1).all()
        lo, hi = np.quantile(draws1, [0.025, 0.975])
        np.save(workdir / (label + "_half_draws_" + str(off) + ".npy"), draws1)
        out.append(
            dict(
                cohort=label,
                n_pa=n,
                n_pairs=len(d),
                quota=k,
                offset=off,
                blocks=M.shape[1],
                loss_mean=z.by_loss.mean(),
                density_mean=z.by_density.mean(),
                difference=z.difference.mean(),
                lo=lo,
                hi=hi,
                positive=(z.difference > 0).sum(),
                directions=40,
                min=z.difference.min(),
                max=z.difference.max(),
            )
        )
    return pd.DataFrame(out)


if __name__ == "__main__":
    save(pd.concat([run(l) for l in ["carbon", "joint"]]), "split_summary")

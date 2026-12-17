"""Paired city-distance calibration on 2001-2024 GPP support. Refit in every block draw."""

import math
from base import draws, keys, cov, np, pd, workdir, summary, cut, res, data, blocks

out = res
from scipy.special import softmax
from scipy.optimize import root
from numba import njit, prange, set_num_threads, get_num_threads

set_num_threads(min(6, get_num_threads()))


@njit(parallel=True)
def rerake(blocks, bound, z, Y, num):
    reps = len(blocks)
    yhat = np.zeros((reps, Y.shape[1]))
    log = np.zeros((reps, 5))
    raw = np.zeros((reps, Y.shape[1]))
    for j in prange(reps):
        m = blocks[j]
        h = np.zeros(len(z))
        a, b = 0.0, 0.0
        converged = False
        for it in range(30):
            denom, fx, fy, xx, yy, xy = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
            for r in range(len(m)):
                if m[r] == 0:
                    continue
                for i in range(bound[r], bound[r + 1]):
                    u = z[i, 0]
                    v = z[i, 1] if num == 2 else 0.0
                    w = math.exp(a * u + b * v) * m[r]
                    h[i] = w
                    denom += w
                    fx += w * u
                    fy += w * v
                    xx += w * u * u
                    yy += w * v * v
                    xy += w * v * u
            err = max(abs(fx), abs(fy)) / denom
            if err < 1e-10:
                converged = True
                break
            if num == 2:
                det = xx * yy - xy * xy
                a -= (yy * fx - xy * fy) / det
                b -= (xx * fy - xy * fx) / det
            else:
                a -= fx / xx
        log[j, 0] = 1.0 if converged else 0.0
        log[j, 1] = it
        log[j, 2] = err
        log[j, 3] = a
        log[j, 4] = b
        base = 0.0
        for r in range(len(m)):
            if m[r] == 0:
                continue
            base += (bound[r + 1] - bound[r]) * m[r]
            for i in range(bound[r], bound[r + 1]):
                for k in range(Y.shape[1]):
                    yhat[j, k] += h[i] * Y[i, k]
                    raw[j, k] += m[r] * Y[i, k]
        for k in range(Y.shape[1]):
            yhat[j, k] /= denom
            raw[j, k] /= base
    return yhat, raw, log


def main():
    T = ["T_" + s for s in cov]
    C = ["C_" + s for s in cov]
    city = cov.index("DistanceCity")
    base = pd.read_parquet(
        data / "pairs.parquet", columns=keys + T + C + ["eco", "T_pa_type"]
    )
    full = pd.read_parquet(workdir / "gpp_eligible.parquet").merge(
        base, on=keys, validate="one_to_one"
    )
    assert len(full) == 75248 and full.pair_id.is_unique
    metrics = ["loss", "gpp", "sd", "cv"]
    assert np.allclose(full.loss, full.C_loss - full.T_loss)
    results = []
    balances = []
    for k in (1, 5):
        d = cut(full, k).reset_index(drop=True)
        p = blocks(summary(d, ["loss"]), "gpp_all" if k == 1 else "gpp")
        ids = pd.Index(p.pa_id).get_indexer(d.pa_id)
        t, c = d[T].to_numpy(float), d[C].to_numpy(float)
        a, b = t[:, city], c[:, city]
        m = 0.5 * (a.mean() + b.mean())
        z = np.c_[a - b, (a - m) ** 2 - (b - m) ** 2]
        z /= z.std(axis=0)
        y = d[metrics].to_numpy(float)
        for off in (0.0, 0.5):
            M, indices = draws(p, off)
            M = np.vstack([np.ones(M.shape[1], dtype="int64"), M])
            pairblock = indices[ids]
            ix = pairblock.argsort()
            bd = np.r_[0, np.bincount(pairblock).cumsum()]
            cols = dict(minimum_pairs=k, n_pa=len(p), n_pairs=len(d))

            def store(typ, sim, raw):
                delta = sim - raw
                lo, hi = np.quantile(sim[1:], [0.025, 0.975], axis=0)
                x, y = np.quantile(delta[1:], [0.025, 0.975], axis=0)
                for j, target in enumerate(metrics):
                    results.append(
                        dict(
                            **cols,
                            offset=off,
                            blocks=M.shape[1],
                            n_bootstrap=len(M) - 1,
                            adjustment=typ,
                            outcome=target,
                            estimate=sim[0, j],
                            lo=lo[j],
                            hi=hi[j],
                            delta=delta[0, j],
                            delta_lo=x[j],
                            delta_hi=y[j],
                        )
                    )

            def diagnostics(label, w):
                assert np.isclose(w.sum(), 1.0) and w.min() > 0
                a1, a2 = w @ t, w @ c
                v1, v2 = w @ ((t - a1) ** 2), w @ ((c - a2) ** 2)
                smd = (a1 - a2) / np.sqrt((v1 + v2) / 2)
                for j, key in enumerate(cov):
                    balances.append(
                        dict(
                            **cols,
                            adjustment=label,
                            variable=key,
                            protected=a1[j],
                            control=a2[j],
                            smd=smd[j],
                            variance_ratio=v1[j] / v2[j],
                            kish_n=1 / (w @ w),
                            min_weight=(w * len(w)).min(),
                            max_weight=(w * len(w)).max(),
                        )
                    )

            for num, label in [(1, "city_mean"), (2, "city_mean_variance")]:
                sim, raw, diag = rerake(
                    M, bd, np.ascontiguousarray(z[ix]), np.ascontiguousarray(y[ix]), num
                )
                assert np.all(diag[:, 0] == 1) and diag[:, 2].max() < 1e-10
                for j in [0, 3, 5625]:
                    use = M[j, pairblock]
                    valid = use > 0
                    u = z[valid, :num]
                    h = np.log(use[valid])
                    lam = root(
                        lambda x: softmax(u @ x + h) @ u, np.zeros(num), tol=1e-11
                    ).x
                    w = softmax(u @ lam + h)
                    assert abs(w @ u).max() < 1e-10
                    np.testing.assert_allclose(w @ y[valid], sim[j], rtol=0, atol=1e-7)
                    if j == 0 and off == 0:
                        if num == 1:
                            diagnostics("unadjusted", np.ones(len(d)) / len(d))
                        diagnostics(label, w)
                if num == 1:
                    store("unadjusted", raw, raw)
                store(label, sim, raw)
    pd.DataFrame(results).to_csv(
        out / "gpp_pair_calibration.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(balances).to_csv(
        out / "gpp_pair_calibration_balance.csv", index=False, encoding="utf-8-sig"
    )


if __name__ == "__main__":
    main()

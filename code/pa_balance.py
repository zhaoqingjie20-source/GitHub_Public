"""Balance and exploratory PA contrasts on the current 2024 register. No coordinates exported."""

from base import draws, keys, cov, np, pd, workdir, summary, cut, res, data, blocks
from stats import bootcorr

out = res
from scipy.stats import rankdata, spearmanr

N = 10000
models = {"unadjusted": [], "distance_to_city": ["DistanceCity"], "all_15": cov}
T = ["T_" + s for s in cov]
C = ["C_" + s for s in cov]


def export(df, name):
    df.to_csv(out / (name + ".csv"), index=False, encoding="utf-8-sig")


def smd(df, cols, unit):
    t, c = df[T].to_numpy(float), df[C].to_numpy(float)
    avg1, avg2 = t.mean(axis=0), c.mean(axis=0)
    var = (t.var(axis=0, ddof=1) + c.var(axis=0, ddof=1)) / 2
    dif = avg1 - avg2
    return [
        dict(
            **cols,
            unit=unit,
            variable=name,
            protected=avg1[j],
            control=avg2[j],
            smd=dif[j] / np.sqrt(var[j]),
            smd_population=dif[j] / np.sqrt(var[j] * (len(df) - 1) / len(df)),
        )
        for j, name in enumerate(cov)
    ]


def fit(pa, block, w, label, outcomes):
    Y = pa[outcomes].to_numpy(float)
    cols = models[label]
    # Scaling without centering preserves the target point of zero covariate differences.
    X = np.ones((len(pa), 1))
    if cols:
        xl = pa[cols].to_numpy(float)
        X = np.column_stack((X, xl / xl.std(axis=0, ddof=1)))
    Xfull = X.copy()
    if label == "all_15":
        # Soil PCs duplicate linear combinations of four soil measures. Preserve
        # all estimable directions of the 15-column design via SVD, not centering.
        u, s, vt = np.linalg.svd(Xfull[:, 1:], full_matrices=False)
        effective = int(np.linalg.matrix_rank(Xfull[:, 1:]))
        assert effective == 13
        X = np.column_stack((Xfull[:, 0], Xfull[:, 1:] @ vt[:effective, :].T))
        assert np.max(abs(Xfull[:, 1:] - X[:, 1:] @ vt[:effective, :])) < 1.0e-10
    n = len(X)
    p = X.shape[1]
    nblocks = int(np.max(block)) + 1
    assert np.linalg.matrix_rank(X) == p
    ref = np.linalg.lstsq(Xfull, Y, rcond=None)[0][0]
    blocks = np.zeros((nblocks, p, p + Y.shape[1]))
    np.add.at(blocks, block, np.einsum("ij,ik->ijk", X, np.column_stack((X, Y))))
    stats = (w @ blocks.reshape(nblocks, -1)).reshape(len(w), p, -1)
    G = stats[:, :, :p]
    H = stats[:, :, p:]
    eig = np.linalg.eigvalsh(G)
    assert np.min(eig[:, 0] / eig[:, -1]) > 1e-10, "Draw with inadequate rank"
    beta = np.linalg.solve(G, H)
    draws = beta[:, 0, :]
    assert np.isfinite(draws).all()
    assert np.allclose(ref, draws[0], rtol=1e-10, atol=1e-10)
    err = 0.0
    for idx in [1, 2, 49, 301, 1447, N]:
        ids = np.repeat(np.arange(n), w[idx, block])
        q = np.linalg.lstsq(Xfull[ids], Y[ids], rcond=None)[0][0]
        err = max(err, np.abs(q - draws[idx]).max())
    assert err < 1e-8
    return draws, dict(
        n_covariates=len(cols),
        covariate_rank=p - 1,
        columns=cols,
        model_matrix_condition_number=float(np.linalg.cond(X)),
        max_resampled_condition_number=float(np.sqrt(np.max(eig[:, -1] / eig[:, 0]))),
        max_direct_lstsq_error=float(err),
    )


def calculate():
    side = pd.read_parquet(
        data / "pairs.parquet", columns=keys + T + C + ["eco", "T_pa_type"]
    )
    assert side.pair_id.is_unique and len(side) == 110096
    balance = []
    means = []
    assoc = []
    checks = []
    for name in ["carbon", "gpp", "gedi", "joint"]:
        p = (
            pd.read_parquet(workdir / f"{name}_pa.parquet")
            .sort_values("pa_id")
            .reset_index(drop=True)
        )
        pool = pd.read_parquet(workdir / f"{name}_eligible.parquet")
        q = pool.merge(side, on=keys, validate="one_to_one")
        assert len(q) == len(pool) and q.pair_id.is_unique
        np.testing.assert_allclose(q.loss, q.C_loss - q.T_loss, rtol=0, atol=1e-11)
        if "density" in q:
            np.testing.assert_allclose(q.density, q.T_d_2024 - q.C_d_2024)
            np.testing.assert_allclose(q.change, q.density - q.d2015)
        threshold = 1 if name == "carbon" else 5
        blocksets = (
            [("main", threshold), ("split", 40)]
            if name == "carbon"
            else [("main", threshold), ("all_eligible", 1)]
        )
        for label, k in blocksets:
            d = cut(q, k).reset_index(drop=True)
            a = summary(d, T + C)
            cols = dict(
                cohort=name, support=label, minimum_pairs=k, n_pa=len(a), n_pairs=len(d)
            )
            balance += smd(a, cols, "pa") + smd(d, cols, "pair")
        d = cut(q, threshold).reset_index(drop=True)
        targets = [
            c
            for c in (
                "loss",
                "amount",
                "d2015",
                "density",
                "change",
                "fhd",
                "gpp",
                "sd",
                "cv",
            )
            if c in d
        ]
        d[cov] = d[T].to_numpy(float) - d[C].to_numpy(float)
        d["city_midpoint"] = 0.5 * (d.T_DistanceCity + d.C_DistanceCity)
        pa = blocks(summary(d, targets + cov + ["city_midpoint"]), name)
        assert np.array_equal(pa.pa_id, p.pa_id) and np.array_equal(pa.pairs, p.pairs)
        np.testing.assert_allclose(pa[targets], p[targets], atol=1e-10, rtol=0)
        ref = pd.read_csv(res / f"{name}_means.csv")
        ranks = pd.read_csv(res / f"{name}_assoc.csv")
        for off in (0.0, 0.5):
            M, b = draws(pa, off)
            assert len(M) == N
            M = np.vstack([np.ones(M.shape[1], dtype="int64"), M])
            cols = dict(
                cohort=name,
                n_pa=len(p),
                n_pairs=len(d),
                blocks=M.shape[1],
                offset=off,
                n_bootstrap=N,
            )
            table = ref[ref.offset == off].set_index("metric")
            for model in models:
                sim, diag = fit(pa, b, M, model, targets)
                checks.append(
                    dict(
                        **cols,
                        adjustment=model,
                        **{j: v for j, v in diag.items() if j != "columns"},
                    )
                )
                if model == "unadjusted":
                    raw = sim.copy()
                delta = sim - raw
                lo, hi = np.quantile(sim[1:], [0.025, 0.975], axis=0)
                dl, dh = np.quantile(delta[1:], [0.025, 0.975], axis=0)
                for j, key in enumerate(targets):
                    if model == "unadjusted":
                        np.testing.assert_allclose(
                            table.loc[key, ["estimate", "low", "high"]].to_numpy(float),
                            [sim[0, j], lo[j], hi[j]],
                            rtol=0,
                            atol=1e-10,
                        )
                    means.append(
                        dict(
                            **cols,
                            adjustment=model,
                            outcome=key,
                            estimate=sim[0, j],
                            lo=lo[j],
                            hi=hi[j],
                            delta=delta[0, j],
                            delta_lo=dl[j],
                            delta_hi=dh[j],
                        )
                    )
            base = ranks[
                (ranks.offset == off) & (ranks.x == "loss") & (~ranks.adjusted)
            ].set_index("y")
            for target in targets:
                if target in ("loss", "d2015"):
                    continue
                rank = rankdata(
                    pa[["loss", target, "DistanceCity", "city_midpoint"]].to_numpy().T,
                    axis=1,
                )
                groups = np.zeros(len(p), dtype=np.int64)
                for adj in (False, True):
                    sim = bootcorr(np.argsort(rank, axis=1), rank, groups, M, b, adj)[
                        :, 0
                    ]
                    assert np.isfinite(sim).all()
                    if adj:
                        W = np.c_[np.ones(len(p)), rank[2:].T]
                        Z = (
                            rank[:2].T
                            - W @ np.linalg.lstsq(W, rank[:2].T, rcond=None)[0]
                        )
                        assert np.isclose(
                            np.corrcoef(Z.T)[0, 1], sim[0], atol=1e-11, rtol=0
                        )
                    else:
                        raw = sim.copy()
                        assert np.isclose(
                            spearmanr(p.loss, p[target]).statistic,
                            sim[0],
                            atol=1e-11,
                            rtol=0,
                        )
                        np.testing.assert_allclose(
                            base.loc[target, ["rho", "rho_lo", "rho_hi"]].to_numpy(
                                float
                            ),
                            np.r_[sim[0], np.quantile(sim[1:], [0.025, 0.975])],
                            rtol=0,
                            atol=1e-10,
                        )
                    delta = sim - raw
                    lo, hi = np.quantile(sim[1:], [0.025, 0.975])
                    dl, dh = np.quantile(delta[1:], [0.025, 0.975])
                    assoc.append(
                        dict(
                            **cols,
                            adjustment="distance_difference_and_mean_ranks"
                            if adj
                            else "unadjusted",
                            target=target,
                            rho=sim[0],
                            lo=lo,
                            hi=hi,
                            delta=delta[0],
                            delta_lo=dl,
                            delta_hi=dh,
                        )
                    )
    export(pd.DataFrame(balance), "balance_15")
    export(pd.DataFrame(means), "pa_regression")
    export(pd.DataFrame(assoc), "pa_rank")
    export(pd.DataFrame(checks), "pa_diagnostics")


if __name__ == "__main__":
    calculate()

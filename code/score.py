"""Pooled held-out losses. Spatial uncertainty conditional on retained predictions."""

from base import *
import sys


def score(tag, refit=False):
    pa = pd.read_parquet(workdir / (tag + "_pa.parquet")).set_index("pa_id")
    r = []
    raw = []
    for goal in tasks[tag]:
        d = pd.read_parquet(
            (workdir if refit else data / "prediction") / f"pred_{tag}_{goal}.parquet"
        )
        assert d.groupby(["buffer_km", "repeat", "pa_id"]).size().eq(1).all()
        assert np.allclose(d.observed, pa.loc[d.pa_id, goal], rtol=0, atol=1e-10)
        assert d.groupby(["buffer_km", "repeat"]).pa_id.nunique().eq(len(pa)).all()
        for dist, g in d.groupby("buffer_km"):
            assert g.groupby("pa_id").size().eq(20).all()
            for m in ["ridge", "rf"]:
                err = g[["mean", m + "_loss", m + "_env", m + "_both"]].sub(
                    g.observed, axis=0
                )
                ae = err.abs().groupby(g.pa_id).mean().reindex(pa.index)
                se = err.pow(2).groupby(g.pa_id).mean().reindex(pa.index)
                for off in (0, 0.5):
                    M, ix = draws(pa, off)
                    mult = np.vstack([np.ones(M.shape[1]), M])
                    sc = np.zeros((M.shape[1], 8))
                    np.add.at(sc, ix, np.column_stack([se, ae]))
                    vals = (mult @ sc) / (mult @ np.bincount(ix))[:, None]
                    assert np.isfinite(vals).all()
                    baseinfo = dict(
                        cohort=tag,
                        target=goal,
                        model=m,
                        km=dist,
                        n_pa=len(pa),
                        n_pairs=pa.pairs.sum(),
                        predictions=len(g),
                        blocks=M.shape[1],
                        offset=off,
                    )
                    item = baseinfo.copy()
                    for j, name in enumerate(["mean", "loss", "env", "both"]):
                        u = baseinfo.copy()
                        u["predictors"] = name
                        for metric, x in [
                            ("MSE", vals[:, j]),
                            ("RMSE", np.sqrt(vals[:, j])),
                            ("MAE", vals[:, j + 4]),
                        ]:
                            u[metric] = x[0]
                            u[metric + "_lo"], u[metric + "_hi"] = np.quantile(
                                x[1:], [0.025, 0.975]
                            )
                        raw.append(u)
                    for a, b, col in [
                        (1, 0, "loss"),
                        (2, 0, "env"),
                        (3, 0, "both"),
                        (3, 2, "added"),
                    ]:
                        gain = 100 * (1 - vals[:, a] / vals[:, b])
                        item[col] = gain[0]
                        item[col + "_lo"], item[col + "_hi"] = np.quantile(
                            gain[1:], [0.025, 0.975]
                        )
                    r.append(item)
    out = pd.DataFrame(r)
    save(out, tag + "_prediction")
    save(pd.DataFrame(raw), tag + "_error")


if __name__ == "__main__":
    refit = "--refit" in sys.argv
    for tag in [s for s in sys.argv[1:] if s != "--refit"]:
        score(tag, refit)

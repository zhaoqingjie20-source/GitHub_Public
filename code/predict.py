"""Geographically separated evaluation with identical held-out areas per comparison."""

from base import *
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from concurrent.futures import ProcessPoolExecutor
import sys


def init(cohort):
    global PA, PART, X, OK
    PA = (
        pd.read_parquet(workdir / (cohort + "_pa.parquet"))
        .sort_values("pa_id")
        .reset_index(drop=True)
    )
    assert PA.pa_id.is_unique
    OK = PA.loss.notna().to_numpy()
    X = [PA[["loss"]].to_numpy(), PA[env].to_numpy(), PA[env + ["loss"]].to_numpy()]
    with np.load(data / "design" / (cohort + "_folds.npz")) as folds:
        PART = {k: v.astype(np.int64) for k, v in folds.items()}
    # The nested fold indices refer to the sorted eligible areas, never individual cells.
    for i in range(200):
        k = str(i) + "_"
        train, test = PART[k + "train"], PART[k + "test"]
        assert not np.intersect1d(train, test).size
        valid = []
        for j in range(3):
            a, b = PART[k + "train" + str(j)], PART[k + "val" + str(j)]
            assert np.isin(a, train).all() and not np.intersect1d(a, b).size
            valid.extend(b)
        np.testing.assert_array_equal(np.sort(valid), train)


def cart(x, y, test, depth):
    m = RandomForestRegressor(
        n_estimators=32,
        max_depth=depth,
        min_samples_leaf=8,
        max_features=0.75,
        bootstrap=True,
        n_jobs=1,
        random_state=20261130,
    )
    return m.fit(x, y).predict(test)


def xy(x, a, b):
    if np.isfinite(x[a]).all() and np.isfinite(x[b]).all():
        return x[a], x[b]
    imp = SimpleImputer(strategy="median")
    return imp.fit_transform(x[a]), imp.transform(x[b])


def work(spec):
    i, target = spec
    k = str(i) + "_"
    tr, te = PART[k + "train"], PART[k + "test"]
    y = PA[target].to_numpy(float)
    assert (
        len(tr) >= 40
        and len(te) > 0
        and np.isfinite(y[OK]).all()
        and not np.intersect1d(tr, te).size
    )
    inn = [(PART[k + "train" + str(j)], PART[k + "val" + str(j)]) for j in range(3)]
    assert min(len(q[0]) for q in inn) >= 30 and min(len(q[1]) for q in inn) > 0
    u = {
        "pa_id": PA.pa_id.to_numpy()[te],
        "observed": y[te],
        "mean": np.mean(y[tr]),
        "split_id": i,
        "target": target,
        "ntrain": len(tr),
        "mininner": min(len(q[0]) for q in inn),
    }
    for name, x in zip(["loss", "env", "both"], X):
        xt, xv = xy(x, tr, te)
        sc = StandardScaler().fit(xt)
        u["ridge_" + name] = (
            Ridge(alpha=10.0).fit(sc.transform(xt), y[tr]).predict(sc.transform(xv))
        )
        losses = np.zeros(2)
        for it, va in inn:
            a, b = xy(x, it, va)
            for j, dp in enumerate([2, 5]):
                losses[j] += np.square(y[va] - cart(a, y[it], b, dp)).sum()
        depth = [2, 5][np.argmin(losses)]
        u["rf_" + name] = cart(xt, y[tr], xv, depth)
        u["depth_" + name] = depth
    return pd.DataFrame(u)


def fit(cohort, nworkers=9):
    folds = pd.read_csv(data / "design" / (cohort + "_folds.csv"))[
        ["split_id", "repeat", "fold", "buffer_km"]
    ]
    pa = pd.read_parquet(workdir / (cohort + "_pa.parquet"))
    with ProcessPoolExecutor(
        max_workers=nworkers, initializer=init, initargs=(cohort,)
    ) as pool:
        for target in tasks[cohort]:
            fn = workdir / ("pred_" + cohort + "_" + target + ".parquet")
            print("Running", cohort, target, "n=", len(pa), flush=True)
            z = list(pool.map(work, [(i, target) for i in range(200)], chunksize=2))
            p = pd.concat(z, ignore_index=True).merge(
                folds, on="split_id", validate="m:1"
            )
            assert (
                len(p) == len(pa) * 40
                and p.groupby(["pa_id", "buffer_km", "repeat"]).size().eq(1).all()
            )
            p.to_parquet(fn, index=False)
            ref = pd.read_parquet(data / "prediction" / fn.name)
            pd.testing.assert_frame_equal(
                p, ref, check_dtype=False, check_exact=False, rtol=1e-8, atol=1e-8
            )


if __name__ == "__main__":
    for c in sys.argv[2:]:
        fit(c, int(sys.argv[1]))

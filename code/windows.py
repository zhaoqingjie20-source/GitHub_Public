"""Annual windows and protected-area categories, using common spatial resamples."""

from base import *

p = pd.read_parquet(workdir / "carbon_pa.parquet")
groups = []
slopes = []
for off in [0, 0.5]:
    M, ix = draws(p, off)

    def boot(w, v):
        vals = v[w]
        mat = np.zeros((M.shape[1], vals.shape[1]))
        np.add.at(mat, ix[w], vals)
        out = (M @ mat) / (M @ np.bincount(ix[w], minlength=M.shape[1]))[:, None]
        return np.vstack([vals.mean(axis=0), out])

    both = p[["d2015", "d2024", "change"]].to_numpy()
    comp = {}
    for k in ["NR", "NAP", "exclude_NP", "all"]:
        flag = (
            (p.type == k)
            if k in ["NR", "NAP"]
            else (p.type != "NP")
            if k == "exclude_NP"
            else p.type.notna()
        ).to_numpy()
        comp[k] = [int(flag.sum()), int(p.pairs[flag].sum()), boot(flag, both)]
    comp["NR_minus_NAP"] = [None, None, comp["NR"][2] - comp["NAP"][2]]
    for k, (n, tot, v) in comp.items():
        for i, key in enumerate(["d2015", "d2024", "change"]):
            groups.append(
                [off, k, n, tot, key, v[0, i], *np.quantile(v[1:, i], [0.025, 0.975])]
            )
    for start, end in [
        (2015, 2024),
        (2015, 2023),
        (2015, 2022),
        (2015, 2021),
        (2017, 2021),
    ]:
        col = ["d" + str(y) for y in range(start, end + 1)]
        X = boot(p.type.notna().to_numpy(), p[col].to_numpy())
        t = np.arange(X.shape[1])
        t = t - t.mean()
        ols = (X @ t) / (t @ t)
        sen = np.median(
            np.column_stack(
                [(X[:, j] - X[:, i]) / (j - i) for j in range(len(t)) for i in range(j)]
            ),
            axis=1,
        )
        for nm, v in [("OLS", ols), ("Theil-Sen", sen)]:
            slopes.append(
                [off, start, end, nm, v[0], *np.quantile(v[1:], [0.025, 0.975])]
            )
z = pd.DataFrame(
    groups, columns="offset category n_pa n_pairs outcome estimate lo hi".split()
)

save(z, "S4_types")
v = pd.DataFrame(slopes, columns="offset start end method estimate lo hi".split())
save(v, "S3_windows")

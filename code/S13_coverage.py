"""Reproduce Supplementary Table 13 using 2015 and 2024 on the same forest footprint."""

from pathlib import Path
import pandas as pd
import numpy as np

METRICS = ["d2015", "density", "change", "loss"]
KEYS = ["pa_id", "pair_id"]


def collapse(x):
    """Average within each protected area, using the same pair weights for both sides."""
    w = x.mass / x.mass.groupby(x.pa_id).transform("sum")
    return x[METRICS].mul(w, axis=0).groupby(x.pa_id).sum()


def compute(data, blocks, seed=20261214, n_draws=10000):
    assert data.pair_id.is_unique and data.mass.min() > 0
    assert np.isfinite(data[METRICS]).all().all()
    hist = data.loc[data.historical.astype(bool)]
    assert (len(data), data.pa_id.nunique(), len(hist), hist.pa_id.nunique()) == (
        110096,
        1768,
        29978,
        652,
    )
    all_areas, limited = collapse(data), collapse(hist)
    rows, results = [], {}

    def report(sample, point, draws, n_pa, n_pairs, n_blocks):
        ci = np.quantile(draws, [0.025, 0.975], axis=0)
        for j, name in enumerate(METRICS):
            rows.append(
                dict(
                    sample=sample,
                    n_pa=n_pa,
                    n_pairs=n_pairs,
                    blocks=n_blocks,
                    metric=name,
                    estimate=point[j],
                    low=ci[0, j],
                    high=ci[1, j],
                )
            )
        results[sample] = (point, draws)

    for block_label, areas in [("restricted", limited), ("carbon", all_areas)]:
        idx = blocks.loc[areas.index, "block_" + block_label].to_numpy(int)
        B = idx.max() + 1
        np.testing.assert_array_equal(np.unique(idx), np.arange(B))
        draw = np.random.default_rng(seed).multinomial(
            B, np.full(B, 1 / B), size=n_draws
        )
        present = areas.index.isin(limited.index)
        groups = (
            {"restricted": present}
            if block_label == "restricted"
            else {
                "all": np.ones(len(areas), bool),
                "same_areas": present,
                "remaining_areas": ~present,
            }
        )
        for sample, keep in groups.items():
            sub = areas.loc[keep]
            totals = np.zeros((B, len(METRICS)))
            np.add.at(totals, idx[keep], sub.to_numpy())
            denom = draw @ np.bincount(idx[keep], minlength=B)
            assert (denom > 0).all()
            est = (draw @ totals) / denom[:, None]
            n_pairs = (
                len(hist)
                if sample == "restricted"
                else int(data.pa_id.isin(sub.index).sum())
            )
            report(sample, sub.mean().to_numpy(), est, len(sub), n_pairs, B)
    outside, inside = results["remaining_areas"], results["same_areas"]
    report(
        "remaining_minus_same",
        outside[0] - inside[0],
        outside[1] - inside[1],
        len(all_areas),
        len(data),
        B,
    )
    return pd.DataFrame(rows)


def run(base):
    pairs = pd.read_parquet(
        base / "data/pairs.parquet",
        columns=KEYS + ["mass", "historical", "T_loss", "C_loss"],
    )
    carbon = pd.read_parquet(
        base / "data/carbon.parquet",
        columns=["pair_id", "T_d_2015", "C_d_2015", "T_d_2024", "C_d_2024"],
    )
    data = pairs.merge(carbon, on="pair_id", validate="1:1")
    data["loss"] = data.C_loss - data.T_loss
    data["d2015"] = data.T_d_2015 - data.C_d_2015
    data["density"] = data.T_d_2024 - data.C_d_2024
    data["change"] = data.density - data.d2015
    blocks = pd.read_csv(base / "data/blocks.csv", dtype={"pa_id": str}).set_index(
        "pa_id"
    )
    return compute(data, blocks)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    out = run(root)
    dest = root / "results/S13_coverage.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(dest, index=False)
    print(out[out.metric == "change"].to_string(index=False))

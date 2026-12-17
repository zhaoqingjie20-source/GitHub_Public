"""Carbon-density trajectories in pairs with no persistent forest loss on either side."""

from pathlib import Path

import numpy as np
import pandas as pd


def calculate(root):
    """Apply the pair restriction before renormalizing weights within each area."""
    data = Path(root) / "data"
    names = ["pa_id", "pair_id", "T_lost_ha", "C_lost_ha", "mass"]
    pairs = pd.read_parquet(data / "pairs.parquet", columns=names)
    eligible = pairs.loc[(pairs.T_lost_ha == 0) & (pairs.C_lost_ha == 0)]
    columns = ["T_d_2015", "T_d_2024", "C_d_2015", "C_d_2024"]
    carbon = pd.read_parquet(data / "carbon.parquet", columns=["pair_id"] + columns)
    d = eligible.merge(carbon, how="left", on="pair_id", validate="1:1")
    assert len(d) == 45314 and d.pa_id.nunique() == 1330
    assert d.mass.gt(0).all() and np.isfinite(d[columns].to_numpy()).all()

    weights = d.mass / d.mass.groupby(d.pa_id).transform("sum")
    means = d[columns].mul(weights, axis=0).groupby(d.pa_id, sort=True).sum()
    means["D_d_2015"] = means.T_d_2015 - means.C_d_2015
    means["D_d_2024"] = means.T_d_2024 - means.C_d_2024
    for group in ("T", "C", "D"):
        means[f"{group}_change"] = means[f"{group}_d_2024"] - means[f"{group}_d_2015"]
    names = [f"{group}_{metric}" for group in ("T", "C", "D")
             for metric in ("d_2015", "d_2024", "change")]
    means = means[names]
    point = means.mean(axis=0).to_numpy()
    labels = pd.read_csv(data / "blocks.csv", index_col="pa_id")
    rows = []
    for offset, block, seed in [(0.0, "block_carbon", 20261214),
                                (0.5, "block_carbon_shift", 20261219)]:
        # Keep each protected area's original carbon block for all variables.
        ids = labels.loc[means.index, block]
        assert ids.notna().all()
        sums = means.groupby(ids, sort=True).sum()
        counts = means.groupby(ids, sort=True).size().to_numpy()
        n = len(sums)
        draws = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=10000)
        boot = (draws @ sums.to_numpy()) / (draws @ counts)[:, None]
        lo, hi = np.quantile(boot, [0.025, 0.975], axis=0)
        for i, metric in enumerate(names):
            rows.append((offset, len(means), len(d), n, metric, point[i], lo[i], hi[i]))
    return pd.DataFrame(rows, columns=["offset", "n_pa", "n_pairs", "blocks",
                                      "metric", "estimate", "lo", "hi"])


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    output = root / "results/supplementary/no_loss.csv"
    output.parent.mkdir(exist_ok=True, parents=True)
    result = calculate(root)
    expected = pd.read_csv(root / "source/supplementary/no_loss.csv")
    pd.testing.assert_frame_equal(result, expected, check_dtype=False,
                                  check_exact=False, atol=1e-8, rtol=1e-8)
    result.to_csv(output, index=False)

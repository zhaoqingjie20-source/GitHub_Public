"""Check carbon accounting and selection arithmetic in the aggregate tables."""

from pathlib import Path

import numpy as np
import pandas as pd

SOURCE = Path(__file__).resolve().parents[1] / "source"


def check():
    main = SOURCE / "main"
    supp = SOURCE / "supplementary"
    annual = pd.read_csv(main / "Fig2ab_annual.csv").pivot(
        index="year", columns="series", values="estimate"
    )
    accounting = pd.read_csv(main / "Fig2c_carbon.csv").set_index("metric").estimate
    shares = pd.read_csv(main / "Fig2c_shares.csv").iloc[0]
    assert annual.index.tolist() == list(range(2015, 2025))
    np.testing.assert_allclose(annual.Protected - annual.Control, annual.Difference)
    np.testing.assert_allclose(annual.at[2024, "Difference"] - annual.at[2015, "Difference"],
                               accounting.change)
    np.testing.assert_allclose(accounting.area_term + accounting.density_term, accounting.amount)
    np.testing.assert_allclose(accounting.density_term / accounting.amount * 100, shares.share_pct)

    counts = pd.read_csv(main / "Fig2d_counts.csv").set_index("group").n_pa
    paths = pd.read_csv(supp / "trajectory_paths.csv")
    single = paths[(paths.start.astype(str) == "2015") & (paths.offset == 0)]
    for r in single.itertuples():
        if r.group in counts:
            assert r.count == counts[r.group]
        if r.parent in counts:
            assert r.denominator == counts[r.parent]
    np.testing.assert_allclose(100 * paths["count"] / paths.denominator, paths.percent)
    by_region = pd.read_csv(supp / "regional.csv")
    subset = by_region.query("cohort == 'carbon' & x == 'loss' & y == 'change'")
    assert subset.groupby("offset").eco.nunique().to_dict() == {0: 14, 0.5: 14}

    lists = pd.read_csv(main / "Fig5a_coverage.csv")
    np.testing.assert_array_equal(lists.hits + lists.miss, lists.quota)
    np.testing.assert_allclose(lists.coverage, 100 * lists.hits / lists.quota)
    print(f"Mean 2015–2024 change in the carbon-density gap: {accounting.change:.5f} Mg C/ha")
    print(f"Protected areas with lower loss: {counts.lower_loss:,} of {counts['all']:,}")


if __name__ == "__main__":
    check()

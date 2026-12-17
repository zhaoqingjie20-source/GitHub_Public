"""Shared analysis definitions and spatial block resampling."""

from pathlib import Path
import os

for field in [
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
]:
    os.environ[field] = "1"
import numpy as np, pandas as pd

root = Path(__file__).resolve().parent.parent
data = root / "data"
res = root / "results"
workdir = res / "derived"
for out in (res, workdir):
    out.mkdir(exist_ok=True)
keys = ["pa_id", "pair_id"]
block_table = pd.read_csv(data / "blocks.csv", index_col="pa_id")


def blocks(p, cohort):
    """Attach precomputed 200 km block labels for the two origins."""
    for suffix in ("", "_shift"):
        p["block" + suffix] = p.pa_id.map(block_table["block_" + cohort + suffix])
        assert p["block" + suffix].notna().all()
    return p


cov = "DEM Slope_log1p Temperature Precipitation Population_log1p DistanceCity DistanceRoad TravelTime Soil_PC1 Soil_PC2 BDOD_0_30 PH_0_30 Sand_0_30 SOC_0_30 clcd_forest_2000_fraction".split()
env = ["env_" + v for v in cov]
loss = "loss"
years = range(2015, 2025)
tasks = {
    "carbon": ["amount", "density", "change"],
    "gpp": ["gpp", "cv"],
    "gedi": ["fhd"],
    "joint": ["amount", "density", "change", "gpp", "cv", "fhd"],
}


def cut(d, n=5):
    return d[d.groupby("pa_id").pair_id.transform("size") >= n].copy()


def summary(d, cols):
    assert d.pair_id.is_unique and np.isfinite(d[cols].to_numpy(float)).all()
    weights = d.mass / d.mass.groupby(d.pa_id).transform("sum")
    g = d[cols].astype(float).mul(weights, axis=0).groupby(d.pa_id, sort=True).sum()
    g["pairs"] = d.groupby("pa_id").size()
    g["type"] = d.groupby("pa_id").T_pa_type.first()
    g["eco"] = (
        d.groupby(["pa_id", "eco"])
        .mass.sum()
        .reset_index()
        .sort_values(["pa_id", "mass", "eco"], ascending=[True, False, True])
        .drop_duplicates("pa_id")
        .set_index("pa_id")
        .eco
    )
    return g.reset_index()


def draws(pa, off=0.0, seed=20261214, N=10000):
    assert off in (0.0, 0.5)
    # Compacting the occupied labels preserves their original order for every subset.
    u, ix = np.unique(
        pa["block_shift" if off else "block"].to_numpy(int), return_inverse=True
    )
    b = len(u)
    mult = np.random.default_rng(seed + int(10 * off)).multinomial(
        b, np.full(b, 1 / b), size=N
    )
    return mult, ix


def mean_ci(pa, cols, off=0.0):
    mult, ix = draws(pa, off)
    total = mult @ np.bincount(ix)
    X = pa[cols].to_numpy(float)
    groups = np.zeros((mult.shape[1], len(cols)))
    np.add.at(groups, ix, X)
    dist = (mult.astype(float) @ groups) / total[:, None]
    lo, hi = np.quantile(dist, [0.025, 0.975], axis=0)
    return pd.DataFrame(
        dict(
            metric=cols,
            n_pa=len(pa),
            n_pairs=int(pa.pairs.sum()),
            blocks=mult.shape[1],
            offset=off,
            estimate=X.mean(axis=0),
            low=lo,
            high=hi,
        )
    ), dist


def save(d, name):
    d.to_csv(res / (name + ".csv"), index=False, encoding="utf-8-sig")

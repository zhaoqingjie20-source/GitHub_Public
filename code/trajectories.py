"""Estimate carbon-density trajectories and conditional frequencies for Fig. 2 and the SI."""

from pathlib import Path
import os

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd


YEARS = np.arange(2015, 2025)
WINDOWS = ((1, "2015", "2024"), (3, "2015-2017", "2022-2024"))


def read_areas(root, sample):
    """Use the derived area table when available, otherwise the supplied area means."""
    derived = root / "results" / "derived" / f"{sample}_pa.parquet"
    if derived.is_file():
        areas = pd.read_parquet(derived)
    else:
        areas = pd.read_csv(root / "source" / "areas" / f"{sample}.csv")
    areas = areas.set_index("pa_id", verify_integrity=True).sort_index()
    labels = pd.read_csv(root / "data" / "blocks.csv", index_col="pa_id")
    for suffix in ("", "_shift"):
        areas["block" + suffix] = labels.loc[areas.index, "block_" + sample + suffix]
    return areas


def spatial_totals(frame, columns, offset):
    """Use the same block draws across years, sides and all subsets of the sample."""
    labels = frame["block_shift" if offset else "block"]
    if labels.isna().any():
        raise ValueError("Missing block labels")
    ids, ix = np.unique(labels.to_numpy(int), return_inverse=True)
    n = len(ids)
    rng = np.random.default_rng(20261214 + int(10 * offset))
    m = rng.multinomial(n, np.full(n, 1 / n), size=10000)
    x = pd.DataFrame(columns).astype(float)
    by_block = np.zeros((n, len(x.columns)))
    np.add.at(by_block, ix, x.to_numpy())
    # Row zero holds the point estimate, followed by the paired block resamples.
    sums = np.vstack([by_block.sum(axis=0), m @ by_block])
    return dict(zip(x.columns, sums.T)), n


def interval(values):
    """Take percentiles over the resamples with nonzero denominators."""
    valid = values[1:][np.isfinite(values[1:])]
    lo, hi = np.quantile(valid, [0.025, 0.975]) if len(valid) else (np.nan, np.nan)
    return float(values[0]), lo, hi, len(valid)


def ratio(top, bottom):
    return np.divide(top, bottom, where=bottom != 0, out=np.full_like(top, np.nan))


def annual_arrays(areas):
    t, c = [areas[[f"{s}_d_{y}" for y in YEARS]].to_numpy(float) for s in "TC"]
    if not (np.isfinite(t).all() and np.isfinite(c).all() and
            np.isfinite(areas.loss).all()):
        raise ValueError("The fixed-footprint series must have complete observations")
    d = areas[[f"d{y}" for y in YEARS]].to_numpy(float)
    np.testing.assert_allclose(t - c, d, rtol=1e-10, atol=1e-10)
    return t, c, d


def window_metrics(t, c, d, width):
    def endpoints(x):
        return x[:, :width].mean(axis=1), x[:, -width:].mean(axis=1)

    t0, t1 = endpoints(t)
    c0, c1 = endpoints(c)
    d0, d1 = endpoints(d)
    return dict(
        protected_start=t0, protected_end=t1, control_start=c0, control_end=c1,
        gap_start=d0, gap_end=d1, protected_change=t1 - t0,
        control_change=c1 - c0, gap_change=d1 - d0,
    )


def path_groups(areas, x, d, width):
    """Define the parent set separately for each proportion."""
    low = areas.loss.to_numpy() > 0
    early, late = x["gap_start"] > 0, x["gap_end"] > 0
    both = low & early & late
    shift, dt, dc = (x[k] for k in ("gap_change", "protected_change", "control_change"))
    narrower = both & (shift < 0)
    pathways = {
        "protected_down_control_up": narrower & (dt < 0) & (dc > 0),
        "both_down": narrower & (dt < 0) & (dc < 0),
        "both_up": narrower & (dt > 0) & (dc > 0),
        "one_side_unchanged": narrower & ((dt == 0) | (dc == 0)),
    }
    np.testing.assert_array_equal(sum(v.astype(int) for v in pathways.values()),
                                  narrower.astype(int))
    groups = dict(
        all=np.ones(len(areas), dtype=bool),
        lower_loss=low,
        positive_start=low & early,
        nonpositive_start=low & ~early,
        positive_end=low & late,
        positive_both=both,
        positive_to_nonpositive=low & early & ~late,
        nonpositive_to_positive=low & ~early & late,
        nonpositive_both=low & ~early & ~late,
        narrower=narrower,
        wider=both & (shift > 0),
        unchanged=both & (shift == 0),
        **pathways,
    )
    comparisons = [
        ("lower_loss", "all"),
        ("positive_start", "lower_loss"), ("nonpositive_start", "lower_loss"),
        ("positive_end", "lower_loss"),
        ("positive_both", "positive_start"),
        ("positive_to_nonpositive", "positive_start"),
        ("nonpositive_to_positive", "nonpositive_start"),
        ("nonpositive_both", "nonpositive_start"),
        ("narrower", "positive_end"), ("narrower", "positive_both"),
        ("wider", "positive_both"), ("unchanged", "positive_both"),
        *((key, "narrower") for key in pathways),
    ]
    if width == 1:
        groups["positive_every_year"] = low & (d > 0).all(axis=1)
        comparisons.append(("positive_every_year", "positive_start"))
    return groups, comparisons


def calculate(areas, common):
    """Compare single-year endpoints with averages over the first and final three years."""
    if not common.index.isin(areas.index).all():
        raise ValueError("The common sample must be a subset of the carbon sample")
    paths, means = [], []
    for cohort, frame in (("carbon", areas), ("joint", common)):
        t, c, d = annual_arrays(frame)
        all_sites = np.ones(len(frame), dtype=bool)
        selections = {cohort: all_sites}
        if cohort == "carbon":
            within = frame.index.isin(common.index)
            selections.update(common_areas_all_pairs=within, other_areas=~within)
        for width, start, end in WINDOWS:
            x = window_metrics(t, c, d, width)
            columns, comparisons = {}, []
            if cohort == "carbon":
                columns, comparisons = path_groups(frame, x, d, width)
            for sample, keep in selections.items():
                columns[sample] = keep
                for metric, values in x.items():
                    columns[(sample, metric)] = np.where(keep, values, 0.0)
            for offset in (0.0, 0.5):
                sums, n_blocks = spatial_totals(frame, columns, offset)
                meta = dict(start=start, end=end, offset=offset, blocks=n_blocks)
                for group, parent in comparisons:
                    values, total = sums[group], sums[parent]
                    if np.any(columns[group] & ~columns[parent]):
                        raise ValueError("Invalid nested comparison")
                    pct, lo, hi, draws = interval(100 * ratio(values, total))
                    paths.append(dict(
                        **meta, group=group, parent=parent, count=int(values[0]),
                        denominator=int(total[0]), percent=pct, low=lo, high=hi, draws=draws,
                    ))
                estimates = {}
                for sample, keep in selections.items():
                    estimates[sample] = {
                        metric: ratio(sums[(sample, metric)], sums[sample])
                        for metric in x
                    }
                if cohort == "carbon":
                    a, b = estimates["other_areas"], estimates["common_areas_all_pairs"]
                    estimates["other_minus_common_areas"] = {
                        metric: a[metric] - b[metric] for metric in x
                    }
                    # An arithmetic partition of the mean decrease, not a causal fraction.
                    estimates[cohort]["control_share_pct"] = 100 * ratio(
                        estimates[cohort]["control_change"], -estimates[cohort]["gap_change"]
                    )
                for sample, cols in estimates.items():
                    keep = selections.get(sample, all_sites)
                    for metric, values in cols.items():
                        point, lo, hi, draws = interval(values)
                        means.append(dict(
                            **meta, sample=sample, n_pa=int(keep.sum()),
                            n_pairs=int(frame.pairs.to_numpy()[keep].sum()), metric=metric,
                            estimate=point, low=lo, high=hi, draws=draws,
                        ))
    return pd.DataFrame(paths), pd.DataFrame(means)


def run(root):
    return calculate(read_areas(root, "carbon"), read_areas(root, "joint"))


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    directory = root / "results"
    directory.mkdir(exist_ok=True)
    for label, table in zip(("trajectory_paths", "trajectory_means"), run(root)):
        table.to_csv(directory / f"{label}.csv", index=False)

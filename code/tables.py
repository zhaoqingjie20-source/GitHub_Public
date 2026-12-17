"""Recreate published tables and compare every numeric field with the supplied source data."""

from base import *


def load(name):
    return pd.read_csv(res / (name + ".csv"))


def write_table(folder, name, frame):
    dest = res / folder
    dest.mkdir(exist_ok=True)
    ref = pd.read_csv(root / "source" / folder / f"{name}.csv")
    dataset = frame.reset_index(drop=True)
    # Check independently of the presentation order of the samples.
    path = dest / f"{name}.csv"
    dataset.to_csv(path, index=False)
    obs = pd.read_csv(path)
    assert set(obs) == set(ref), (name, set(obs) ^ set(ref))
    obs = obs[ref.columns]
    assert len(obs) == len(ref), (name, len(obs), len(ref))
    sortcols = [c for c in ref if not pd.api.types.is_float_dtype(ref[c])]

    def ordered(frame):
        if sortcols:
            return frame.sort_values(sortcols, kind="stable", ignore_index=True)
        return frame

    try:
        pd.testing.assert_frame_equal(
            ordered(ref),
            ordered(obs),
            check_dtype=False,
            check_exact=False,
            rtol=1e-8,
            atol=1e-8,
        )
    except AssertionError as e:
        raise ValueError(f"Numerical comparison failed in {folder}/{name}.csv") from e


def supplementary():
    names = [
        "means",
        "error",
        "prediction",
        "lists",
        "assoc",
        "regional",
        "trends",
        "directions",
    ]
    for name in names:
        z = pd.concat(
            [
                load(t + "_" + name)
                for t in tasks
                if name not in ["trends", "directions"] or t in ["carbon", "joint"]
            ]
        )
        if name == "regional":
            z = z.drop(
                columns=[
                    "r_within",
                    "regions",
                    "adjusted",
                    "within_draws",
                    "within_lo",
                    "within_hi",
                ]
            )
        save(z, name)
    for name in names + [
        "aux_classes",
        "aux_contrasts",
        "aux_coverage95",
        "aux_paired",
        "aux_purity",
        "aux_threshold",
        "aux_weight_and_minimum_pairs",
        "annual_coverage",
        "balance_15",
        "Carbon_on_restricted_pairs",
        "gpp_pair_calibration",
        "L4B_cross_section",
        "L4B_weight_sensitivity",
        "pa_rank",
        "pa_regression",
        "split_summary",
        "S3_windows",
        "S4_types",
        "S13_coverage",
        "SFig2",
        "trajectory_means",
        "trajectory_paths",
    ]:
        write_table("supplementary", name, load(name))
    print("Supplementary tables verified")


def main_tables():
    def table(name, frame):
        write_table("main", name, frame)

    means = load("means").query("offset==0")
    a = means[means.cohort == "carbon"].set_index("metric")
    table("Fig1bc_loss", a.loc[["T_loss", "C_loss", "loss"]].reset_index())
    table("Fig1d_matching", load("Fig1d_matching"))
    table(
        "Fig2c_carbon",
        a.loc[
            ["T_q", "C_q", "area_term", "density_term", "amount", "change"]
        ].reset_index(),
    )
    table(
        "Fig2c_direction_counts",
        load("aux_classes").query("cohort=='carbon' and exposure=='fraction'"),
    )
    table("Fig2c_shares", load("aux_shares").query("cohort=='carbon'"))
    annual = []
    for y in years:
        for name, field in zip(
            ["Protected", "Control", "Difference"], [f"T_d_{y}", f"C_d_{y}", f"d{y}"]
        ):
            r = a.loc[field]
            annual.append(
                dict(
                    year=y,
                    series=name,
                    estimate=r.estimate,
                    low=r.low,
                    high=r.high,
                    n_pa=r.n_pa,
                    n_pairs=r.n_pairs,
                )
            )
    table("Fig2ab_annual", pd.DataFrame(annual))
    table("Fig2b_trends", load("carbon_trends").query("offset==0 and year_end==2024"))
    paths = load("trajectory_paths")
    primary = paths[(paths.start.astype(str) == "2015") & (paths.offset == 0)]
    assert primary.groupby("group")["count"].nunique().eq(1).all()
    counts = primary.drop_duplicates("group").set_index("group")["count"].to_dict()
    counts["all"] = int(a.at["change", "n_pa"])
    order = [
        "all", "lower_loss", "positive_start", "nonpositive_start", "positive_both",
        "positive_to_nonpositive", "nonpositive_to_positive", "nonpositive_both",
        "narrower", "wider",
    ]
    table("Fig2d_counts", pd.DataFrame({"group": order, "n_pa": [counts[g] for g in order]}))
    table(
        "Results2_group_comparison",
        load("S4_types").query("offset==0 and category in ['NR','NAP','NR_minus_NAP']"),
    )
    table("Fig3de_means", means.query("cohort=='gpp' and metric in ['gpp','cv']"))
    table(
        "Fig3g_paired_comparison",
        load("aux_paired").query("cohort=='carbon' and offset==0"),
    )
    primary = ["carbon", "gpp", "gedi"]
    for t in primary:
        p = pd.read_parquet(workdir / f"{t}_pa.parquet")
        cols = ["loss"] + tasks[t] + (["T_loss", "C_loss"] if t == "carbon" else [])
        table("sites_" + t, p[cols].sample(frac=1, random_state=217 + len(p)))
    assoc = load("assoc").rename(columns={"y": "target"})
    table(
        "Fig3_Fig4_correlations",
        assoc[
            (assoc.offset == 0)
            & (assoc.x == "loss")
            & (~assoc.adjusted)
            & assoc.target.isin(tasks["joint"])
        ],
    )
    table(
        "Fig4_predictions",
        load("prediction").query("offset==0 and cohort in @primary and km==200"),
    )
    table("Fig5a_coverage", load("lists").query("offset==0 and cohort in @primary"))
    table("Fig5b_directions", load("carbon_directions"))
    table(
        "Fig5b_summary", load("split_summary").query("cohort=='carbon' and offset==0")
    )
    print("Main figure tables verified")


if __name__ == "__main__":
    supplementary()
    main_tables()

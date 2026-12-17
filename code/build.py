"""Construct the four analytical samples from the matched-pair tables."""

from base import *


def productivity(pairs):
    years = np.arange(2001, 2025)
    annual = []
    flags = []
    for side in "TC":
        d = (
            pd.read_parquet(data / f"gpp_{side}.parquet")
            .set_index("pair_id")
            .loc[pairs.pair_id]
        )
        g = d[[f"gpp_{year}_kgC_m2_yr" for year in years]].to_numpy(float)
        f = d[[f"gpp_valid_fraction_{year}" for year in years]].to_numpy(float)
        annual.append(g)
        flags.append(np.isfinite(g) & np.isfinite(f) & (f >= 0.5))
    common = flags[0] & flags[1]
    n = common.sum(axis=1)
    valid = n >= 20
    for g in annual:
        valid &= np.where(common, g, 0).sum(axis=1) > 0
    result = pairs.loc[valid, keys].copy()
    result["n_years"] = n[valid]
    min5 = valid & (pd.Series(valid).groupby(pairs.pa_id).transform("sum").values >= 5)
    coverage = []
    for j, y in enumerate(years):
        coverage.append(
            dict(
                year=y,
                T_cells=flags[0][:, j].sum(),
                C_cells=flags[1][:, j].sum(),
                pairs_both=common[:, j].sum(),
                pairs_eligible=common[valid, j].sum(),
                pairs_min5=common[min5, j].sum(),
                pa_min5_with_data=pairs.loc[common[:, j] & min5, "pa_id"].nunique(),
            )
        )
    save(pd.DataFrame(coverage), "annual_coverage")
    # A pair shares one time mask. SD uses n-1 and CV uses the original mean.
    mask = common[valid]
    t = (
        years[None, :]
        - np.nanmean(np.where(mask, years[None, :], np.nan), axis=1)[:, None]
    )
    t = np.where(mask, t, 0.0)
    for side, g in zip("TC", annual):
        x = np.where(mask, g[valid] * 1000, np.nan)
        mu = np.nanmean(x, axis=1)
        slope = np.nansum(t * (x - mu[:, None]), axis=1) / (t * t).sum(axis=1)
        residual = x - mu[:, None] - slope[:, None] * t
        sd = np.sqrt(np.nansum(residual**2, axis=1) / (mask.sum(axis=1) - 1))
        result[side + "_gpp"] = mu
        result[side + "_sd"] = sd
        result[side + "_cv"] = sd / mu * 100
    for h in ["gpp", "sd", "cv"]:
        result[h] = result["T_" + h] - result["C_" + h]
    return result[
        keys
        + ["n_years", "gpp", "sd", "cv"]
        + [s + "_" + h for s in "TC" for h in ["gpp", "sd", "cv"]]
    ]


def carbon(pairs):
    z = pairs[keys].merge(
        pd.read_parquet(data / "carbon.parquet"), validate="1:1", on="pair_id"
    )
    for side in "TC":
        z[side + "_q"] = pairs[side + "_ret_ha"] / pairs[side + "_base_ha"]
        for var in ["ret_ha", "base_ha"]:
            z[side + "_" + var] = pairs[side + "_" + var]
    for y in years:
        z[f"d{y}"] = z[f"T_d_{y}"] - z[f"C_d_{y}"]
    z["density"] = z.d2024
    z["change"] = z.d2024 - z.d2015
    z["initialmean"] = (z.T_d_2015 + z.C_d_2015) / 2
    z["fraction"] = z.T_q - z.C_q
    z["T_amount"] = z.T_q * z.T_d_2024
    z["C_amount"] = z.C_q * z.C_d_2024
    z["amount"] = z.T_amount - z.C_amount
    z["area_term"] = z.fraction * (z.T_d_2024 + z.C_d_2024) / 2
    z["density_term"] = z.density * (z.T_q + z.C_q) / 2
    np.testing.assert_allclose(z.area_term + z.density_term, z.amount, atol=1e-11)
    fields = [s + "_" + f for s in "TC" for f in ["q", "ret_ha", "base_ha"]]
    for y in years:
        fields.extend([f"T_d_{y}", f"C_d_{y}", f"d{y}"])
    return z[
        keys
        + fields
        + [
            "density",
            "change",
            "initialmean",
            "fraction",
            "T_amount",
            "C_amount",
            "amount",
            "area_term",
            "density_term",
        ]
    ]


def build():
    x = pd.read_parquet(data / "pairs.parquet")
    assert (
        len(x) == 110096
        and x.pa_id.nunique() == 1768
        and x.pair_id.is_unique
        and x.mass.min() > 0
    )
    np.testing.assert_allclose(
        x.mass, 1e6 * x.T_pa_coverage * x.T_clcd_forest_frac, atol=1e-5
    )
    for s in "TC":
        result = 100 * (x[s + "_lost_ha"] / x[s + "_base_ha"])
        np.testing.assert_allclose(result, x[s + "_loss"], atol=1e-12)
        x[s + "_loss"] = result
    x["loss"] = x.C_loss - x.T_loss
    for v in cov:
        col = "clcd_forest_frac" if v == cov[-1] else v
        x["env_" + v] = (x["T_" + col].astype(float) + x["C_" + col].astype(float)) / 2
    f = x[keys].merge(
        pd.read_parquet(data / "fhd.parquet"), on="pair_id", validate="1:1"
    )
    f = f.loc[(f.T_cov >= 0.5) & (f.C_cov >= 0.5)].dropna().copy()
    f["fhd"] = f.T_fhd - f.C_fhd
    tables = {"carbon": carbon(x), "gedi": f, "gpp": productivity(x)}
    expected = {
        "carbon": (1768, 110096),
        "gpp": (938, 74599),
        "gedi": (1029, 42002),
        "joint": (621, 28633),
    }
    common = ["loss", "T_loss", "C_loss"]
    for tag in tasks:
        d = x[keys + ["mass", "eco", "T_pa_type"] + common + env]
        features = []
        for name in tables if tag == "joint" else [tag]:
            inp = tables[name]
            d = d.merge(inp, how="inner", on=keys, validate="1:1")
            features += list(inp.drop(columns=keys).columns)
        d[keys + ["mass"] + common + features].to_parquet(
            workdir / f"{tag}_eligible.parquet", index=False
        )
        main = d if tag == "carbon" else cut(d)
        p = summary(main, common + features + env)
        assert (len(p), len(main)) == expected[tag]
        ref = pd.read_csv(root / "source/areas" / f"{tag}.csv")
        pd.testing.assert_frame_equal(
            p, ref, check_dtype=False, check_exact=False, atol=1e-10, rtol=1e-10
        )
        blocks(p, tag).to_parquet(workdir / f"{tag}_pa.parquet", index=False)
        print(f"{tag}: {len(p):,} areas, {len(main):,} pairs", flush=True)


if __name__ == "__main__":
    build()

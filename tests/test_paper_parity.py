"""Paper-parity gate: reproduce the published results of the India NTL convergence study.

"Regional growth, convergence, and spatial spillovers in India: A reproducible view
from outer space" (Mendez, Kabiraj & Li, REGION 2026; replication repository
quarcs-lab/project2025s-py). The published values are those of the accepted
manuscript:

- **Table 2** — unconditional and conditional convergence, Models 1-4, OLS (HC1) vs the
  spatial Durbin model (direct / indirect / total impacts of the initial level, with
  Monte-Carlo standard errors) and AIC;
- **Table 3** — the implied speeds of convergence and half-lives, from the totals;
- **Table 4** — the Model 4 SDM impacts under seven spatial weights matrices;
- **Fig. 2** — the unconditional scatter (slope, R², speed, half-life);
- the **σ-convergence** result — the cross-district standard deviation of log
  per-capita luminosity falls from 1.09 (1996) to 0.95 (2010), a 13.5% reduction.

The paper's dependent variable is the annualized per-capita NTL growth 1996-2010
(T = 14) regressed on the initial (log) per-capita NTL; ``load_india()`` carries that
series as ``ntl_pc`` (1996 and 2010), so the public functions reproduce the paper from
the shipped data with no reshaping. Point estimates are checked against the published
3-decimal values (within 5e-4), Monte-Carlo standard errors within 1e-3, AIC within 1.
"""

from __future__ import annotations

import numpy as np
import pytest
import statsmodels.api as sm

from geometrics.convergence import (
    analyze_beta_convergence,
    analyze_sigma_convergence,
    compare_beta_convergence,
    growth_cross_section,
)
from geometrics.spatial_models import analyze_spatial_model_by_weights
from geometrics.weights import make_weights

pytestmark = pytest.mark.network

#: The paper's growth horizon: 1996 -> 2010.
HORIZON = 14.0

#: The 16 conditional controls of Models 3 and 4 (geometrics names).
CONTROLS = [
    "agri_suitability",
    "rainfall",
    "malaria",
    "temperature",
    "ruggedness",
    "dist_coast",
    "latitude",
    "rural_share",
    "log_pop_density",
    "sc_share",
    "st_share",
    "work_share",
    "literacy_share",
    "higher_edu_share",
    "electricity_share",
    "log_paved_roads",
]

#: Model -> (controls, fixed effects).
SPECS = {
    "Model 1": (None, None),
    "Model 2": (None, "state"),
    "Model 3": (CONTROLS, None),
    "Model 4": (CONTROLS, "state"),
}

#: Published Table 2: (estimate, standard error) per model, estimator and effect.
TABLE_2 = {
    "Model 1": {
        "ols": {"total": (-0.020, 0.002)},
        "sdm": {
            "direct": (-0.021, 0.002),
            "indirect": (-0.001, 0.006),
            "total": (-0.022, 0.006),
        },
    },
    "Model 2": {
        "ols": {"total": (-0.022, 0.003)},
        "sdm": {
            "direct": (-0.021, 0.002),
            "indirect": (-0.001, 0.005),
            "total": (-0.022, 0.005),
        },
    },
    "Model 3": {
        "ols": {"total": (-0.025, 0.003)},
        "sdm": {
            "direct": (-0.026, 0.002),
            "indirect": (-0.015, 0.008),
            "total": (-0.041, 0.009),
        },
    },
    "Model 4": {
        "ols": {"total": (-0.025, 0.003)},
        "sdm": {
            "direct": (-0.025, 0.002),
            "indirect": (-0.012, 0.007),
            "total": (-0.037, 0.007),
        },
    },
}

#: Published Table 2 AIC: (OLS, SDM).
TABLE_2_AIC = {
    "Model 1": (-1945, -2292),
    "Model 2": (-2409, -2468),
    "Model 3": (-2211, -2358),
    "Model 4": (-2465, -2501),
}

#: Published Table 3: speed (% per year) and half-life (years), OLS then SDM.
TABLE_3 = {
    "Model 1": ((2.3, 30), (2.6, 27)),
    "Model 2": ((2.6, 27), (2.7, 26)),
    "Model 3": ((3.0, 23), (6.2, 11)),
    "Model 4": ((3.0, 23), (5.2, 13)),
}

#: The seven weights of Table 4 (the paper's c07 construction).
TABLE_4_WEIGHTS = {
    "4 nearest neighbors": {"method": "knn", "k": 4, "crs": None},
    "6 nearest neighbors (base)": {"method": "knn", "k": 6, "crs": None},
    "8 nearest neighbors": {"method": "knn", "k": 8, "crs": None},
    "Queen contiguity": {"method": "queen"},
    "Rook contiguity": {"method": "rook"},
    "Inverse distance": {
        "method": "inverse_distance",
        "power": 1.0,
        "crs": "EPSG:7755",
    },
    "Inverse distance squared": {
        "method": "inverse_distance",
        "power": 2.0,
        "crs": "EPSG:7755",
    },
}

#: Published Table 4: (direct, se), (indirect, se), (total, se), AIC.
TABLE_4 = {
    "4 nearest neighbors": ((-0.024, 0.002), (-0.008, 0.005), (-0.032, 0.006), -2468),
    "6 nearest neighbors (base)": (
        (-0.025, 0.002),
        (-0.012, 0.007),
        (-0.037, 0.007),
        -2501,
    ),
    "8 nearest neighbors": ((-0.025, 0.002), (-0.011, 0.008), (-0.036, 0.008), -2485),
    "Queen contiguity": ((-0.025, 0.002), (-0.010, 0.005), (-0.035, 0.005), -2463),
    "Rook contiguity": ((-0.025, 0.002), (-0.009, 0.004), (-0.034, 0.005), -2469),
    "Inverse distance": ((-0.025, 0.002), (-0.016, 0.007), (-0.041, 0.008), -2486),
    "Inverse distance squared": (
        (-0.025, 0.002),
        (-0.012, 0.006),
        (-0.037, 0.006),
        -2485,
    ),
}

EST_TOL = 5e-4  # published values carry 3 decimals
SE_TOL = 1e-3  # Monte-Carlo standard errors differ by draw
AIC_TOL = 1.0


@pytest.fixture(scope="module")
def india():
    """The case-study inputs (downloaded once, cached by pooch), labels declared."""
    from geometrics._labels import set_labels
    from geometrics.data import load_india

    gdf, df, df_dict = load_india()
    return gdf, set_labels(df, df_dict, set_panel=True)


@pytest.fixture(scope="module")
def w6(india):
    """The paper's W6nn: 6 nearest neighbors on WGS84 centroids, row-standardized."""
    gdf, _ = india
    return make_weights(gdf, method="knn", k=6, crs=None)


@pytest.fixture(scope="module")
def table2(india, w6):
    """The four SDM fits of Table 2 (each carries its OLS baseline)."""
    gdf, df = india
    return {
        name: analyze_beta_convergence(
            df, "ntl_pc", controls, model="sdm", gdf=gdf, w=w6, fixed_effects=fe
        )
        for name, (controls, fe) in SPECS.items()
    }


def test_ntl_pc_growth_is_the_papers_dependent_variable(india):
    _, df = india
    cs = growth_cross_section(df, "ntl_pc")
    assert len(cs) == 520
    base = df[df["year"] == 1996][
        ["statedist", "growth_ntl_pc_9610", "log_ntl_pc_1996"]
    ]
    merged = cs.merge(base, on="statedist", validate="1:1")
    assert np.abs(merged["growth"] - merged["growth_ntl_pc_9610"]).max() < 1e-12
    # log(initial) == the paper's regressor up to the source file's storage precision
    assert np.abs(np.log(merged["initial"]) - merged["log_ntl_pc_1996"]).max() < 1e-5


def test_fig2_unconditional_scatter(india):
    _, df = india
    res = analyze_beta_convergence(df, "ntl_pc")
    base = df[df["year"] == 1996]
    # an independent OLS on the paper's own columns
    fit = sm.OLS(
        base["growth_ntl_pc_9610"].to_numpy(dtype=float),
        sm.add_constant(base["log_ntl_pc_1996"].to_numpy(dtype=float)),
    ).fit()
    assert res.horizon == HORIZON and res.n_obs == 520
    assert res.beta_total == pytest.approx(float(fit.params[1]), abs=1e-6)
    assert res.r2 == pytest.approx(float(fit.rsquared), abs=1e-5)
    # Fig. 2 annotation: slope -0.020, speed 2.3% per year, half-life ~30 years
    assert res.beta_total == pytest.approx(-0.020, abs=EST_TOL)
    assert res.speed == pytest.approx(0.023, abs=5e-4)
    assert res.half_life == pytest.approx(29.7, abs=0.05)


@pytest.mark.parametrize("model", list(SPECS))
def test_table2_matches_published(table2, model):
    res = table2[model]
    assert res.n_obs == 520
    ols = res.summary.set_index("metric")["ols"]
    total, se = TABLE_2[model]["ols"]["total"]
    assert ols["total"] == pytest.approx(total, abs=EST_TOL)
    assert ols["se_total"] == pytest.approx(se, abs=SE_TOL)
    for effect, (est, se) in TABLE_2[model]["sdm"].items():
        assert getattr(res, f"beta_{effect}") == pytest.approx(est, abs=EST_TOL)
        assert getattr(res, f"se_{effect}") == pytest.approx(se, abs=SE_TOL)
    aic_ols, aic_sdm = TABLE_2_AIC[model]
    assert ols["aic"] == pytest.approx(aic_ols, abs=AIC_TOL)
    assert res.aic == pytest.approx(aic_sdm, abs=AIC_TOL)


@pytest.mark.parametrize("model", list(SPECS))
def test_table3_speeds_and_half_lives(table2, model):
    res = table2[model]
    ols = res.summary.set_index("metric")["ols"]
    (speed_o, hl_o), (speed_s, hl_s) = TABLE_3[model]
    assert ols["speed"] * 100 == pytest.approx(speed_o, abs=0.05)
    assert ols["half_life"] == pytest.approx(hl_o, abs=0.5)
    assert res.speed * 100 == pytest.approx(speed_s, abs=0.05)
    assert res.half_life == pytest.approx(hl_s, abs=0.5)


def test_compare_beta_convergence_reproduces_tables_2_and_3(table2):
    table = compare_beta_convergence(table2)
    summary = table.summary.set_index("column")
    for model in SPECS:
        sdm = summary.loc[f"{model} · SDM"]
        for effect, (est, _se) in TABLE_2[model]["sdm"].items():
            assert sdm[effect] == pytest.approx(est, abs=EST_TOL)
        assert summary.loc[f"{model} · OLS", "total"] == pytest.approx(
            TABLE_2[model]["ols"]["total"][0], abs=EST_TOL
        )
    html = table.gt.as_raw_html()
    # the published cells, verbatim (Model 4 SDM: -0.025*** / -0.012* / -0.037***)
    for cell in ("-0.025***", "-0.012*", "-0.037***", "5.2%", "-2501"):
        assert cell in html


@pytest.fixture(scope="module")
def table4_weights(india):
    gdf, _ = india
    return {name: make_weights(gdf, **kw) for name, kw in TABLE_4_WEIGHTS.items()}


def _assert_table4_row(name, direct, indirect, total, aic):
    (d, sd), (i, si), (t, st), published_aic = TABLE_4[name]
    assert direct[0] == pytest.approx(d, abs=EST_TOL), name
    assert indirect[0] == pytest.approx(i, abs=EST_TOL), name
    assert total[0] == pytest.approx(t, abs=EST_TOL), name
    assert direct[1] == pytest.approx(sd, abs=SE_TOL), name
    assert indirect[1] == pytest.approx(si, abs=SE_TOL), name
    assert total[1] == pytest.approx(st, abs=SE_TOL), name
    assert aic == pytest.approx(published_aic, abs=AIC_TOL), name


def test_table4_with_beta_convergence_fits(india, table4_weights):
    gdf, df = india
    fits = {
        name: analyze_beta_convergence(
            df, "ntl_pc", CONTROLS, model="sdm", gdf=gdf, w=w, fixed_effects="state"
        )
        for name, w in table4_weights.items()
    }
    table = compare_beta_convergence(fits, include_ols=False)
    assert table.columns == tuple(TABLE_4)
    for row in table.summary.to_dict("records"):
        _assert_table4_row(
            row["column"],
            (row["direct"], row["se_direct"]),
            (row["indirect"], row["se_indirect"]),
            (row["total"], row["se_total"]),
            row["aic"],
        )


@pytest.fixture(scope="module")
def table4_by_weights(india, table4_weights):
    """Table 4 via analyze_spatial_model_by_weights, drawn at the paper's 10% level."""
    gdf, df = india
    cross = df[df["year"] == 1996]
    return analyze_spatial_model_by_weights(
        cross,
        "growth_ntl_pc_9610",
        ["log_ntl_pc_1996", *CONTROLS],
        gdf=gdf,
        weights=table4_weights,
        fixed_effects="state",
        period=1996,
        baseline="6 nearest neighbors (base)",
        alpha=0.10,
    )


def test_table4_with_spatial_model_by_weights(table4_by_weights):
    res = table4_by_weights
    assert res.impact_method == "exact"
    for row in res.df.to_dict("records"):
        _assert_table4_row(
            row["weights"],
            (row["direct"], row["se_direct"]),
            (row["indirect"], row["se_indirect"]),
            (row["total"], row["se_total"]),
            row["aic"],
        )


def test_sigma_convergence_matches_published(india):
    _, df = india
    res = analyze_sigma_convergence(df, "ntl_pc", method="endpoints")
    assert (res.start, res.end) == (1996.0, 2010.0)
    assert res.n_units == 520
    # "falls from 1.09 in 1996 to 0.95 in 2010, a reduction of 13.5%" (c02: 1.0934 /
    # 0.9454 to four decimals)
    assert res.std_start == pytest.approx(1.0934, abs=5e-5)
    assert res.std_end == pytest.approx(0.9454, abs=5e-5)
    assert res.std_change == pytest.approx(-0.135, abs=5e-4)


# The paper reads its spillovers at the 10% level: the Model 3 and 4 indirect effects
# are "statistically significant at the 10% level", and Table 4's indirect effect is
# "statistically significant under five of the seven" weights matrices.
Z90 = 1.6448536269514722
Z95 = 1.959963984540054


def _excludes_zero(est: float, se: float, z: float) -> bool:
    return est + z * se < 0.0 or est - z * se > 0.0


def test_table2_spillovers_are_significant_at_the_10_percent_level(table2):
    table = compare_beta_convergence(table2, alpha=0.10)
    summary = table.summary.set_index("column")
    clear = {
        model: _excludes_zero(
            summary.loc[f"{model} · SDM", "indirect"],
            summary.loc[f"{model} · SDM", "se_indirect"],
            Z90,
        )
        for model in SPECS
    }
    assert clear == {
        "Model 1": False,
        "Model 2": False,
        "Model 3": True,
        "Model 4": True,
    }
    # ... while a 95% interval still reaches zero for both
    for model in ("Model 3", "Model 4"):
        sdm = summary.loc[f"{model} · SDM"]
        assert not _excludes_zero(sdm["indirect"], sdm["se_indirect"], Z95)
    assert "90% CIs" in str(table.fig.layout.to_plotly_json())
    assert (
        "significant in 2 of the 4 spatial columns (Model 3 · SDM and Model 4 · SDM)"
        in table.interpret()
    )


def test_table4_spillovers_are_significant_under_five_of_seven(table4_by_weights):
    res = table4_by_weights
    significant = {
        row["weights"]
        for row in res.df.to_dict("records")
        if _excludes_zero(row["indirect"], row["se_indirect"], Z90)
    }
    assert significant == {
        "6 nearest neighbors (base)",
        "Queen contiguity",
        "Rook contiguity",
        "Inverse distance",
        "Inverse distance squared",
    }
    text = res.interpret()
    assert "significant under 5 of the 7 specifications" in text
    assert "90% interval" in text

"""Tests for ``growth_cross_section``, ``analyze_beta_convergence`` and ``analyze_sigma_convergence``."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

from geometrics._labels import set_labels
from geometrics._types import BetaConvergenceResult, SigmaConvergenceResult
from geometrics._validation import GeometricsWarning
from geometrics.convergence import (
    analyze_beta_convergence,
    analyze_sigma_convergence,
    growth_cross_section,
)
from geometrics.pedagogy._interpret._shared import _ASSOC_NOTE

# The conftest convergence_panel plants log y_it = log y_i0 + t*(a - b*log y_i0) + eps
# with b = 0.02, a = 0.05 over years 2000..2005, so the annualized log growth regressed
# on the initial log level recovers a slope of exactly -b up to the (tiny) noise term:
# growth_i = a - b*log y_i0 + eps_i,2005 / 5 with eps sd = 0.005 -> slope error < 1e-3.
PLANTED_B = 0.02
PANEL_T = 5.0  # 2005 - 2000


@pytest.fixture(scope="module")
def sar_growth_panel(grid_gdf, grid_w):
    """Two-period panel whose growth field follows a SAR DGP with rho = 0.5.

    growth = (I - 0.5 W)^-1 (a - b*log y0 + eps) is *exactly* the spatial-lag model
    analyze_beta_convergence(model='sar') estimates, so ML should recover rho.
    """
    rng = np.random.default_rng(7)
    ids = list(grid_gdf["unit"])
    w_dense, w_ids = grid_w.full()
    order = [w_ids.index(i) for i in ids]
    w_dense = w_dense[np.ix_(order, order)]
    n = len(ids)
    log_y0 = rng.normal(9.0, 0.8, n)
    eps = rng.normal(0.0, 0.002, n)
    growth = np.linalg.solve(np.eye(n) - 0.5 * w_dense, 0.05 - 0.02 * log_y0 + eps)
    horizon = 10.0
    return pd.concat(
        [
            pd.DataFrame({"unit": ids, "year": 2000, "y": np.exp(log_y0)}),
            pd.DataFrame(
                {"unit": ids, "year": 2010, "y": np.exp(log_y0 + horizon * growth)}
            ),
        ],
        ignore_index=True,
    )


# ---------------------------------------------------------------------------
# growth_cross_section
# ---------------------------------------------------------------------------


def test_growth_cross_section_columns_and_formula(convergence_panel):
    cs = growth_cross_section(convergence_panel, "gdppc", entity="unit", time="year")
    assert list(cs.columns) == ["unit", "initial", "final", "growth"]
    assert len(cs) == 64
    # growth is exactly (log(final) - log(initial)) / T over the common window
    first = convergence_panel[convergence_panel["year"] == 2000].set_index("unit")
    last = convergence_panel[convergence_panel["year"] == 2005].set_index("unit")
    merged = cs.set_index("unit")
    expected = (
        np.log(last["gdppc"].reindex(merged.index))
        - np.log(first["gdppc"].reindex(merged.index))
    ) / PANEL_T
    assert np.allclose(merged["growth"], expected, atol=1e-12)
    assert np.allclose(merged["initial"], first["gdppc"].reindex(merged.index))
    # panel attrs are re-declared on the output
    assert cs.attrs["geometrics_panel"]["entity"] == "unit"


def test_growth_cross_section_annualize_false(convergence_panel):
    ann = growth_cross_section(convergence_panel, "gdppc", entity="unit", time="year")
    tot = growth_cross_section(
        convergence_panel, "gdppc", entity="unit", time="year", annualize=False
    )
    assert np.allclose(tot["growth"], ann["growth"] * PANEL_T)


def test_growth_cross_section_window_endpoints(convergence_panel):
    cs = growth_cross_section(
        convergence_panel, "gdppc", entity="unit", time="year", start=2000, end=2002
    )
    at_2002 = convergence_panel[convergence_panel["year"] == 2002].set_index("unit")
    assert np.allclose(
        cs.set_index("unit")["final"], at_2002["gdppc"].reindex(cs["unit"])
    )


def test_growth_cross_section_controls_at_initial_period(convergence_panel):
    df = convergence_panel.copy()
    df["ctrl"] = df["year"].astype(float)  # time-varying on purpose
    cs = growth_cross_section(df, "gdppc", ["ctrl"], entity="unit", time="year")
    assert (cs["ctrl"] == 2000.0).all()  # initial-period value carried


def test_growth_cross_section_validation(convergence_panel):
    with pytest.raises(KeyError, match="nope"):
        growth_cross_section(convergence_panel, "nope", entity="unit", time="year")
    df = convergence_panel.copy()
    df["txt"] = "a"
    with pytest.raises(TypeError, match="numeric"):
        growth_cross_section(df, "txt", entity="unit", time="year")
    with pytest.raises(ValueError, match="after start"):
        growth_cross_section(
            convergence_panel, "gdppc", entity="unit", time="year", start=2005, end=2000
        )
    with pytest.raises(ValueError, match="reserved"):
        growth_cross_section(
            df.assign(growth=1.0), "gdppc", ["growth"], entity="unit", time="year"
        )


def test_growth_cross_section_nonpositive_values_raise(convergence_panel):
    df = convergence_panel.copy()
    df.loc[(df["unit"] == "u00") & (df["year"] == 2000), "gdppc"] = 0.0
    with pytest.raises(ValueError, match="non-positive"):
        growth_cross_section(df, "gdppc", entity="unit", time="year")


def test_growth_cross_section_duplicates_warn(convergence_panel):
    dirty = pd.concat(
        [convergence_panel.iloc[[0]], convergence_panel], ignore_index=True
    )
    with pytest.warns(GeometricsWarning, match="duplicate"):
        cs = growth_cross_section(dirty, "gdppc", entity="unit", time="year")
    assert len(cs) == 64


# ---------------------------------------------------------------------------
# analyze_beta_convergence — OLS on the planted panel
# ---------------------------------------------------------------------------


def test_beta_recovers_planted_slope(convergence_panel):
    res = analyze_beta_convergence(
        convergence_panel, "gdppc", entity="unit", time="year"
    )
    assert isinstance(res, BetaConvergenceResult)
    assert -0.025 < res.beta_total < -0.015
    # the DGP implies a slope of exactly -b up to noise sd(eps)/T ~ 1e-3
    assert res.beta_total == pytest.approx(-PLANTED_B, abs=3e-3)
    # speed / half-life derive from the total slope (Barro-Sala-i-Martin mapping)
    assert math.isfinite(res.speed) and res.speed > 0
    assert res.speed == pytest.approx(
        -math.log1p(res.beta_total * res.horizon) / res.horizon
    )
    assert math.isfinite(res.half_life)
    assert res.half_life == pytest.approx(math.log(2.0) / res.speed)


def test_beta_ols_result_surface(convergence_panel):
    res = analyze_beta_convergence(
        convergence_panel, "gdppc", entity="unit", time="year"
    )
    assert res.model == "ols"
    assert res.beta_direct == res.beta_total
    assert math.isnan(res.beta_indirect) and math.isnan(res.se_indirect)
    assert math.isnan(res.rho) and math.isnan(res.lam)
    assert res.impacts is None
    assert res.n_draws == 0
    assert res.w_spec is None
    assert res.fig_map is None
    assert res.fig_conditional is None
    assert res.horizon == PANEL_T
    assert res.n_obs == 64
    assert len(res.models) == 1
    assert list(res.df.columns) == ["unit", "initial", "final", "growth"]
    with pytest.raises(dataclasses.FrozenInstanceError):
        res.beta_total = 0.0  # type: ignore[misc]


def test_beta_fig_and_summary(convergence_panel):
    res = analyze_beta_convergence(
        convergence_panel, "gdppc", entity="unit", time="year"
    )
    assert isinstance(res.fig, go.Figure)
    markers = [t for t in res.fig.data if t.mode == "markers"]
    assert markers and markers[0].hovertemplate.endswith("<extra></extra>")
    assert list(res.summary.columns) == ["metric", "ols"]
    assert "total" in set(res.summary["metric"])
    total = float(res.summary.set_index("metric").loc["total", "ols"])
    assert total == pytest.approx(res.beta_total)
    assert type(res.gt).__name__ == "GT"
    assert res.tidy() is res.summary
    assert res.glance().shape[0] == 1


def test_beta_fig_map_with_gdf(convergence_panel, grid_gdf):
    res = analyze_beta_convergence(
        convergence_panel, "gdppc", entity="unit", time="year", gdf=grid_gdf
    )
    assert isinstance(res.fig_map, go.Figure)
    assert len(res.fig_map.data) >= 1
    assert len(res.df) == 64  # all lattice units matched


def test_beta_conditional_controls(convergence_panel):
    rng = np.random.default_rng(3)
    df = convergence_panel.copy()
    ctrl = dict(zip(df["unit"].unique(), rng.normal(size=64), strict=True))
    df["z"] = df["unit"].map(ctrl)
    res = analyze_beta_convergence(df, "gdppc", ["z"], entity="unit", time="year")
    assert res.controls == ("z",)
    assert isinstance(res.fig_conditional, go.Figure)
    assert "z" in res.df.columns


def test_beta_fixed_effects_dummies(convergence_panel):
    df = convergence_panel.copy()
    df["zone"] = np.where(df["unit"].str[1:].astype(int) < 32, "north", "south")
    res = analyze_beta_convergence(
        df, "gdppc", entity="unit", time="year", fixed_effects="zone"
    )
    assert isinstance(res.fig_conditional, go.Figure)  # FE are partialled out too
    assert "zone" in res.df.columns


# ---------------------------------------------------------------------------
# analyze_beta_convergence — spatial models
# ---------------------------------------------------------------------------


def test_beta_sar_recovers_spatial_lag(sar_growth_panel, grid_gdf, grid_w):
    res = analyze_beta_convergence(
        sar_growth_panel,
        "y",
        entity="unit",
        time="year",
        model="sar",
        gdf=grid_gdf,
        w=grid_w,
        n_draws=400,
        seed=1,
    )
    assert res.model == "sar"
    assert math.isfinite(res.rho)
    assert 0.2 < res.rho < 0.8  # planted rho = 0.5
    assert res.beta_direct == pytest.approx(-0.02, abs=5e-3)
    # simple-method impacts: direct = b, total = b / (1 - rho)
    assert res.beta_total == pytest.approx(res.beta_direct / (1.0 - res.rho))
    assert res.impacts is not None
    assert set(res.impacts["term"]) == {"log_initial"}
    assert res.n_draws == 400
    assert res.w_spec is not None
    assert len(res.models) == 2
    assert list(res.summary.columns) == ["metric", "ols", "sar"]
    assert math.isfinite(res.se_total) and res.se_total > 0


def test_beta_sdm_and_slx_and_sem_run(sar_growth_panel, grid_gdf, grid_w):
    for model in ("sdm", "slx", "sem"):
        res = analyze_beta_convergence(
            sar_growth_panel,
            "y",
            entity="unit",
            time="year",
            model=model,
            gdf=grid_gdf,
            w=grid_w,
            n_draws=200,
            seed=1,
        )
        assert res.model == model
        assert res.impacts is not None
        assert math.isfinite(res.beta_total)
        if model == "sdm":
            assert math.isfinite(res.rho) and math.isfinite(res.beta_indirect)
        if model == "sem":
            assert math.isfinite(res.lam) and math.isnan(res.rho)
        if model == "slx":
            assert math.isfinite(res.beta_indirect)
            assert res.n_draws == 0


def test_beta_default_weights_warns(sar_growth_panel, grid_gdf):
    with pytest.warns(GeometricsWarning, match="no spatial weights"):
        res = analyze_beta_convergence(
            sar_growth_panel,
            "y",
            entity="unit",
            time="year",
            model="sar",
            gdf=grid_gdf,
            n_draws=200,
        )
    assert res.w_spec is not None
    assert any("defaulted" in n for n in res.notes)


# ---------------------------------------------------------------------------
# analyze_beta_convergence — validation
# ---------------------------------------------------------------------------


def test_beta_validation_errors(convergence_panel, grid_gdf):
    with pytest.raises(ValueError, match="needs entity geometry"):
        analyze_beta_convergence(
            convergence_panel, "gdppc", entity="unit", time="year", model="sar"
        )
    with pytest.raises(ValueError, match="unknown model"):
        analyze_beta_convergence(
            convergence_panel, "gdppc", entity="unit", time="year", model="gwr"
        )
    with pytest.raises(ValueError, match="vcov"):
        analyze_beta_convergence(
            convergence_panel, "gdppc", entity="unit", time="year", vcov="cluster"
        )
    with pytest.raises(KeyError, match="nope"):
        analyze_beta_convergence(convergence_panel, "nope", entity="unit", time="year")
    df = convergence_panel.copy()
    df["txt"] = "x"
    with pytest.raises(TypeError, match="numeric"):
        analyze_beta_convergence(df, "txt", entity="unit", time="year")


def test_beta_too_few_units_raises(convergence_panel):
    small = convergence_panel[convergence_panel["unit"].isin(["u00", "u01", "u02"])]
    with pytest.raises(ValueError, match="need at least"):
        analyze_beta_convergence(small, "gdppc", entity="unit", time="year")


def test_beta_zero_variance_initial_raises():
    df = pd.concat(
        [
            pd.DataFrame(
                {"unit": [f"r{i}" for i in range(12)], "year": 2000, "y": 5.0}
            ),
            pd.DataFrame(
                {
                    "unit": [f"r{i}" for i in range(12)],
                    "year": 2010,
                    "y": np.linspace(5.0, 9.0, 12),
                }
            ),
        ],
        ignore_index=True,
    )
    with pytest.raises(ValueError, match="zero variance"):
        analyze_beta_convergence(df, "y", entity="unit", time="year")


def test_beta_interpret_is_association_only(convergence_panel):
    res = analyze_beta_convergence(
        convergence_panel, "gdppc", entity="unit", time="year"
    )
    text = res.interpret()
    assert text.endswith(_ASSOC_NOTE)
    assert "causes" not in text
    assert "effect of" not in text
    assert "convergence" in text


# ---------------------------------------------------------------------------
# analyze_sigma_convergence
# ---------------------------------------------------------------------------


def test_sigma_detects_planted_convergence(convergence_panel):
    res = analyze_sigma_convergence(
        convergence_panel, "gdppc", entity="unit", time="year"
    )
    assert isinstance(res, SigmaConvergenceResult)
    # dispersion of log gdppc shrinks mechanically: sd_t = 0.8 * (1 - 0.02 t)
    assert res.std_slope < 0
    assert res.std_pvalue < 0.05
    assert res.gini_slope < 0
    assert res.cv_slope < 0
    assert bool(res.summary["converging"].all())
    assert res.n_units == 64
    assert res.n_periods == 6
    # the planted log-sd contracts ~2% per period
    assert res.std_slope == pytest.approx(-0.0204, abs=5e-3)


def test_sigma_result_surface(convergence_panel):
    res = analyze_sigma_convergence(
        convergence_panel, "gdppc", entity="unit", time="year"
    )
    assert list(res.df.columns) == ["year", "n_units", "mean", "std", "gini", "cv"]
    assert len(res.df) == 6
    assert isinstance(res.fig, go.Figure)
    assert len(res.fig.data) >= 2  # std + gini series (plus trend overlays)
    assert type(res.gt).__name__ == "GT"
    assert res.models  # fitted statsmodels trend models
    assert list(res.summary["measure"]) == ["std", "gini", "cv"]
    assert res.tidy() is res.summary
    with pytest.raises(dataclasses.FrozenInstanceError):
        res.std_slope = 0.0  # type: ignore[misc]


def test_sigma_window_restriction(convergence_panel):
    res = analyze_sigma_convergence(
        convergence_panel, "gdppc", entity="unit", time="year", start=2001, end=2004
    )
    assert res.n_periods == 4
    assert res.df["year"].min() == 2001.0


def test_sigma_unbalanced_raises(convergence_panel):
    unbalanced = convergence_panel.drop(convergence_panel.index[0])
    with pytest.raises(ValueError, match="not balanced"):
        analyze_sigma_convergence(unbalanced, "gdppc", entity="unit", time="year")


def test_sigma_nonpositive_raises(convergence_panel):
    df = convergence_panel.copy()
    df.loc[df.index[0], "gdppc"] = -1.0
    with pytest.raises(ValueError, match="non-positive"):
        analyze_sigma_convergence(df, "gdppc", entity="unit", time="year")


def test_sigma_too_few_periods_raises(convergence_panel):
    short = convergence_panel[convergence_panel["year"] <= 2001]
    with pytest.raises(ValueError, match="periods"):
        analyze_sigma_convergence(short, "gdppc", entity="unit", time="year")


def test_sigma_duplicates_warn_and_note(convergence_panel):
    dirty = pd.concat(
        [convergence_panel.iloc[[0]], convergence_panel], ignore_index=True
    )
    with pytest.warns(GeometricsWarning, match="duplicate"):
        res = analyze_sigma_convergence(dirty, "gdppc", entity="unit", time="year")
    assert any("duplicate" in n for n in res.notes)


def test_sigma_validation_errors(convergence_panel):
    with pytest.raises(KeyError, match="nope"):
        analyze_sigma_convergence(convergence_panel, "nope", entity="unit", time="year")
    df = convergence_panel.copy()
    df["txt"] = "x"
    with pytest.raises(TypeError, match="numeric"):
        analyze_sigma_convergence(df, "txt", entity="unit", time="year")
    with pytest.raises(ValueError, match="vcov"):
        analyze_sigma_convergence(
            convergence_panel, "gdppc", entity="unit", time="year", vcov="cluster"
        )


def test_sigma_interpret_is_association_only(convergence_panel):
    res = analyze_sigma_convergence(
        convergence_panel, "gdppc", entity="unit", time="year"
    )
    text = res.interpret()
    assert text.endswith(_ASSOC_NOTE)
    assert "causes" not in text
    assert "effect of" not in text
    assert "σ-convergence" in text


def test_exact_sdm_with_baseline_controls_and_aligned_weighted_graph(grid_gdf, grid_w):
    """Run the public API on weighted, shuffled and incomplete input."""
    from libpysal.weights import W

    import geometrics as gm

    ids = list(grid_gdf["unit"])
    rng = np.random.default_rng(44)
    n = len(ids)
    neighbors = {i: list(grid_w.neighbors[i]) for i in ids}
    raw = {i: list(rng.uniform(0.2, 3.0, len(neighbors[i]))) for i in ids}
    keep = ids[1:]
    weights = W(neighbors, raw, id_order=ids[::-1])
    weights.transform = "r"

    # Independently induce and standardize the expected nonbinary graph.
    original = np.array(
        [
            [dict(zip(neighbors[i], raw[i], strict=True)).get(j, 0.0) for j in keep]
            for i in keep
        ]
    )
    row_sums = original.sum(axis=1)[:, None]
    dense = np.divide(
        original, row_sums, out=np.zeros_like(original), where=row_sums > 0
    )
    eye = np.eye(n - 1)
    x = rng.normal(3.0, 0.7, n)
    z = rng.normal(size=n)
    growth = np.linalg.solve(
        eye - 0.40 * dense,
        0.04
        - 0.02 * x[1:]
        + 0.04 * (dense @ x[1:])
        + 0.07 * z[1:]
        - 0.015 * (dense @ z[1:])
        + rng.normal(0.0, 0.004, n - 1),
    )
    z[0] = np.nan
    df = pd.concat(
        [
            pd.DataFrame({"unit": ids, "year": 2000, "level": np.exp(x), "z": z}),
            pd.DataFrame(
                {
                    "unit": ids,
                    "year": 2005,
                    "level": np.exp(x + 5 * np.r_[0.0, growth]),
                    "z": np.nan,
                }
            ),
        ]
    ).sample(frac=1, random_state=1)
    with pytest.warns(GeometricsWarning, match="nonfinite"):
        res = gm.analyze_beta_convergence(
            df,
            "level",
            controls=["z"],
            entity="unit",
            time="year",
            spatial=True,
            gdf=grid_gdf,
            w=weights,
            n_draws=600,
            seed=17,
        )
    assert res.model == "sdm"
    assert res.n_obs == n - 1
    assert list(res.df["unit"]) == keep
    np.testing.assert_allclose(res.df["z"], z[1:])
    assert weights.id_order == ids[::-1]  # caller's graph wasn't mutated
    fit = res.models[1]
    b = np.asarray(fit.betas).ravel()
    idx = {name: i for i, name in enumerate(fit.name_x)}
    impact = res.impacts.set_index("term")
    for name in ("log_initial", "z"):
        derivative = np.linalg.solve(
            eye - res.rho * dense,
            b[idx[name]] * eye + b[idx[f"W_{name}"]] * dense,
        )
        direct = np.trace(derivative) / len(dense)
        total = derivative.sum() / len(dense)
        for effect, expected in (
            ("direct", direct),
            ("indirect", total - direct),
            ("total", total),
        ):
            assert impact.loc[name, effect] == pytest.approx(expected, abs=1e-12)
            se = float(impact.loc[name, f"se_{effect}"])
            p = math.erfc(abs(expected / se) / math.sqrt(2))
            assert se > 0
            assert impact.loc[name, f"p_{effect}"] == pytest.approx(p)
            assert bool(impact.loc[name, f"significant_{effect}"]) == (p < 0.05)


def test_beta_spatial_alias_rejects_conflicts(sar_growth_panel, grid_gdf):
    import geometrics as gm

    call = dict(df=sar_growth_panel, var="y", entity="unit", time="year", gdf=grid_gdf)
    with pytest.raises(ValueError, match="conflicts"):
        gm.analyze_beta_convergence(**call, spatial=True, model="ols")


def test_beta_takes_w_and_no_longer_weights(sar_growth_panel, grid_gdf, grid_w):
    """The ``weights=`` alias of ``w=`` was removed in 0.2.3."""
    import geometrics as gm

    with pytest.raises(TypeError, match="weights"):
        gm.analyze_beta_convergence(
            sar_growth_panel,
            "y",
            entity="unit",
            time="year",
            gdf=grid_gdf,
            spatial=True,
            weights=grid_w,
        )


# ---------------------------------------------------------------------------
# σ-convergence: levels-based Gini / CV and the endpoints mode
# ---------------------------------------------------------------------------


def _independent_gini(values: np.ndarray) -> float:
    """Gini as the mean absolute difference over twice the mean (all pairs)."""
    v = np.asarray(values, dtype=float)
    return float(np.abs(v[:, None] - v[None, :]).mean() / (2.0 * v.mean()))


def test_sigma_gini_and_cv_are_measured_on_levels(convergence_panel):
    res = analyze_sigma_convergence(
        convergence_panel, "gdppc", entity="unit", time="year"
    )
    for _, row in res.df.iterrows():
        level = convergence_panel.loc[
            convergence_panel["year"] == row["year"], "gdppc"
        ].to_numpy(dtype=float)
        logs = np.log(level)
        assert row["std"] == pytest.approx(np.std(logs, ddof=1), rel=1e-12)
        assert row["mean"] == pytest.approx(np.mean(logs), rel=1e-12)
        assert row["gini"] == pytest.approx(_independent_gini(level), rel=1e-10)
        assert row["cv"] == pytest.approx(
            np.std(level, ddof=1) / np.mean(level), rel=1e-12
        )


def test_sigma_levels_measures_are_defined_below_one():
    # Values below 1 have negative logs: the Gini/CV of the levels stay defined.
    rng = np.random.default_rng(3)
    rows = []
    for year in (2000, 2001, 2002):
        for unit in range(30):
            rows.append(
                {"unit": unit, "year": year, "y": float(np.exp(-5 + rng.normal()))}
            )
    res = analyze_sigma_convergence(pd.DataFrame(rows), "y", entity="unit", time="year")
    assert np.isfinite(res.df["gini"]).all()
    assert np.isfinite(res.df["cv"]).all()
    assert np.isfinite(res.gini_slope)
    assert not res.notes


def _two_period_panel(rho: float, horizon: int = 14, n: int = 40) -> pd.DataFrame:
    """Two snapshots whose log deviations shrink by a planted factor ``rho``."""
    rng = np.random.default_rng(11)
    dev = rng.normal(0.0, 1.0, n)
    rows = []
    for year, scale in ((1996, 1.0), (1996 + horizon, rho)):
        for unit, d in enumerate(dev):
            rows.append(
                {"unit": f"u{unit}", "year": year, "y": float(np.exp(3 + scale * d))}
            )
    return pd.DataFrame(rows)


def test_sigma_endpoints_recovers_planted_ratio():
    panel = _two_period_panel(rho=0.8)
    res = analyze_sigma_convergence(
        panel, "y", entity="unit", time="year", method="endpoints"
    )
    assert isinstance(res, SigmaConvergenceResult)
    assert res.method == "endpoints"
    assert (res.start, res.end) == (1996.0, 2010.0)
    assert res.n_periods == 2
    assert res.n_units == 40
    # the SD of the logs scales exactly by the planted factor
    assert res.std_end / res.std_start == pytest.approx(0.8, rel=1e-12)
    assert res.std_change == pytest.approx(-0.2, abs=1e-12)
    assert res.gini_change < 0 and res.cv_change < 0
    assert list(res.summary["measure"]) == ["std", "gini", "cv"]
    assert list(res.summary.columns) == [
        "measure",
        "start",
        "end",
        "change",
        "converging",
    ]
    assert bool(res.summary["converging"].all())
    assert len(res.df) == 2
    # trend fields stay empty in the endpoints mode
    assert math.isnan(res.std_slope) and res.models == []
    assert type(res.gt).__name__ == "GT"
    # two panels: distribution histograms + dumbbell
    assert {t.type for t in res.fig.data} >= {"histogram", "scatter"}
    assert sum(t.type == "histogram" for t in res.fig.data) == 2


def test_sigma_endpoints_uses_first_and_last_period_of_window(convergence_panel):
    res = analyze_sigma_convergence(
        convergence_panel,
        "gdppc",
        entity="unit",
        time="year",
        method="endpoints",
        start=2001,
        end=2004,
    )
    assert (res.start, res.end) == (2001.0, 2004.0)
    sd = convergence_panel.assign(lg=np.log(convergence_panel["gdppc"]))
    sd = sd.groupby("year")["lg"].std(ddof=1)
    assert res.std_start == pytest.approx(sd.loc[2001], rel=1e-12)
    assert res.std_end == pytest.approx(sd.loc[2004], rel=1e-12)


def test_sigma_endpoints_skips_missing_middle_periods():
    # A series observed only at the endpoints (NaN in between), like India's ntl_pc.
    panel = _two_period_panel(rho=0.9)
    middle = panel[panel["year"] == 1996].assign(year=2003, y=np.nan)
    res = analyze_sigma_convergence(
        pd.concat([panel, middle], ignore_index=True),
        "y",
        entity="unit",
        time="year",
        method="endpoints",
    )
    assert res.std_change == pytest.approx(-0.1, abs=1e-12)


def test_sigma_trend_with_two_periods_points_to_endpoints():
    with pytest.raises(ValueError, match="method='endpoints'"):
        analyze_sigma_convergence(
            _two_period_panel(rho=0.8), "y", entity="unit", time="year"
        )


def test_sigma_endpoints_validation():
    panel = _two_period_panel(rho=0.8)
    with pytest.raises(ValueError, match="method must be one of"):
        analyze_sigma_convergence(panel, "y", entity="unit", time="year", method="ends")
    with pytest.raises(ValueError, match="not balanced"):
        analyze_sigma_convergence(
            panel.drop(panel.index[-1]),
            "y",
            entity="unit",
            time="year",
            method="endpoints",
        )
    one = panel[panel["year"] == 1996]
    with pytest.raises(ValueError, match="two distinct periods"):
        analyze_sigma_convergence(
            one, "y", entity="unit", time="year", method="endpoints"
        )


def test_sigma_trend_records_method_and_window(convergence_panel):
    res = analyze_sigma_convergence(
        convergence_panel, "gdppc", entity="unit", time="year"
    )
    assert res.method == "trend"
    assert (res.start, res.end) == (2000.0, 2005.0)
    assert math.isnan(res.std_start) and math.isnan(res.std_change)


def test_sigma_endpoints_interpret_is_association_only():
    res = analyze_sigma_convergence(
        _two_period_panel(rho=0.8), "y", entity="unit", time="year", method="endpoints"
    )
    text = res.interpret()
    assert text.endswith(_ASSOC_NOTE)
    assert "-20.0%" in text
    assert "σ-convergence" in text
    assert "causes" not in text and "effect of" not in text


def test_sigma_endpoints_dark_theme_figure():
    res = analyze_sigma_convergence(
        _two_period_panel(rho=0.8),
        "y",
        entity="unit",
        time="year",
        method="endpoints",
        theme="dark",
    )
    assert res.fig.layout.template.layout.paper_bgcolor not in (
        None,
        "white",
        "#ffffff",
    )


# ---------------------------------------------------------------------------
# analyze_beta_convergence: label=
# ---------------------------------------------------------------------------


def _labelled_panel(convergence_panel: pd.DataFrame) -> pd.DataFrame:
    from geometrics._panel import set_panel

    df = convergence_panel.assign(name="Name " + convergence_panel["unit"].astype(str))
    return set_panel(df, entity="unit", time="year", entity_name="name")


def _annotation_texts(fig: go.Figure) -> set[str]:
    return {a.text for a in fig.layout.annotations if a.showarrow}


def test_beta_label_by_id_and_by_name(convergence_panel):
    df = _labelled_panel(convergence_panel)
    ids = list(df["unit"].unique())
    res = analyze_beta_convergence(df, "gdppc", label=[str(ids[0]), f"Name {ids[1]}"])
    assert _annotation_texts(res.fig) == {f"Name {ids[0]}", f"Name {ids[1]}"}
    assert not res.notes


def test_beta_label_single_string_and_conditional_figure(convergence_panel):
    df = _labelled_panel(convergence_panel)
    df["ctrl"] = np.linspace(0.0, 1.0, len(df))
    target = f"Name {df['unit'].iloc[0]}"
    res = analyze_beta_convergence(df, "gdppc", "ctrl", label=target)
    assert _annotation_texts(res.fig) == {target}
    assert res.fig_conditional is not None
    assert _annotation_texts(res.fig_conditional) == {target}


def test_beta_label_unknown_warns(convergence_panel):
    df = _labelled_panel(convergence_panel)
    with pytest.warns(GeometricsWarning, match="Atlantis"):
        res = analyze_beta_convergence(df, "gdppc", label=["Atlantis"])
    assert _annotation_texts(res.fig) == set()
    assert any("Atlantis" in n for n in res.notes)


def test_beta_label_type_error(convergence_panel):
    with pytest.raises(TypeError, match="label"):
        analyze_beta_convergence(
            convergence_panel, "gdppc", entity="unit", time="year", label=[1, 2]
        )


def test_beta_records_window_and_fixed_effects(convergence_panel):
    df = convergence_panel.assign(
        region=np.where(convergence_panel["unit"].astype(str) < "u4", "a", "b")
    )
    res = analyze_beta_convergence(
        df, "gdppc", entity="unit", time="year", fixed_effects="region"
    )
    assert res.fixed_effects == ("region",)
    assert (res.start, res.end) == (2000.0, 2005.0)
    assert res.var_label == "gdppc"  # no label declared: the column name
    labelled = analyze_beta_convergence(
        set_labels(df, {"gdppc": "GDP per capita"}), "gdppc", entity="unit", time="year"
    )
    assert labelled.var_label == "GDP per capita"
    from geometrics.convergence import compare_beta_convergence

    layout = compare_beta_convergence([labelled]).fig.layout.to_plotly_json()
    assert "growth of GDP per capita" in str(layout)


# ---------------------------------------------------------------------------
# compare_beta_convergence
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def beta_fits(sar_growth_panel, grid_gdf, grid_w):
    ols = analyze_beta_convergence(sar_growth_panel, "y", entity="unit", time="year")
    sdm = analyze_beta_convergence(
        sar_growth_panel,
        "y",
        entity="unit",
        time="year",
        model="sdm",
        gdf=grid_gdf,
        w=grid_w,
        n_draws=300,
    )
    return ols, sdm


def test_compare_cells_equal_the_input_fits(beta_fits):
    from geometrics._types import BetaComparisonResult
    from geometrics.convergence import compare_beta_convergence

    ols, sdm = beta_fits
    res = compare_beta_convergence({"Plain": ols, "Spatial": sdm})
    assert isinstance(res, BetaComparisonResult)
    assert res.columns == ("Plain · OLS", "Spatial · OLS", "Spatial · SDM")
    summary = res.summary.set_index("column")
    assert summary.loc["Plain · OLS", "total"] == ols.beta_total
    assert summary.loc["Plain · OLS", "speed"] == ols.speed
    # the spatial fit's OLS baseline is the same regression as the plain OLS fit
    assert summary.loc["Spatial · OLS", "total"] == pytest.approx(
        ols.beta_total, abs=1e-14
    )
    for key in ("direct", "indirect", "total"):
        assert summary.loc["Spatial · SDM", key] == getattr(sdm, f"beta_{key}")
        assert summary.loc["Spatial · SDM", f"se_{key}"] == getattr(sdm, f"se_{key}")
    assert summary.loc["Spatial · SDM", "aic"] == sdm.aic
    assert summary.loc["Spatial · SDM", "half_life"] == sdm.half_life
    assert summary.loc["Spatial · SDM", "w_spec"] == sdm.w_spec
    # tidy long form: one row per column and effect
    assert len(res.df) == 3 * 3
    assert list(res.df.columns) == [
        "column",
        "spec",
        "model",
        "effect",
        "estimate",
        "se",
        "pvalue",
    ]
    assert res.tidy() is res.df and res.glance() is res.summary
    assert type(res.gt).__name__ == "GT"
    assert isinstance(res.fig, go.Figure)
    with pytest.raises(dataclasses.FrozenInstanceError):
        res.columns = ()  # type: ignore[misc]


def test_compare_without_ols_pairs_and_sequence_labels(beta_fits):
    from geometrics.convergence import compare_beta_convergence

    ols, sdm = beta_fits
    res = compare_beta_convergence([ols, sdm], include_ols=False)
    assert res.columns == ("(1)", "(2)")
    assert list(res.summary["model"]) == ["ols", "sdm"]
    assert res.include_ols is False
    single = compare_beta_convergence(sdm, include_ols=False)
    assert single.columns == ("(1)",)


def test_compare_table_rows_and_stars(beta_fits):
    from geometrics.convergence import compare_beta_convergence

    _ols, sdm = beta_fits
    res = compare_beta_convergence({"M": sdm}, digits=4)
    html = res.gt.as_raw_html()
    assert f"{sdm.beta_total:.4f}" in html
    assert f"({sdm.se_total:.4f})" in html
    for row in ("Direct", "Indirect", "Total", "Speed", "Half-life", "AIC"):
        assert row in html


def test_compare_validation(beta_fits):
    from geometrics.convergence import compare_beta_convergence

    ols, _sdm = beta_fits
    with pytest.raises(TypeError, match="BetaConvergenceResult"):
        compare_beta_convergence({"a": ols, "b": "nope"})
    with pytest.raises(TypeError, match="mapping or a sequence"):
        compare_beta_convergence(42)
    with pytest.raises(ValueError, match="at least one"):
        compare_beta_convergence({})
    with pytest.raises(ValueError, match="digits"):
        compare_beta_convergence([ols], digits=9)


def test_compare_warns_on_mixed_variables(beta_fits, convergence_panel):
    from geometrics.convergence import compare_beta_convergence

    ols, _sdm = beta_fits
    other = analyze_beta_convergence(
        convergence_panel, "gdppc", entity="unit", time="year"
    )
    with pytest.warns(GeometricsWarning, match="different variables"):
        res = compare_beta_convergence([ols, other])
    assert any("different variables" in n for n in res.notes)


def test_compare_interpret_is_association_only(beta_fits):
    from geometrics.convergence import compare_beta_convergence

    ols, sdm = beta_fits
    text = compare_beta_convergence({"A": ols, "B": sdm}).interpret()
    assert text.endswith(_ASSOC_NOTE)
    assert "causes" not in text and "effect of" not in text
    assert "speeds of convergence" in text
    assert compare_beta_convergence({"B": sdm}).explain().topic == "spatial_convergence"


# ---------------------------------------------------------------------------
# alpha=: the significance level of the interval plots and readings
# ---------------------------------------------------------------------------

BAD_ALPHAS = (0, 1, -0.1, 1.5, 0.0, 1.0, True, "0.1", None, float("nan"))


def _whiskers(fig: go.Figure) -> list[np.ndarray]:
    """The error_x half-widths of every dot-whisker trace with markers."""
    return [
        np.asarray(t.error_x.array, dtype=float)
        for t in fig.data
        if t.error_x is not None and t.error_x.array is not None
    ]


def test_alpha_helpers():
    from scipy.stats import norm

    from geometrics._impacts import check_alpha, ci_label, critical_z

    assert critical_z(0.05) == pytest.approx(norm.ppf(0.975))
    assert critical_z(0.10) == pytest.approx(1.6448536, abs=1e-6)
    assert [ci_label(a) for a in (0.10, 0.05, 0.01, 0.025)] == [
        "90%",
        "95%",
        "99%",
        "97.5%",
    ]
    assert check_alpha(0.1, "f") == 0.1
    assert check_alpha(np.float64(0.05), "f") == 0.05
    for bad in BAD_ALPHAS:
        with pytest.raises(ValueError, match="alpha must be a number strictly"):
            check_alpha(bad, "f")


def test_compare_alpha_sets_whiskers_hover_and_subtitle(beta_fits):
    from geometrics.convergence import compare_beta_convergence

    _ols, sdm = beta_fits
    default = compare_beta_convergence({"M": sdm})
    ninety = compare_beta_convergence({"M": sdm}, alpha=0.10)
    assert default.alpha == 0.05 and ninety.alpha == 0.10
    z95, z90 = 1.959963984540054, 1.6448536269514722
    for wide, narrow in zip(_whiskers(default.fig), _whiskers(ninety.fig), strict=True):
        finite = np.isfinite(wide) & (wide > 0)
        assert np.allclose(narrow[finite] / wide[finite], z90 / z95)
    summary = ninety.summary.set_index("column")
    assert _whiskers(ninety.fig)[1][0] == pytest.approx(
        z90 * summary.loc["M · SDM", "se_direct"]
    )
    layout = str(ninety.fig.layout.to_plotly_json())
    assert "90% CIs" in layout and "95%" not in layout
    assert all("90% CI" in t.hovertemplate for t in ninety.fig.data)
    assert "95% CIs" in str(default.fig.layout.to_plotly_json())
    for bad in BAD_ALPHAS:
        with pytest.raises(ValueError, match="alpha"):
            compare_beta_convergence({"M": sdm}, alpha=bad)


def test_compare_interpret_names_significant_spillovers(beta_fits):
    from geometrics.convergence import compare_beta_convergence
    from geometrics.pedagogy._format import z_pvalue

    _ols, sdm = beta_fits
    p = z_pvalue(sdm.beta_indirect, sdm.se_indirect)
    for alpha in (0.01, 0.05, 0.10, 0.5):
        text = compare_beta_convergence({"M": sdm}, alpha=alpha).interpret()
        level = f"At the {100 * alpha:g}% level"
        assert level in text
        verdict = "is significant in M · SDM" if p < alpha else "is not significant"
        assert verdict in text


def test_beta_alpha_band_matches_statsmodels(convergence_panel):
    import statsmodels.api as sm

    res = analyze_beta_convergence(
        convergence_panel, "gdppc", entity="unit", time="year", alpha=0.10
    )
    assert res.alpha == 0.10
    band = next(t for t in res.fig.data if t.fill == "toself")
    xs = np.sort(np.log(res.df["initial"].to_numpy(dtype=float)))
    order = np.argsort(np.log(res.df["initial"].to_numpy(dtype=float)))
    ys = res.df["growth"].to_numpy(dtype=float)[order]
    design = sm.add_constant(xs)
    ci = sm.OLS(ys, design).fit().get_prediction(design).conf_int(alpha=0.10)
    n = len(xs)
    assert np.allclose(np.asarray(band.y[:n], dtype=float), ci[:, 1])
    assert np.allclose(np.asarray(band.y[n:], dtype=float), ci[::-1, 0])
    assert band.name == "90% CI"
    assert any(t.name == "fit (90% CI band)" for t in res.fig.data)
    wide = analyze_beta_convergence(
        convergence_panel, "gdppc", entity="unit", time="year"
    )
    assert any(t.name == "fit (95% CI band)" for t in wide.fig.data)
    with pytest.raises(ValueError, match="alpha"):
        analyze_beta_convergence(
            convergence_panel, "gdppc", entity="unit", time="year", alpha=1.0
        )


def test_beta_alpha_reaches_conditional_figure(convergence_panel):
    df = convergence_panel.assign(ctrl=np.arange(len(convergence_panel)) % 7)
    res = analyze_beta_convergence(
        df, "gdppc", ["ctrl"], entity="unit", time="year", alpha=0.01
    )
    assert res.fig_conditional is not None
    assert any(t.name == "99% CI" for t in res.fig_conditional.data)


def test_beta_interpret_names_significant_effects(beta_fits):
    from geometrics.pedagogy._format import split_by_significance

    ols, sdm = beta_fits
    assert "At the" not in ols.interpret()  # OLS keeps its conventional phrase only
    items = [
        ("direct", sdm.beta_direct, sdm.se_direct),
        ("indirect (spillover)", sdm.beta_indirect, sdm.se_indirect),
        ("total", sdm.beta_total, sdm.se_total),
    ]
    sig, nsig = split_by_significance(items, 0.05)
    text = sdm.interpret()
    assert "At the 5% level" in text
    for name in nsig:
        assert f"the {name}" in text.split("At the 5% level")[1].split(".")[0]
    assert len(sig) + len(nsig) == 3
    assert "causes" not in text and "effect of" not in text

"""Tests for the spreg suite: analyze_spatial_model / diagnostics / by_weights.

Known-answer style on the conftest SAR field (rho = 0.6, beta = (1.0, -0.5) on the
8x8 lattice's row-standardized queen weights), plus result-surface and validation
checks. Monte-Carlo draws are reduced (500) for speed.
"""

from __future__ import annotations

import dataclasses
import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

from geometrics._types import (
    SpatialDiagnosticsResult,
    SpatialModelResult,
    WeightsRobustnessResult,
)
from geometrics._validation import GeometricsWarning
from geometrics.pedagogy._interpret._shared import _ASSOC_NOTE
from geometrics.spatial_models import (
    analyze_spatial_diagnostics,
    analyze_spatial_model,
    analyze_spatial_model_by_weights,
)
from geometrics.weights import make_weights

N_DRAWS = 500

SAR_RHO = 0.6
SAR_BETA = {"x1": 1.0, "x2": -0.5}


def _lag_result(sar_field, grid_gdf, grid_w, **kwargs):
    defaults = dict(
        gdf=grid_gdf,
        w=grid_w,
        model="sar",
        entity="unit",
        time="year",
        n_draws=N_DRAWS,
    )
    defaults.update(kwargs)
    return analyze_spatial_model(sar_field, "y", ["x1", "x2"], **defaults)


# ---------------------------------------------------------------------------
# analyze_spatial_model — parameter recovery on the SAR DGP
# ---------------------------------------------------------------------------


def test_lag_recovers_rho(sar_field, grid_gdf, grid_w):
    res = _lag_result(sar_field, grid_gdf, grid_w)
    assert abs(res.rho - SAR_RHO) < 0.15
    assert np.isnan(res.lam)


def test_lag_recovers_betas_within_3_se(sar_field, grid_gdf, grid_w):
    res = _lag_result(sar_field, grid_gdf, grid_w)
    tidy = res.df.set_index("term")
    for term, beta in SAR_BETA.items():
        est, se = tidy.loc[term, "estimate"], tidy.loc[term, "se"]
        assert abs(est - beta) < 3 * se, f"{term}: {est} vs {beta} (se {se})"


def test_lag_result_surfaces(sar_field, grid_gdf, grid_w):
    res = _lag_result(sar_field, grid_gdf, grid_w)
    assert isinstance(res, SpatialModelResult)
    assert list(res.df.columns) == ["term", "estimate", "se", "z", "p"]
    # constant, x1, x2, and the spatial-lag parameter row
    assert len(res.df) == 4
    assert res.df["p"].between(0.0, 1.0).all()
    assert res.gt is not None
    assert res.impacts is not None
    assert list(res.impacts["term"]) == ["x1", "x2"]  # one row per regressor
    assert list(res.impacts.columns) == [
        "term",
        "direct",
        "se_direct",
        "indirect",
        "se_indirect",
        "total",
        "se_total",
    ]
    assert res.model == "sar"
    assert res.method == "ml"
    assert res.n_obs == 64
    assert res.n_draws == N_DRAWS
    assert res.outcome == "y"
    assert res.covariates == ("x1", "x2")
    assert res.period == 2020
    assert any("period" in note for note in res.notes)
    assert "n=64" in res.w_spec
    assert np.isfinite(res.r2)
    assert np.isfinite(res.log_likelihood)
    assert np.isfinite(res.aic)
    with pytest.raises(dataclasses.FrozenInstanceError):
        res.rho = 0.0


def test_lag_glance_and_tidy(sar_field, grid_gdf, grid_w):
    res = _lag_result(sar_field, grid_gdf, grid_w)
    assert res.tidy() is res.df
    glance = res.glance()
    assert len(glance) == 1
    assert glance.loc[0, "model"] == "sar"


def test_lag_interpret_is_association_only(sar_field, grid_gdf, grid_w):
    res = _lag_result(sar_field, grid_gdf, grid_w)
    text = res.interpret()
    assert "causes" not in text
    assert "effect of" not in text
    assert text.endswith(_ASSOC_NOTE)
    assert "ρ" in text


def test_lag_gm_method_runs(sar_field, grid_gdf, grid_w):
    res = _lag_result(sar_field, grid_gdf, grid_w, method="gm")
    assert res.method == "gm"
    assert abs(res.rho - SAR_RHO) < 0.25
    # GM has no likelihood: AIC / logll degrade to NaN with a note
    assert np.isnan(res.aic)
    assert np.isnan(res.log_likelihood)
    assert any("AIC" in note for note in res.notes)
    # rho row is still present in the tidy frame (labelled from name_y)
    assert len(res.df) == 4


def test_default_weights_warns(sar_field, grid_gdf):
    with pytest.warns(GeometricsWarning, match="no spatial weights supplied"):
        res = _lag_result(sar_field, grid_gdf, None, w=None)
    assert any("defaulted to" in note for note in res.notes)
    assert "queen contiguity" in res.w_spec


# ---------------------------------------------------------------------------
# analyze_spatial_model — durbin / slx / error variants
# ---------------------------------------------------------------------------


def test_durbin_total_impacts_match_coefficients(sar_field, grid_gdf, grid_w):
    res = _lag_result(sar_field, grid_gdf, grid_w, model="sdm")
    tidy = res.df.set_index("term")["estimate"]
    impacts = res.impacts.set_index("term")
    assert np.isfinite(res.rho)
    for term in ("x1", "x2"):
        expected = (tidy[term] + tidy[f"W_{term}"]) / (1.0 - res.rho)
        assert abs(impacts.loc[term, "total"] - expected) < 1e-8


def test_durbin_tidy_has_slx_terms(sar_field, grid_gdf, grid_w):
    res = _lag_result(sar_field, grid_gdf, grid_w, model="sdm")
    terms = list(res.df["term"])
    assert "W_x1" in terms and "W_x2" in terms
    assert res.model == "sdm"


def test_slx_impacts_are_analytic(sar_field, grid_gdf, grid_w):
    res = _lag_result(sar_field, grid_gdf, grid_w, model="slx")
    tidy = res.df.set_index("term")
    impacts = res.impacts.set_index("term")
    for term in ("x1", "x2"):
        assert impacts.loc[term, "direct"] == pytest.approx(
            tidy.loc[term, "estimate"], abs=1e-12
        )
        assert impacts.loc[term, "se_direct"] == pytest.approx(
            tidy.loc[term, "se"], abs=1e-12
        )
        assert impacts.loc[term, "indirect"] == pytest.approx(
            tidy.loc[f"W_{term}", "estimate"], abs=1e-12
        )
        assert impacts.loc[term, "total"] == pytest.approx(
            impacts.loc[term, "direct"] + impacts.loc[term, "indirect"], abs=1e-12
        )
    assert np.isnan(res.rho)  # no spatially lagged outcome in SLX
    assert res.n_draws == 0  # analytic impacts use no Monte-Carlo draws


def test_error_model_has_lambda_and_no_impacts(sar_field, grid_gdf, grid_w):
    res = _lag_result(sar_field, grid_gdf, grid_w, model="sem")
    assert np.isfinite(res.lam)
    assert np.isnan(res.rho)
    assert res.impacts is None
    assert any("not defined" in note for note in res.notes)


def test_durbin_error_gm_raises(sar_field, grid_gdf, grid_w):
    with pytest.raises(ValueError, match="no GM estimator"):
        _lag_result(sar_field, grid_gdf, grid_w, model="sdem", method="gm")


def test_durbin_error_ml_runs(sar_field, grid_gdf, grid_w):
    res = _lag_result(sar_field, grid_gdf, grid_w, model="sdem")
    assert np.isfinite(res.lam)
    assert res.impacts is not None
    assert list(res.impacts["term"]) == ["x1", "x2"]


# ---------------------------------------------------------------------------
# analyze_spatial_model — validation order
# ---------------------------------------------------------------------------


def test_missing_column_raises_keyerror(sar_field, grid_gdf, grid_w):
    with pytest.raises(KeyError, match="nope"):
        analyze_spatial_model(
            sar_field, "y", ["nope"], gdf=grid_gdf, w=grid_w, entity="unit"
        )


def test_non_numeric_outcome_raises_typeerror(sar_field, grid_gdf, grid_w):
    bad = sar_field.assign(y=sar_field["y"].astype(str))
    with pytest.raises(TypeError, match="numeric"):
        analyze_spatial_model(bad, "y", ["x1"], gdf=grid_gdf, w=grid_w, entity="unit")


def test_unknown_model_raises_valueerror(sar_field, grid_gdf, grid_w):
    with pytest.raises(ValueError, match="unknown model"):
        _lag_result(sar_field, grid_gdf, grid_w, model="sarar")


def test_unknown_period_raises_valueerror(sar_field, grid_gdf, grid_w):
    with pytest.raises(ValueError, match="period"):
        _lag_result(sar_field, grid_gdf, grid_w, period=1999)


def test_zero_variance_covariate_raises_valueerror(sar_field, grid_gdf, grid_w):
    flat = sar_field.assign(x1=1.0)
    with pytest.raises(ValueError, match="zero variance"):
        analyze_spatial_model(
            flat, "y", ["x1", "x2"], gdf=grid_gdf, w=grid_w, entity="unit"
        )


def test_missing_roles_raise_valueerror(sar_field, grid_gdf, grid_w):
    with pytest.raises(ValueError, match="outcome"):
        analyze_spatial_model(sar_field, gdf=grid_gdf, w=grid_w, entity="unit")


# ---------------------------------------------------------------------------
# analyze_spatial_diagnostics
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def diag_result(sar_field, grid_gdf, grid_w):
    return analyze_spatial_diagnostics(
        sar_field,
        "y",
        ["x1", "x2"],
        gdf=grid_gdf,
        w=grid_w,
        entity="unit",
        time="year",
    )


def test_diagnostics_frame_shape(diag_result):
    assert isinstance(diag_result, SpatialDiagnosticsResult)
    assert list(diag_result.df["test"]) == [
        "moran_residuals",
        "lm_lag",
        "lm_error",
        "robust_lm_lag",
        "robust_lm_error",
        "lm_sarma",
    ]
    assert list(diag_result.df.columns) == ["test", "statistic", "df", "p"]
    assert diag_result.df["p"].between(0.0, 1.0).all()
    assert diag_result.gt is not None


def test_diagnostics_recommend_lag_on_sar_dgp(diag_result):
    # The SAR DGP should trip robust LM lag but not robust LM error.
    by_test = diag_result.df.set_index("test")
    assert by_test.loc["robust_lm_lag", "p"] < 0.05
    assert by_test.loc["robust_lm_error", "p"] >= 0.05
    assert diag_result.recommendation == "sar"
    assert "SAR" in diag_result.reasoning
    assert diag_result.reasoning
    assert diag_result.moran_i_resid > 0
    assert diag_result.ols_model is not None
    assert diag_result.alpha == 0.05


def test_diagnostics_interpret_is_association_only(diag_result):
    text = diag_result.interpret()
    assert "causes" not in text
    assert "effect of" not in text
    assert text.endswith(_ASSOC_NOTE)
    assert "`sar`" in text


def test_diagnostics_bad_alpha_raises(sar_field, grid_gdf, grid_w):
    with pytest.raises(ValueError, match="alpha"):
        analyze_spatial_diagnostics(
            sar_field, "y", ["x1"], gdf=grid_gdf, w=grid_w, entity="unit", alpha=1.5
        )


# ---------------------------------------------------------------------------
# analyze_spatial_model_by_weights
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def two_weights(grid_gdf, grid_w):
    return {"queen": grid_w, "knn4": make_weights(grid_gdf, method="knn", k=4)}


@pytest.fixture(scope="module")
def robustness_result(sar_field, grid_gdf, two_weights):
    return analyze_spatial_model_by_weights(
        sar_field,
        "y",
        ["x1", "x2"],
        gdf=grid_gdf,
        weights=two_weights,
        entity="unit",
        time="year",
        n_draws=N_DRAWS,
    )


def test_by_weights_frame(robustness_result):
    res = robustness_result
    assert isinstance(res, WeightsRobustnessResult)
    assert len(res.df) == 2
    assert list(res.df["weights"]) == ["queen", "knn4"]
    for col in (
        "weights",
        "rho",
        "direct",
        "se_direct",
        "indirect",
        "se_indirect",
        "total",
        "se_total",
        "aic",
        "n_obs",
    ):
        assert col in res.df.columns
    assert res.baseline == "queen"
    assert res.focal == "x1"
    assert res.model == "sdm"
    assert (res.df["n_obs"] == 64).all()
    assert res.gt is not None


def test_by_weights_figure_has_three_facets(robustness_result):
    fig = robustness_result.fig
    assert isinstance(fig, go.Figure)
    titles = [a.text for a in fig.layout.annotations]
    for label in ("Direct", "Indirect", "Total"):
        assert label in titles
    assert fig.layout.xaxis3 is not None  # third facet exists
    # baseline dashed reference line in each facet
    dashed = [s for s in fig.layout.shapes if s.line.dash == "dash"]
    assert len(dashed) == 3
    # entity hover contract on the dot traces
    assert all(t.hovertemplate.endswith("<extra></extra>") for t in fig.data)
    assert all(t.customdata is not None for t in fig.data)


def test_by_weights_is_reproducible(
    sar_field, grid_gdf, two_weights, robustness_result
):
    again = analyze_spatial_model_by_weights(
        sar_field,
        "y",
        ["x1", "x2"],
        gdf=grid_gdf,
        weights=two_weights,
        entity="unit",
        time="year",
        n_draws=N_DRAWS,
    )
    pd.testing.assert_frame_equal(again.df, robustness_result.df)


def test_by_weights_interpret_is_association_only(robustness_result):
    text = robustness_result.interpret()
    assert "causes" not in text
    assert "effect of" not in text
    assert text.endswith(_ASSOC_NOTE)
    assert "queen" in text


def test_by_weights_rejects_models_without_impacts(sar_field, grid_gdf, two_weights):
    with pytest.raises(ValueError, match="impact decomposition"):
        analyze_spatial_model_by_weights(
            sar_field,
            "y",
            ["x1"],
            gdf=grid_gdf,
            weights=two_weights,
            model="ols",
            entity="unit",
        )


def test_by_weights_unknown_baseline_raises(sar_field, grid_gdf, two_weights):
    with pytest.raises(ValueError, match="baseline"):
        analyze_spatial_model_by_weights(
            sar_field,
            "y",
            ["x1"],
            gdf=grid_gdf,
            weights=two_weights,
            baseline="hexagon",
            entity="unit",
            n_draws=N_DRAWS,
        )


def test_by_weights_default_suite(sar_field, grid_gdf):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = analyze_spatial_model_by_weights(
            sar_field,
            "y",
            ["x1", "x2"],
            gdf=grid_gdf,
            model="sar",
            entity="unit",
            time="year",
            n_draws=N_DRAWS,
        )
    # The lattice's contiguity graphs are complete: no unit needs attaching.
    assert not [w for w in caught if "neighbor (islands" in str(w.message)]
    assert list(res.df["weights"]) == [
        "knn4",
        "knn6",
        "knn8",
        "queen",
        "rook",
        "inv_distance",
        "inv_distance2",
    ]
    assert res.baseline == "knn4"
    assert res.df["total"].notna().all()


# ---------------------------------------------------------------------------
# Model names are the acronyms; the descriptive names were removed in 0.2.3
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("old", ["lag", "error", "durbin", "durbin_error"])
def test_removed_model_names_are_refused(sar_field, grid_gdf, grid_w, old):
    with pytest.raises(ValueError, match=f"unknown model '{old}'.*'sdm'"):
        _lag_result(sar_field, grid_gdf, grid_w, model=old)


def test_model_acronyms_ignore_case(sar_field, grid_gdf, grid_w):
    res = _lag_result(sar_field, grid_gdf, grid_w, model="SAR")
    assert res.model == "sar"


def test_by_weights_refuses_removed_model_names(sar_field, grid_gdf):
    weights = {"queen": make_weights(grid_gdf, method="queen")}
    with pytest.raises(ValueError, match="unknown model 'durbin'"):
        analyze_spatial_model_by_weights(
            sar_field,
            "y",
            ["x1", "x2"],
            gdf=grid_gdf,
            weights=weights,
            model="durbin",
            entity="unit",
            time="year",
            n_draws=N_DRAWS,
        )


def test_default_model_is_sdm():
    import inspect

    from geometrics.spatial_models import analyze_spatial_model

    params = inspect.signature(analyze_spatial_model).parameters
    assert params["model"].default == "sdm"
    assert params["seed"].default == 12345


def test_model_titles_keep_acronyms_and_proper_names():
    from geometrics.spatial_models import _MODELS, _model_title

    assert _model_title("sdm") == "Spatial Durbin (SDM)"
    assert _model_title("ols") == "OLS"
    assert _model_title("slx") == "SLX"
    for model in _MODELS:
        title = _model_title(model)
        assert title[0].isupper()
        assert title[1:] == title[1:].replace("durbin", "Durbin")  # no lowered names


# ---------------------------------------------------------------------------
# impact_method: the exact LeSage-Pace split (default) vs the legacy approximation
# ---------------------------------------------------------------------------


def _exact_direct_total(res, term: str, w_dense: np.ndarray) -> tuple[float, float]:
    """Direct/total of ``term`` from the exact impact matrix (I - rho W)^-1 (b I + g W)."""
    tidy = res.df.set_index("term")["estimate"]
    n = w_dense.shape[0]
    multiplier = np.linalg.inv(np.eye(n) - res.rho * w_dense)
    s = multiplier @ (tidy[term] * np.eye(n) + tidy[f"W_{term}"] * w_dense)
    return float(np.trace(s) / n), float(s.sum() / n)


def test_sdm_default_impacts_are_exact(sar_field, grid_gdf, grid_w):
    res = _lag_result(sar_field, grid_gdf, grid_w, model="sdm")
    assert res.impact_method == "exact"
    impacts = res.impacts.set_index("term")
    w_dense = grid_w.full()[0]
    for term in ("x1", "x2"):
        direct, total = _exact_direct_total(res, term, w_dense)
        assert impacts.loc[term, "direct"] == pytest.approx(direct, abs=1e-10)
        assert impacts.loc[term, "total"] == pytest.approx(total, abs=1e-10)
        assert impacts.loc[term, "indirect"] == pytest.approx(total - direct, abs=1e-10)


def test_sdm_legacy_impacts_omit_the_lag_from_the_direct_effect(
    sar_field, grid_gdf, grid_w
):
    exact = _lag_result(sar_field, grid_gdf, grid_w, model="sdm")
    legacy = _lag_result(
        sar_field, grid_gdf, grid_w, model="sdm", impact_method="legacy"
    )
    assert legacy.impact_method == "legacy"
    tidy = legacy.df.set_index("term")["estimate"]
    w_dense = grid_w.full()[0]
    n = w_dense.shape[0]
    adi = float(np.trace(np.linalg.inv(np.eye(n) - legacy.rho * w_dense)) / n)
    e, lg = exact.impacts.set_index("term"), legacy.impacts.set_index("term")
    for term in ("x1", "x2"):
        assert lg.loc[term, "direct"] == pytest.approx(adi * tidy[term], abs=1e-10)
        # the total is the same under both splits; only direct/indirect move
        assert lg.loc[term, "total"] == pytest.approx(e.loc[term, "total"], abs=1e-10)
        assert lg.loc[term, "direct"] != pytest.approx(e.loc[term, "direct"], abs=1e-6)


def test_sar_impacts_agree_across_methods(sar_field, grid_gdf, grid_w):
    exact = _lag_result(sar_field, grid_gdf, grid_w, model="sar")
    legacy = _lag_result(
        sar_field, grid_gdf, grid_w, model="sar", impact_method="legacy"
    )
    e, lg = exact.impacts.set_index("term"), legacy.impacts.set_index("term")
    for key in ("direct", "indirect", "total"):
        assert np.allclose(e[key], lg[key], atol=1e-10)


def test_impact_method_validation(sar_field, grid_gdf, grid_w, two_weights):
    with pytest.raises(ValueError, match="impact_method"):
        _lag_result(sar_field, grid_gdf, grid_w, model="sdm", impact_method="full")
    with pytest.raises(ValueError, match="impact_method"):
        analyze_spatial_model_by_weights(
            sar_field,
            "y",
            ["x1"],
            gdf=grid_gdf,
            weights=two_weights,
            entity="unit",
            time="year",
            impact_method="simple",
        )


def test_by_weights_records_impact_method(
    robustness_result, sar_field, grid_gdf, two_weights
):
    assert robustness_result.impact_method == "exact"
    legacy = analyze_spatial_model_by_weights(
        sar_field,
        "y",
        ["x1", "x2"],
        gdf=grid_gdf,
        weights=two_weights,
        entity="unit",
        time="year",
        n_draws=N_DRAWS,
        impact_method="legacy",
    )
    assert legacy.impact_method == "legacy"
    # totals agree, the direct/indirect split moves
    assert np.allclose(legacy.df["total"], robustness_result.df["total"], atol=1e-10)


# ---------------------------------------------------------------------------
# alpha=: the significance level of the robustness figure and reading
# ---------------------------------------------------------------------------


def test_by_weights_alpha_sets_whiskers_hover_and_subtitle(
    robustness_result, sar_field, grid_gdf, two_weights
):
    from geometrics._impacts import critical_z

    assert robustness_result.alpha == 0.05
    ninety = analyze_spatial_model_by_weights(
        sar_field,
        "y",
        ["x1", "x2"],
        gdf=grid_gdf,
        weights=two_weights,
        entity="unit",
        time="year",
        n_draws=N_DRAWS,
        alpha=0.10,
    )
    assert ninety.alpha == 0.10
    # same draws (same seed), so the estimates match and only the width moves
    assert np.allclose(ninety.df["se_total"], robustness_result.df["se_total"])
    by_name = {}
    for trace in ninety.fig.data:
        by_name.setdefault(trace.name, []).append(trace)
    alt = by_name["alternative"][0]  # first facet = direct
    se = ninety.df.loc[ninety.df["weights"] != ninety.baseline, "se_direct"]
    assert np.allclose(alt.error_x.array, critical_z(0.10) * se.to_numpy())
    assert all("90% CI" in t.hovertemplate for t in ninety.fig.data)
    layout = str(ninety.fig.layout.to_plotly_json())
    assert "90% CIs" in layout and "95%" not in layout
    assert "95% CIs" in str(robustness_result.fig.layout.to_plotly_json())


def test_by_weights_alpha_validation(sar_field, grid_gdf, two_weights):
    for bad in (0, 1, -0.1, True, "0.1"):
        with pytest.raises(ValueError, match="alpha"):
            analyze_spatial_model_by_weights(
                sar_field,
                "y",
                ["x1"],
                gdf=grid_gdf,
                weights=two_weights,
                entity="unit",
                time="year",
                alpha=bad,
            )


def test_by_weights_interpret_follows_alpha(robustness_result):
    import dataclasses as dc

    from geometrics.pedagogy._format import split_by_significance

    for alpha in (0.05, 0.10, 0.5):
        res = dc.replace(robustness_result, alpha=alpha)
        text = res.interpret()
        level = f"{100 * (1 - alpha):g}% interval"
        assert level in text
        items = [
            (str(r.weights), float(r.indirect), float(r.se_indirect))
            for r in res.df.itertuples()
        ]
        sig, nsig = split_by_significance(items, alpha)
        assert f"At the {100 * alpha:g}% level, the indirect (spillover) impact" in text
        if sig and nsig:
            assert f"significant under {len(sig)} of the {len(items)}" in text
        elif sig:
            assert f"significant under all {len(items)}" in text
        else:
            assert "not significant under any" in text


def test_by_weights_zero_line_only_where_an_interval_reaches_zero(robustness_result):
    fig = robustness_result.fig
    zero_lines = [s for s in fig.layout.shapes if s.line.dash == "dot" and s.x0 == 0.0]
    z = 1.959963984540054
    expected = 0
    for key in ("direct", "indirect", "total"):
        lo = robustness_result.df[key] - z * robustness_result.df["se_" + key]
        hi = robustness_result.df[key] + z * robustness_result.df["se_" + key]
        expected += int(lo.min() <= 0.0 <= hi.max())
    assert len(zero_lines) == expected

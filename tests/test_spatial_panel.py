"""Known-answer tests for ``analyze_spatial_panel_model``.

Panels are simulated on the 8x8 lattice from
:func:`geometrics.sandbox._dgp.spatial_panel` with planted parameters. The unit and time
effects are correlated with the regressors, so the right fixed effects matter. Each
recovery test plants only the effects its specification removes, so the estimator is
correctly specified; the Lee-Yu transformation then makes every parameter, ``sigma2_e``
included, consistent. A 20-seed probe put the largest |z| over all parameters of any
model x effects cell at about 3, so 3.5 standard errors is the per-parameter bound.

The weights are row-standardized queen contiguity (``make_weights``), so every row
sums to one. Several identities below (``total = (beta + theta)/(1 - rho)``, Lee-Yu
with time effects) need that.
"""

from __future__ import annotations

import dataclasses
import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

from geometrics._labels import _LABELS_KEY
from geometrics._validation import GeometricsWarning
from geometrics.sandbox._dgp import dense_w, spatial_panel
from geometrics.spatial_panel import analyze_spatial_panel_model
from geometrics.weights import make_weights

BETA = (1.0, -0.5)
THETA = (0.5, 0.3)
RHO, LAM = 0.4, 0.3
SIGMA = 0.5
N_T = 10
SEED = 1000

TRUTH = {
    ("Main", "x1"): BETA[0],
    ("Main", "x2"): BETA[1],
    ("Wx", "x1"): THETA[0],
    ("Wx", "x2"): THETA[1],
    ("Spatial", "rho"): RHO,
    ("Spatial", "lambda"): LAM,
    ("Variance", "sigma2_e"): SIGMA**2,
    ("Main", "tau (y, t-1)"): 0.4,
    ("Main", "psi (Wy, t-1)"): 0.1,
}


def _long(
    y: np.ndarray, x: np.ndarray, ids: list[str], *, year0: int = 2001
) -> pd.DataFrame:
    """Time-major ``(T, n)``/``(T, n, k)`` arrays -> long frame ``unit, year, x1.., y``."""
    n_t, n = y.shape
    frame = pd.DataFrame(
        {
            "unit": np.tile(ids, n_t),
            "year": np.repeat(np.arange(year0, year0 + n_t), n),
            "y": y.ravel(),
        }
    )
    for j in range(x.shape[2]):
        frame[f"x{j + 1}"] = x[:, :, j].ravel()
    return frame


def _simulate(grid_gdf, w, model: str, fe: str = "both", seed: int = SEED, **extra):
    ids = list(grid_gdf["unit"])
    kw = {
        "n_periods": N_T,
        "beta": BETA,
        "sigma": SIGMA,
        "seed": seed,
        "unit_sd": 0.0 if fe == "time" else 1.0,
        "time_sd": 0.0 if fe == "ind" else 1.0,
    }
    if model in ("sdm", "sdem"):
        kw["theta"] = THETA
    if model in ("sar", "sdm", "sac"):
        kw["rho"] = RHO
    if model in ("sem", "sdem", "sac"):
        kw["lam"] = LAM
    kw.update(extra)
    y, x, mu, gamma = spatial_panel(dense_w(w, ids), **kw)
    return _long(y, x, ids), mu, gamma


def _fit(frame, w, *, covs=("x1", "x2"), **kw):
    kw.setdefault("impacts_vcov", "dm")
    return analyze_spatial_panel_model(
        frame, "y", list(covs), w=w, entity="unit", time="year", **kw
    )


@pytest.fixture(scope="module")
def panel_w(grid_gdf):
    """Row-standardized queen weights on the lattice (no islands)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", GeometricsWarning)
        w = make_weights(grid_gdf, method="queen")
    assert not w.islands
    return w


@pytest.fixture(scope="module")
def sdm_both(grid_gdf, panel_w):
    frame, mu, gamma = _simulate(grid_gdf, panel_w, "sdm")
    return frame, _fit(frame, panel_w, gdf=grid_gdf), mu, gamma


# ---------------------------------------------------------------------------
# recovery
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fe", ["ind", "time", "both"])
@pytest.mark.parametrize("model", ["sar", "sdm", "sem", "sdem", "sac"])
def test_recovers_planted_parameters_within_3p5_se(grid_gdf, panel_w, model, fe):
    frame, _, _ = _simulate(grid_gdf, panel_w, model, fe)
    res = _fit(frame, panel_w, model=model, fe_type=fe, leeyu=True)
    assert res.converged
    for row in res.df.itertuples(index=False):
        truth = TRUTH[(row.equation, row.term)]
        assert abs(row.estimate - truth) < 3.5 * row.se, (row.equation, row.term)


def test_unit_and_time_effects_are_recovered(sdm_both):
    _, res, mu, gamma = sdm_both
    # Two-way effects are identified up to a common level: compare centred values.
    alpha = res.fixed_effects["alpha"].to_numpy()
    assert np.corrcoef(alpha, mu)[0, 1] > 0.95
    g = res.time_effects["gamma"].to_numpy()
    assert np.corrcoef(g, gamma)[0, 1] > 0.95
    assert abs(g.mean()) < 1e-10


def test_two_way_fit_beats_unit_effects_when_common_shocks_exist(grid_gdf, panel_w):
    """Ignoring correlated time shocks distorts rho; the two-way model recovers it."""
    frame, _, _ = _simulate(grid_gdf, panel_w, "sar", "both")
    both = _fit(frame, panel_w, model="sar", fe_type="both", leeyu=True)
    ind = _fit(frame, panel_w, model="sar", fe_type="ind")
    assert abs(both.rho - RHO) < abs(ind.rho - RHO)
    assert ind.rho > RHO + 0.1


# ---------------------------------------------------------------------------
# identities
# ---------------------------------------------------------------------------


def test_lee_yu_with_unit_effects_rescales_sigma2_only(grid_gdf, panel_w):
    frame, _, _ = _simulate(grid_gdf, panel_w, "sdm", "ind")
    direct = _fit(frame, panel_w, fe_type="ind")
    leeyu = _fit(frame, panel_w, fe_type="ind", leeyu=True)
    keep = direct.df["equation"] != "Variance"
    np.testing.assert_allclose(
        leeyu.df.loc[keep, "estimate"], direct.df.loc[keep, "estimate"], rtol=1e-6
    )
    assert leeyu.sigma2_e == pytest.approx(direct.sigma2_e * N_T / (N_T - 1), rel=1e-6)
    assert direct.n_obs == 64 * N_T
    assert leeyu.n_obs == 64 * (N_T - 1)


def _coef(res, eq, term):
    row = res.df[(res.df["equation"] == eq) & (res.df["term"] == term)]
    return float(row["estimate"].iloc[0])


def test_sdem_impacts_are_the_coefficients(grid_gdf, panel_w):
    frame, _, _ = _simulate(grid_gdf, panel_w, "sdem")
    res = _fit(frame, panel_w, model="sdem")
    imp = res.impacts.set_index("term")
    for v in ("x1", "x2"):
        b, t = _coef(res, "Main", v), _coef(res, "Wx", v)
        assert imp.loc[v, "direct"] == pytest.approx(b, abs=1e-12)
        assert imp.loc[v, "indirect"] == pytest.approx(t, abs=1e-12)
        assert imp.loc[v, "total"] == pytest.approx(b + t, abs=1e-12)


def test_sdm_total_impact_is_the_long_run_multiplier(sdm_both):
    _, res, _, _ = sdm_both
    imp = res.impacts.set_index("term")
    for v in ("x1", "x2"):
        expected = (_coef(res, "Main", v) + _coef(res, "Wx", v)) / (1.0 - res.rho)
        assert imp.loc[v, "total"] == pytest.approx(expected, rel=1e-10)
        assert imp.loc[v, "direct"] + imp.loc[v, "indirect"] == pytest.approx(
            imp.loc[v, "total"], rel=1e-12
        )


def test_sar_total_impact(grid_gdf, panel_w):
    frame, _, _ = _simulate(grid_gdf, panel_w, "sar")
    res = _fit(frame, panel_w, model="sar")
    imp = res.impacts.set_index("term")
    assert imp.loc["x1", "total"] == pytest.approx(
        _coef(res, "Main", "x1") / (1.0 - res.rho), rel=1e-10
    )
    assert res.wald is None


@pytest.mark.parametrize("model", ["sem", "ols"])
def test_models_without_spillover_impacts(grid_gdf, panel_w, model):
    frame, _, _ = _simulate(grid_gdf, panel_w, "sem")
    res = _fit(frame, panel_w, model=model)
    assert res.impacts is None
    assert res.fig is None
    assert any("not defined" in n for n in res.notes)


def test_dynamic_sdm_short_and_long_run_totals(grid_gdf, panel_w):
    frame, _, _ = _simulate(grid_gdf, panel_w, "sdm", tau=0.4, psi=0.1)
    res = _fit(frame, panel_w, dlag=3)
    imp = res.impacts.set_index(["horizon", "term"])
    assert set(res.impacts["horizon"]) == {"short_run", "long_run"}
    for v in ("x1", "x2"):
        bt = _coef(res, "Main", v) + _coef(res, "Wx", v)
        assert imp.loc[("short_run", v), "total"] == pytest.approx(
            bt / (1.0 - res.rho), rel=1e-10
        )
        assert imp.loc[("long_run", v), "total"] == pytest.approx(
            bt / (1.0 - res.tau - res.rho - res.psi), rel=1e-10
        )
    assert res.n_periods == N_T - 1
    assert res.time_effects["year"].tolist() == list(range(2002, 2001 + N_T))
    assert res.uncorrected is not None
    assert not np.allclose(res.uncorrected["estimate"], res.df["estimate"])


def test_simulated_and_delta_method_impact_ses_agree(sdm_both, panel_w):
    frame, dm, _, _ = sdm_both
    sim = _fit(frame, panel_w, impacts_vcov="sim", n_draws=999)
    for col in ("direct", "indirect", "total"):
        np.testing.assert_allclose(sim.impacts[col], dm.impacts[col], rtol=1e-12)
        np.testing.assert_allclose(
            sim.impacts["se_" + col], dm.impacts["se_" + col], rtol=0.15
        )
    again = _fit(frame, panel_w, impacts_vcov="sim", n_draws=999)
    pd.testing.assert_frame_equal(sim.impacts, again.impacts)


@pytest.mark.parametrize("fe", ["ind", "time", "both"])
def test_ols_equals_the_within_estimator(grid_gdf, panel_w, fe):
    frame, _, _ = _simulate(grid_gdf, panel_w, "sem", fe)
    res = _fit(frame, panel_w, model="ols", fe_type=fe)
    d = frame.copy()
    cols = ["y", "x1", "x2"]
    if fe in ("ind", "both"):
        d[cols] = d[cols] - d.groupby("unit")[cols].transform("mean")
    if fe in ("time", "both"):
        d[cols] = d[cols] - d.groupby("year")[cols].transform("mean")
    beta, *_ = np.linalg.lstsq(
        d[["x1", "x2"]].to_numpy(), d["y"].to_numpy(), rcond=None
    )
    np.testing.assert_allclose(res.df["estimate"].iloc[:2], beta, rtol=1e-8)
    assert np.isnan(res.rho) and np.isnan(res.lam)


# ---------------------------------------------------------------------------
# options
# ---------------------------------------------------------------------------


def test_durbin_subset_and_lag_only_regressor(sdm_both, panel_w):
    frame = sdm_both[0]
    sub = _fit(frame, panel_w, durbin=["x1"])
    wx = sub.df[sub.df["equation"] == "Wx"]["term"].tolist()
    assert wx == ["x1"]
    lag_only = _fit(frame, panel_w, covs=("x1",), durbin=["x1", "x2"])
    assert lag_only.df[lag_only.df["equation"] == "Main"]["term"].tolist() == ["x1"]
    assert lag_only.df[lag_only.df["equation"] == "Wx"]["term"].tolist() == ["x1", "x2"]
    assert lag_only.durbin == ("x1", "x2")
    assert set(lag_only.impacts["term"]) == {"x1", "x2"}


@pytest.mark.parametrize("vce", ["cluster", "dkraay"])
def test_robust_vce_changes_only_the_standard_errors(sdm_both, panel_w, vce):
    frame, oim, _, _ = sdm_both
    rob = _fit(frame, panel_w, vcov=vce)
    np.testing.assert_allclose(rob.df["estimate"], oim.df["estimate"], rtol=1e-10)
    assert not np.allclose(rob.df["se"], oim.df["se"])
    assert rob.log_likelihood == pytest.approx(oim.log_likelihood)


def test_weights_alone_match_the_geometry_path(sdm_both, panel_w):
    frame, with_gdf, _, _ = sdm_both
    alone = _fit(frame, panel_w)
    pd.testing.assert_frame_equal(alone.df, with_gdf.df)
    assert alone.fig_map is None
    assert isinstance(with_gdf.fig_map, go.Figure)


def test_default_weights_from_geometry_warn(sdm_both, grid_gdf):
    frame = sdm_both[0]
    with pytest.warns(GeometricsWarning):
        res = analyze_spatial_panel_model(
            frame,
            "y",
            ["x1", "x2"],
            gdf=grid_gdf,
            entity="unit",
            time="year",
            impacts_vcov="dm",
        )
    assert any("defaulted" in n for n in res.notes)


def test_unbalanced_panel_is_balanced_with_a_warning(sdm_both, grid_gdf, panel_w):
    frame = sdm_both[0]
    gapped = frame.drop(
        index=frame.index[(frame["unit"] == "u10") & (frame["year"] == 2005)]
    )
    with pytest.warns(GeometricsWarning, match="balanced the panel"):
        res = _fit(gapped, panel_w)
    assert res.n_units == 63
    assert res.n_obs == 63 * N_T
    sub_gdf = grid_gdf[grid_gdf["unit"] != "u10"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", GeometricsWarning)
        w63 = make_weights(sub_gdf, method="queen")
    ref = _fit(frame[frame["unit"] != "u10"], w63)
    np.testing.assert_allclose(res.df["estimate"], ref.df["estimate"], rtol=1e-8)


# ---------------------------------------------------------------------------
# result surface
# ---------------------------------------------------------------------------


def test_result_surface(sdm_both):
    _, res, _, _ = sdm_both
    with pytest.raises(dataclasses.FrozenInstanceError):
        res.rho = 0.0  # type: ignore[misc]
    assert list(res.df.columns) == ["equation", "term", "estimate", "se", "z", "p"]
    assert res.tidy() is res.df
    assert len(res.glance()) == 1
    assert res.vcov.shape == (len(res.df), len(res.df))
    assert list(res.vcov.index) == list(res.vcov.columns)
    assert res.wald["test"].tolist() == ["theta = 0", "rho = 0", "theta + rho*beta = 0"]
    assert res.fixed_effects.shape == (64, 2)
    assert res.time_effects.shape == (N_T, 2)
    assert res.n_params == len(res.df)
    assert res.aic == pytest.approx(-2 * res.log_likelihood + 2 * res.n_params)
    assert res.bic > res.aic
    assert 0.0 < res.r2_within <= 1.0
    assert res.w_spec
    titles = [a.text for a in res.fig.layout.annotations]
    assert {"Direct", "Indirect", "Total"} <= set(titles)
    for trace in res.fig.data:
        assert trace.customdata is not None
    assert res.gt is not None


def test_interpret_is_association_only(sdm_both, grid_gdf, panel_w):
    _, res, _, _ = sdm_both
    frame, _, _ = _simulate(grid_gdf, panel_w, "sdm", tau=0.4, psi=0.1)
    dyn = _fit(frame, panel_w, dlag=3)
    for r in (res, dyn):
        text = r.interpret().lower()
        assert "causes" not in text
        assert "effect of" not in text
        assert r.explain() is not None
    assert (
        "short run" in dyn.interpret().lower() or "short-run" in dyn.interpret().lower()
    )


# ---------------------------------------------------------------------------
# validation order
# ---------------------------------------------------------------------------


def test_missing_column_raises_keyerror(sdm_both, panel_w):
    with pytest.raises(KeyError):
        _fit(sdm_both[0], panel_w, covs=("x1", "nope"))


def test_non_numeric_covariate_raises_typeerror(sdm_both, panel_w):
    frame = sdm_both[0].assign(x2="a")
    with pytest.raises(TypeError):
        _fit(frame, panel_w)


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        ({"model": "gspre"}, "unknown model"),
        ({"fe_type": "re"}, "unknown fe_type"),
        ({"dlag": 4}, "dlag must be"),
        ({"model": "sem", "dlag": 1}, "dynamic terms"),
        ({"leeyu": True, "dlag": 1}, "Lee-Yu"),
        ({"vcov": "robust"}, "unknown vcov"),
        ({"model": "sar", "durbin": ["x1"]}, "durbin= applies"),
        ({"impacts_vcov": "none"}, "unknown impacts_vcov"),
    ],
)
def test_bad_options_raise_valueerror(sdm_both, panel_w, kw, match):
    with pytest.raises(ValueError, match=match):
        _fit(sdm_both[0], panel_w, **kw)


def test_no_weights_and_no_geometry_raises(sdm_both):
    with pytest.raises(ValueError, match="pass w="):
        analyze_spatial_panel_model(
            sdm_both[0], "y", ["x1"], entity="unit", time="year"
        )


def test_covariate_absorbed_by_the_effects_raises(sdm_both, panel_w):
    frame = sdm_both[0].copy()
    frame["x3"] = frame["unit"].str[1:].astype(float)  # time-invariant
    with pytest.raises(ValueError, match="absorbed"):
        _fit(frame, panel_w, covs=("x1", "x3"), fe_type="ind")


@pytest.mark.filterwarnings("ignore::geometrics._validation.GeometricsWarning")
def test_lee_yu_time_effects_need_row_standardized_weights(sdm_both, grid_gdf):
    from libpysal import weights

    wb = weights.Queen.from_dataframe(
        grid_gdf, ids=list(grid_gdf["unit"]), use_index=False, silence_warnings=True
    )
    with pytest.raises(ValueError, match="row-standardized"):
        _fit(sdm_both[0], wb, leeyu=True)


# ---------------------------------------------------------------------------
# dynamic bias correction (Monte Carlo)
# ---------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.parametrize(
    ("fe", "unit_sd", "time_sd"),
    [("ind", 1.0, 0.0), ("time", 0.0, 1.0), ("both", 1.0, 1.0)],
)
def test_bias_correction_shrinks_the_dynamic_bias(fe, unit_sd, time_sd):
    """Over 40 short panels (n = 49, T = 8) the correction shrinks the worst bias.

    With unit effects the QML ``tau`` is biased down by about 0.11 (Nickell-type); with
    time effects only, it is unbiased and the correction works on ``rho``/``sigma2``.
    """
    from geometrics._panel_ml import fit_spatial_panel
    from geometrics.sandbox._dgp import lattice_w

    w, _ = lattice_w(7)
    wd = dense_w(w, list(range(49)))
    raw, corrected = [], []
    for r in range(40):
        y, x, _, _ = spatial_panel(
            wd,
            n_periods=8,
            beta=(1.0,),
            theta=(0.5,),
            rho=0.3,
            tau=0.4,
            psi=0.1,
            unit_sd=unit_sd,
            time_sd=time_sd,
            seed=500 + r,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", GeometricsWarning)
            fit = fit_spatial_panel(
                y, x, wd, model="sdm", fe_type=fe, dlag=3, x_names=["x"]
            )
        raw.append(fit.params_uncorrected)
        corrected.append(fit.params)
    tau = fit.index("Main", "tau")
    rho = fit.index("Spatial", "rho")
    truth = np.array([0.4, 0.1, 1.0, 0.5, 0.3, 1.0])  # tau, psi, x, Wx, rho, sigma2
    assert [t for _, t in fit.names] == ["tau", "psi", "x", "x", "rho", "sigma2_e"]
    bias_raw = np.mean(raw, axis=0) - truth
    bias_cor = np.mean(corrected, axis=0) - truth
    assert abs(bias_cor[tau]) < 0.03
    assert abs(bias_cor[rho]) < 0.03
    assert np.max(np.abs(bias_cor)) < 0.6 * np.max(np.abs(bias_raw))


# ---------------------------------------------------------------------------
# inputs that would otherwise give meaningless numbers
# ---------------------------------------------------------------------------


def _quiet_fit(frame, w, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", GeometricsWarning)
        return _fit(frame, w, **kw)


def test_absorbed_float_covariate_raises(sdm_both, panel_w):
    """A time-invariant covariate with non-integer values is still absorbed."""
    frame = sdm_both[0]
    units = frame["unit"].unique()
    level = dict(zip(units, np.resize([0.1, 0.3, 0.7], len(units)), strict=True))
    frame = frame.assign(z=frame["unit"].map(level))
    with pytest.raises(ValueError, match=r"covariate 'z'.*absorbed"):
        _fit(frame, panel_w, covs=("x1", "z"), fe_type="ind")


def test_collinear_covariates_raise(sdm_both, panel_w):
    frame = sdm_both[0]
    frame = frame.assign(x3=2.0 * frame["x1"] + frame["x2"])
    with pytest.raises(ValueError, match=r"covariate 'x3'.*collinear"):
        _fit(frame, panel_w, covs=("x1", "x2", "x3"), model="sar")
    with pytest.raises(ValueError, match="more than once"):
        _fit(frame, panel_w, covs=("x1", "x1", "x2"))


def test_time_only_covariate_in_durbin_raises_with_a_hint(sdm_both, panel_w):
    """Under row-standardized W, W x = x for a series that varies only over time."""
    frame = sdm_both[0]
    years = sorted(frame["year"].unique())
    national = dict(zip(years, np.linspace(0.0, 1.0, len(years)), strict=True))
    frame = frame.assign(m=frame["year"].map(national) ** 2)
    with pytest.raises(ValueError, match=r"spatial lag of 'm'.*W x = x"):
        _fit(frame, panel_w, covs=("x1", "m"), fe_type="ind")
    res = _quiet_fit(frame, panel_w, covs=("x1", "m"), fe_type="ind", durbin=["x1"])
    assert res.df["se"].between(0.0, 10.0).all()


def test_regressor_with_no_variation_after_the_first_period_raises(sdm_both, panel_w):
    frame = sdm_both[0]
    frame = frame.assign(first=(frame["year"] == frame["year"].min()).astype(float))
    with pytest.raises(ValueError, match=r"covariate 'first'.*absorbed"):
        _fit(frame, panel_w, covs=("x1", "first"), model="sar", fe_type="ind", dlag=1)


def test_reserved_and_key_columns_are_rejected(sdm_both, panel_w):
    frame = sdm_both[0]
    with pytest.raises(ValueError, match="dynamic lag parameters"):
        _fit(frame.rename(columns={"x1": "tau"}), panel_w, covs=("tau", "x2"))
    with pytest.raises(TypeError, match="'unit' needs to be numeric"):
        _fit(frame, panel_w, covs=("x1", "unit"))  # string ids fail the dtype check
    from libpysal.weights import full2W

    ids = list(panel_w.id_order)
    numeric = frame.assign(unit=frame["unit"].map({u: i for i, u in enumerate(ids)}))
    w_int = full2W(dense_w(panel_w, ids), ids=list(range(len(ids))))
    with pytest.raises(ValueError, match="entity column 'unit'"):
        _fit(numeric, w_int, covs=("x1", "unit"))
    with pytest.raises(ValueError, match="cannot include the outcome"):
        _fit(frame, panel_w, durbin=["x1", "y"])


def test_covariate_labels_never_rename_model_parameters(sdm_both, panel_w):
    frame = sdm_both[0].rename(columns={"x2": "rho"})
    frame.attrs[_LABELS_KEY] = {"rho": "Road density"}
    res = _fit(frame, panel_w, covs=("x1", "rho"), model="sar")
    terms = set(zip(res.df["equation"], res.df["term"], strict=True))
    assert ("Main", "Road density") in terms and ("Spatial", "rho") in terms
    assert ("Main", "rho") not in terms
    assert "Spatial:rho" in res.vcov.index


def test_the_time_column_can_be_a_trend(sdm_both, panel_w):
    frame = sdm_both[0]
    trend = _fit(frame, panel_w, covs=("x1", "year"), model="sar", fe_type="ind")
    copy = _fit(
        frame.assign(t=frame["year"].astype(float)),
        panel_w,
        covs=("x1", "t"),
        model="sar",
        fe_type="ind",
    )
    np.testing.assert_allclose(trend.df["estimate"], copy.df["estimate"], rtol=1e-10)


def test_conflicting_duplicates_raise(sdm_both, panel_w):
    frame = sdm_both[0]
    noisy = frame.iloc[:20].assign(y=lambda d: d["y"] + 1.0)
    with pytest.raises(ValueError, match="different values"):
        _fit(pd.concat([noisy, frame], ignore_index=True), panel_w)


def test_dynamic_models_order_periods_by_value(grid_gdf, panel_w):
    frame, _, _ = _simulate(
        grid_gdf, panel_w, "sar", "ind", tau=0.4, n_periods=12, burn=30
    )
    as_text = frame.assign(year=(frame["year"] - 2000).astype(str))
    a = _quiet_fit(frame, panel_w, model="sar", fe_type="ind", dlag=1)
    b = _quiet_fit(as_text, panel_w, model="sar", fe_type="ind", dlag=1)
    np.testing.assert_allclose(a.df["estimate"], b.df["estimate"], rtol=1e-10)


def test_dynamic_models_reject_gaps_between_periods(grid_gdf, panel_w):
    frame, _, _ = _simulate(grid_gdf, panel_w, "sar", "ind", tau=0.4)
    gapped = frame[~frame["year"].isin([2004, 2007])]
    with pytest.raises(ValueError, match="equally spaced"):
        _fit(gapped, panel_w, model="sar", fe_type="ind", dlag=1)
    with pytest.warns(GeometricsWarning, match="unequally spaced"):
        _fit(gapped, panel_w, model="sar", fe_type="ind", vcov="dkraay")


def test_numeric_options_are_coerced_and_recorded(sdm_both, panel_w):
    frame = sdm_both[0]
    a = _fit(frame, panel_w, vcov="dkraay", dkraay_lags=2.0)
    b = _fit(frame, panel_w, vcov="dkraay", dkraay_lags=2)
    np.testing.assert_allclose(a.df["se"], b.df["se"], rtol=1e-12)
    assert a.options["dkraay_lags"] == 2
    default = _fit(frame, panel_w, vcov="dkraay")
    assert default.options["dkraay_lags"] == 2  # floor(4 (10/100)^(2/9)) = 2
    assert _fit(frame, panel_w).options["dkraay_lags"] is None
    with pytest.warns(GeometricsWarning, match="dkraay_lags is ignored"):
        _fit(frame, panel_w, dkraay_lags=3)
    res = _fit(frame, panel_w, impacts_vcov="sim", n_draws=50.0)
    assert res.options["n_draws"] == 50
    with pytest.raises(ValueError, match="n_draws must be an integer"):
        _fit(frame, panel_w, impacts_vcov="sim", n_draws=2.5)
    with pytest.raises(ValueError, match="n_draws must be an integer"):
        _fit(frame, panel_w, impacts_vcov="sim", n_draws=float("inf"))
    with pytest.raises(ValueError, match="dkraay_lags must be a non-negative"):
        _fit(frame, panel_w, vcov="dkraay", dkraay_lags=float("nan"))
    with pytest.raises(ValueError, match="infinite"):
        _fit(frame.assign(x1=frame["x1"].where(frame.index != 5, np.inf)), panel_w)


@pytest.mark.parametrize("fe", ["time", "both"])
def test_time_effects_bias_correction_is_equivariant_to_rescaling_w(fe):
    """The model is unchanged when W is divided by c and rho multiplied by c.

    The corrected estimates must follow. The time-effects term uses 1'G1/n, which
    scales with W. The old ``1/(1 - rho)`` (exact only for row sums of one) did not,
    and on a binary W it left rho and tau uncorrected.
    """
    from geometrics._panel_ml import fit_spatial_panel
    from geometrics.sandbox._dgp import lattice_w

    w_obj, _ = lattice_w(7)
    w_obj.transform = "b"
    binary = dense_w(w_obj, list(w_obj.id_order))
    c = float(np.max(np.abs(np.linalg.eigvals(binary))))
    y, x, _, _ = spatial_panel(
        binary / c,
        n_periods=6,
        beta=(1.0,),
        rho=0.5,
        tau=0.3,
        unit_sd=1.0 if fe == "both" else 0.0,
        time_sd=1.0,
        seed=7,
        burn=30,
    )
    fits = [
        fit_spatial_panel(y, x, wm, model="sar", fe_type=fe, dlag=1, x_names=["x"])
        for wm in (binary, binary / c)
    ]
    raw, scaled = fits
    rho = raw.names.index(("Spatial", "rho"))
    assert scaled.params_uncorrected[rho] == pytest.approx(
        c * raw.params_uncorrected[rho], rel=1e-6
    )
    assert scaled.params[rho] == pytest.approx(c * raw.params[rho], rel=1e-6)
    others = [i for i in range(len(raw.params)) if i != rho]
    np.testing.assert_allclose(scaled.params[others], raw.params[others], rtol=1e-6)


# ---------------------------------------------------------------------------
# Option names (vce/nsim/vceeffects and the .vce field were removed in 0.2.3)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("old", ["vce", "nsim", "vceeffects"])
def test_removed_option_names_are_refused(sdm_both, panel_w, old):
    with pytest.raises(TypeError, match=old):
        _fit(sdm_both[0], panel_w, **{old: "sim" if old == "vceeffects" else 50})


def test_vcov_type_field_and_option_keys(sdm_both, panel_w):
    res = _fit(sdm_both[0], panel_w, vcov="cluster", impacts_vcov="sim", n_draws=20)
    assert res.vcov_type == "cluster"
    assert res.glance().loc[0, "vcov_type"] == "cluster"
    assert type(res.options) is dict
    assert res.options["n_draws"] == 20 and res.options["impacts_vcov"] == "sim"
    assert "nsim" not in res.options and "vceeffects" not in res.options
    assert not hasattr(res, "vce")


# ---------------------------------------------------------------------------
# alpha=: the significance level of the impacts figure and reading
# ---------------------------------------------------------------------------


def test_alpha_sets_impact_whiskers_and_reading(sdm_both, panel_w):
    from geometrics._impacts import critical_z
    from geometrics.pedagogy._format import split_by_significance

    frame, default, _, _ = sdm_both
    assert default.alpha == 0.05
    res = _fit(frame, panel_w, alpha=0.10)
    assert res.alpha == 0.10
    first = res.fig.data[0]  # direct facet
    assert np.allclose(
        first.error_x.array, critical_z(0.10) * res.impacts["se_direct"].to_numpy()
    )
    layout = str(res.fig.layout.to_plotly_json())
    assert "90% CIs" in layout and "95%" not in layout
    assert all("90% CI" in t.hovertemplate for t in res.fig.data)
    text = res.interpret()
    for row in res.impacts.itertuples():
        items = [
            (k, getattr(row, k), getattr(row, f"se_{k}"))
            for k in ("direct", "indirect", "total")
        ]
        sig, nsig = split_by_significance(items, 0.10)
        assert f"At the 10% level, for **{row.term}**" in text
        assert len(sig) + len(nsig) == 3


@pytest.mark.parametrize("bad", [0, 1, 2.0, -0.05, True, "0.05"])
def test_alpha_validation(sdm_both, panel_w, bad):
    frame, _, _, _ = sdm_both
    with pytest.raises(ValueError, match="alpha"):
        _fit(frame, panel_w, alpha=bad)

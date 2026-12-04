"""Parity of the spatial panel engine with genuine Stata ``xsmle`` 1.4.5 output.

The targets in ``tests/fixtures/xsmle`` come from ``xsmle_parity.do`` and
``xsmle_vce_extra.do`` run in StataNow 19.5 (``tools/build_xsmle_fixtures.py`` folds the
output into the CSVs read here). Three kinds of check appear below:

* **Exact parity** (relative tolerance about 1e-6): unit fixed effects, static models
  (SAR, SDM, SEM, SDEM, SAC), the Lee-Yu transformation, OIM/clustered/Driscoll-Kraay
  variances, R-squared, fixed effects, impacts, Wald tests, and the QML stage of
  dynamic models.
* **Convention parity**: where geometrics deliberately differs from xsmle (the
  time/two-way likelihood and the dynamic bias correction), the reference in
  ``_xsmle_reference`` shows the engine's pieces reproduce xsmle under xsmle's choice.
  Separate tests then bound the size of the difference.
* **Textbook checks** for the Lee-Yu time and two-way transformation, which xsmle
  does not implement: an explicit orthonormal transformation must give the same
  log-likelihood.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from _xsmle_reference import (
    FIXTURES,
    converged,
    estimates,
    impacts,
    read_panel,
    read_w,
    scalars,
    xsmle_bias_correction,
    xsmle_design,
)
from geometrics._panel_impacts import panel_impacts
from geometrics._panel_ml import (
    _bounds,
    _build_design,
    _full_ll,
    _post_estimation,
    _Raw,
    _score_hessian,
    demean,
    fit_spatial_panel,
    spatial_lag,
)
from geometrics.spatial_panel import _wald_tests

XN = ["logp", "logy"]


@pytest.fixture(scope="module")
def cig():
    """Baltagi's cigarette panel (46 states x 30 years) and row-standardized W."""
    y, x, ids, frame = read_panel("cig_data.csv", "state", "year", "logc", XN)
    w = read_w("cig_W_binary.csv", ids)
    w = w / w.sum(axis=1, keepdims=True)
    return y, x, w, ids, frame


def _xsmle_names(run: str) -> list[tuple[str, str]]:
    """xsmle (eq, term) labels translated to the engine's (dynamic lags, SDEM)."""
    out = []
    for eq, term in estimates(run)[["eq", "term"]].itertuples(index=False):
        if term.startswith("L.W"):
            out.append(("Main", "psi"))
        elif term.startswith("L."):
            out.append(("Main", "tau"))
        elif eq == "Main" and term.startswith("W_"):
            out.append(("Wx", term[2:]))
        else:
            out.append((eq, term))
    return out


def _aligned(fit, run: str, params: np.ndarray | None = None):
    """Engine estimates and SEs aligned to the xsmle row order of ``run``."""
    params = fit.params if params is None else params
    pos = [fit.index(eq, term) for eq, term in _xsmle_names(run)]
    se = np.sqrt(np.diag(fit.vcov))
    return params[pos], se[pos]


STATIC_IND = [
    ("cig_sar_ind", "sar", False),
    ("cig_sdm_ind", "sdm", False),
    ("cig_sem_ind", "sem", False),
    ("cig_sdem_ind", "sdem", False),
    ("cig_sac_ind", "sac", False),
    ("cig_sar_ind_leeyu", "sar", True),
    ("cig_sdm_ind_leeyu", "sdm", True),
    ("cig_sem_ind_leeyu", "sem", True),
    ("cig_sdem_ind_leeyu", "sdem", True),
    ("cig_sac_ind_leeyu", "sac", True),
]


# ---------------------------------------------------------------------------
# exact parity: static models with unit fixed effects
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("run", "model", "leeyu"), STATIC_IND)
def test_static_unit_effects_match_xsmle(cig, run, model, leeyu):
    y, x, w, _, _ = cig
    assert converged(run)
    fit = fit_spatial_panel(
        y, x, w, model=model, fe_type="ind", leeyu=leeyu, x_names=XN
    )
    b, se = _aligned(fit, run)
    target = estimates(run)
    if model == "sac" and not leeyu:
        # xsmle 1.4.5 prints sigma2_e * T/(T-1) for the direct SAC (its variance and
        # log-likelihood are evaluated at the unscaled value, which match below).
        sig = fit.index("Variance", "sigma2_e")
        b = b.copy()
        b[-1] = fit.params[sig] * fit.n_periods / (fit.n_periods - 1)
    np.testing.assert_allclose(b, target["b"], rtol=2e-6, atol=1e-9)
    np.testing.assert_allclose(se, target["se"], rtol=2e-6)
    s = scalars(run)
    assert fit.log_likelihood == pytest.approx(s["ll"], abs=1e-6)
    assert fit.n_obs == int(s["N"])
    assert fit.r2_within == pytest.approx(s["r2_w"], abs=1e-7)
    assert fit.r2_between == pytest.approx(s["r2_b"], abs=1e-7)
    assert fit.r2_overall == pytest.approx(s["r2"], abs=1e-7)
    assert fit.intercept == pytest.approx(s["a_avg"], abs=1e-6)


@pytest.mark.parametrize("run", ["cig_sar_ind", "cig_sdm_ind"])
def test_unit_fixed_effects_match_xsmle_predict_a(cig, run):
    y, x, w, ids, _ = cig
    fit = fit_spatial_panel(y, x, w, model=run.split("_")[1], fe_type="ind", x_names=XN)
    alpha = pd.read_csv(FIXTURES / "alpha.csv")
    alpha = alpha[alpha["run"] == run].set_index("id").loc[ids, "alpha"]
    np.testing.assert_allclose(fit.alpha, alpha.to_numpy(), atol=1e-6)


@pytest.mark.parametrize(
    ("run", "model"), [("cig_sar_ind", "sar"), ("cig_sdm_ind", "sdm")]
)
def test_static_impacts_match_xsmle_delta_method(cig, run, model):
    y, x, w, _, _ = cig
    fit = fit_spatial_panel(y, x, w, model=model, fe_type="ind", x_names=XN)
    tab = panel_impacts(
        fit.params,
        fit.vcov,
        fit.names,
        w,
        XN,
        model=model,
        dynamic=False,
        bounds=_bounds(np.linalg.eigvals(w).astype(complex)),
        method="dm",
    )
    target = impacts(run).set_index(["eq", "term"])
    for _, row in tab.iterrows():
        for kind in ("direct", "indirect", "total"):
            ref = target.loc[(f"LR_{kind.capitalize()}", row["term"])]
            assert row[kind] == pytest.approx(ref["b"], rel=2e-6, abs=1e-10)
            assert row["se_" + kind] == pytest.approx(ref["se"], rel=1e-4)


# ---------------------------------------------------------------------------
# exact parity: robust variances
# ---------------------------------------------------------------------------

VCE_EXTRA = [
    ("vce_sar_ind_dkraay", "sar", "dkraay", None, 0),
    ("vce_sdm_ind_dkraay2", "sdm", "dkraay", 2, 0),
    ("vce_sem_ind_dkraay", "sem", "dkraay", None, 0),
    ("vce_sdm_ind_cluster", "sdm", "cluster", None, 0),
    ("vce_sac_ind_cluster", "sac", "cluster", None, 0),
    ("vce_sdm_ind_dlag1_cluster", "sdm", "cluster", None, 1),
    ("vce_sar_ind_dlag3_dkraay", "sar", "dkraay", None, 3),
]


@pytest.mark.parametrize(("run", "model", "vce", "lags", "dlag"), VCE_EXTRA)
def test_robust_variances_match_xsmle(cig, run, model, vce, lags, dlag):
    y, x, w, _, _ = cig
    fit = fit_spatial_panel(
        y,
        x,
        w,
        model=model,
        fe_type="ind",
        dlag=dlag,
        x_names=XN,
        vce=vce,
        dkraay_lags=lags,
    )
    _, se = _aligned(fit, run)
    np.testing.assert_allclose(se, estimates(run)["se"], rtol=2e-6)
    assert fit.log_likelihood == pytest.approx(scalars(run)["ll"], abs=1e-6)


# The paper's electricity demand application (section 4.2): 48 states, 1990-2010.
EL_X = [
    "ln_rinc_cap",
    "ln_gprice_res",
    "ln_hunit_pop",
    "ln_degday_cool",
    "ln_degday_heat",
]
EL_ALL = [*EL_X, "ln_gprice_tot"]  # ln_gprice_tot enters the SDM only through W


@pytest.fixture(scope="module")
def el():
    """Electricity panel, with W applied in the paper's (file) order."""
    y, x, ids, frame = read_panel(
        "el_data.csv", "state_id", "year", "ln_sales_rpop", EL_ALL
    )
    # The paper's do-file passes a Stata matrix stored in state-abbreviation order while
    # the data are sorted by state_id, so W must be read in file order to reproduce it.
    w = read_w("el_W.csv", [], file_order=True)
    return y, x, w, ids, frame


EL_RUNS = [
    (f"{run}{suffix}", model, dlag, vce)
    for run, model, dlag in (
        ("el_sar", "sar", 0),
        ("el_dsar", "sar", 1),
        ("el_sdm", "sdm", 0),
        ("el_dsdm", "sdm", 1),
        ("el_sem", "sem", 0),
        ("el_sac", "sac", 0),
    )
    for suffix, vce in (("", "cluster"), ("_oim", "oim"))
]


def _el_fit(el, model, dlag, vce):
    y, x, w, _, _ = el
    if model == "sdm":
        return fit_spatial_panel(
            y,
            x,
            w,
            model=model,
            fe_type="ind",
            dlag=dlag,
            x_names=EL_ALL,
            vce=vce,
            beta_mask=[True] * 5 + [False],
            durbin_mask=[False] * 5 + [True],
        )
    return fit_spatial_panel(
        y, x[:, :, :5], w, model=model, fe_type="ind", dlag=dlag, x_names=EL_X, vce=vce
    )


@pytest.mark.parametrize(("run", "model", "dlag", "vce"), EL_RUNS)
def test_electricity_runs_match_xsmle(el, run, model, dlag, vce):
    """Coefficients, robust/OIM SEs and log-likelihoods of the paper's Table 5/7 runs."""
    if run not in set(pd.read_csv(FIXTURES / "runs.csv")["name"]):
        pytest.skip(f"{run} not in the fixtures")
    assert converged(run)
    fit = _el_fit(el, model, dlag, vce)
    target = estimates(run)
    _, se = _aligned(fit, run)
    np.testing.assert_allclose(se, target["se"], rtol=2e-6)
    assert fit.log_likelihood == pytest.approx(scalars(run)["ll"], abs=1e-6)
    if dlag:  # xsmle's correction, reproduced from the engine's QML fit and Hessian
        y, x, w, _, _ = el
        xk = x if model == "sdm" else x[:, :, :5]
        design, _, _ = _build_design(
            y,
            xk,
            w,
            model=model,
            fe_type="ind",
            leeyu=False,
            dlag=dlag,
            names_x=EL_ALL if model == "sdm" else EL_X,
            bmask=[True] * 5 + ([False] if model == "sdm" else []),
            dmask=([False] * 5 + [True]) if model == "sdm" else [True] * 5,
        )
        raw = fit.params_uncorrected
        k = design.z.shape[1]
        _, hess = _score_hessian(design, raw[:k], raw[k], 0.0, raw[-1])
        b, m = xsmle_bias_correction(raw, fit.names, w, hess, n_periods=fit.n_periods)
        assert m == 0
        b, _ = _aligned(fit, run, b)
    else:
        b, _ = _aligned(fit, run)
        if model == "sac":  # xsmle prints sigma2_e * T/(T-1) for the direct SAC
            b = b.copy()
            b[-1] *= fit.n_periods / (fit.n_periods - 1)
    np.testing.assert_allclose(b, target["b"], rtol=2e-6, atol=1e-10)


def test_lag_only_regressor_through_the_public_api(el):
    """``durbin=`` naming a non-covariate reproduces ``xsmle ..., durbin(ln_gprice_tot)``."""
    from libpysal.weights import full2W

    from geometrics.spatial_panel import analyze_spatial_panel_model

    _, _, w, ids, frame = el
    res = analyze_spatial_panel_model(
        frame,
        "ln_sales_rpop",
        EL_X,
        w=full2W(w, ids=ids),
        entity="state_id",
        time="year",
        fe_type="ind",
        durbin=["ln_gprice_tot"],
        vce="cluster",
        vceeffects="dm",
    )
    target = estimates("el_sdm")
    np.testing.assert_allclose(res.df["estimate"], target["b"], rtol=2e-6)
    np.testing.assert_allclose(res.df["se"], target["se"], rtol=2e-6)
    ref = impacts("el_sdm").set_index(["eq", "term"])
    imp = res.impacts.set_index("term")
    assert set(imp.index) == set(EL_ALL)
    for term in EL_ALL:
        for kind in ("direct", "indirect", "total"):
            row = ref.loc[(f"LR_{kind.capitalize()}", term)]
            assert imp.loc[term, kind] == pytest.approx(row["b"], rel=2e-6, abs=1e-12)
            assert imp.loc[term, "se_" + kind] == pytest.approx(row["se"], rel=1e-4)


# ---------------------------------------------------------------------------
# the 2022 workshop panel (164 NUTS2 regions x 6 years, 5-nearest-neighbour W)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def ws():
    y, x, ids, frame = read_panel("ws_data.csv", "_ID", "year", "U", ["NM"])
    w = read_w("ws_W_binary.csv", ids)
    return y, x, w / w.sum(axis=1, keepdims=True), ids, frame


@pytest.mark.parametrize(
    ("run", "leeyu"), [("ws_sar_ind", False), ("ws_sar_ind_leeyu", True)]
)
def test_workshop_unit_effects_match_xsmle(ws, run, leeyu):
    y, x, w, ids, _ = ws
    fit = fit_spatial_panel(
        y, x, w, model="sar", fe_type="ind", leeyu=leeyu, x_names=["NM"]
    )
    target = estimates(run)
    np.testing.assert_allclose(fit.params, target["b"], rtol=2e-6)
    np.testing.assert_allclose(np.sqrt(np.diag(fit.vcov)), target["se"], rtol=2e-6)
    assert fit.log_likelihood == pytest.approx(scalars(run)["ll"], abs=1e-6)
    if not leeyu:
        alpha = pd.read_csv(FIXTURES / "alpha.csv")
        alpha = alpha[alpha["run"] == run].set_index("id").loc[ids, "alpha"]
        np.testing.assert_allclose(fit.alpha, alpha.to_numpy(), atol=1e-6)


def test_xsmle_lee_yu_with_two_way_effects_is_its_unit_effects_fit(ws):
    """xsmle 1.4.5 turns ``type(both, leeyu)`` into ``type(ind, leeyu)``."""
    np.testing.assert_allclose(
        estimates("ws_sar_both_leeyu")["b"],
        estimates("ws_sar_ind_leeyu")["b"],
        rtol=1e-12,
    )
    y, x, w, _, _ = ws
    textbook = fit_spatial_panel(
        y, x, w, model="sar", fe_type="both", leeyu=True, x_names=["NM"]
    )
    assert textbook.n_obs == (y.shape[1] - 1) * (y.shape[0] - 1)
    assert textbook.get("Spatial", "rho") != pytest.approx(
        estimates("ws_sar_ind_leeyu")["b"].iloc[1], rel=1e-3
    )


@pytest.mark.parametrize(
    ("run", "model", "spatial"),
    [("ws_sar_indt_leeyu", "sar", "rho"), ("ws_sem_indt_leeyu", "sem", "lambda")],
)
def test_exact_two_way_equals_xsmle_with_year_dummies(ws, run, model, spatial):
    """Independent check of the exact two-way likelihood.

    xsmle with unit effects plus explicit year dummies, ``xsmle U NM t2-t6,
    fe type(ind, leeyu)``, maximizes the exact two-way likelihood (the dummies are
    regressors, so ``W y`` is never demeaned over time). geometrics' direct
    ``fe_type="both"`` must reproduce its slope and spatial parameter. ``sigma2``
    follows after the Lee-Yu ``T/(T-1)`` scaling.
    """
    y, x, w, _, _ = ws
    fit = fit_spatial_panel(y, x, w, model=model, fe_type="both", x_names=["NM"])
    b = estimates(run).set_index("term")["b"]
    assert fit.get("Main", "NM") == pytest.approx(b["NM"], rel=1e-6)
    assert fit.get("Spatial", spatial) == pytest.approx(b[spatial], rel=1e-6)
    n_t = y.shape[0]
    assert fit.sigma2 * n_t / (n_t - 1) == pytest.approx(b["sigma2_e"], rel=1e-6)


@pytest.mark.parametrize("run", ["ws_sar_time", "ws_sar_both"])
def test_workshop_time_effects(ws, run):
    """xsmle's objective is identified; the exact likelihood is at least as high."""
    y, x, w, _, _ = ws
    fe = run.rsplit("_", 1)[1]
    design, _ = xsmle_design(y, x, w, model="sar", fe_type=fe)
    b = estimates(run).set_index("term")["b"]
    ll = _full_ll(design, b.iloc[:1].to_numpy(), b["rho"], 0.0, b["sigma2_e"])
    assert ll == pytest.approx(scalars(run)["ll"], abs=1e-6)
    fit = fit_spatial_panel(y, x, w, model="sar", fe_type=fe, x_names=["NM"])
    assert fit.log_likelihood >= scalars(run)["ll"] - 1e-8
    np.testing.assert_allclose(fit.params, estimates(run)["b"], rtol=3e-3)


# ---------------------------------------------------------------------------
# exact parity: Wald tests (function level, at xsmle's own estimates)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("run", "suffix"), [("cig_sdm_both", "both"), ("cig_sdm_both_leeyu", "both_leeyu")]
)
def test_sdm_wald_tests_match_xsmle_test_and_testnl(run, suffix):
    b = estimates(run)
    names = list(zip(b["eq"], b["term"], strict=True))
    v = pd.read_csv(FIXTURES / "vcov.csv")
    v = v[v["run"] == run].pivot(index="row", columns="col", values="value")
    keys = [f"{eq}:{term}" for eq, term in names]
    vcov = v.loc[keys, keys].to_numpy()
    out = _wald_tests(b["b"].to_numpy(), vcov, names, {}).set_index("test")
    ref = pd.read_csv(FIXTURES / "wald.csv").set_index("name")
    for test, stem in (
        ("theta = 0", "theta0"),
        ("rho = 0", "rho0"),
        ("theta + rho*beta = 0", "common"),
    ):
        row = ref.loc[f"cig_wald_{stem}_{suffix}"]
        assert out.loc[test, "statistic"] == pytest.approx(row["chi2"], rel=1e-7)
        assert int(out.loc[test, "df"]) == int(row["df"])
        assert out.loc[test, "p"] == pytest.approx(row["p"], rel=1e-6, abs=1e-15)


# ---------------------------------------------------------------------------
# time and two-way effects: xsmle's convention vs the exact likelihood
# ---------------------------------------------------------------------------

TIME_BOTH = [
    (f"cig_{m}_{fe}", m, fe)
    for m in ("sar", "sdm", "sem", "sdem", "sac")
    for fe in ("time", "both")
    # xsmle's two-way SAC objective is neither convention (its e(ll) sits 0.39 below
    # the demean-then-lag likelihood at its own estimates), so it is not a target.
    if (m, fe) != ("sac", "both")
]


@pytest.mark.parametrize(("run", "model", "fe"), TIME_BOTH)
def test_xsmle_time_effects_objective_is_identified(cig, run, model, fe):
    """xsmle's e(ll) is the demean-then-lag likelihood at its own estimates."""
    y, x, w, _, _ = cig
    if model == "sdem":  # xsmle fits SDEM as SEM on generated W x columns
        wx = np.stack([spatial_lag(w, x[:, :, j]) for j in range(2)], axis=2)
        design, _ = xsmle_design(
            y, np.concatenate([x, wx], axis=2), w, model="sem", fe_type=fe
        )
    else:
        design, _ = xsmle_design(y, x, w, model=model, fe_type=fe)
    b = estimates(run).set_index("term")["b"]
    k = design.z.shape[1]
    beta = b.iloc[:k].to_numpy()
    ll = _full_ll(design, beta, b.get("rho", 0.0), b.get("lambda", 0.0), b["sigma2_e"])
    assert ll == pytest.approx(scalars(run)["ll"], abs=1e-6)


@pytest.mark.parametrize(
    ("run", "model", "fe"), [r for r in TIME_BOTH if r[1] != "sac" and converged(r[0])]
)
def test_exact_time_effects_likelihood_stays_close_to_xsmle(cig, run, model, fe):
    """The exact likelihood is never below xsmle's and moves estimates by < 0.5%."""
    y, x, w, _, _ = cig
    fit = fit_spatial_panel(y, x, w, model=model, fe_type=fe, x_names=XN)
    b, se = _aligned(fit, run)
    target = estimates(run)
    np.testing.assert_allclose(b, target["b"], rtol=5e-3)
    np.testing.assert_allclose(se, target["se"], rtol=5e-3)
    assert fit.log_likelihood >= scalars(run)["ll"] - 1e-8


# ---------------------------------------------------------------------------
# textbook Lee-Yu with time effects (no xsmle counterpart)
# ---------------------------------------------------------------------------


def _orthonormal_complement(m: int) -> np.ndarray:
    """``m x (m-1)`` orthonormal basis of the space orthogonal to the ones vector."""
    j = np.eye(m) - np.ones((m, m)) / m
    vals, vecs = np.linalg.eigh(j)
    return vecs[:, vals > 0.5]


@pytest.mark.parametrize(
    ("fe", "model"), [("both", "sdm"), ("time", "sar"), ("both", "sac")]
)
def test_lee_yu_time_effects_match_an_explicit_orthonormal_transformation(
    cig, fe, model
):
    """Lee-Yu: transform with F_{T,T-1} (unit effects) and F_{n,n-1} (time effects)."""
    y, x, w, _, _ = cig
    fit = fit_spatial_panel(y, x, w, model=model, fe_type=fe, leeyu=True, x_names=XN)
    n_t, n = y.shape
    f_n = _orthonormal_complement(n)
    f_t = _orthonormal_complement(n_t) if fe == "both" else np.eye(n_t)
    w_star = f_n.T @ w @ f_n

    def tr(a):  # (T, n) -> transformed (T*, n-1)
        return f_t.T @ a @ f_n

    p = dict(zip(fit.names, fit.params, strict=True))
    rho, lam = p.get(("Spatial", "rho"), 0.0), p.get(("Spatial", "lambda"), 0.0)
    s2 = p[("Variance", "sigma2_e")]
    wx = [spatial_lag(w, x[:, :, j]) for j in range(2)]
    zcols = [x[:, :, j] for j in range(2)] + (wx if model == "sdm" else [])
    znames = [("Main", v) for v in XN] + (
        [("Wx", v) for v in XN] if model == "sdm" else []
    )
    xb = sum(p[nm] * tr(c) for nm, c in zip(znames, zcols, strict=True))
    r = tr(y) - rho * tr(y) @ w_star.T - xb
    eye = np.eye(n - 1)
    e = r @ (eye - lam * w_star).T
    n_star = e.size
    ll = (
        -0.5 * n_star * math.log(2 * math.pi * s2)
        - float((e**2).sum()) / (2 * s2)
        + f_t.shape[1] * np.linalg.slogdet(eye - rho * w_star)[1]
        + f_t.shape[1] * np.linalg.slogdet(eye - lam * w_star)[1]
    )
    assert fit.n_obs == n_star
    assert fit.log_likelihood == pytest.approx(ll, abs=1e-6)


# ---------------------------------------------------------------------------
# dynamic models
# ---------------------------------------------------------------------------

DYNAMIC_IND = [
    (f"cig_{m}_ind_dlag{d}", m, d) for m in ("sar", "sdm") for d in (1, 2, 3)
]


def _hessian(cig, model, dlag, params):
    y, x, w, _, _ = cig
    design, _, _ = _build_design(
        y,
        x,
        w,
        model=model,
        fe_type="ind",
        leeyu=False,
        dlag=dlag,
        names_x=XN,
        bmask=[True, True],
        dmask=[True, True],
    )
    k = design.z.shape[1]
    _, hess = _score_hessian(design, params[:k], params[k], 0.0, params[-1])
    return hess


@pytest.mark.parametrize(("run", "model", "dlag"), DYNAMIC_IND)
def test_dynamic_qml_stage_matches_xsmle(cig, run, model, dlag):
    """xsmle reports the uncorrected QML log-likelihood and standard errors."""
    y, x, w, _, _ = cig
    fit = fit_spatial_panel(y, x, w, model=model, fe_type="ind", dlag=dlag, x_names=XN)
    _, se = _aligned(fit, run)
    np.testing.assert_allclose(se, estimates(run)["se"], rtol=2e-6)
    s = scalars(run)
    assert fit.log_likelihood == pytest.approx(s["ll"], abs=1e-6)
    assert fit.n_obs == int(s["N"])


@pytest.mark.parametrize(("run", "model", "dlag"), DYNAMIC_IND)
def test_xsmle_bias_correction_is_reproduced(cig, run, model, dlag):
    """Fed xsmle's formula, the engine's QML fit and Hessian give xsmle's estimates."""
    y, x, w, _, _ = cig
    fit = fit_spatial_panel(y, x, w, model=model, fe_type="ind", dlag=dlag, x_names=XN)
    raw = fit.params_uncorrected
    corrected, m = xsmle_bias_correction(
        raw, fit.names, w, _hessian(cig, model, dlag, raw), n_periods=fit.n_periods
    )
    b, _ = _aligned(fit, run, corrected)
    if m:  # xsmle's unit-root branch is not reverse-engineered (see _xsmle_reference)
        pytest.skip("near-unit-root case: xsmle's unit-root adjustment differs")
    np.testing.assert_allclose(b, estimates(run)["b"], rtol=1e-6, atol=1e-9)


def test_engine_bias_correction_equals_xsmle_formula_for_symmetric_w():
    """xsmle's symmetric-matrix inversions are exact for a symmetric W."""
    from geometrics._panel_ml import _dynamic_bias_correction
    from geometrics.sandbox._dgp import spatial_panel

    side = 6
    n = side * side
    w = np.zeros((n, n))
    for i in range(n):
        r, c = divmod(i, side)
        for dr, dc in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            if 0 <= r + dr < side and 0 <= c + dc < side:
                w[i, (r + dr) * side + c + dc] = 1.0
    w /= np.max(np.abs(np.linalg.eigvals(w)))  # symmetric, spectral radius 1
    y, x, _, _ = spatial_panel(
        w,
        n_periods=8,
        beta=(1.0,),
        theta=(0.5,),
        rho=0.3,
        tau=0.3,
        psi=0.1,
        time_sd=0.0,
        seed=3,
    )
    fit = fit_spatial_panel(y, x, w, model="sdm", fe_type="ind", dlag=3, x_names=["x"])
    assert fit.unit_root == 0
    design, _, _ = _build_design(
        y,
        x,
        w,
        model="sdm",
        fe_type="ind",
        leeyu=False,
        dlag=3,
        names_x=["x"],
        bmask=[True],
        dmask=[True],
    )
    raw = fit.params_uncorrected
    k = design.z.shape[1]
    _, hess = _score_hessian(design, raw[:k], raw[k], 0.0, raw[-1])
    ref, _ = xsmle_bias_correction(raw, fit.names, w, hess, n_periods=fit.n_periods)
    ours, _ = _dynamic_bias_correction(
        raw, fit.names, w, hess, n_periods=fit.n_periods, fe_type="ind"
    )
    np.testing.assert_allclose(ours, ref, rtol=1e-10)
    np.testing.assert_allclose(fit.params, ref, rtol=1e-10)


@pytest.mark.parametrize(
    ("run", "model", "dlag"), [r for r in DYNAMIC_IND if r[2] != 1 or r[1] == "sar"]
)
def test_dynamic_fit_statistics_use_the_corrected_estimates(cig, run, model, dlag):
    """xsmle's R-squared and mean fixed effect follow from its corrected coefficients."""
    y, x, w, _, _ = cig
    fit = fit_spatial_panel(y, x, w, model=model, fe_type="ind", dlag=dlag, x_names=XN)
    xs_params = np.empty(len(fit.names))
    for (eq, term), value in zip(_xsmle_names(run), estimates(run)["b"], strict=True):
        xs_params[fit.index(eq, term)] = value
    lags = []
    if dlag in (1, 3):
        lags.append(y[:-1])
    if dlag in (2, 3):
        lags.append(spatial_lag(w, y[:-1]))
    cols = [*lags, x[1:, :, 0], x[1:, :, 1]]
    if model == "sdm":
        cols += [spatial_lag(w, x[1:, :, 0]), spatial_lag(w, x[1:, :, 1])]
    raw = _Raw(y=y[1:], wy=spatial_lag(w, y[1:]), z=np.stack(cols, axis=2))
    kz = raw.z.shape[2]
    _, _, level, r2 = _post_estimation(
        raw, w, xs_params[:kz], xs_params[fit.index("Spatial", "rho")], fe_type="ind"
    )
    s = scalars(run)
    assert r2 == pytest.approx((s["r2_w"], s["r2_b"], s["r2"]), abs=1e-7)
    assert level == pytest.approx(s["a_avg"], abs=1e-6)


@pytest.mark.parametrize(
    ("run", "model"), [("cig_sar_ind_dlag2", "sar"), ("cig_sdm_ind_dlag3", "sdm")]
)
def test_dynamic_impacts_match_xsmle_at_its_estimates(cig, run, model):
    """Short- and long-run impact formulas (point values and delta-method SEs)."""
    _, _, w, _, _ = cig
    b = estimates(run)
    names = _xsmle_names(run)
    v = pd.read_csv(FIXTURES / "vcov.csv")
    v = v[v["run"] == run].pivot(index="row", columns="col", values="value")
    keys = [f"{eq}:{term}" for eq, term in zip(b["eq"], b["term"], strict=True)]
    tab = panel_impacts(
        b["b"].to_numpy(),
        v.loc[keys, keys].to_numpy(),
        names,
        w,
        XN,
        model=model,
        dynamic=True,
        bounds=(-1e6, 1e6),
        method="dm",
    )
    ref = impacts(run).set_index(["eq", "term"])
    prefix = {"short_run": "SR", "long_run": "LR"}
    for _, row in tab.iterrows():
        for kind in ("direct", "indirect", "total"):
            target = ref.loc[
                (f"{prefix[row['horizon']]}_{kind.capitalize()}", row["term"])
            ]
            assert row[kind] == pytest.approx(target["b"], rel=1e-6, abs=1e-10)
            assert row["se_" + kind] == pytest.approx(target["se"], rel=1e-4)


def test_demean_projects_out_both_effects():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(5, 4)) + rng.normal(size=(1, 4)) + rng.normal(size=(5, 1))
    d = demean(a, "both")
    np.testing.assert_allclose(d.mean(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(d.mean(axis=1), 0.0, atol=1e-12)

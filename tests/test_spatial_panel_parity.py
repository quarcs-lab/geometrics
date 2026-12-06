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

The data are the cigarette panel, the paper's electricity application (section 4.2),
a 2022 workshop panel and the paper's simulated data (section 4.1), whose printed
output the engine also reproduces.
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


def _assert_impacts_match(
    tab: pd.DataFrame, run: str, *, rtol_se: float = 1e-4
) -> None:
    """Point impacts and SEs of ``tab`` equal xsmle's ``SR_``/``LR_`` rows of ``run``."""
    ref = impacts(run).set_index(["eq", "term"])
    prefix = {"static": "LR", "short_run": "SR", "long_run": "LR"}
    for _, row in tab.iterrows():
        pre = prefix[row["horizon"]]
        for kind in ("direct", "indirect", "total"):
            target = ref.loc[(f"{pre}_{kind.capitalize()}", row["term"])]
            assert row[kind] == pytest.approx(target["b"], rel=2e-6, abs=1e-10)
            assert row["se_" + kind] == pytest.approx(target["se"], rel=rtol_se)


def _impacts_at_xsmle_estimates(run: str, w: np.ndarray, terms, model: str):
    """Dynamic impacts evaluated at xsmle's own estimates and variance matrix."""
    b = estimates(run)
    v = pd.read_csv(FIXTURES / "vcov.csv")
    v = v[v["run"] == run].pivot(index="row", columns="col", values="value")
    keys = [f"{eq}:{term}" for eq, term in zip(b["eq"], b["term"], strict=True)]
    return panel_impacts(
        b["b"].to_numpy(),
        v.loc[keys, keys].to_numpy(),
        _xsmle_names(run),
        w,
        list(terms),
        model=model,
        dynamic=True,
        bounds=(-1e6, 1e6),
        method="dm",
    )


def _qml_hessian(y, x, w, *, model, fe_type, dlag, names_x, params):
    """Observed Hessian of the dynamic QML objective at ``params``."""
    k_x = x.shape[2]
    design, _, _ = _build_design(
        y,
        x,
        w,
        model=model,
        fe_type=fe_type,
        leeyu=False,
        dlag=dlag,
        names_x=list(names_x),
        bmask=[True] * k_x,
        dmask=[True] * k_x,
    )
    k = design.z.shape[1]
    _, hess = _score_hessian(design, params[:k], params[k], 0.0, params[-1])
    return hess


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
    _assert_impacts_match(tab, run)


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
        vcov="cluster",
        impacts_vcov="dm",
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
    return _qml_hessian(
        y, x, w, model=model, fe_type="ind", dlag=dlag, names_x=XN, params=params
    )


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
    _assert_impacts_match(_impacts_at_xsmle_estimates(run, w, XN, model), run)


# ---------------------------------------------------------------------------
# the paper's simulated data (Belotti, Hughes & Piano Mortari 2017, section 4.1)
# ---------------------------------------------------------------------------

SIM_X = ["x1", "x2", "x3"]


@pytest.fixture(scope="module")
def sims():
    """sim1: SDM data on n = 188, T = 5; sim2: dynamic SDM on a 14 x 14 rook lattice."""
    out = {}
    for tag in ("sim1", "sim2"):
        y, x, ids, _ = read_panel(f"{tag}_data.csv", "id", "t", "y", SIM_X)
        out[tag] = (y, x, read_w(f"{tag}_W.csv", ids), ids)
    return out


@pytest.mark.parametrize(
    ("run", "model"),
    [
        ("sim1_sdm_fe_ind", "sdm"),
        ("sim1_sdm_fe_ind_eff", "sdm"),
        ("sim1_sac_fe_ind", "sac"),
        ("sim2_sdm_static_dm", "sdm"),
    ],
)
def test_simulated_static_runs_match_xsmle(sims, run, model):
    y, x, w, _ = sims[run[:4]]
    assert converged(run)
    fit = fit_spatial_panel(y, x, w, model=model, fe_type="ind", x_names=SIM_X)
    b, se = _aligned(fit, run)
    rtol = 2e-6
    if model == "sac":
        # xsmle prints sigma2_e * T/(T-1) for the direct SAC. Its (rho, lambda) surface
        # is flat here (the log-likelihoods agree to 1e-10), so rho agrees only to
        # xsmle's convergence tolerance.
        b = b.copy()
        b[-1] *= fit.n_periods / (fit.n_periods - 1)
        rtol = 1e-5
    target = estimates(run)
    np.testing.assert_allclose(b, target["b"], rtol=rtol, atol=1e-9)
    np.testing.assert_allclose(se, target["se"], rtol=rtol)
    s = scalars(run)
    assert fit.log_likelihood == pytest.approx(s["ll"], abs=1e-6)
    assert fit.n_obs == int(s["N"])
    assert (fit.r2_within, fit.r2_between, fit.r2_overall) == pytest.approx(
        (s["r2_w"], s["r2_b"], s["r2"]), abs=1e-7
    )
    assert fit.intercept == pytest.approx(s["a_avg"], abs=1e-6)
    if not impacts(run).empty:
        tab = panel_impacts(
            fit.params,
            fit.vcov,
            fit.names,
            w,
            SIM_X,
            model=model,
            dynamic=False,
            bounds=_bounds(np.linalg.eigvals(w).astype(complex)),
            method="dm",
        )
        _assert_impacts_match(tab, run)


def test_simulated_fixed_effects_match_xsmle_predict_a(sims):
    y, x, w, ids = sims["sim1"]
    fit = fit_spatial_panel(y, x, w, model="sdm", fe_type="ind", x_names=SIM_X)
    alpha = pd.read_csv(FIXTURES / "alpha.csv")
    alpha = alpha[alpha["run"] == "sim1_sdm_fe_ind"].set_index("id").loc[ids, "alpha"]
    np.testing.assert_allclose(fit.alpha, alpha.to_numpy(), atol=1e-6)


def test_simulated_two_way_sdm_follows_the_documented_convention(sims):
    """xsmle's demean-then-lag objective; the exact likelihood is higher."""
    y, x, w, _ = sims["sim1"]
    run = "sim1_sdm_fe_both"
    target = estimates(run)
    design, _ = xsmle_design(y, x, w, model="sdm", fe_type="both")
    b = target.set_index("term")["b"]
    k = design.z.shape[1]
    ll = _full_ll(design, target["b"].to_numpy()[:k], b["rho"], 0.0, b["sigma2_e"])
    assert ll == pytest.approx(scalars(run)["ll"], abs=1e-6)
    fit = fit_spatial_panel(y, x, w, model="sdm", fe_type="both", x_names=SIM_X)
    assert fit.log_likelihood > scalars(run)["ll"]
    ours, se = _aligned(fit, run)
    np.testing.assert_allclose(ours, target["b"], rtol=1e-3)
    np.testing.assert_allclose(se, target["se"], rtol=1e-3)


SIM_DYNAMIC = [
    ("sim2_dsdm_dlag1_dm", "sdm", 1),
    ("sim2_dsdm_dlag2_dm", "sdm", 2),
    ("sim2_dsdm_dlag3_dm", "sdm", 3),
    ("sim2_dsar_dlag3_dm", "sar", 3),
]


@pytest.mark.parametrize(("run", "model", "dlag"), SIM_DYNAMIC)
def test_simulated_dynamic_runs_match_xsmle(sims, run, model, dlag):
    """QML stage exact; xsmle's correction reproduced; the engine's within 0.2%.

    The rook W is row-standardized, hence asymmetric. xsmle's symmetric-matrix
    inverses then differ from the engine's exact ones, which moves the corrected
    estimates by a few parts in ten thousand.
    """
    y, x, w, _ = sims["sim2"]
    assert converged(run)
    fit = fit_spatial_panel(
        y, x, w, model=model, fe_type="ind", dlag=dlag, x_names=SIM_X
    )
    target = estimates(run)
    _, se = _aligned(fit, run)
    np.testing.assert_allclose(se, target["se"], rtol=2e-6)
    s = scalars(run)
    assert fit.log_likelihood == pytest.approx(s["ll"], abs=1e-6)
    assert fit.n_obs == int(s["N"])
    assert fit.unit_root == 0
    raw = fit.params_uncorrected
    hess = _qml_hessian(
        y, x, w, model=model, fe_type="ind", dlag=dlag, names_x=SIM_X, params=raw
    )
    corrected, m = xsmle_bias_correction(
        raw, fit.names, w, hess, n_periods=fit.n_periods
    )
    assert m == 0
    b, _ = _aligned(fit, run, corrected)
    np.testing.assert_allclose(b, target["b"], rtol=1e-6, atol=1e-9)
    ours, _ = _aligned(fit, run)
    np.testing.assert_allclose(ours, target["b"], rtol=2e-3)


@pytest.mark.parametrize(
    ("run", "model"), [("sim2_dsdm_dlag3_dm", "sdm"), ("sim2_dsar_dlag3_dm", "sar")]
)
def test_simulated_dynamic_impacts_match_xsmle_at_its_estimates(sims, run, model):
    _, _, w, _ = sims["sim2"]
    _assert_impacts_match(_impacts_at_xsmle_estimates(run, w, SIM_X, model), run)


def test_simulated_dynamic_two_way_differs_only_by_the_time_effects_term(sims):
    """xsmle's own correction applied to the engine's two-way QML fit reproduces xsmle.

    The QML stages agree. xsmle 1.4.5 then applies only the unit-effects
    (Yu, de Jong & Lee) term; geometrics adds the Lee & Yu (2010b) time-effects term,
    which is the whole remaining difference.
    """
    y, x, w, _ = sims["sim2"]
    run = "sim2_dsdm_dlag3_both_dm"
    fit = fit_spatial_panel(y, x, w, model="sdm", fe_type="both", dlag=3, x_names=SIM_X)
    target = estimates(run)
    _, se = _aligned(fit, run)
    np.testing.assert_allclose(se, target["se"], rtol=1e-5)
    assert fit.log_likelihood >= scalars(run)["ll"] - 1e-8
    raw = fit.params_uncorrected
    hess = _qml_hessian(
        y, x, w, model="sdm", fe_type="both", dlag=3, names_x=SIM_X, params=raw
    )
    xs_corrected, m = xsmle_bias_correction(
        raw, fit.names, w, hess, n_periods=fit.n_periods
    )
    assert m == 0
    b, _ = _aligned(fit, run, xs_corrected)
    np.testing.assert_allclose(b, target["b"], rtol=1e-5, atol=1e-9)
    ours, _ = _aligned(fit, run)
    assert not np.allclose(ours, target["b"], rtol=1e-2)  # the time-effects term


def test_xsmle_simulated_impacts_report_the_mean_of_the_draws(sims):
    """``vceeffects(sim)`` prints draw means as point impacts; geometrics does not.

    The options leave the coefficients unchanged. ``vceeffects(none)`` and
    ``vceeffects(dm)`` report the impacts at the estimates, which is what geometrics
    reports for every ``vceeffects``. With ``vceeffects(sim)``, xsmle reports instead
    the mean of its simulated impacts. Those means match the mean of independent
    draws within Monte Carlo error, and the long-run means sit visibly above the
    impacts at the estimates.
    """
    from geometrics._panel_impacts import impact_values

    _, _, w, _ = sims["sim2"]
    base = estimates("sim2_dsdm_dlag3_dm")
    for run in ("sim2_dsdm_dlag3_none", "sim2_dsdm_dlag3_sim"):
        np.testing.assert_allclose(estimates(run)["b"], base["b"], rtol=1e-12)
    analytic = impacts("sim2_dsdm_dlag3_dm").set_index(["eq", "term"])["b"]
    none = impacts("sim2_dsdm_dlag3_none").set_index(["eq", "term"])["b"]
    np.testing.assert_allclose(none.loc[analytic.index], analytic, rtol=1e-8)

    v = pd.read_csv(FIXTURES / "vcov.csv")
    v = v[v["run"] == "sim2_dsdm_dlag3_dm"].pivot(
        index="row", columns="col", values="value"
    )
    keys = [f"{eq}:{term}" for eq, term in zip(base["eq"], base["term"], strict=True)]
    root = np.linalg.cholesky(v.loc[keys, keys].to_numpy())
    rng = np.random.default_rng(20250620)
    draws = base["b"].to_numpy() + rng.standard_normal((1000, len(keys))) @ root.T
    vals = impact_values(
        draws, _xsmle_names("sim2_dsdm_dlag3_dm"), w, SIM_X, model="sdm", dynamic=True
    )
    mean, sd = vals.mean(axis=0), vals.std(axis=0)
    sim = impacts("sim2_dsdm_dlag3_sim").set_index(["eq", "term"])["b"]
    gaps = []
    for h, pre in enumerate(("SR", "LR")):
        for j, term in enumerate(SIM_X):
            for kk, kind in enumerate(("Direct", "Indirect", "Total")):
                key = (f"{pre}_{kind}", term)
                # xsmle uses 500 draws by default; allow 4 combined Monte Carlo SEs
                tol = 4.0 * sd[h, j, kk] * math.sqrt(1 / 1000 + 1 / 500)
                assert abs(sim[key] - mean[h, j, kk]) < tol
                gaps.append(abs(sim[key] - analytic[key]))
    assert max(gaps) > 0.05


# Printed in Belotti, Hughes & Piano Mortari (2017), section 4.1.
PAPER_SIM1_SDM = {
    "ll": -1204.1194,
    "rho": 0.2274947,
    "sigma2_e": 0.7500305,
    "x1": 0.5456416,
}
PAPER_SIM1_SAC = {
    "ll": -1290.9574,
    "rho": -0.134535,
    "lambda": 0.4760945,
    "sigma2_e": 1.073918,  # sigma2_e * T/(T-1), as xsmle prints it
}
PAPER_SIM2_DSDM = {
    "tau": 0.278483,
    "psi": 0.3371464,
    "rho": 0.152554,
    "sigma2_e": 0.9612217,
    "r2": (0.3876, 0.9108, 0.8354),
    "a_avg": 0.0708,
    "ll": -2396.3051,  # the likelihood at the bias-corrected estimates (see below)
}


def test_engine_reproduces_the_papers_printed_simulation_output(sims):
    y, x, w, _ = sims["sim1"]
    sdm = fit_spatial_panel(y, x, w, model="sdm", fe_type="ind", x_names=SIM_X)
    assert sdm.log_likelihood == pytest.approx(PAPER_SIM1_SDM["ll"], abs=5e-5)
    for eq, term in (("Spatial", "rho"), ("Variance", "sigma2_e"), ("Main", "x1")):
        assert sdm.get(eq, term) == pytest.approx(PAPER_SIM1_SDM[term], abs=5e-7)

    sac = fit_spatial_panel(y, x, w, model="sac", fe_type="ind", x_names=SIM_X)
    assert sac.log_likelihood == pytest.approx(PAPER_SIM1_SAC["ll"], abs=5e-5)
    assert sac.get("Spatial", "rho") == pytest.approx(PAPER_SIM1_SAC["rho"], abs=2e-6)
    assert sac.get("Spatial", "lambda") == pytest.approx(
        PAPER_SIM1_SAC["lambda"], abs=2e-6
    )
    scaled = sac.get("Variance", "sigma2_e") * sac.n_periods / (sac.n_periods - 1)
    assert scaled == pytest.approx(PAPER_SIM1_SAC["sigma2_e"], abs=5e-6)

    # The dynamic table agrees with xsmle 1.4.5 except the log-likelihood: the
    # paper's xsmle printed it at the bias-corrected estimates, xsmle 1.4.5 (and
    # geometrics) report the uncorrected QML value.
    y, x, w, _ = sims["sim2"]
    dyn = fit_spatial_panel(y, x, w, model="sdm", fe_type="ind", dlag=3, x_names=SIM_X)
    xs = dict(
        zip(
            _xsmle_names("sim2_dsdm_dlag3_dm"),
            estimates("sim2_dsdm_dlag3_dm")["b"],
            strict=True,
        )
    )
    for eq, term in (
        ("Main", "tau"),
        ("Main", "psi"),
        ("Spatial", "rho"),
        ("Variance", "sigma2_e"),
    ):
        assert xs[(eq, term)] == pytest.approx(PAPER_SIM2_DSDM[term], abs=5e-7)
    s = scalars("sim2_dsdm_dlag3_dm")
    assert (s["r2_w"], s["r2_b"], s["r2"]) == pytest.approx(
        PAPER_SIM2_DSDM["r2"], abs=5e-5
    )
    assert s["a_avg"] == pytest.approx(PAPER_SIM2_DSDM["a_avg"], abs=5e-5)
    design, names, _ = _build_design(
        y,
        x,
        w,
        model="sdm",
        fe_type="ind",
        leeyu=False,
        dlag=3,
        names_x=SIM_X,
        bmask=[True] * 3,
        dmask=[True] * 3,
    )
    at = np.array([xs[name] for name in names])
    k = design.z.shape[1]
    ll_corrected = _full_ll(
        design, at[:k], xs[("Spatial", "rho")], 0.0, xs[("Variance", "sigma2_e")]
    )
    assert ll_corrected == pytest.approx(PAPER_SIM2_DSDM["ll"], abs=5e-5)
    assert dyn.log_likelihood == pytest.approx(s["ll"], abs=1e-6)
    assert dyn.log_likelihood > ll_corrected + 10


def test_demean_projects_out_both_effects():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(5, 4)) + rng.normal(size=(1, 4)) + rng.normal(size=(5, 1))
    d = demean(a, "both")
    np.testing.assert_allclose(d.mean(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(d.mean(axis=1), 0.0, atol=1e-12)

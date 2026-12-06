"""Fixed-effects spatial panel models (the Stata ``xsmle`` family).

:func:`analyze_spatial_panel_model` estimates the static and dynamic fixed-effects
spatial panel models of Belotti, Hughes & Piano Mortari (2017, *Stata Journal* 17(1),
139-180), the paper behind Stata's ``xsmle``:

* ``"sar"`` (spatial lag), ``"sdm"`` (spatial Durbin), ``"sem"`` (spatial error),
  ``"sdem"`` (spatial Durbin error: SEM plus spatially lagged covariates), ``"sac"``
  (lag and error) and ``"ols"`` (the non-spatial fixed-effects baseline);
* individual, time or two-way fixed effects, optionally with the Lee & Yu (2010)
  orthonormal transformation;
* dynamic SAR/SDM (``tau y_{t-1}``, ``psi W y_{t-1}`` or both) with the Yu, de Jong &
  Lee (2008) bias correction and short-/long-run impacts;
* OIM, entity-clustered or Driscoll-Kraay standard errors; delta-method or Monte-Carlo
  standard errors for the direct/indirect/total impacts.

Estimation runs in-package (:mod:`geometrics._panel_ml`) and every convention is
checked against genuine ``xsmle`` 1.4.5 output (``tests/fixtures/xsmle``). Coefficient
labels follow xsmle (``Main``/``Wx``/``Spatial``/``Variance`` equations), which differs
from the spreg labels of :func:`geometrics.analyze_spatial_model`.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats

from geometrics._deprecation import DeprecatedKeyDict, renamed_kwargs
from geometrics._geo import _align_panel_long, resolve_gdf_entity
from geometrics._impacts import stars
from geometrics._labels import resolve_label, resolve_labels
from geometrics._mapping import continuous_map
from geometrics._panel import resolve_panel
from geometrics._panel_impacts import panel_impacts
from geometrics._panel_ml import (
    FE_TYPES,
    MODELS,
    _bounds,
    dkraay_default_lags,
    fit_spatial_panel,
)
from geometrics._theme import active, apply_default_layout, color_for, style_gt, themed
from geometrics._types import SpatialPanelModelResult
from geometrics._validation import (
    GeometricsWarning,
    ensure_dataframe,
    ensure_geodataframe,
    find_stack_level,
)
from geometrics.spatial_models import (
    _STARS_NOTE,
    _fmt,
    _resolve_variables,
    _w_spec_of,
)
from geometrics.weights import _default_weights

if TYPE_CHECKING:
    import geopandas as gpd
    from great_tables import GT
    from libpysal.weights import W

__all__ = ["analyze_spatial_panel_model"]

_VCES = ("oim", "cluster", "dkraay")
_VCE_EFFECTS = ("sim", "dm")

_MODEL_LABELS = {
    "sar": "spatial lag (SAR)",
    "sdm": "spatial Durbin (SDM)",
    "sem": "spatial error (SEM)",
    "sdem": "spatial Durbin error (SDEM)",
    "sac": "spatial lag and error (SAC)",
    "ols": "non-spatial fixed-effects",
}
_FE_LABELS = {"ind": "unit", "time": "time", "both": "two-way"}
_VCE_LABELS = {"oim": "OIM", "cluster": "clustered by unit", "dkraay": "Driscoll-Kraay"}
_DLAG_TERMS = {1: ("tau",), 2: ("psi",), 3: ("tau", "psi")}


# ---------------------------------------------------------------------------
# validation helpers
# ---------------------------------------------------------------------------


def _is_integral(value: object) -> bool:
    """Whether ``value`` is a finite whole number (``2`` or ``2.0``, not ``True``)."""
    if isinstance(value, bool) or not isinstance(
        value, int | float | np.integer | np.floating
    ):
        return False
    return bool(np.isfinite(value)) and float(value).is_integer()


def _check_options(
    *,
    model: str,
    fe_type: str,
    leeyu: bool,
    dlag: int,
    vcov: str,
    dkraay_lags: int | None,
    impacts_vcov: str,
    n_draws: int,
    func: str,
) -> None:
    """Raise ``ValueError`` for unknown or incompatible estimation options."""
    if model not in MODELS:
        raise ValueError(f"{func}: unknown model {model!r}; choose from {list(MODELS)}")
    if fe_type not in FE_TYPES:
        raise ValueError(
            f"{func}: unknown fe_type {fe_type!r}; choose from {list(FE_TYPES)}"
        )
    if isinstance(dlag, bool) or dlag not in (0, 1, 2, 3):
        raise ValueError(f"{func}: dlag must be 0, 1, 2 or 3, got {dlag!r}")
    if dlag and model not in ("sar", "sdm"):
        raise ValueError(
            f"{func}: dynamic terms (dlag > 0) are available for model='sar' or "
            f"'sdm', not {model!r}"
        )
    if dlag and leeyu:
        raise ValueError(
            f"{func}: the Lee-Yu transformation is not available for dynamic models "
            "(dlag > 0)"
        )
    if vcov not in _VCES:
        raise ValueError(f"{func}: unknown vcov {vcov!r}; choose from {list(_VCES)}")
    if dkraay_lags is not None and (not _is_integral(dkraay_lags) or dkraay_lags < 0):
        raise ValueError(
            f"{func}: dkraay_lags must be a non-negative integer, got {dkraay_lags!r}"
        )
    if impacts_vcov not in _VCE_EFFECTS:
        raise ValueError(
            f"{func}: unknown impacts_vcov {impacts_vcov!r}; choose from "
            f"{list(_VCE_EFFECTS)}"
        )
    if not _is_integral(n_draws):
        raise ValueError(f"{func}: n_draws must be an integer, got {n_draws!r}")
    if impacts_vcov == "sim" and n_draws < 2:
        raise ValueError(f"{func}: n_draws must be at least 2, got {n_draws}")


#: Parameter names of the dynamic terms; covariates cannot reuse them.
_RESERVED = ("tau", "psi")


def _check_variable_names(
    covs: Sequence[str],
    durbin_vars: Sequence[str],
    *,
    outcome: str,
    entity: str,
    func: str,
) -> None:
    """Raise ``ValueError`` for covariate names the model cannot tell apart."""
    repeated = sorted({c for c in covs if list(covs).count(c) > 1})
    if repeated:
        raise ValueError(f"{func}: covariate(s) listed more than once: {repeated}")
    names = [*covs, *durbin_vars]
    if entity in names:
        raise ValueError(
            f"{func}: the entity column {entity!r} cannot be a covariate (unit "
            "fixed effects already absorb anything that is constant within a unit)"
        )
    if outcome in durbin_vars:
        raise ValueError(
            f"{func}: durbin= cannot include the outcome {outcome!r} — its spatial "
            "lag is the rho W y term"
        )
    reserved = sorted({c for c in names if c in _RESERVED})
    if reserved:
        raise ValueError(
            f"{func}: {reserved} name the dynamic lag parameters; rename the "
            "column(s) before fitting"
        )


def _resolve_durbin(
    durbin: str | Sequence[str] | None,
    covs: list[str],
    df: pd.DataFrame,
    *,
    model: str,
    func: str,
) -> tuple[list[str], list[str]]:
    """Return ``(all_regressors, durbin_vars)`` for the spatially lagged covariates.

    ``durbin=None`` lags every covariate (sdm/sdem). A list lags only those; a name
    not among ``covariates`` enters as a lag-only (``Wx``) regressor.
    """
    if model not in ("sdm", "sdem"):
        if durbin is not None:
            raise ValueError(
                f"{func}: durbin= applies to model='sdm' or 'sdem' only, not {model!r}"
            )
        return covs, []
    if durbin is None:
        return covs, list(covs)
    dvars = [durbin] if isinstance(durbin, str) else list(dict.fromkeys(durbin))
    if not dvars:
        raise ValueError(f"{func}: durbin= needs at least one variable")
    missing = [c for c in dvars if c not in df.columns]
    if missing:
        raise KeyError(f"{func}: durbin column(s) not found in df: {missing}")
    for col in dvars:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise TypeError(f"{func}: column {col!r} needs to be numeric")
    extra = [c for c in dvars if c not in covs]
    return covs + extra, dvars


def _period_span(periods: Sequence[object], k: int = 4) -> str:
    """Short rendering of a period sequence for messages (first few, then the last)."""
    shown = [str(p) for p in periods[:k]]
    if len(periods) > k:
        shown += ["...", str(periods[-1])]
    return ", ".join(shown)


def _check_outcome_variation(y: np.ndarray, *, fe_type: str, func: str) -> None:
    """Raise ``ValueError`` when the outcome has no variation left after the FE.

    The regressors are checked by the engine (absorbed or collinear columns, in the
    estimation sample).
    """
    from geometrics._panel_ml import demean

    scale = float(np.std(y))
    if scale == 0.0 or float(np.std(demean(y, fe_type))) <= 1e-10 * scale:
        raise ValueError(
            f"{func}: the outcome has no variation left after removing the "
            f"{_FE_LABELS[fe_type]} fixed effects"
        )


# ---------------------------------------------------------------------------
# post-estimation tables
# ---------------------------------------------------------------------------


_DYNAMIC_LABELS = {("Main", "tau"): "tau (y, t-1)", ("Main", "psi"): "psi (Wy, t-1)"}


def _term_label(name: tuple[str, str], labels: dict[str, str]) -> str:
    """Display label of a parameter: covariate labels apply to Main/Wx rows only."""
    if name in _DYNAMIC_LABELS:
        return _DYNAMIC_LABELS[name]
    eq, term = name
    return labels.get(term, term) if eq in ("Main", "Wx") else term


def _tidy(
    names: Sequence[tuple[str, str]],
    params: np.ndarray,
    se: np.ndarray,
    labels: dict[str, str],
) -> pd.DataFrame:
    """Tidy coefficient frame with display labels for covariate terms."""
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(se > 0, params / se, np.nan)
    p = 2.0 * stats.norm.sf(np.abs(z))
    return pd.DataFrame(
        {
            "equation": [eq for eq, _ in names],
            "term": [_term_label(nm, labels) for nm in names],
            "estimate": params,
            "se": se,
            "z": z,
            "p": p,
        }
    )


def _wald_tests(
    params: np.ndarray,
    vcov: np.ndarray,
    names: Sequence[tuple[str, str]],
    labels: dict[str, str],
) -> pd.DataFrame:
    """SDM restriction tests: theta = 0 (SAR), rho = 0 (SLX), theta + rho beta = 0 (SEM)."""
    idx = {nm: i for i, nm in enumerate(names)}
    wx = [nm for nm in names if nm[0] == "Wx"]
    rows = []

    sel = [idx[nm] for nm in wx]
    theta = params[sel]
    stat = float(theta @ np.linalg.solve(vcov[np.ix_(sel, sel)], theta))
    rows.append(
        (
            "theta = 0",
            "all Wx coefficients are zero (SDM reduces to SAR)",
            stat,
            len(sel),
        )
    )

    r = idx[("Spatial", "rho")]
    rows.append(
        (
            "rho = 0",
            "no spatial lag of the outcome (SDM reduces to SLX)",
            float(params[r] ** 2 / vcov[r, r]),
            1,
        )
    )

    common = [nm for nm in wx if ("Main", nm[1]) in idx]
    if common:
        rho = params[r]
        g = np.array(
            [params[idx[nm]] + rho * params[idx[("Main", nm[1])]] for nm in common]
        )
        jac = np.zeros((len(common), len(params)))
        for row, nm in enumerate(common):
            jac[row, idx[nm]] = 1.0
            jac[row, idx[("Main", nm[1])]] = rho
            jac[row, r] = params[idx[("Main", nm[1])]]
        cov = jac @ vcov @ jac.T
        rows.append(
            (
                "theta + rho*beta = 0",
                "common-factor restriction (SDM reduces to SEM), over "
                + ", ".join(labels.get(nm[1], nm[1]) for nm in common),
                float(g @ np.linalg.solve(cov, g)),
                len(common),
            )
        )
    out = pd.DataFrame(rows, columns=["test", "hypothesis", "statistic", "df"])
    out["p"] = stats.chi2.sf(out["statistic"], out["df"])
    return out


def _coefficient_gt(
    tidy: pd.DataFrame,
    *,
    model: str,
    fe_type: str,
    leeyu: bool,
    dlag: int,
    vce: str,
    outcome_label: str,
    n_obs: int,
    n_units: int,
    n_periods: int,
    log_likelihood: float,
    r2_within: float,
    w_spec: str,
    title: str | None,
) -> GT:
    """Render the coefficient table, grouped by xsmle equation."""
    from great_tables import GT

    disp = pd.DataFrame(
        {
            "Equation": tidy["equation"],
            "Term": tidy["term"],
            "Estimate": [
                f"{est:.4f}{stars(est, se)}"
                for est, se in zip(tidy["estimate"], tidy["se"], strict=True)
            ],
            "Std. Error": [
                f"({se:.4f})" if np.isfinite(se) else "--" for se in tidy["se"]
            ],
            "z": [_fmt(z, 2) for z in tidy["z"]],
            "p": [_fmt(p, 4) for p in tidy["p"]],
        }
    )
    kind = "Dynamic " + _MODEL_LABELS[model] if dlag else _MODEL_LABELS[model]
    header = title or f"{kind[0].upper() + kind[1:]} panel model of {outcome_label}"
    fe = _FE_LABELS[fe_type] + (" (Lee-Yu)" if leeyu else "")
    gt = (
        style_gt(GT(disp, rowname_col="Term", groupname_col="Equation"))
        .tab_header(
            title=header,
            subtitle=(
                f"{fe} fixed effects | SE: {_VCE_LABELS[vce]} | N = {n_obs} "
                f"({n_units} units x {n_periods} periods) | "
                f"log L = {_fmt(log_likelihood, 2)} | within R² = {_fmt(r2_within, 3)}"
            ),
        )
        .tab_source_note(_STARS_NOTE)
        .tab_source_note(f"W: {w_spec}")
    )
    if dlag:
        gt = gt.tab_source_note(
            "Bias-corrected QML estimates (Yu, de Jong & Lee 2008); standard errors "
            "from the uncorrected QML fit."
        )
    return gt


# ---------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------


def _impacts_fig(
    impacts: pd.DataFrame,
    *,
    model: str,
    dlag: int,
    outcome_label: str,
    title: str | None,
) -> go.Figure:
    """Three-facet (Direct/Indirect/Total) dot-whisker of the impacts per covariate."""
    effects = (("direct", "Direct"), ("indirect", "Indirect"), ("total", "Total"))
    fig = make_subplots(
        rows=1,
        cols=3,
        shared_yaxes=True,
        subplot_titles=[label for _, label in effects],
        horizontal_spacing=0.06,
    )
    horizons = list(dict.fromkeys(impacts["horizon"]))
    horizon_labels = {
        "static": "impact",
        "short_run": "short run",
        "long_run": "long run",
    }
    terms = list(dict.fromkeys(impacts["term"]))
    for col_idx, (key, label) in enumerate(effects, start=1):
        for h_idx, horizon in enumerate(horizons):
            sub = impacts[impacts["horizon"] == horizon]
            est = sub[key].to_numpy(dtype=float)
            se = sub["se_" + key].to_numpy(dtype=float)
            color = color_for(h_idx)
            fig.add_trace(
                go.Scatter(
                    x=est,
                    y=sub["term"],
                    mode="markers",
                    marker={
                        "color": color,
                        "size": 10,
                        "symbol": "circle" if h_idx == 0 else "diamond",
                    },
                    error_x={
                        "type": "data",
                        "array": 1.96 * se,
                        "color": color,
                        "thickness": 1.5,
                        "width": 4,
                    },
                    customdata=np.column_stack(
                        [sub["term"], est - 1.96 * se, est + 1.96 * se]
                    ),
                    hovertemplate=(
                        "%{customdata[0]}<br>"
                        + label
                        + f" ({horizon_labels.get(horizon, horizon)})"
                        + ": %{x:.4f}<br>95% CI: [%{customdata[1]:.4f}, "
                        "%{customdata[2]:.4f}]<extra></extra>"
                    ),
                    name=horizon_labels.get(horizon, horizon),
                    legendgroup=horizon,
                    showlegend=(col_idx == 1 and len(horizons) > 1),
                ),
                row=1,
                col=col_idx,
            )
        fig.add_vline(
            x=0.0,
            line_dash="dot",
            line_color=active().muted,
            line_width=1,
            row=1,
            col=col_idx,
        )
    fig.update_yaxes(
        categoryorder="array", categoryarray=list(reversed(terms)), row=1, col=1
    )
    kind = ("dynamic " if dlag else "") + _MODEL_LABELS[model]
    layout: dict[str, Any] = {}
    if len(horizons) > 1:
        layout["legend"] = {
            "orientation": "h",
            "yanchor": "top",
            "y": -0.16,
            "xanchor": "center",
            "x": 0.5,
        }
        layout["margin_b"] = 90
    apply_default_layout(
        fig,
        title=title or f"Impacts on {outcome_label}",
        subtitle=f"{kind[0].upper() + kind[1:]} panel model | 95% CIs",
        height=max(360, 140 + 60 * len(terms)),
        **layout,
    )
    return fig


def _fe_map(
    gdf: gpd.GeoDataFrame,
    ids: list[Any],
    alpha: np.ndarray,
    *,
    outcome_label: str,
    tiles: str | None = None,
) -> go.Figure:
    """Choropleth of the estimated unit fixed effects (``alpha``)."""
    col = resolve_gdf_entity(gdf)
    g = gdf.set_index(col).loc[ids].reset_index()
    return continuous_map(
        g,
        alpha,
        entity=col,
        diverging=True,
        midpoint=float(np.mean(alpha)),
        tiles=tiles,
        title=f"Estimated unit fixed effects ({outcome_label})",
        colorbar_title="fixed effect",
    )


# ---------------------------------------------------------------------------
# analyze_spatial_panel_model
# ---------------------------------------------------------------------------


@themed
@renamed_kwargs(  # REMOVED IN 0.2.3
    vce="vcov", nsim="n_draws", vceeffects="impacts_vcov"
)
def analyze_spatial_panel_model(
    df: pd.DataFrame,
    outcome: str | None = None,
    covariates: str | Sequence[str] | None = None,
    *,
    gdf: gpd.GeoDataFrame | None = None,
    w: W | None = None,
    model: str = "sdm",
    fe_type: str = "both",
    leeyu: bool = False,
    dlag: int = 0,
    durbin: str | Sequence[str] | None = None,
    vcov: str = "oim",
    dkraay_lags: int | None = None,
    impacts_vcov: str = "sim",
    n_draws: int = 999,
    seed: int | None = 12345,
    entity: str | None = None,
    time: str | None = None,
    tiles: str | None = "auto",
    theme: str | None = None,
    title: str | None = None,
) -> SpatialPanelModelResult:
    """Estimate a fixed-effects spatial panel model (Stata ``xsmle`` conventions).

    The long panel is aligned to the weights (balanced automatically; see Notes), the
    requested model is estimated by maximum likelihood with the fixed effects
    concentrated out,
    and the direct/indirect/total impacts of each covariate are computed analytically at
    the estimates, with delta-method or Monte-Carlo standard errors. The specifications,
    estimators and labels follow Belotti, Hughes & Piano Mortari (2017) and Stata's
    ``xsmle``.

    Parameters
    ----------
    df
        Long panel with one row per entity and period.
    outcome
        Dependent variable. Defaults to the outcome declared via
        :func:`geometrics.set_roles`.
    covariates
        Regressor column(s), entered without a constant (the fixed effects absorb it).
        Default to the covariates declared via :func:`geometrics.set_roles`.
    gdf
        Optional entity geometry. Needed for ``fig_map`` and to build default weights
        when ``w`` is ``None``.
    w
        ``libpysal`` weights over the entities; the panel follows ``w.id_order``.
        ``None`` builds the default weights from ``gdf`` (queen contiguity for
        polygons) with a :class:`~geometrics.GeometricsWarning`.
    model
        ``"sdm"`` (default; spatial Durbin), ``"sar"``, ``"sem"``, ``"sdem"`` (SEM plus
        spatially lagged covariates), ``"sac"`` or ``"ols"`` (non-spatial baseline).
    fe_type
        ``"both"`` (default; unit and time effects), ``"ind"`` (unit) or ``"time"``.
    leeyu
        Apply the Lee & Yu (2010) transformation, which removes the incidental-
        parameter bias of ``sigma2_e`` (and of the spatial parameters with time effects).
        With ``fe_type="ind"`` it equals ``xsmle``'s ``leeyu`` option; with time or
        two-way effects it applies the textbook transformation (``xsmle`` 1.4.5 instead
        switches to unit effects). Requires a row-standardized ``w`` for time effects.
    dlag
        Dynamic terms (sar/sdm only): 0 (static), 1 (``tau y_{t-1}``), 2
        (``psi W y_{t-1}``) or 3 (both). Estimates are bias-corrected (Yu, de Jong &
        Lee 2008 for unit effects; Lee & Yu 2010b for time effects; both for two-way
        effects) and impacts reported for the short and the long run.
    durbin
        Covariates entering spatially lagged in sdm/sdem. ``None`` lags all of them; a
        name not in ``covariates`` enters only through its spatial lag.
    vcov
        Standard errors: ``"oim"`` (observed information), ``"cluster"`` (clustered by
        entity) or ``"dkraay"`` (Driscoll-Kraay). Stata's ``vce()`` option; the
        ``vce=`` spelling used until 0.2.1 still works with a deprecation warning
        until 0.2.3.
    dkraay_lags
        Bartlett lag truncation for Driscoll-Kraay; ``None`` uses
        ``floor(4 (T/100)^(2/9))``. ``options["dkraay_lags"]`` records the lag used.
    impacts_vcov
        Impact standard errors: ``"sim"`` (Monte-Carlo, default) or ``"dm"`` (delta
        method). Point impacts are evaluated at the estimates either way (xsmle's
        ``vceeffects(sim)`` prints the mean of its draws instead). Formerly
        ``vceeffects=`` (deprecated, removed in 0.2.3).
    n_draws
        Monte-Carlo draws for ``impacts_vcov="sim"``. Formerly ``nsim=`` (deprecated,
        removed in 0.2.3).
    seed
        Seed for the Monte-Carlo draws (reproducible by default).
    entity, time
        Panel identifiers; default to the ids declared via :func:`geometrics.set_panel`.
        The time column may also be a covariate (a linear trend), and need not be
        numeric: labels that all parse as numbers ("1" ... "12") are ordered by value,
        and datetimes and pandas Periods chronologically.
    tiles
        MapLibre base-map style for ``fig_map``: ``"auto"`` (default) uses the active
        theme's base map (``"carto-positron"`` light, ``"carto-darkmatter"`` dark), any
        other name picks that style, and ``None`` draws the vector backend
        (deterministic PNG export).
    theme
        ``"light"`` or ``"dark"``: the theme of this call's figures and tables.
        ``None`` (default) uses the package-wide theme (:func:`geometrics.set_theme`).
    title
        Header for the coefficient table (and the impacts figure).

    Returns
    -------
    SpatialPanelModelResult
        Frozen result with the tidy coefficients (``df``), the Great Tables table
        (``gt``), the impacts dot-whisker (``fig``), the fixed-effects map
        (``fig_map``), the spatial and dynamic parameters, fit statistics (log
        likelihood, AIC/BIC/AICc, within/between/overall R²), the labelled ``vcov``,
        ``impacts``, the SDM ``wald`` tests, the recovered fixed effects and ``w_spec``.

    Raises
    ------
    KeyError
        If a requested column is not in ``df``.
    TypeError
        If the outcome or a covariate is not numeric.
    ValueError
        For unknown options, incompatible combinations (e.g. ``dlag`` with ``sem``),
        missing weights and geometry, too few units/periods, infinite values,
        duplicate ``(entity, time)`` rows that disagree, a dynamic model on unequally
        spaced periods, covariates named ``tau``/``psi`` or after the entity, the
        outcome in ``durbin``, or a regressor that is absorbed by the fixed effects or
        perfectly collinear with the others in the estimation sample.

    Notes
    -----
    Data handling. Rows without an entity or period are dropped, and so are exact
    duplicate ``(entity, time)`` rows and periods with no complete observation, each
    with a ``GeometricsWarning``. Units with a missing period or value are then dropped
    to balance the panel, and ``w`` is restricted to the remaining units and
    re-standardized. Every such step is recorded in ``notes``.
    """
    func = "analyze_spatial_panel_model"
    df = ensure_dataframe(df)
    if gdf is not None:
        gdf = ensure_geodataframe(gdf, func=func)
    entity, time = resolve_panel(
        df, entity, time, require_entity=True, require_time=True
    )
    assert entity is not None and time is not None  # guaranteed by require_*
    outcome, covs = _resolve_variables(df, outcome, covariates, None, func=func)
    model = str(model).lower()
    fe_type = str(fe_type).lower()
    # The engine keeps Stata's names (vce / vceeffects / nsim) for the xsmle parity code.
    vce = str(vcov).lower()
    vceeffects = str(impacts_vcov).lower()
    _check_options(
        model=model,
        fe_type=fe_type,
        leeyu=bool(leeyu),
        dlag=dlag,
        vcov=vce,
        dkraay_lags=dkraay_lags,
        impacts_vcov=vceeffects,
        n_draws=n_draws,
        func=func,
    )
    dkraay_lags = None if dkraay_lags is None else int(dkraay_lags)
    nsim = int(n_draws)
    regressors, durbin_vars = _resolve_durbin(durbin, covs, df, model=model, func=func)
    _check_variable_names(covs, durbin_vars, outcome=outcome, entity=entity, func=func)

    notes: list[str] = []
    if w is None:
        if gdf is None:
            raise ValueError(
                f"{func}: pass w=... (spatial weights) or gdf=... (geometry)"
            )
        w = _default_weights(gdf, func=func)
        notes.append(f"{func}: no weights supplied — defaulted to {_w_spec_of(w)}")

    k = len(regressors)
    panel, w_aligned, info = _align_panel_long(
        df,
        [outcome, *regressors],
        w=w,
        gdf=gdf,
        entity=entity,
        time=time,
        min_units=k + 3,
        min_periods=3 if dlag else 2,
        func=func,
    )
    notes.extend(info["notes"])
    ids, periods = info["ids"], info["periods"]
    n_units, n_t = info["n"], info["n_periods"]
    if dlag and info["spacing"] == "unequal":
        raise ValueError(
            f"{func}: dynamic models need equally spaced periods, but {time!r} has "
            f"gaps ({_period_span(periods)}) — y(t-1) would pair non-adjacent periods"
        )
    if (dlag or vce == "dkraay") and info["spacing"] == "unknown":
        msg = (
            f"{func}: the periods in {time!r} have no numeric scale; their order "
            f"({_period_span(periods)}) comes from sorting the labels — check that "
            "consecutive labels are consecutive periods"
        )
        warnings.warn(msg, GeometricsWarning, stacklevel=find_stack_level())
        notes.append(msg)
    if vce == "dkraay" and info["spacing"] == "unequal":
        msg = (
            f"{func}: the periods in {time!r} are unequally spaced "
            f"({_period_span(periods)}); Driscoll-Kraay lags count positions, not "
            "elapsed time"
        )
        warnings.warn(msg, GeometricsWarning, stacklevel=find_stack_level())
        notes.append(msg)
    if dkraay_lags is not None and vce != "dkraay":
        msg = f"{func}: dkraay_lags is ignored unless vcov='dkraay'"
        warnings.warn(msg, GeometricsWarning, stacklevel=find_stack_level())
        notes.append(msg)

    y = panel[outcome].to_numpy(dtype=float).reshape(n_t, n_units)
    x = np.stack(
        [panel[c].to_numpy(dtype=float).reshape(n_t, n_units) for c in regressors],
        axis=2,
    )
    _check_outcome_variation(y, fe_type=fe_type, func=func)
    w_dense = np.asarray(w_aligned.full()[0], dtype=float)
    if leeyu and fe_type in ("time", "both"):
        rows = w_dense.sum(axis=1)
        if not np.allclose(rows, 1.0):
            raise ValueError(
                f"{func}: the Lee-Yu transformation with time effects needs a "
                "row-standardized w without islands (set w.transform = 'r')"
            )

    beta_mask = [c in covs for c in regressors]
    durbin_mask = [c in durbin_vars for c in regressors]
    fit = fit_spatial_panel(
        y,
        x,
        w_dense,
        model=model,
        fe_type=fe_type,
        leeyu=bool(leeyu),
        dlag=dlag,
        x_names=regressors,
        beta_mask=beta_mask,
        durbin_mask=durbin_mask,
        vce=vce,
        dkraay_lags=dkraay_lags,
        func=func,
    )
    if not fit.converged:
        msg = (
            f"{func}: the spatial parameter(s) sit at the boundary of the stationary "
            "interval — the likelihood may not have a proper maximum"
        )
        warnings.warn(msg, GeometricsWarning, stacklevel=find_stack_level())
        notes.append(msg)
    if fit.unit_root:
        adjusted = (
            "the Yu, de Jong & Lee unit-root adjustment was applied and "
            if fe_type in ("ind", "both")
            else ""
        )
        msg = (
            f"{func}: the dynamic multiplier has {fit.unit_root} eigenvalue(s) at or "
            "above 1 - 1/n (near-unit-root / spatially cointegrated case); "
            f"{adjusted}long-run impacts may be unreliable"
        )
        warnings.warn(msg, GeometricsWarning, stacklevel=find_stack_level())
        notes.append(msg)

    if dlag:
        omega = np.linalg.eigvals(w_dense)
        tau_, psi_ = fit.get("Main", "tau", 0.0), fit.get("Main", "psi", 0.0)
        rho_ = fit.get("Spatial", "rho", 0.0)
        modulus = float(np.max(np.abs((tau_ + psi_ * omega) / (1.0 - rho_ * omega))))
        if modulus >= 1.0:
            msg = (
                f"{func}: the estimated dynamic process is not stationary (largest "
                f"eigenvalue modulus of (I - rho W)^-1 (tau I + psi W) = {modulus:.3f} "
                ">= 1) — long-run impacts are not meaningful"
            )
            warnings.warn(msg, GeometricsWarning, stacklevel=find_stack_level())
            notes.append(msg)

    labels = dict(zip(regressors, resolve_labels(df, regressors), strict=True))
    y_label = resolve_label(df, outcome)
    se = np.sqrt(np.clip(np.diag(fit.vcov), 0.0, None))
    tidy = _tidy(fit.names, fit.params, se, labels)
    col_names = [f"{nm[0]}:{_term_label(nm, labels)}" for nm in fit.names]
    vcov_matrix = pd.DataFrame(fit.vcov, index=col_names, columns=col_names)
    uncorrected = None
    if fit.params_uncorrected is not None:
        uncorrected = _tidy(fit.names, fit.params_uncorrected, se, labels)

    impact_terms = [c for c in regressors]
    impacts = panel_impacts(
        fit.params,
        fit.vcov,
        fit.names,
        w_dense,
        impact_terms,
        model=model,
        dynamic=bool(dlag),
        bounds=_bounds(np.linalg.eigvals(w_dense).astype(complex)),
        method=vceeffects,
        nsim=nsim,
        seed=seed,
    )
    if impacts is not None:
        impacts["term"] = [labels.get(t, t) for t in impacts["term"]]
    else:
        notes.append(
            f"{func}: direct/indirect impacts are not defined for model {model!r}"
        )

    wald = (
        _wald_tests(fit.params, fit.vcov, fit.names, labels) if model == "sdm" else None
    )

    fixed_effects = (
        pd.DataFrame({entity: ids, "alpha": fit.alpha})
        if fit.alpha is not None
        else None
    )
    used_periods = periods[1:] if dlag else periods
    time_effects = (
        pd.DataFrame({time: used_periods, "gamma": fit.time_effects})
        if fit.time_effects is not None
        else None
    )

    n_params = len(fit.params)
    ll = fit.log_likelihood
    n_obs = fit.n_obs
    aic = -2.0 * ll + 2.0 * n_params
    bic = -2.0 * ll + n_params * math.log(n_obs)
    aicc = (
        aic + 2.0 * n_params * (n_params + 1) / (n_obs - n_params - 1)
        if n_obs - n_params - 1 > 0
        else float("nan")
    )

    w_spec = _w_spec_of(w_aligned)
    gt = _coefficient_gt(
        tidy,
        model=model,
        fe_type=fe_type,
        leeyu=bool(leeyu),
        dlag=dlag,
        vce=vce,
        outcome_label=y_label,
        n_obs=n_obs,
        n_units=n_units,
        n_periods=fit.n_periods,
        log_likelihood=ll,
        r2_within=fit.r2_within,
        w_spec=w_spec,
        title=title,
    )
    fig = (
        _impacts_fig(
            impacts, model=model, dlag=dlag, outcome_label=y_label, title=title
        )
        if impacts is not None
        else None
    )
    fig_map = (
        _fe_map(gdf, ids, fit.alpha, outcome_label=y_label, tiles=tiles)
        if gdf is not None and fit.alpha is not None
        else None
    )

    return SpatialPanelModelResult(
        df=tidy,
        gt=gt,
        fig=fig,
        fig_map=fig_map,
        model=model,
        fe_type=fe_type,
        leeyu=bool(leeyu),
        dlag=dlag,
        vcov_type=vce,
        rho=fit.get("Spatial", "rho"),
        lam=fit.get("Spatial", "lambda"),
        tau=fit.get("Main", "tau"),
        psi=fit.get("Main", "psi"),
        sigma2_e=fit.sigma2,
        log_likelihood=ll,
        n_params=n_params,
        aic=aic,
        bic=bic,
        aicc=aicc,
        r2_within=fit.r2_within,
        r2_between=fit.r2_between,
        r2_overall=fit.r2_overall,
        intercept=fit.intercept,
        n_obs=n_obs,
        n_units=n_units,
        n_periods=fit.n_periods,
        outcome=outcome,
        covariates=tuple(covs),
        durbin=tuple(durbin_vars),
        vcov=vcov_matrix,
        w_spec=w_spec,
        impacts=impacts,
        wald=wald,
        fixed_effects=fixed_effects,
        time_effects=time_effects,
        uncorrected=uncorrected,
        converged=fit.converged,
        options=DeprecatedKeyDict(
            {
                "impacts_vcov": vceeffects,
                "n_draws": nsim if vceeffects == "sim" else 0,
                "seed": seed,
                "dkraay_lags": (
                    (
                        dkraay_default_lags(fit.n_periods)
                        if dkraay_lags is None
                        else dkraay_lags
                    )
                    if vce == "dkraay"
                    else None
                ),
                "durbin": tuple(durbin_vars),
            },
            aliases={
                "vceeffects": "impacts_vcov",
                "nsim": "n_draws",
            },  # REMOVED IN 0.2.3
            owner="SpatialPanelModelResult.options",
        ),
        notes=tuple(notes),
    )

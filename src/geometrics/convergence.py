"""Convergence analysis: growth cross-sections, β-convergence and σ-convergence.

:func:`growth_cross_section` builds the one-row-per-unit growth table every convergence
analysis starts from: each unit's initial and final level of a variable over a common
window and the (annualized) **log growth** between them, with controls attached at their
initial-period values.

:func:`analyze_beta_convergence` regresses that growth on the **initial log level** — the
canonical Barro-Sala-i-Martin test. A **negative** slope β is convergence (units that
start lower grow faster). Beyond plain OLS, the same regression can be estimated with
the standard spatial econometric family on a cross-section aligned to entity geometry:
``"sar"`` (spatial lag), ``"sem"`` (spatial error), ``"slx"`` (spatially lagged
regressors) and ``"sdm"`` (spatial Durbin), with the LeSage-Pace direct/indirect/total
impact decomposition of the initial-level term and Monte-Carlo impact inference — the
workflow of the source paper's Tables 2-4, with exact matrix impacts in the SDM.
:func:`compare_beta_convergence` stacks several such fits into one paper-style table.

:func:`analyze_sigma_convergence` takes the complementary **σ-convergence** view: it
tracks the *cross-sectional dispersion* of the variable over time — the standard
deviation of its log, and the Gini index and coefficient of variation of its levels —
and tests whether that dispersion shrinks, either via an OLS trend of the **log
dispersion** on time or, with ``method="endpoints"``, by comparing the first and last
period. A falling dispersion is σ-convergence (the distribution is narrowing).

Both analyses take the variable in **levels** (e.g. GDP per capita, nighttime lights per
capita) and handle the logs internally, so the growth rate is the annualized
log-difference and the x-axis of the β-convergence scatter is the initial log level.
"""

from __future__ import annotations

import contextlib
import io
import math
import warnings
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import statsmodels.api as sm
from pandas.api import types as pdt
from plotly.subplots import make_subplots

from geometrics._common import entity_display_map
from geometrics._geo import _align_cross_section, resolve_gdf_entity
from geometrics._impacts import (
    analytic_slx_impacts,
    check_alpha,
    ci_label,
    critical_z,
    full_rank_lag_mask,
    mc_impacts,
    stars,
)
from geometrics._labels import resolve_label
from geometrics._mapping import classified_map
from geometrics._panel import resolve_entity_name, resolve_panel, set_panel
from geometrics._theme import (
    active,
    annotation_corner,
    apply_default_layout,
    color_for,
    style_gt,
    themed,
)
from geometrics._types import (
    BetaComparisonResult,
    BetaConvergenceResult,
    SigmaConvergenceResult,
)
from geometrics._validation import (
    GeometricsWarning,
    ensure_dataframe,
    ensure_geodataframe,
    find_stack_level,
)

if TYPE_CHECKING:
    import geopandas as gpd
    from libpysal.weights import W

__all__ = [
    "growth_cross_section",
    "analyze_beta_convergence",
    "analyze_sigma_convergence",
    "compare_beta_convergence",
]

#: Estimators supported by :func:`analyze_beta_convergence`.
_BETA_MODELS = ("ols", "sar", "sem", "slx", "sdm")

#: Name of the focal regressor (the initial log level) in designs and impact tables.
_FOCAL = "log_initial"

#: Column names reserved by the growth cross-section.
_RESERVED = ("initial", "final", "growth")

#: Row order of the numeric ``summary`` frame of :func:`analyze_beta_convergence`.
_BETA_METRICS = (
    "direct",
    "se_direct",
    "indirect",
    "se_indirect",
    "total",
    "se_total",
    "rho",
    "lambda",
    "r2",
    "aic",
    "n_obs",
    "speed",
    "half_life",
)


def _as_list(value: Sequence[str] | str | None) -> list[str]:
    """Normalize an optional name-or-names argument to a plain list of strings."""
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return [str(v) for v in value]


def _as_labels(value: object) -> list[str]:
    """Normalize ``label=`` to a list of strings (``TypeError`` for anything else)."""
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, Sequence) and all(isinstance(v, str) for v in value):
        return list(value)
    if isinstance(value, (pd.Index, pd.Series, np.ndarray)) and all(
        isinstance(v, str) for v in value
    ):
        return [str(v) for v in value]
    raise TypeError(
        "analyze_beta_convergence: label must be a string or a sequence of strings "
        f"(entity ids or names), got {type(value).__name__}"
    )


def _entity_names(df: pd.DataFrame, entity: str) -> dict[str, str]:
    """Map each entity id (as ``str``) to its plain name from the ``entity_name`` role.

    Falls back to the id itself when no name column is declared.
    """
    name_col = resolve_entity_name(df)
    if name_col is None or name_col == entity or name_col not in df.columns:
        return {}
    pairs = df[[entity, name_col]].dropna().drop_duplicates(entity)
    return {
        str(uid): str(name)
        for uid, name in zip(pairs[entity], pairs[name_col], strict=True)
    }


def _label_texts(
    ids: np.ndarray, names: dict[str, str], labels: list[str], func: str
) -> tuple[np.ndarray | None, list[str]]:
    """Return per-unit label texts (``""`` = unlabeled) for ``labels``, plus notes.

    A label matches a unit by its entity id or by its plain name; the text drawn is the
    name (the id when no name is declared). Labels that match no unit of the estimation
    sample raise a :class:`~geometrics.GeometricsWarning` (and are recorded as a note).
    """
    if not labels:
        return None, []
    wanted = set(labels)
    id_str = [str(u) for u in ids]
    name_str = [names.get(u, u) for u in id_str]
    hit = [i in wanted or n in wanted for i, n in zip(id_str, name_str, strict=True)]
    texts = np.array(
        [n if h else "" for n, h in zip(name_str, hit, strict=True)], dtype=object
    )
    matched = {i for i, h in zip(id_str, hit, strict=True) if h} | {
        n for n, h in zip(name_str, hit, strict=True) if h
    }
    unknown = sorted(wanted - matched)
    notes: list[str] = []
    if unknown:
        msg = (
            f"{func}: label(s) {unknown} match no unit of the estimation sample "
            "(by entity id or name) and were not drawn"
        )
        warnings.warn(msg, GeometricsWarning, stacklevel=find_stack_level())
        notes.append(msg)
    return texts, notes


def _speed_of_convergence(beta: float, horizon: float) -> float:
    """Return the structural speed ``lambda = -log1p(beta*T) / T`` implied by ``beta``.

    Positive lambda means convergence. Returns ``nan`` when ``1 + beta*T <= 0`` (the
    mapping is undefined) or the horizon is non-positive.
    """
    arg = 1.0 + beta * horizon
    if horizon <= 0.0 or not math.isfinite(arg) or arg <= 0.0:
        return float("nan")
    return -math.log1p(beta * horizon) / horizon


def _half_life(speed: float) -> float:
    """Return the half-life ``ln 2 / lambda`` (periods to close half a gap); ``nan`` if ``lambda <= 0``."""
    if not math.isfinite(speed) or speed <= 0.0:
        return float("nan")
    return math.log(2.0) / speed


def _cross_section(
    df: pd.DataFrame,
    var: str,
    carry: list[str],
    entity: str,
    time: str,
    start: float | None,
    end: float | None,
    annualize: bool,
    func: str,
) -> tuple[pd.DataFrame, float, float, float]:
    """Build the one-row-per-unit growth cross-section over a common window.

    Returns ``(cs, horizon, t0, t1)`` where ``cs`` has columns ``entity``, ``initial``,
    ``final``, ``growth`` (the log-difference, divided by the horizon when
    ``annualize``) and one column per ``carry`` name (its initial-period value).
    """
    cols = list(dict.fromkeys([entity, time, var, *carry]))
    sub = df[cols].copy()
    sub[time] = pd.to_numeric(sub[time], errors="coerce")
    years = sub[time].dropna()
    if years.empty:
        raise ValueError(f"{func}: time column {time!r} has no numeric values")
    t0 = float(start) if start is not None else float(years.min())
    t1 = float(end) if end is not None else float(years.max())
    if t1 <= t0:
        raise ValueError(f"{func}: end ({t1:g}) must be after start ({t0:g})")
    horizon = t1 - t0

    clash = [c for c in carry if c in _RESERVED]
    if clash:
        raise ValueError(
            f"{func}: control/fixed-effect name(s) {clash} collide with the reserved "
            f"cross-section columns {list(_RESERVED)} — rename them"
        )

    # groupby(...).first() skips NaN per column, so a missing-valued duplicate row
    # cannot evict an otherwise-valid observation of the same unit.
    init = sub[sub[time] == t0].groupby(entity, observed=True).first()
    fin = sub[sub[time] == t1].groupby(entity, observed=True).first()
    if init.empty or fin.empty:
        raise ValueError(
            f"{func}: no units with data at both start ({t0:g}) and end ({t1:g}); "
            "check the periods present in the panel or pass start=/end="
        )

    cs = pd.DataFrame(index=init.index)
    cs["initial"] = init[var]
    cs["final"] = fin[var].reindex(cs.index)
    for c in carry:
        cs[c] = init[c]
    cs = cs.dropna(subset=["initial", "final"])
    if cs.empty:
        raise ValueError(
            f"{func}: no units with a non-missing {var!r} at both {t0:g} and {t1:g}"
        )

    non_positive = (cs["initial"] <= 0.0) | (cs["final"] <= 0.0)
    if bool(non_positive.any()):
        offending = list(cs.index[non_positive].astype(str)[:5])
        raise ValueError(
            f"{func}: {var!r} has non-positive endpoint values for "
            f"{int(non_positive.sum())} unit(s) (e.g. {offending}) — growth is the "
            "log-difference, so the variable must be strictly positive (pass levels, "
            "not logs or demeaned values)"
        )

    log_diff = np.log(cs["final"].to_numpy(dtype=float)) - np.log(
        cs["initial"].to_numpy(dtype=float)
    )
    cs["growth"] = log_diff / horizon if annualize else log_diff
    cs = cs.reset_index()
    return cs[[entity, "initial", "final", "growth", *carry]], horizon, t0, t1


def growth_cross_section(
    df: pd.DataFrame,
    var: str,
    controls: Sequence[str] | str | None = None,
    *,
    entity: str | None = None,
    time: str | None = None,
    start: float | None = None,
    end: float | None = None,
    annualize: bool = True,
) -> pd.DataFrame:
    """Build the per-unit growth cross-section a convergence analysis starts from.

    For each unit observed at both endpoints of a common window, the function records
    the ``initial`` and ``final`` level of ``var`` and the log growth between them:
    ``growth = (log(final) - log(initial)) / T`` when ``annualize`` (the average
    per-period log growth over the horizon ``T = end - start``), or the raw
    log-difference otherwise. Controls are attached at their **initial-period** values.

    Parameters
    ----------
    df
        Long panel data frame.
    var
        Numeric, strictly positive variable in **levels** (e.g. GDP per capita); the
        log is taken internally.
    controls
        Optional column name(s) whose initial-period values are carried into the
        cross-section (the conditional-convergence controls).
    entity, time
        Panel identifiers. Default to those declared via :func:`geometrics.set_panel`.
    start, end
        First and last period of the growth window. Default to the earliest and latest
        period in the panel; only units observed at **both** endpoints are kept.
    annualize
        Divide the log-difference by the horizon ``T`` (default). ``False`` returns
        the total log growth over the window.

    Returns
    -------
    pandas.DataFrame
        One row per unit with columns ``entity``, ``initial``, ``final``, ``growth``
        and one column per control, with the panel entity re-declared on
        ``df.attrs`` (:func:`geometrics.set_panel`).

    Raises
    ------
    KeyError
        If ``var`` or a control is not a column of ``df``.
    TypeError
        If ``var`` or a control is not numeric.
    ValueError
        If the window is empty or inverted, no unit spans it, or ``var`` has
        non-positive endpoint values (the log is undefined).
    """
    df = ensure_dataframe(df)
    controls = _as_list(controls)
    entity, time = resolve_panel(
        df, entity, time, require_entity=True, require_time=True
    )
    assert entity is not None and time is not None  # guaranteed by require_* above

    missing = [c for c in [var, *controls] if c not in df.columns]
    if missing:
        raise KeyError(f"growth_cross_section: column(s) not found in df: {missing}")
    if not pdt.is_numeric_dtype(df[var]):
        raise TypeError(f"growth_cross_section: {var!r} needs to be numeric")
    for c in controls:
        if not pdt.is_numeric_dtype(df[c]):
            raise TypeError(f"growth_cross_section: control {c!r} needs to be numeric")

    n_dup = int(df.duplicated([entity, time]).sum())
    if n_dup:
        warnings.warn(
            f"growth_cross_section: found {n_dup} duplicate ({entity!r}, {time!r}) "
            "row(s); the first non-missing value of each is used",
            GeometricsWarning,
            stacklevel=find_stack_level(),
        )

    cs, _horizon, _t0, _t1 = _cross_section(
        df, var, controls, entity, time, start, end, annualize, "growth_cross_section"
    )
    return set_panel(cs, entity=entity)


# ------------------------------------------------------------------------------------
# β-convergence
# ------------------------------------------------------------------------------------


def _fit_baseline_ols(
    y: np.ndarray, x_df: pd.DataFrame, vcov: str
) -> tuple[Any, float, float, float, float, int]:
    """Fit the statsmodels OLS baseline; return ``(model, beta, se, r2, aic, n)``."""
    design = sm.add_constant(x_df.astype(float), has_constant="add")
    cov = "HC1" if vcov == "hetero" else "nonrobust"
    res = sm.OLS(y, design).fit(cov_type=cov)
    return (
        res,
        float(res.params[_FOCAL]),
        float(res.bse[_FOCAL]),
        float(res.rsquared),
        float(res.aic),
        int(res.nobs),
    )


def _residualize(target: np.ndarray, others: pd.DataFrame) -> np.ndarray:
    """Return the residuals of ``target`` on ``others`` (plus a constant) via OLS."""
    design = sm.add_constant(others.astype(float), has_constant="add")
    return np.asarray(sm.OLS(target, design).fit().resid, dtype=float)


def _fit_spatial(
    model: str,
    y: np.ndarray,
    x: np.ndarray,
    names: list[str],
    w: W,
    n_draws: int,
    seed: int,
) -> tuple[Any, pd.DataFrame, list[bool] | None]:
    """Estimate the requested spreg model; return ``(model, impacts, slx_mask)``.

    ``"sar"`` / ``"sdm"`` use ``spreg.ML_Lag`` (the SDM adds ``slx_lags=1`` restricted
    to the full-rank lag mask) with Monte-Carlo impact inference; ``"sem"`` uses
    ``spreg.ML_Error`` and ``"slx"`` ``spreg.OLS(slx_lags=1)`` with analytic impacts.
    SDM uses the exact average diagonal and row sum of each regressor's impact
    matrix. The existing SAR simple approximation remains available for compatibility.
    """
    import spreg

    w_dense = w.full()[0]
    mask: list[bool] | None = None
    slx_vars: Any = "All"
    if model in ("slx", "sdm"):
        mask = full_rank_lag_mask(x, w_dense)
        slx_vars = "All" if all(mask) else mask

    with contextlib.redirect_stdout(io.StringIO()):
        if model == "sar":
            fitted = spreg.ML_Lag(y=y, x=x, w=w, name_x=names, name_y="growth")
        elif model == "sdm":
            fitted = spreg.ML_Lag(
                y=y,
                x=x,
                w=w,
                slx_lags=1,
                slx_vars=slx_vars,
                name_x=names,
                name_y="growth",
            )
        elif model == "sem":
            fitted = spreg.ML_Error(y=y, x=x, w=w, name_x=names, name_y="growth")
        else:  # slx
            fitted = spreg.OLS(
                y=y,
                x=x,
                w=w,
                slx_lags=1,
                slx_vars=slx_vars,
                name_x=names,
                name_y="growth",
            )

    if model == "sar":
        impacts = mc_impacts(
            fitted,
            w_dense,
            names,
            has_slx=False,
            n_draws=n_draws,
            seed=seed,
            method="simple",
        )
    elif model == "sdm":
        impacts = mc_impacts(
            fitted,
            w_dense,
            names,
            has_slx=True,
            slx_mask=mask,
            n_draws=n_draws,
            seed=seed,
            method="exact",
        )
    else:  # sem / slx: no spatial multiplier -> analytic impacts
        impacts = analytic_slx_impacts(fitted, names, mask)
    return fitted, impacts, mask


def _scatter_fig(
    xv: np.ndarray,
    yv: np.ndarray,
    entities: np.ndarray,
    x_label: str,
    y_label: str,
    stat_lines: list[str],
    title: str | None,
    subtitle: str | None,
    label_texts: np.ndarray | None = None,
    alpha: float = 0.05,
) -> go.Figure:
    """Growth-vs-initial scatter: OLS fit + ``1 - alpha`` band, unit hover, stat box.

    ``label_texts`` is an optional array (aligned with ``xv``) of names to write next
    to each marker (``""`` leaves a unit unlabeled). The band is the t-based
    confidence interval of the fitted line.
    """
    finite = np.isfinite(xv) & np.isfinite(yv)
    texts = (
        np.full(xv.shape, "", dtype=object)
        if label_texts is None
        else np.asarray(label_texts, dtype=object)
    )
    xv, yv, entities, texts = xv[finite], yv[finite], entities[finite], texts[finite]
    order = np.argsort(xv)
    xs, ys, ents, texts = xv[order], yv[order], entities[order], texts[order]
    marks = texts != ""

    fig = go.Figure()
    fit: np.ndarray | None = None
    if xs.size >= 3 and np.ptp(xs) > 0:
        design = sm.add_constant(xs, has_constant="add")
        pred = sm.OLS(ys, design).fit().get_prediction(design)
        fit = pred.predicted_mean
        ci = pred.conf_int(alpha=alpha)
        level = ci_label(alpha)
        fig.add_trace(
            go.Scatter(
                x=np.concatenate([xs, xs[::-1]]),
                y=np.concatenate([ci[:, 1], ci[:, 0][::-1]]),
                fill="toself",
                fillcolor=active().band,
                line={"color": "rgba(0,0,0,0)"},
                hoverinfo="skip",
                showlegend=False,
                name=f"{level} CI",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=fit,
                mode="lines",
                line={"color": color_for(2), "width": 2},
                name=f"fit ({level} CI band)",
            )
        )
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=ys,
            mode="markers",
            marker={
                "color": color_for(0),
                "size": 8,
                "opacity": 0.75,
                "line": {"color": active().edge, "width": 0.5},
            },
            customdata=ents,
            hovertemplate=(
                "%{customdata}<br>initial=%{x:.4g}<br>growth=%{y:.4g}<extra></extra>"
            ),
            name="units",
            showlegend=False,
        )
    )
    for x_i, y_i, name in zip(xs[marks], ys[marks], texts[marks], strict=True):
        fig.add_annotation(
            x=float(x_i),
            y=float(y_i),
            text=str(name),
            showarrow=True,
            arrowhead=0,
            arrowwidth=1,
            arrowcolor=active().muted,
            ax=0,
            ay=-22,
            font={"size": 11},
            bgcolor=active().annotation_bg,
            bordercolor=active().annotation_border,
            borderwidth=1,
            borderpad=2,
        )
    # Place the stat box in the emptiest corner, avoiding both the point cloud and the
    # (downward-sloping) fit line, instead of pinning it top-left over the line's origin.
    corner_x = xs if fit is None else np.concatenate([xs, xs])
    corner_y = ys if fit is None else np.concatenate([ys, fit])
    corner = annotation_corner(corner_x, corner_y)
    fig.add_annotation(
        xref="paper",
        yref="paper",
        showarrow=False,
        align="left",
        bordercolor=active().annotation_border,
        borderwidth=1,
        bgcolor=active().annotation_bg,
        text="<br>".join(stat_lines),
        **corner,
    )
    apply_default_layout(
        fig,
        title=title,
        subtitle=subtitle,
        xaxis={"title": x_label},
        yaxis={"title": y_label},
    )
    return fig


def _stat_lines(
    beta: float, se: float, r2: float, n: int, speed: float, hl: float
) -> list[str]:
    """Compose the stat-box lines of the β-convergence scatter."""
    lines = [f"β = {beta:.4g}", f"SE = {se:.4g}"]
    if math.isfinite(r2):
        lines.append(f"R² = {r2:.3f}")
    lines.append(f"N = {n:,}")
    if math.isfinite(speed):
        lines.append(f"speed λ = {speed:.4g}")
    if math.isfinite(hl):
        lines.append(f"half-life = {hl:.4g}")
    return lines


def _fmt_est(est: float, se: float) -> str:
    """Format one estimate cell as ``est*** (se)`` (``—`` when not finite)."""
    if not math.isfinite(est):
        return "—"
    cell = f"{est:.4f}"
    if math.isfinite(se):
        cell = f"{cell}{stars(est, se)} ({se:.4f})"
    return cell


def _fmt_plain(value: float, *, integer: bool = False, digits: int = 3) -> str:
    """Format one plain numeric cell (``—`` when not finite)."""
    if not math.isfinite(value):
        return "—"
    if integer:
        return f"{round(value):,}"
    return f"{value:.{digits}g}"


def _beta_summary_and_gt(
    columns: dict[str, list[float]],
    var_label: str,
    horizon: float,
    w_spec: str | None,
) -> tuple[pd.DataFrame, Any]:
    """Build the numeric ``summary`` frame and its Great-Tables rendering.

    ``columns`` maps a column label (``"ols"`` and, for spatial models, the model
    name) to its 13 metric values in :data:`_BETA_METRICS` order.
    """
    from great_tables import GT

    summary = pd.DataFrame({"metric": list(_BETA_METRICS), **columns})

    display_rows = [
        ("Direct β", "est", "direct", "se_direct"),
        ("Indirect β", "est", "indirect", "se_indirect"),
        ("Total β", "est", "total", "se_total"),
        ("ρ (spatial lag)", "plain", "rho", None),
        ("λ (spatial error)", "plain", "lambda", None),
        ("R²", "plain", "r2", None),
        ("AIC", "plain", "aic", None),
        ("N", "int", "n_obs", None),
        ("Speed of convergence (λ)", "plain", "speed", None),
        ("Half-life", "plain", "half_life", None),
    ]
    idx = {m: i for i, m in enumerate(_BETA_METRICS)}
    disp: dict[str, list[str]] = {"Metric": [r[0] for r in display_rows]}
    for col, values in columns.items():
        cells = []
        for _label, kind, metric, se_metric in display_rows:
            if kind == "est":
                cells.append(
                    _fmt_est(
                        values[idx[metric]],
                        values[idx[se_metric]] if se_metric else float("nan"),
                    )
                )
            elif kind == "int":
                cells.append(_fmt_plain(values[idx[metric]], integer=True))
            else:
                cells.append(_fmt_plain(values[idx[metric]], digits=4))
        disp[col.upper()] = cells

    subtitle = f"growth over a {horizon:g}-period horizon vs. initial log level"
    if w_spec is not None:
        subtitle += f" — W: {w_spec}"
    gt = (
        style_gt(GT(pd.DataFrame(disp), rowname_col="Metric"))
        .tab_header(title=f"β-convergence: {var_label}", subtitle=subtitle)
        .tab_source_note(
            "β < 0 indicates convergence. Direct/Indirect/Total follow the "
            "LeSage-Pace impact decomposition of the initial-level term (Monte-Carlo "
            "standard errors for SAR/SDM). Speed λ = -ln(1 + β·T)/T per period; "
            "half-life = ln 2 / λ. *** p<0.01, ** p<0.05, * p<0.10."
        )
    )
    return summary, gt


@themed
def analyze_beta_convergence(
    df: pd.DataFrame,
    var: str,
    controls: Sequence[str] | str | None = None,
    *,
    entity: str | None = None,
    time: str | None = None,
    start: float | None = None,
    end: float | None = None,
    model: str | None = None,
    spatial: bool = False,
    gdf: gpd.GeoDataFrame | None = None,
    w: W | None = None,
    fixed_effects: Sequence[str] | str | None = None,
    vcov: str = "hetero",
    n_draws: int = 10_000,
    seed: int = 12345,
    min_obs: int = 10,
    label: str | Sequence[str] | None = None,
    alpha: float = 0.05,
    tiles: str | None = "auto",
    theme: str | None = None,
    title: str | None = None,
) -> BetaConvergenceResult:
    """β-convergence of a panel variable, from plain OLS to the spatial Durbin model.

    Builds the growth cross-section (:func:`growth_cross_section`) over a common window
    and regresses each unit's annualized log growth on its **initial log level** (plus
    initial-period ``controls`` and ``fixed_effects`` dummies). A **negative** slope β
    is convergence: units that start lower grow faster. The slope maps to a speed
    ``λ = -ln(1 + β·T)/T`` and a half-life ``ln 2 / λ``.

    With a spatial ``model`` the cross-section is first aligned to the entity geometry
    ``gdf`` (and the weights ``w``) so rows, polygons and weights always match, and the
    regression is estimated with :mod:`spreg`: ``"sar"`` (ML spatial lag), ``"sem"``
    (ML spatial error), ``"slx"`` (spatially lagged regressors) or ``"sdm"`` (spatial
    Durbin). The initial-level term is decomposed into **direct**, **indirect**
    (spillover) and **total** impacts with Monte-Carlo standard errors from ``n_draws``
    draws (the ``impacts`` table covers every regressor); speed and half-life derive
    from the **total** impact (a descriptive summary, not a structural adjustment
    speed). The SDM uses the average diagonal of its exact impact matrix for direct
    effects, its average row sum for total effects, and the difference for indirect
    effects. Inference uses the fitted joint covariance (including rho); unstable
    draws are excluded and poor draw retention suppresses inference. An OLS baseline
    with the specified controls on the same sample is always reported alongside.
    To compare absolute and conditional convergence without changing the sample or
    network, restrict both fits to the same complete-case unit IDs over the same
    endpoints.

    Parameters
    ----------
    df
        Long panel data frame.
    var
        Numeric, strictly positive variable in **levels** (the log is taken
        internally; growth is the annualized log-difference).
    controls
        Optional control name(s), entering at their initial-period values
        (conditional convergence).
    entity, time
        Panel identifiers. Default to those declared via :func:`geometrics.set_panel`.
    start, end
        Growth window endpoints; default to the earliest and latest period.
    model
        Explicit estimator: ``"ols"``, ``"sar"``, ``"sem"``, ``"slx"`` or ``"sdm"``.
        If omitted, uses OLS unless ``spatial=True``.
    spatial
        Select the spatial Durbin model when ``True`` and no explicit model is
        supplied. An explicit spatial ``model`` also works without this flag;
        ``spatial=True, model="ols"`` is an error.
    gdf
        Entity geometry (required for the spatial models; optional for OLS, where it
        only adds the growth map and restricts the sample to matched units).
    w
        ``libpysal`` weights aligned to the ``gdf`` ids. ``None`` builds the default
        weights (queen contiguity for polygons, 6-nearest-neighbor otherwise) with a
        :class:`~geometrics.GeometricsWarning`. Custom weights should be
        row-standardized and identified by the same keys as the geometry.
    fixed_effects
        Optional categorical column name(s) (e.g. a state id) entered as dummy
        variables (first level dropped), valued at the initial period.
    vcov
        Standard errors of the OLS baseline: ``"hetero"`` (HC1, default) or
        ``"iid"``. The spatial models use their spreg (ML) covariance.
    n_draws
        Monte-Carlo draws for the SAR/SDM impact standard errors.
    seed
        Seed for the Monte-Carlo draws (reproducible).
    min_obs
        Minimum number of cross-section units required.
    label
        Optional unit(s) to name on the scatter (``fig`` and ``fig_conditional``),
        given as entity ids or entity names (the ``entity_name`` column declared with
        :func:`geometrics.set_panel` or a data dictionary); a name labels every unit
        that carries it. Use it to point at outliers, e.g. the districts the source
        paper's Fig. 2 annotates.
        Units that are not in the estimation sample are reported with a
        :class:`~geometrics.GeometricsWarning`.
    alpha
        Significance level of the shaded confidence band around the fitted line on
        ``fig`` and ``fig_conditional``, which spans ``1 - alpha`` (default 0.05, a
        95% band; ``0.10`` draws a 90% band), and of the reading's sentence on which
        effects are significant.
    tiles
        MapLibre base-map style for ``fig_map``: ``"auto"`` (default) uses the active
        theme's base map (``"carto-positron"`` light, ``"carto-darkmatter"`` dark), any
        other name picks that style, and ``None`` draws the vector backend
        (deterministic PNG export).
    theme
        ``"light"`` or ``"dark"``: the theme of this call's figures and tables.
        ``None`` (default) uses the package-wide theme (:func:`geometrics.set_theme`).
    title
        Title for the growth-vs-initial scatter.

    Returns
    -------
    BetaConvergenceResult
        The growth cross-section ``df``; the scatter ``fig``, the Frisch-Waugh-Lovell
        partial scatter ``fig_conditional`` (``None`` without controls/fixed effects)
        and the growth choropleth ``fig_map`` (``None`` without ``gdf``); the estimate
        table ``gt`` / ``summary`` (OLS column always, an impact column for spatial
        models); the fitted ``models``; the ``beta_direct`` / ``beta_indirect`` /
        ``beta_total`` triple with standard errors; ``rho`` / ``lam``; ``speed`` and
        ``half_life``; and the per-regressor ``impacts`` table for spatial models.
        The impact table includes two-sided normal-approximation ``p_direct``,
        ``p_indirect``, and ``p_total``, along with the corresponding
        ``significant_*`` flags at 5%. Results without a usable standard error
        have missing p-values and flags.

    Raises
    ------
    KeyError
        If ``var``, a control or a fixed-effect column is missing from ``df``.
    TypeError
        If ``var`` or a control is not numeric, or ``label`` is not a string or a
        sequence of strings.
    ValueError
        For an unknown ``model`` / ``vcov``, a spatial model without ``gdf``, an
        empty or inverted window, non-positive values of ``var``, too few units, or a
        zero-variance initial level.
    """
    df = ensure_dataframe(df)
    controls = _as_list(controls)
    fe_cols = _as_list(fixed_effects)
    entity, time = resolve_panel(
        df, entity, time, require_entity=True, require_time=True
    )
    assert entity is not None and time is not None  # guaranteed by require_* above
    func = "analyze_beta_convergence"

    missing = [c for c in [var, *controls, *fe_cols] if c not in df.columns]
    if missing:
        raise KeyError(f"{func}: column(s) not found in df: {missing}")
    if not pdt.is_numeric_dtype(df[var]):
        raise TypeError(f"{func}: {var!r} needs to be numeric")
    for c in controls:
        if not pdt.is_numeric_dtype(df[c]):
            raise TypeError(f"{func}: control {c!r} needs to be numeric")
    labels = _as_labels(label)
    if model is None:
        model = "sdm" if spatial else "ols"
    elif spatial and model == "ols":
        raise ValueError(f"{func}: spatial=True conflicts with model='ols'")
    if model not in _BETA_MODELS:
        raise ValueError(
            f"{func}: unknown model {model!r}; choose from {list(_BETA_MODELS)}"
        )
    if vcov not in ("hetero", "iid"):
        raise ValueError(f"{func}: vcov must be 'hetero' or 'iid', got {vcov!r}")
    alpha = check_alpha(alpha, func)
    spatial = model != "ols"
    if spatial and gdf is None:
        raise ValueError(
            f"{func}: model={model!r} needs entity geometry — pass gdf=... "
            "(and optionally w=make_weights(gdf, ...))"
        )
    if _FOCAL in {*controls, *fe_cols}:
        raise ValueError(
            f"{func}: the name {_FOCAL!r} is reserved for the initial log level"
        )

    var_label = resolve_label(df, var)
    ent_disp = entity_display_map(df, entity, resolve_entity_name(df))
    notes: list[str] = []

    n_dup = int(df.duplicated([entity, time]).sum())
    if n_dup:
        msg = (
            f"{func}: found {n_dup} duplicate ({entity!r}, {time!r}) row(s); the "
            "first non-missing value of each is used"
        )
        warnings.warn(msg, GeometricsWarning, stacklevel=find_stack_level())
        notes.append(msg)

    cs, horizon, t0, t1 = _cross_section(
        df, var, [*controls, *fe_cols], entity, time, start, end, True, func
    )
    need = ["initial", "growth", *controls, *fe_cols]
    n_before = len(cs)
    data = cs.replace([np.inf, -np.inf], np.nan).dropna(subset=need)
    if len(data) < n_before:
        msg = (
            f"{func}: dropped {n_before - len(data)} of {n_before} unit(s) with "
            f"missing or nonfinite values in {need}"
        )
        warnings.warn(msg, GeometricsWarning, stacklevel=find_stack_level())
        notes.append(msg)

    # --- geometry / weights alignment (spatial models, or OLS with a map) ----------
    w_used: W | None = None
    w_spec: str | None = None
    gdf_entity: str | None = None
    aligned: pd.DataFrame
    if gdf is not None:
        gdf = ensure_geodataframe(gdf, func=func)
        gdf_entity = resolve_gdf_entity(gdf)
        if spatial and w is None:
            w = _default_weights_for(gdf, func)
            notes.append(
                f"{func}: no spatial weights supplied — defaulted to "
                f"{w.geometrics_meta['spec']}"
            )
        if not spatial and w is not None:
            msg = f"{func}: w is ignored for model='ols'"
            warnings.warn(msg, GeometricsWarning, stacklevel=find_stack_level())
            notes.append(msg)
            w = None
        aligned, w_used, info = _align_cross_section(
            data,
            gdf,
            cols=["initial", "final", "growth", *controls, *fe_cols],
            entity=entity,
            w=w,
            min_obs=max(3, min_obs),
            func=func,
        )
        notes.extend(info["notes"])
        est = pd.DataFrame(aligned.drop(columns=aligned.geometry.name))
        ent_col = gdf_entity
    else:
        aligned = data
        est = data
        ent_col = entity
    if w_used is not None:
        meta = dict(getattr(w_used, "geometrics_meta", {}) or {})
        w_spec = meta.get("spec") or _describe_w_fallback(w_used)

    if len(est) < max(3, min_obs):
        raise ValueError(
            f"{func}: only {len(est)} unit(s) with data at both endpoints; need at "
            f"least {max(3, min_obs)}. Try a different start/end or lower min_obs."
        )
    log_initial = np.log(est["initial"].to_numpy(dtype=float))
    if np.ptp(log_initial) <= 1e-10 * (1.0 + float(np.abs(log_initial).max())):
        raise ValueError(
            f"{func}: initial {var!r} has (near) zero variance across units; a "
            "convergence slope is not identified"
        )

    # --- design -------------------------------------------------------------------
    x_df = pd.DataFrame({_FOCAL: log_initial}, index=est.index)
    for c in controls:
        x_df[c] = est[c].to_numpy(dtype=float)
    dummy_names: list[str] = []
    for c in fe_cols:
        dummies = pd.get_dummies(est[c].astype(str), prefix=c, drop_first=True).astype(
            float
        )
        for name in dummies.columns:
            x_df[str(name)] = dummies[name].to_numpy()
            dummy_names.append(str(name))
    names = [_FOCAL, *controls, *dummy_names]
    y = est["growth"].to_numpy(dtype=float)

    # --- estimation: OLS baseline always; the spatial model when requested ---------
    ols_res, beta_o, se_o, r2_o, aic_o, n_o = _fit_baseline_ols(y, x_df, vcov)
    speed_o = _speed_of_convergence(beta_o, horizon)
    hl_o = _half_life(speed_o)
    models: list[Any] = [ols_res]

    impacts: pd.DataFrame | None = None
    if spatial:
        assert w_used is not None  # guaranteed by the alignment path above
        fitted, impacts, _mask = _fit_spatial(
            model,
            y.reshape(-1, 1),
            x_df.to_numpy(dtype=float),
            names,
            w_used,
            n_draws,
            seed,
        )
        models.append(fitted)
        for effect in ("direct", "indirect", "total"):
            p_values = [
                math.erfc(abs(est / se) / math.sqrt(2))
                if math.isfinite(est) and math.isfinite(se) and se > 0
                else float("nan")
                for est, se in zip(
                    impacts[effect], impacts[f"se_{effect}"], strict=True
                )
            ]
            impacts[f"p_{effect}"] = p_values
            impacts[f"significant_{effect}"] = pd.array(
                [p < 0.05 if math.isfinite(p) else pd.NA for p in p_values],
                dtype="boolean",
            )
        focal = impacts.loc[impacts["term"] == _FOCAL].iloc[0]
        beta_direct = float(focal["direct"])
        beta_indirect = float(focal["indirect"])
        beta_total = float(focal["total"])
        se_direct = float(focal["se_direct"])
        se_indirect = float(focal["se_indirect"])
        se_total = float(focal["se_total"])
        rho = float(getattr(fitted, "rho", float("nan")))
        lam = float(getattr(fitted, "lam", float("nan")))
        r2 = float(getattr(fitted, "pr2", getattr(fitted, "r2", float("nan"))))
        aic = float(getattr(fitted, "aic", float("nan")))
        n_obs = int(fitted.n)
    else:
        beta_direct = beta_total = beta_o
        beta_indirect = float("nan")
        se_direct = se_total = se_o
        se_indirect = float("nan")
        rho = lam = float("nan")
        r2, aic, n_obs = r2_o, aic_o, n_o

    speed = _speed_of_convergence(beta_total, horizon)
    hl = _half_life(speed)
    if not math.isfinite(speed):
        notes.append(
            f"{func}: the speed of convergence is undefined (1 + β·T ≤ 0 for "
            f"β = {beta_total:.4g}, T = {horizon:g})"
        )
    elif not math.isfinite(hl):
        notes.append(
            f"{func}: the half-life is undefined (speed λ = {speed:.4g} ≤ 0 — no "
            "convergence)"
        )

    # --- table ----------------------------------------------------------------------
    columns: dict[str, list[float]] = {
        "ols": [
            beta_o,
            se_o,
            float("nan"),
            float("nan"),
            beta_o,
            se_o,
            float("nan"),
            float("nan"),
            r2_o,
            aic_o,
            float(n_o),
            speed_o,
            hl_o,
        ]
    }
    if spatial:
        columns[model] = [
            beta_direct,
            se_direct,
            beta_indirect,
            se_indirect,
            beta_total,
            se_total,
            rho,
            lam,
            r2,
            aic,
            float(n_obs),
            speed,
            hl,
        ]
    summary, gt = _beta_summary_and_gt(columns, var_label, horizon, w_spec)

    # --- figures ----------------------------------------------------------------------
    ents = (
        est[ent_col].map(lambda u: ent_disp.get(str(u), str(u))).to_numpy(dtype=object)
    )
    label_texts, label_notes = _label_texts(
        est[ent_col].to_numpy(dtype=object), _entity_names(df, entity), labels, func
    )
    notes.extend(label_notes)
    subtitle = model.upper() if w_spec is None else f"{model.upper()} — W: {w_spec}"
    fig = _scatter_fig(
        log_initial,
        y,
        ents,
        f"Initial log {var_label}",
        # Concise (rotated) y title — the variable is already named in the plot title and
        # on the x-axis, and a long rotated title overflows the plot height.
        "Annualized growth",
        _stat_lines(beta_total, se_total, r2, n_obs, speed, hl),
        title if title is not None else f"β-convergence: {var_label}",
        subtitle,
        label_texts,
        alpha=alpha,
    )

    fig_conditional: go.Figure | None = None
    partial_cols = [*controls, *dummy_names]
    if partial_cols:
        x_res = _residualize(log_initial, x_df[partial_cols])
        y_res = _residualize(y, x_df[partial_cols])
        fig_conditional = _scatter_fig(
            x_res,
            y_res,
            ents,
            f"Residualized initial log {var_label}",
            "Residualized growth",
            _stat_lines(beta_o, se_o, r2_o, n_o, speed_o, hl_o),
            f"Conditional β-convergence (FWL): {var_label}",
            "controls and fixed effects partialled out (OLS baseline)",
            label_texts,
            alpha=alpha,
        )

    fig_map: go.Figure | None = None
    if gdf is not None:
        assert gdf_entity is not None  # resolved alongside gdf above
        fig_map, _bins = classified_map(
            aligned,  # type: ignore[arg-type]  # GeoDataFrame on this path
            est["growth"].to_numpy(dtype=float),
            entity=gdf_entity,
            scheme="fisherjenks",
            k=5,
            title=f"Growth of {var_label}, {t0:g}-{t1:g}",
            legend_title="growth",
            hover_names=ent_disp,
            tiles=tiles,
        )

    out_df = pd.DataFrame(
        {
            entity: est[ent_col].to_numpy(),
            **{
                c: est[c].to_numpy()
                for c in ["initial", "final", "growth", *controls, *fe_cols]
            },
        }
    )

    return BetaConvergenceResult(
        df=out_df,
        fig=fig,
        fig_conditional=fig_conditional,
        fig_map=fig_map,
        gt=gt,
        summary=summary,
        models=models,
        model=model,
        var=var,
        controls=tuple(controls),
        horizon=float(horizon),
        beta_direct=beta_direct,
        beta_indirect=beta_indirect,
        beta_total=beta_total,
        se_direct=se_direct,
        se_indirect=se_indirect,
        se_total=se_total,
        rho=rho,
        lam=lam,
        r2=r2,
        aic=aic,
        n_obs=n_obs,
        speed=speed,
        half_life=hl,
        impacts=impacts,
        n_draws=n_draws if model in ("sar", "sdm") else 0,
        w_spec=w_spec,
        notes=tuple(notes),
        fixed_effects=tuple(fe_cols),
        start=float(t0),
        end=float(t1),
        var_label=var_label,
        alpha=alpha,
    )


# ------------------------------------------------------------------------------------
# Comparing β-convergence fits
# ------------------------------------------------------------------------------------

#: Effects compared by :func:`compare_beta_convergence`, in table order.
_COMPARE_EFFECTS = (("direct", "Direct"), ("indirect", "Indirect"), ("total", "Total"))


def _comparison_items(
    results: object, func: str
) -> list[tuple[str, BetaConvergenceResult]]:
    """Normalize ``results`` to ``[(spec_label, result), ...]`` (validated)."""
    if isinstance(results, BetaConvergenceResult):
        items: list[tuple[str, object]] = [("(1)", results)]
    elif isinstance(results, Mapping):
        items = [(str(k), v) for k, v in results.items()]
    elif isinstance(results, Sequence) and not isinstance(results, str):
        items = [(f"({i})", v) for i, v in enumerate(results, start=1)]
    else:
        raise TypeError(
            f"{func}: results must be a mapping or a sequence of "
            f"BetaConvergenceResult, got {type(results).__name__}"
        )
    for spec, res in items:
        if not isinstance(res, BetaConvergenceResult):
            raise TypeError(
                f"{func}: results[{spec!r}] is a {type(res).__name__}, not a "
                "BetaConvergenceResult (the output of analyze_beta_convergence)"
            )
    if not items:
        raise ValueError(f"{func}: results needs at least one fit to compare")
    # (re-filtered only so the type checker sees the narrowed element type)
    return [
        (spec, res) for spec, res in items if isinstance(res, BetaConvergenceResult)
    ]


def _comparison_row(
    column: str, spec: str, res: BetaConvergenceResult, *, ols_baseline: bool
) -> dict[str, Any]:
    """One column of the comparison: the fit's effects and scalars (or its OLS baseline)."""
    nan = float("nan")
    meta = {
        "var": res.var,
        "horizon": float(res.horizon),
        "start": float(res.start),
        "end": float(res.end),
        "controls": ", ".join(res.controls),
        "fixed_effects": ", ".join(res.fixed_effects),
    }
    if ols_baseline:
        ols = res.summary.set_index("metric")["ols"]
        return {
            "column": column,
            "spec": spec,
            "model": "ols",
            "direct": float(ols["direct"]),
            "se_direct": float(ols["se_direct"]),
            "indirect": nan,
            "se_indirect": nan,
            "total": float(ols["total"]),
            "se_total": float(ols["se_total"]),
            "rho": nan,
            "lam": nan,
            "r2": float(ols["r2"]),
            "aic": float(ols["aic"]),
            "n_obs": int(ols["n_obs"]),
            "speed": float(ols["speed"]),
            "half_life": float(ols["half_life"]),
            "w_spec": None,
            **meta,
        }
    return {
        "column": column,
        "spec": spec,
        "model": res.model,
        "direct": float(res.beta_direct),
        "se_direct": float(res.se_direct),
        "indirect": float(res.beta_indirect),
        "se_indirect": float(res.se_indirect),
        "total": float(res.beta_total),
        "se_total": float(res.se_total),
        "rho": float(res.rho),
        "lam": float(res.lam),
        "r2": float(res.r2),
        "aic": float(res.aic),
        "n_obs": int(res.n_obs),
        "speed": float(res.speed),
        "half_life": float(res.half_life),
        "w_spec": res.w_spec,
        **meta,
    }


def _z_p(est: float, se: float) -> float:
    """Two-sided normal p-value of ``est / se`` (``nan`` without a usable SE)."""
    if not (math.isfinite(est) and math.isfinite(se)) or se <= 0.0:
        return float("nan")
    return math.erfc(abs(est / se) / math.sqrt(2.0))


def _comparison_gt(
    summary: pd.DataFrame,
    *,
    include_ols: bool,
    digits: int,
    title: str,
    subtitle: str,
) -> Any:
    """Render the paper-style comparison table (estimate rows with SEs underneath)."""
    from great_tables import GT

    def est(value: float, se: float) -> str:
        if not math.isfinite(value):
            return "—"
        return f"{value:.{digits}f}{stars(value, se)}"

    def se_cell(se: float) -> str:
        return f"({se:.{digits}f})" if math.isfinite(se) else ""

    def pct(value: float) -> str:
        return f"{value * 100:.1f}%" if math.isfinite(value) else "—"

    def num(value: float, fmt: str) -> str:
        return format(value, fmt) if math.isfinite(value) else "—"

    ids = [f"c{i}" for i in range(len(summary))]
    stub: list[str] = []
    cells: dict[str, list[str]] = {cid: [] for cid in ids}

    def add(label: str, values: list[str]) -> None:
        stub.append(label)
        for cid, value in zip(ids, values, strict=True):
            cells[cid].append(value)

    rows = summary.to_dict("records")
    blank = ""
    for key, label in _COMPARE_EFFECTS:
        add(label, [est(r[key], r[f"se_{key}"]) for r in rows])
        blank += " "  # distinct stub entries for the SE rows (rendered blank)
        add(blank, [se_cell(r[f"se_{key}"]) for r in rows])
    add("Speed (per period)", [pct(r["speed"]) for r in rows])
    add("Half-life (periods)", [num(r["half_life"], ".0f") for r in rows])
    if any(math.isfinite(r["rho"]) for r in rows):
        add("ρ (spatial lag)", [num(r["rho"], ".3f") for r in rows])
    add("Controls", ["Yes" if r["controls"] else "No" for r in rows])
    add("Fixed effects", ["Yes" if r["fixed_effects"] else "No" for r in rows])
    add("AIC", [num(r["aic"], ".0f") for r in rows])
    add("N", [f"{int(r['n_obs']):,}" for r in rows])

    frame = pd.DataFrame({"row": stub, **cells})
    gt = style_gt(GT(frame, rowname_col="row"))
    labels: dict[str, Any] = {  # great_tables types the values as str | BaseText
        cid: str(r["model"]).upper() if include_ols else str(r["column"])
        for cid, r in zip(ids, rows, strict=True)
    }
    gt = gt.cols_label(cases=labels)
    if include_ols:
        for spec in dict.fromkeys(r["spec"] for r in rows):
            members = [
                cid for cid, r in zip(ids, rows, strict=True) if r["spec"] == spec
            ]
            gt = gt.tab_spanner(label=str(spec), columns=members)
    specs = sorted({str(r["w_spec"]) for r in rows if r["w_spec"]})
    w_note = f" W: {specs[0]}." if len(specs) == 1 else ""
    return gt.tab_header(title=title, subtitle=subtitle).tab_source_note(
        "Direct / Indirect / Total: LeSage-Pace impacts of the initial log level "
        "(for OLS the slope itself), standard errors in parentheses (the OLS "
        "baseline's own; Monte-Carlo for SAR/SDM). Speed λ = -ln(1 + β·T)/T from "
        "the total; half-life = ln 2 / λ. *** p<0.01, ** p<0.05, * p<0.10 "
        f"(z-based).{w_note}"
    )


def _comparison_fig(
    summary: pd.DataFrame, *, title: str, subtitle: str, alpha: float
) -> go.Figure:
    """Three-facet dot-whisker chart of the effects (``1 - alpha`` CIs) per column."""
    z = critical_z(alpha)
    level = ci_label(alpha)
    fig = make_subplots(
        rows=1,
        cols=3,
        shared_yaxes=True,
        subplot_titles=[label for _, label in _COMPARE_EFFECTS],
        horizontal_spacing=0.05,
    )
    models = list(dict.fromkeys(summary["model"]))
    colors = {m: color_for(i) for i, m in enumerate(models)}
    shown: set[str] = set()  # one legend entry per model, at its first trace
    for col_idx, (key, label) in enumerate(_COMPARE_EFFECTS, start=1):
        for m in models:
            sub = summary[summary["model"] == m]
            est = sub[key].to_numpy(dtype=float)
            se = sub[f"se_{key}"].to_numpy(dtype=float)
            ok = np.isfinite(est)
            if not ok.any():
                continue
            half = np.where(np.isfinite(se), z * se, 0.0)
            fig.add_trace(
                go.Scatter(
                    x=est[ok],
                    y=sub["column"].to_numpy(dtype=object)[ok],
                    mode="markers",
                    marker={
                        "color": colors[m],
                        "size": 10,
                        "symbol": "circle" if m == "ols" else "diamond",
                    },
                    error_x={
                        "type": "data",
                        "array": half[ok],
                        "color": colors[m],
                        "thickness": 1.5,
                        "width": 4,
                    },
                    customdata=np.column_stack(
                        [est[ok] - half[ok], est[ok] + half[ok]]
                    ),
                    hovertemplate=(
                        "%{y}<br>"
                        + label
                        + f": %{{x:.4f}}<br>{level} CI: [%{{customdata[0]:.4f}}, "
                        "%{customdata[1]:.4f}]<extra></extra>"
                    ),
                    name=m.upper(),
                    legendgroup=m,
                    showlegend=m not in shown,
                ),
                row=1,
                col=col_idx,
            )
            shown.add(m)
        fig.add_vline(
            x=0.0,
            line_dash="dot",
            line_color=active().refline,
            line_width=1,
            row=1,
            col=col_idx,
        )
    fig.update_yaxes(
        categoryorder="array",
        categoryarray=list(reversed(list(summary["column"]))),
        row=1,
        col=1,
    )
    apply_default_layout(
        fig,
        title=title,
        subtitle=subtitle,
        height=max(380, 150 + 30 * len(summary)),
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.14,
            "xanchor": "center",
            "x": 0.5,
        },
        margin_t=124,
        margin_b=90,
    )
    return fig


@themed
def compare_beta_convergence(
    results: Mapping[str, BetaConvergenceResult]
    | Sequence[BetaConvergenceResult]
    | BetaConvergenceResult,
    *,
    include_ols: bool = True,
    digits: int = 3,
    alpha: float = 0.05,
    theme: str | None = None,
    title: str | None = None,
) -> BetaComparisonResult:
    """Stack several β-convergence fits into one paper-style comparison table.

    Each fit from :func:`analyze_beta_convergence` becomes a column (or, with
    ``include_ols=True``, an OLS | spatial pair built from the fit's own OLS baseline,
    which is the layout of the source paper's convergence table): the direct, indirect
    and total effects of the initial log level with their standard errors and
    significance stars, the implied speed of convergence and half-life, whether
    controls and fixed effects entered, the AIC and N. Run each specification (with or
    without controls, fixed effects, a spatial model or a different weights matrix)
    and compare them side by side; the figure draws every effect with its ``1 - alpha``
    confidence interval (95% by default; ``alpha=0.10`` draws 90% intervals, the
    10% level of the table's single star).

    Parameters
    ----------
    results
        The fits to compare: a mapping of specification label to
        :class:`~geometrics.BetaConvergenceResult` (labels become column headers), a
        sequence of results (labelled ``(1)``, ``(2)``, ...), or a single result.
    include_ols
        With ``True`` (default) every spatial fit contributes two columns, its OLS
        baseline and the spatial model, grouped under the specification label (OLS
        fits contribute one). With ``False`` each fit is one column of its own model.
    digits
        Decimal places of the effects and standard errors in ``gt`` (0 to 6).
    alpha
        Significance level of the figure's confidence intervals, which span
        ``1 - alpha`` (default 0.05, a 95% interval), and of the reading's sentence on
        which spillovers are significant. The table's stars stay at the conventional
        1/5/10% levels.
    theme
        ``"light"`` or ``"dark"``: the theme of this call's figure and table.
        ``None`` (default) uses the package-wide theme (:func:`geometrics.set_theme`).
    title
        Title of the table and the figure.

    Returns
    -------
    BetaComparisonResult
        ``df``, the tidy effects (one row per column and effect: ``column``, ``spec``,
        ``model``, ``effect``, ``estimate``, ``se``, ``pvalue``); ``summary``, one row
        per column with every effect and scalar (``rho``, ``r2``, ``aic``, ``n_obs``,
        ``speed``, ``half_life``, ``controls``, ``fixed_effects``, ``w_spec``, the
        window); the paper-style ``gt``; the dot-whisker ``fig``; and ``columns``.

    Raises
    ------
    TypeError
        If ``results`` is not a mapping or sequence of
        :class:`~geometrics.BetaConvergenceResult`.
    ValueError
        If ``results`` is empty, ``digits`` is outside 0-6 or ``alpha`` is not
        strictly between 0 and 1.
    """
    func = "compare_beta_convergence"
    items = _comparison_items(results, func)
    if isinstance(digits, bool) or not isinstance(digits, int) or not 0 <= digits <= 6:
        raise ValueError(
            f"{func}: digits must be an integer from 0 to 6, got {digits!r}"
        )
    alpha = check_alpha(alpha, func)

    notes: list[str] = []
    for attr, what in (("var", "variables"), ("horizon", "growth horizons")):
        values = {getattr(res, attr) for _, res in items}
        if len(values) > 1:
            msg = (
                f"{func}: the fits have different {what} ({sorted(map(str, values))}); "
                "their effects and speeds are not directly comparable"
            )
            warnings.warn(msg, GeometricsWarning, stacklevel=find_stack_level())
            notes.append(msg)

    rows: list[dict[str, Any]] = []
    for spec, res in items:
        if include_ols and res.model != "ols":
            rows.append(_comparison_row(f"{spec} · OLS", spec, res, ols_baseline=True))
            rows.append(
                _comparison_row(
                    f"{spec} · {res.model.upper()}", spec, res, ols_baseline=False
                )
            )
        elif include_ols:
            rows.append(_comparison_row(f"{spec} · OLS", spec, res, ols_baseline=False))
        else:
            rows.append(_comparison_row(spec, spec, res, ols_baseline=False))
    summary = pd.DataFrame(rows)

    tidy = pd.DataFrame(
        [
            {
                "column": r["column"],
                "spec": r["spec"],
                "model": r["model"],
                "effect": key,
                "estimate": r[key],
                "se": r[f"se_{key}"],
                "pvalue": _z_p(r[key], r[f"se_{key}"]),
            }
            for r in rows
            for key, _label in _COMPARE_EFFECTS
        ]
    )

    first = items[0][1]
    heading = title if title is not None else "β-convergence by specification"
    window = (
        f"{first.start:g}-{first.end:g}"
        if math.isfinite(first.start) and math.isfinite(first.end)
        else f"{first.horizon:g} periods"
    )
    subtitle = (
        f"annualized growth of {first.var_label or first.var} on its initial log "
        f"level, {window}"
    )
    gt = _comparison_gt(
        summary,
        include_ols=include_ols,
        digits=digits,
        title=heading,
        subtitle=subtitle,
    )
    fig = _comparison_fig(
        summary,
        title=heading,
        subtitle=f"{subtitle} | {ci_label(alpha)} CIs",
        alpha=alpha,
    )
    return BetaComparisonResult(
        df=tidy,
        summary=summary,
        gt=gt,
        fig=fig,
        columns=tuple(summary["column"]),
        include_ols=include_ols,
        notes=tuple(notes),
        alpha=alpha,
    )


def _default_weights_for(gdf: gpd.GeoDataFrame, func: str) -> W:
    """Build the library-default weights for ``gdf`` (thin wrapper for import order)."""
    from geometrics.weights import _default_weights

    return _default_weights(gdf, func=func)


def _describe_w_fallback(w: W) -> str:
    """Describe a user-supplied W without ``geometrics_meta`` (thin wrapper)."""
    from geometrics.weights import _describe_w

    return _describe_w(w)


# ------------------------------------------------------------------------------------
# σ-convergence
# ------------------------------------------------------------------------------------

_SIGMA_MEASURES = ("std", "gini", "cv")
_SIGMA_LABELS = {
    "std": "Standard deviation",
    "gini": "Gini index",
    "cv": "Coefficient of variation",
}


def _gini(x: np.ndarray) -> float:
    """Return the Gini coefficient of ``x`` (relative mean absolute difference / 2).

    Uses the sorted-order identity ``G = 2*sum(i*x_(i)) / (n*sum x) - (n + 1)/n`` on
    the values sorted ascending. Returns ``nan`` for fewer than two finite values, a
    non-positive sum, or any negative value (the index is only defined on non-negative
    data).
    """
    v = np.asarray(x, dtype=float)
    v = v[np.isfinite(v)]
    n = v.size
    if n < 2 or bool(np.any(v < 0.0)):
        return float("nan")
    total = float(v.sum())
    if total <= 0.0:
        return float("nan")
    v = np.sort(v)
    idx = np.arange(1, n + 1, dtype=float)
    return float(2.0 * float(np.sum(idx * v)) / (n * total) - (n + 1.0) / n)


def _balance_offenders(
    work: pd.DataFrame, entity: str, time: str
) -> tuple[int, int, int, int]:
    """Return ``(n_units, n_periods, units_missing, periods_missing)`` describing balance.

    A panel is **balanced** when every unit is observed in every period — i.e. both
    ``units_missing`` and ``periods_missing`` are zero.
    """
    n_periods = int(work[time].nunique())
    n_units = int(work[entity].nunique())
    per_unit = work.groupby(entity, observed=True)[time].nunique()
    per_period = work.groupby(time, observed=True)[entity].nunique()
    units_missing = int((per_unit < n_periods).sum())
    periods_missing = int((per_period < n_units).sum())
    return n_units, n_periods, units_missing, periods_missing


def _period_table(
    work: pd.DataFrame, log_col: str, level_col: str, time: str
) -> pd.DataFrame:
    """One row per period: ``time``, ``n_units``, ``mean``, ``std``, ``gini``, ``cv``.

    ``mean`` and ``std`` (``ddof=1``, the classic σ) are taken on the **log** values
    ``log_col``; the Gini index and the coefficient of variation on the **levels**
    ``level_col`` (both are scale-free inequality measures defined on positive data).
    """
    rows: list[dict[str, float]] = []
    for t in sorted(work[time].unique()):
        sub = work.loc[work[time] == t]
        logs = sub[log_col].to_numpy(dtype=float)
        levels = sub[level_col].to_numpy(dtype=float)
        level_mean = float(np.mean(levels))
        level_std = float(np.std(levels, ddof=1)) if levels.size > 1 else float("nan")
        rows.append(
            {
                time: float(t),
                "n_units": int(logs.size),
                "mean": float(np.mean(logs)),
                "std": float(np.std(logs, ddof=1)) if logs.size > 1 else float("nan"),
                "gini": _gini(levels),
                "cv": level_std / level_mean if level_mean > 0.0 else float("nan"),
            }
        )
    return pd.DataFrame(rows).sort_values(time).reset_index(drop=True)


def _dispersion_trend(
    tab: pd.DataFrame, measure: str, time: str, vcov: str
) -> tuple[Any | None, float, float, float, float, float, int]:
    """Fit ``log(<measure>) ~ time`` over periods with a positive, finite dispersion.

    Returns ``(model, intercept, slope, se, pvalue, r2, n_used)``. ``model`` is
    ``None`` and the scalars ``nan`` when fewer than three usable periods remain
    (``log`` needs a positive dispersion). The slope is the average proportional change
    in the dispersion per period; a **negative** slope is σ-convergence.
    """
    nan = float("nan")
    disp = tab[measure].to_numpy(dtype=float)
    tv = tab[time].to_numpy(dtype=float)
    ok = np.isfinite(disp) & (disp > 0.0)
    n_used = int(ok.sum())
    if n_used < 3:
        return None, nan, nan, nan, nan, nan, n_used
    design = pd.DataFrame({"const": 1.0, "t": tv[ok]})
    cov = "HC1" if vcov == "hetero" else "nonrobust"
    model = sm.OLS(np.log(disp[ok]), design).fit(cov_type=cov)
    return (
        model,
        float(model.params["const"]),
        float(model.params["t"]),
        float(model.bse["t"]),
        float(model.pvalues["t"]),
        float(model.rsquared),
        n_used,
    )


def _sigma_annotation(trends: dict[str, tuple], n_periods: int) -> list[str]:
    """Build the annotation-box lines reporting each measure's log-dispersion trend."""

    def line(measure: str, label: str) -> str:
        slope, pval = trends[measure][2], trends[measure][4]
        if not math.isfinite(slope):
            return f"{label}: not estimated"
        verdict = "converging" if slope < 0 else "diverging"
        ptxt = f", p = {pval:.2g}" if math.isfinite(pval) else ""
        return f"{label} trend = {slope:.3g}/period ({verdict}{ptxt})"

    return [line("std", "Std"), line("gini", "Gini"), f"periods = {n_periods}"]


def _sigma_fig(
    tab: pd.DataFrame,
    trends: dict[str, tuple],
    time: str,
    time_label: str,
    var_label: str,
    title: str | None,
) -> go.Figure:
    """Build the dual-axis figure: std (left axis) and Gini (right axis) over time."""
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    tv = tab[time].to_numpy(dtype=float)
    std_color, gini_color = color_for(0), color_for(1)

    fig.add_trace(
        go.Scatter(
            x=tv,
            y=tab["std"].to_numpy(dtype=float),
            mode="lines+markers",
            name="Std. dev.",
            line={"color": std_color, "width": 2},
            marker={"color": std_color, "size": 7},
            hovertemplate=f"{time_label} = %{{x}}<br>std = %{{y:.4g}}<extra></extra>",
        ),
        secondary_y=False,
    )
    gini_v = tab["gini"].to_numpy(dtype=float)
    has_gini = bool(np.any(np.isfinite(gini_v)))
    if has_gini:
        fig.add_trace(
            go.Scatter(
                x=tv,
                y=gini_v,
                mode="lines+markers",
                name="Gini index",
                line={"color": gini_color, "width": 2},
                marker={"color": gini_color, "size": 7},
                hovertemplate=(
                    f"{time_label} = %{{x}}<br>Gini = %{{y:.4g}}<extra></extra>"
                ),
            ),
            secondary_y=True,
        )

    # Dashed exp(log-trend) overlays so the fitted convergence path is visible.
    for measure, color, sec in (("std", std_color, False), ("gini", gini_color, True)):
        model = trends[measure][0]
        if model is None or (measure == "gini" and not has_gini):
            continue
        b0, b1 = float(trends[measure][1]), float(trends[measure][2])
        fig.add_trace(
            go.Scatter(
                x=tv,
                y=np.exp(b0 + b1 * tv),
                mode="lines",
                line={"color": color, "width": 1, "dash": "dash"},
                hoverinfo="skip",
                showlegend=False,
                name=f"{measure} trend",
            ),
            secondary_y=sec,
        )

    corner = annotation_corner(tv, tab["std"].to_numpy(dtype=float))
    fig.add_annotation(
        xref="paper",
        yref="paper",
        showarrow=False,
        align="left",
        bordercolor=active().annotation_border,
        borderwidth=1,
        bgcolor=active().annotation_bg,
        text="<br>".join(_sigma_annotation(trends, len(tab))),
        **corner,
    )
    apply_default_layout(
        fig,
        title=title,
        xaxis={"title": time_label},
        # Horizontal legend under the plot so it clears the right (secondary) axis title.
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.18,
            "xanchor": "center",
            "x": 0.5,
        },
        margin_b=104,
    )
    fig.update_yaxes(
        title_text=f"Std. dev. of log {var_label}", color=std_color, secondary_y=False
    )
    fig.update_yaxes(
        title_text=f"Gini of {var_label}", color=gini_color, secondary_y=True
    )
    return fig


def _sigma_summary_and_gt(
    trends: dict[str, tuple],
    var_label: str,
    n_periods: int,
    n_units: int,
) -> tuple[pd.DataFrame, Any]:
    """Build the numeric ``summary`` frame and its Great-Tables trend rendering."""
    from great_tables import GT

    def converging(slope: float) -> bool:
        return bool(slope < 0) if math.isfinite(slope) else False

    summary = pd.DataFrame(
        {
            "measure": list(_SIGMA_MEASURES),
            "slope": [trends[m][2] for m in _SIGMA_MEASURES],
            "se": [trends[m][3] for m in _SIGMA_MEASURES],
            "pvalue": [trends[m][4] for m in _SIGMA_MEASURES],
            "r2": [trends[m][5] for m in _SIGMA_MEASURES],
            "n_periods_used": [trends[m][6] for m in _SIGMA_MEASURES],
            "converging": [converging(trends[m][2]) for m in _SIGMA_MEASURES],
        }
    )

    def fmt(value: float, *, dp: bool = False) -> str:
        if not math.isfinite(value):
            return "—"
        return f"{value:.3f}" if dp else f"{value:.4g}"

    disp = pd.DataFrame(
        {
            "Measure": [_SIGMA_LABELS[m] for m in _SIGMA_MEASURES],
            "Trend (per period)": [fmt(trends[m][2]) for m in _SIGMA_MEASURES],
            "Std. error": [fmt(trends[m][3]) for m in _SIGMA_MEASURES],
            "p-value": [fmt(trends[m][4], dp=True) for m in _SIGMA_MEASURES],
            "σ-convergence": [
                "—"
                if not math.isfinite(trends[m][2])
                else ("yes" if trends[m][2] < 0 else "no")
                for m in _SIGMA_MEASURES
            ],
        }
    )
    gt = (
        style_gt(GT(disp, rowname_col="Measure"))
        .tab_header(
            title=f"σ-convergence: {var_label}",
            subtitle=(
                f"trend of the log dispersion of {var_label} over {n_periods} "
                f"periods, {n_units} units"
            ),
        )
        .tab_source_note(
            "A negative trend in log dispersion is σ-convergence (the cross-sectional "
            "distribution is narrowing). Trend = OLS slope of ln(dispersion) on time. "
            "The standard deviation is measured on the log of the variable; the Gini "
            "index and the coefficient of variation on its levels."
        )
    )
    return summary, gt


_SIGMA_METHODS = ("trend", "endpoints")

#: Short row labels of the endpoint dumbbell / table (SD on logs; Gini, CV on levels).
_ENDPOINT_LABELS = {
    "std": "SD of log",
    "gini": "Gini",
    "cv": "CV",
}


def _endpoint_values(tab: pd.DataFrame) -> dict[str, tuple[float, float, float]]:
    """Return ``{measure: (start, end, change)}`` from a two-row period table.

    ``change`` is the proportional change ``end / start - 1`` (``nan`` when the start
    value is not a positive finite number).
    """
    out: dict[str, tuple[float, float, float]] = {}
    for m in _SIGMA_MEASURES:
        first = float(tab[m].iloc[0])
        last = float(tab[m].iloc[-1])
        ok = math.isfinite(first) and math.isfinite(last) and first > 0.0
        out[m] = (first, last, last / first - 1.0 if ok else float("nan"))
    return out


def _fmt_period(t: float) -> str:
    """Format a period label (``1996`` rather than ``1996.0``)."""
    return f"{t:g}"


def _sigma_endpoints_fig(
    work: pd.DataFrame,
    log_col: str,
    time: str,
    t0: float,
    t1: float,
    values: dict[str, tuple[float, float, float]],
    var_label: str,
    title: str | None,
) -> go.Figure:
    """Two-panel endpoint figure: overlaid log distributions and a start/end dumbbell."""
    p0, p1 = _fmt_period(t0), _fmt_period(t1)
    fig = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.58, 0.42],
        horizontal_spacing=0.12,
        subplot_titles=[f"Distribution of log {var_label}", "Dispersion, start vs end"],
    )
    start_color, end_color = color_for(0), color_for(1)
    logs0 = work.loc[work[time] == t0, log_col].to_numpy(dtype=float)
    logs1 = work.loc[work[time] == t1, log_col].to_numpy(dtype=float)
    both = np.concatenate([logs0, logs1])
    edges = np.histogram_bin_edges(both, bins="auto")
    if edges.size > 41:  # keep the bars readable for large cross-sections
        edges = np.linspace(float(both.min()), float(both.max()), 41)
    size = float(edges[1] - edges[0]) if edges.size > 1 else 1.0
    for logs, color, period in ((logs0, start_color, p0), (logs1, end_color, p1)):
        fig.add_trace(
            go.Histogram(
                x=logs,
                xbins={"start": float(edges[0]), "end": float(edges[-1]), "size": size},
                histnorm="probability density",
                marker={"color": color, "line": {"color": active().edge, "width": 0.5}},
                opacity=0.55,
                name=period,
                legendgroup=period,
                hovertemplate=(
                    f"{period}<br>log {var_label} = %{{x}}<br>density = %{{y:.3g}}"
                    "<extra></extra>"
                ),
            ),
            row=1,
            col=1,
        )

    # Dumbbell: one row per measure, a segment from the start to the end value.
    measures = list(_SIGMA_MEASURES)
    labels = [_ENDPOINT_LABELS[m] for m in measures]
    for m, label in zip(measures, labels, strict=True):
        first, last, _change = values[m]
        if not (math.isfinite(first) and math.isfinite(last)):
            continue
        fig.add_trace(
            go.Scatter(
                x=[first, last],
                y=[label, label],
                mode="lines",
                line={"color": active().neutral, "width": 3},
                hoverinfo="skip",
                showlegend=False,
            ),
            row=1,
            col=2,
        )
    for idx, (color, period) in enumerate(((start_color, p0), (end_color, p1))):
        xs = [values[m][idx] for m in measures]
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=labels,
                mode="markers",
                marker={
                    "color": color,
                    "size": 12,
                    "line": {"color": active().edge, "width": 1},
                },
                name=period,
                legendgroup=period,
                showlegend=False,
                hovertemplate=f"{period}<br>%{{y}} = %{{x:.4g}}<extra></extra>",
            ),
            row=1,
            col=2,
        )
    for m, label in zip(measures, labels, strict=True):
        first, last, change = values[m]
        if not math.isfinite(change):
            continue
        fig.add_annotation(
            x=max(first, last),
            y=label,
            xref="x2",
            yref="y2",
            text=f"{change:+.1%}",
            showarrow=False,
            xanchor="left",
            xshift=10,
            font={"size": 12},
        )

    # Stat box in the emptiest corner of the distribution panel.
    counts0, _ = np.histogram(logs0, bins=edges, density=True)
    counts1, _ = np.histogram(logs1, bins=edges, density=True)
    centers = (edges[:-1] + edges[1:]) / 2.0
    corner = annotation_corner(
        np.concatenate([centers, centers]), np.concatenate([counts0, counts1])
    )
    if corner["yanchor"] == "top":
        corner["y"] = 0.95  # clear the panel title above the plotting area
    sd0, sd1, sd_change = values["std"]
    fig.add_annotation(
        xref="x domain",
        yref="y domain",
        showarrow=False,
        align="left",
        bordercolor=active().annotation_border,
        borderwidth=1,
        bgcolor=active().annotation_bg,
        text="<br>".join(
            [
                f"SD of log, {p0} = {sd0:.4g}",
                f"SD of log, {p1} = {sd1:.4g}",
                f"change = {sd_change:+.1%}" if math.isfinite(sd_change) else "",
                f"N = {logs0.size:,}",
            ]
        ),
        **corner,
    )
    xmax = max(
        (
            max(values[m][0], values[m][1])
            for m in measures
            if math.isfinite(values[m][0])
        ),
        default=1.0,
    )
    fig.update_xaxes(title_text=f"log {var_label}", row=1, col=1)
    fig.update_yaxes(title_text="Density", row=1, col=1)
    fig.update_xaxes(
        title_text="Value", range=[0.0, 1.28 * xmax], rangemode="tozero", row=1, col=2
    )
    fig.update_yaxes(
        categoryorder="array", categoryarray=list(reversed(labels)), row=1, col=2
    )
    apply_default_layout(
        fig,
        title=title,
        subtitle=(
            f"σ-convergence between {p0} and {p1}: SD on logs; Gini and CV on levels"
        ),
        barmode="overlay",
        height=480,
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.18,
            "xanchor": "center",
            "x": 0.5,
        },
        # The subtitle and the two panel titles both sit above the plots.
        margin_t=124,
        margin_b=104,
    )
    return fig


def _sigma_endpoints_summary_and_gt(
    values: dict[str, tuple[float, float, float]],
    var_label: str,
    t0: float,
    t1: float,
    n_units: int,
) -> tuple[pd.DataFrame, Any]:
    """Build the endpoint comparison ``summary`` frame and its Great-Tables rendering."""
    from great_tables import GT

    summary = pd.DataFrame(
        {
            "measure": list(_SIGMA_MEASURES),
            "start": [values[m][0] for m in _SIGMA_MEASURES],
            "end": [values[m][1] for m in _SIGMA_MEASURES],
            "change": [values[m][2] for m in _SIGMA_MEASURES],
            "converging": [
                bool(values[m][2] < 0) if math.isfinite(values[m][2]) else False
                for m in _SIGMA_MEASURES
            ],
        }
    )

    def fmt(value: float) -> str:
        return f"{value:.4f}" if math.isfinite(value) else "—"

    p0, p1 = _fmt_period(t0), _fmt_period(t1)
    disp = pd.DataFrame(
        {
            "Measure": [
                "Standard deviation of log",
                "Gini index",
                "Coefficient of variation",
            ],
            p0: [fmt(values[m][0]) for m in _SIGMA_MEASURES],
            p1: [fmt(values[m][1]) for m in _SIGMA_MEASURES],
            "Change": [
                f"{values[m][2]:+.1%}" if math.isfinite(values[m][2]) else "—"
                for m in _SIGMA_MEASURES
            ],
            "σ-convergence": [
                "—"
                if not math.isfinite(values[m][2])
                else ("yes" if values[m][2] < 0 else "no")
                for m in _SIGMA_MEASURES
            ],
        }
    )
    gt = (
        style_gt(GT(disp, rowname_col="Measure"))
        .tab_header(
            title=f"σ-convergence: {var_label}",
            subtitle=f"dispersion in {p0} and {p1}, {n_units} units",
        )
        .tab_source_note(
            "A fall in dispersion between the two periods is σ-convergence. The "
            "standard deviation is measured on the log of the variable (the classic σ); "
            "the Gini index and the coefficient of variation on its levels. "
            "Change = end / start - 1."
        )
    )
    return summary, gt


@themed
def analyze_sigma_convergence(
    df: pd.DataFrame,
    var: str,
    *,
    entity: str | None = None,
    time: str | None = None,
    start: float | None = None,
    end: float | None = None,
    method: str = "trend",
    min_periods: int = 3,
    vcov: str = "hetero",
    theme: str | None = None,
    title: str | None = None,
) -> SigmaConvergenceResult:
    r"""σ-convergence: track and test the cross-sectional dispersion of a panel variable.

    For each period the function measures how spread out ``var`` is across units: the
    standard deviation of its **log** (the classic σ), plus the Gini index and the
    coefficient of variation of its **levels**. A shrinking dispersion is
    σ-convergence: the cross-sectional distribution is narrowing (units are becoming
    more alike). This is the distributional complement to β-convergence
    (:func:`analyze_beta_convergence`).

    Two ways to ask the question:

    - ``method="trend"`` (default) regresses each measure's **log dispersion** on time
      over every period; a **negative** slope is σ-convergence. It needs at least
      three periods.
    - ``method="endpoints"`` compares the dispersion in the first and the last period
      of the window, the two-period σ comparison used when a variable is observed at
      two points in time (as per-capita luminosity is in the India case study); a
      **fall** between the two periods is σ-convergence. No trend is fitted.

    The variable is taken in **levels** and logged internally (so pass GDP per capita,
    not log GDP per capita). The panel must be **balanced** over the periods compared
    (every unit present in every period) so the dispersion is comparable.

    Parameters
    ----------
    df
        Long panel data frame.
    var
        Numeric, strictly positive variable in levels whose dispersion is tracked.
        Rows where it is missing are ignored (so a series observed in only some
        periods compares those periods).
    entity, time
        Panel identifiers. Default to those declared via :func:`geometrics.set_panel`.
    start, end
        Optional first and last period to include. Default to the full range; the
        retained window must still be balanced. With ``method="endpoints"`` the
        comparison uses the first and the last period with data inside the window.
    method
        ``"trend"`` (default): the OLS trend of each measure's log dispersion over all
        periods. ``"endpoints"``: the dispersion in the first and last period and its
        proportional change ``end / start - 1``.
    min_periods
        Minimum number of periods required to estimate a dispersion trend (at
        least 3). Ignored by ``method="endpoints"``.
    vcov
        Standard errors of the trend regressions: ``"hetero"`` (HC1, default) or
        ``"iid"``. Does not change the point estimates. Ignored by
        ``method="endpoints"``.
    theme
        ``"light"`` or ``"dark"``: the theme of this call's figures and tables.
        ``None`` (default) uses the package-wide theme (:func:`geometrics.set_theme`).
    title
        Title for the figure.

    Returns
    -------
    SigmaConvergenceResult
        The per-period dispersion table ``df`` (``time``, ``n_units``, and ``mean`` /
        ``std`` of the log values, ``gini`` / ``cv`` of the levels; two rows with
        ``method="endpoints"``). With ``method="trend"``: the dual-axis ``fig`` (std on
        the left axis, Gini on the right, with fitted trend overlays), the trend table
        ``gt`` / ``summary``, the fitted trend ``models`` and the trend scalars
        (``std_slope`` / ``std_se`` / ``std_pvalue`` / ``std_r2`` plus the ``gini_*``
        and ``cv_*`` counterparts). With ``method="endpoints"``: a two-panel ``fig``
        (overlaid log distributions; a start-vs-end dumbbell per measure), the
        comparison table ``gt`` / ``summary``, and the endpoint scalars
        (``std_start`` / ``std_end`` / ``std_change`` plus the ``gini_*`` and ``cv_*``
        counterparts). ``method``, ``start`` and ``end`` record the comparison;
        ``notes`` records any degraded measure.

    Raises
    ------
    KeyError
        If ``var`` is not a column of ``df``.
    TypeError
        If ``var`` is not numeric.
    ValueError
        For an unknown ``method`` or ``vcov``, if no usable rows remain, ``var`` has
        non-positive values (the log is undefined), the panel is unbalanced, or there
        are too few units/periods.

    Notes
    -----
    For a dispersion measure :math:`D_t` computed cross-sectionally at each period
    ``t``, the trend is the OLS slope ``b`` in :math:`\ln D_t = a + b t +
    \varepsilon_t`, so ``b`` is the average proportional change in dispersion per
    period and ``b < 0`` is σ-convergence. The endpoint comparison reports
    :math:`D_{t_1} / D_{t_0} - 1`. The standard deviation uses ``ddof = 1`` on the log
    values; the Gini index is the relative mean absolute difference over twice the
    mean, and the coefficient of variation the standard deviation over the mean, both
    on the levels. See Barro & Sala-i-Martin, *Economic Growth*, ch. 11.
    """
    df = ensure_dataframe(df)
    entity, time = resolve_panel(
        df, entity, time, require_entity=True, require_time=True
    )
    assert entity is not None and time is not None  # guaranteed by require_* above
    func = "analyze_sigma_convergence"

    if var not in df.columns:
        raise KeyError(f"{func}: column {var!r} not found in df")
    if not pdt.is_numeric_dtype(df[var]):
        raise TypeError(f"{func}: {var!r} needs to be numeric")
    if method not in _SIGMA_METHODS:
        raise ValueError(
            f"{func}: method must be one of {list(_SIGMA_METHODS)}, got {method!r}"
        )
    if vcov not in ("hetero", "iid"):
        raise ValueError(f"{func}: vcov must be 'hetero' or 'iid', got {vcov!r}")

    var_label = resolve_label(df, var)
    time_label = resolve_label(df, time)
    notes: list[str] = []

    work = df[[entity, time, var]].copy()
    work[time] = pd.to_numeric(work[time], errors="coerce")
    work = work.dropna(subset=[time, var])
    if work.empty:
        raise ValueError(
            f"{func}: no rows with both a numeric {time!r} and a non-missing {var!r}"
        )
    if start is not None:
        work = work[work[time] >= float(start)]
    if end is not None:
        work = work[work[time] <= float(end)]
    if work.empty:
        raise ValueError(f"{func}: no rows remain in the [start, end] window")

    before = len(work)
    work = work.groupby([time, entity], observed=True, as_index=False).first()
    if len(work) < before:
        msg = (
            f"{func}: found duplicate ({entity!r}, {time!r}) rows; kept the first of "
            f"each ({before - len(work)} dropped)"
        )
        warnings.warn(msg, GeometricsWarning, stacklevel=find_stack_level())
        notes.append(msg)

    if bool((work[var] <= 0.0).any()):
        raise ValueError(
            f"{func}: {var!r} has non-positive values — dispersion is measured on "
            "log values, so the variable must be strictly positive (pass levels)"
        )

    periods = np.sort(work[time].unique())
    if method == "endpoints":
        if periods.size < 2:
            raise ValueError(
                f"{func}: method='endpoints' needs two distinct periods with data; "
                f"got {periods.size}"
            )
        t0, t1 = float(periods[0]), float(periods[-1])
        work = work[work[time].isin([t0, t1])]
    work["_gm_log"] = np.log(work[var].to_numpy(dtype=float))

    n_units, n_periods, units_missing, periods_missing = _balance_offenders(
        work, entity, time
    )
    if units_missing or periods_missing:
        raise ValueError(
            f"{func}: panel is not balanced: {units_missing} of {n_units} units are "
            f"missing in some period and {periods_missing} of {n_periods} periods "
            "are missing some units. σ-convergence compares dispersion across a fixed "
            "set of units; restrict to a balanced window with start=/end= or drop "
            "the offending units."
        )
    if n_units < 2:
        raise ValueError(
            f"{func}: need >= 2 units to measure cross-sectional dispersion; "
            f"got {n_units}"
        )

    if method == "endpoints":
        tab = _period_table(work, "_gm_log", var, time)
        values = _endpoint_values(tab)
        fig = _sigma_endpoints_fig(
            work,
            "_gm_log",
            time,
            t0,
            t1,
            values,
            var_label,
            title if title is not None else f"σ-convergence: {var_label}",
        )
        summary, gt = _sigma_endpoints_summary_and_gt(
            values, var_label, t0, t1, n_units
        )
        nan = float("nan")
        return SigmaConvergenceResult(
            df=tab,
            fig=fig,
            gt=gt,
            summary=summary,
            models=[],
            var=var,
            entity=entity,
            time=time,
            n_periods=n_periods,
            n_units=n_units,
            std_slope=nan,
            std_se=nan,
            std_pvalue=nan,
            std_r2=nan,
            notes=tuple(notes),
            method="endpoints",
            start=t0,
            end=t1,
            std_start=values["std"][0],
            std_end=values["std"][1],
            std_change=values["std"][2],
            gini_start=values["gini"][0],
            gini_end=values["gini"][1],
            gini_change=values["gini"][2],
            cv_start=values["cv"][0],
            cv_end=values["cv"][1],
            cv_change=values["cv"][2],
        )

    if n_periods < max(3, min_periods):
        hint = (
            " — with two periods, compare them with method='endpoints'"
            if n_periods == 2
            else ""
        )
        raise ValueError(
            f"{func}: need >= {max(3, min_periods)} periods to estimate a dispersion "
            f"trend; got {n_periods}{hint}"
        )

    tab = _period_table(work, "_gm_log", var, time)

    trends = {m: _dispersion_trend(tab, m, time, vcov) for m in _SIGMA_MEASURES}
    for m in _SIGMA_MEASURES:
        if trends[m][0] is None:
            notes.append(
                f"{func}: fewer than 3 periods with a positive {m}; its trend was "
                "not estimated"
            )

    fig = _sigma_fig(
        tab,
        trends,
        time,
        time_label,
        var_label,
        title if title is not None else f"σ-convergence: {var_label}",
    )
    summary, gt = _sigma_summary_and_gt(trends, var_label, n_periods, n_units)
    models = [trends[m][0] for m in _SIGMA_MEASURES if trends[m][0] is not None]

    return SigmaConvergenceResult(
        df=tab,
        fig=fig,
        gt=gt,
        summary=summary,
        models=models,
        var=var,
        entity=entity,
        time=time,
        n_periods=n_periods,
        n_units=n_units,
        std_slope=trends["std"][2],
        std_se=trends["std"][3],
        std_pvalue=trends["std"][4],
        std_r2=trends["std"][5],
        gini_slope=trends["gini"][2],
        gini_se=trends["gini"][3],
        gini_pvalue=trends["gini"][4],
        gini_r2=trends["gini"][5],
        cv_slope=trends["cv"][2],
        cv_se=trends["cv"][3],
        cv_pvalue=trends["cv"][4],
        cv_r2=trends["cv"][5],
        notes=tuple(notes),
        method="trend",
        start=float(tab[time].iloc[0]),
        end=float(tab[time].iloc[-1]),
    )

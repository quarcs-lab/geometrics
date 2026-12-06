"""The Explore app's pages — maps, weights, ESDA, and space-time views."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, cast

import streamlit as st

from geometrics._common import _is_blank_name
from geometrics._panel import resolve_entity_name
from geometrics.streamlit_app._common import compute, show_result
from geometrics.streamlit_app._data import (
    Active,
    keep_positive_units,
    nonpositive_units,
    run_cached,
)

if TYPE_CHECKING:
    import pandas as pd

__all__ = [
    "page_map",
    "page_connectivity",
    "page_autocorrelation",
    "page_moran_time",
    "page_distributions",
]

_SCHEMES = {
    "Fisher-Jenks": "fisherjenks",
    "Quantiles": "quantiles",
    "Equal interval": "equalinterval",
    "Continuous": None,
}


def _pick_var(active: Active, *, key: str, label: str = "Variable") -> str:
    """Render a labelled numeric-variable picker defaulted to the outcome role."""
    options = list(active.numeric_vars)
    default = options.index(active.outcome) if active.outcome in options else 0
    return st.selectbox(
        label, options, index=default, key=key, format_func=active.label
    )


def _pick_period(active: Active, *, key: str):
    """Render a period picker defaulted to the latest period."""
    options = list(active.periods)
    return st.selectbox(
        f"Period ({active.time})", options, index=len(options) - 1, key=key
    )


_LOG_PREFIXES = ("ln_", "log_")
_OVER_TIME_HELP = (
    "Variables that change over time; a cross-section (a growth rate, a baseline "
    "covariate) would be flat."
)


def _level_choices(active: Active, prefer: str | None = None) -> tuple[list[str], str]:
    """Return the variables an over-time page can follow, and the default.

    The choices are the numeric variables that change over time within some unit: a
    cross-section, such as a growth rate or a baseline covariate, is flat over time.
    The default is ``prefer`` when it is a choice, else the level behind a log outcome
    (``gdppc`` for ``ln_gdppc``), else the outcome itself, else — among the levels
    observed in every period, when there are any — the one with the fewest units that
    are ever zero or negative (the pages that take logs leave those units out). A
    series observed in only some periods (India's per-capita ``ntl_pc``: 1996 and
    2010) is offered but never the generic default.
    """
    df = active.df
    numeric = list(active.numeric_vars)
    within = (
        df.groupby(active.entity)[numeric].nunique(dropna=True) if numeric else None
    )
    choices = [v for v in numeric if within is not None and (within[v] > 1).any()]
    choices = choices or numeric
    if prefer is not None and prefer in choices:
        return choices, prefer
    outcome = active.outcome
    for prefix in _LOG_PREFIXES:
        level = outcome.removeprefix(prefix)
        if outcome.startswith(prefix) and level in choices:
            return choices, level
    if outcome in choices:
        return choices, outcome
    levels = [v for v in choices if not v.startswith(_LOG_PREFIXES)] or choices
    complete = [v for v in levels if not df[v].isna().any()] or levels
    default = min(complete, key=lambda v: len(nonpositive_units(df, v, active.entity)))
    return choices, default


def _pick_level_var(
    active: Active,
    *,
    key: str,
    help: str = _OVER_TIME_HELP,
    prefer: str | None = None,
) -> str:
    """Render the variable picker of the over-time pages (see :func:`_level_choices`)."""
    choices, default = _level_choices(active, prefer)
    return st.selectbox(
        "Variable",
        choices,
        index=choices.index(default),
        key=key,
        format_func=active.label,
        help=help,
    )


def _unit_names(df: pd.DataFrame, entity: str, units: list[object]) -> list[str]:
    """Name ``units`` by the dictionary's entity-name column, else by their ids."""
    column = resolve_entity_name(df)
    if column is None or column == entity:
        return [str(unit) for unit in units]
    names = df.drop_duplicates(entity).set_index(entity)[column]
    out = []
    for unit in units:
        name = names.get(unit)
        out.append(str(unit) if _is_blank_name(name) else str(name))
    return out


def _positive_units_only(active: Active, var: str, *, why: str) -> pd.DataFrame:
    """Leave out the units whose ``var`` is ever zero or negative, saying so."""
    dropped = nonpositive_units(active.df, var, active.entity)
    if dropped:
        names = ", ".join(_unit_names(active.df, active.entity, dropped[:3]))
        n_units = active.df[active.entity].nunique()
        who = (
            names
            if len(dropped) == 1
            else f"{len(dropped)} of {n_units} units ({names}"
            + (", ..." if len(dropped) > 3 else "")
            + ")"
        )
        st.caption(
            f"Left out: {who}, where {active.label(var)} is zero or negative in at "
            "least one period (all its periods go, so the panel stays balanced). "
            f"{why}"
        )
    return keep_positive_units(active.df, var)


def page_map(active: Active) -> None:
    """Classified / animated choropleth of one variable."""
    import geometrics as gm

    st.header("Choropleth map")
    c1, c2, c3, c4 = st.columns([2, 1, 1, 1])
    with c1:
        var = _pick_var(active, key="map_var")
    with c2:
        scheme_name = st.selectbox("Scheme", list(_SCHEMES), key="map_scheme")
    with c3:
        k = st.slider("Classes", 3, 9, 5, key="map_k")
    with c4:
        animate = st.checkbox(
            "Animate", key="map_animate", disabled=not active.is_panel
        )

    kwargs = {"gdf": active.gdf, "scheme": _SCHEMES[scheme_name], "k": int(k)}
    if animate:
        kwargs["animate"] = True
    else:
        kwargs["period"] = _pick_period(active, key="map_period")
    res = compute(lambda: gm.explore_choropleth_map(active.df, var, **kwargs))
    if res is not None:
        show_result(res, show_df=True)


def page_connectivity(active: Active) -> None:
    """Draw the weights graph so it can be inspected before it is trusted."""
    import geometrics as gm

    st.header("Connectivity of the spatial weights")
    st.caption(
        "The sidebar's W drives every spatial page — this graph is what it looks "
        "like. Change the method or k there and watch the structure move."
    )
    res = compute(lambda: gm.explore_connectivity_map(active.gdf, w=active.w))
    if res is not None:
        show_result(res, show_df=True)
        st.subheader("Neighbor cardinalities")
        st.plotly_chart(res.fig_hist, width="stretch", theme=None)


def page_autocorrelation(active: Active) -> None:
    """Global Moran scatterplot + the LISA cluster map."""
    import geometrics as gm

    st.header("Spatial autocorrelation")
    c1, c2, c3, c4 = st.columns([2, 1, 1, 1])
    with c1:
        var = _pick_var(active, key="ac_var")
    with c2:
        period = _pick_period(active, key="ac_period")
    with c3:
        permutations = st.selectbox("Permutations", (99, 999), key="ac_perm")
    with c4:
        alpha = st.selectbox("LISA α", (0.10, 0.05, 0.01), index=1, key="ac_alpha")

    st.subheader("Is it clustered? (global Moran)")
    moran = compute(
        lambda: gm.explore_moran_plot(
            active.df,
            var,
            gdf=active.gdf,
            w=active.w,
            period=period,
            permutations=int(permutations),
        )
    )
    if moran is not None:
        show_result(moran)

    st.subheader("Where exactly? (LISA)")
    lisa = compute(
        lambda: gm.explore_lisa_cluster_map(
            active.df,
            var,
            gdf=active.gdf,
            w=active.w,
            period=period,
            permutations=int(permutations),
            alpha=float(alpha),
            panels="map",  # the Moran scatter is already on this page
        )
    )
    if lisa is not None:
        show_result(lisa, show_df=True)


def page_moran_time(active: Active) -> None:
    """Global Moran's I period by period."""
    st.header("Moran's I over time")
    var = _pick_level_var(active, key="mt_var")
    permutations = st.selectbox("Permutations", (99, 999), key="mt_perm")
    res = compute(
        lambda: run_cached(
            "explore_moran_over_time",
            active.name,
            active.w_method,
            active.w_k,
            needs=("df", "gdf", "w"),
            var=var,
            permutations=int(permutations),
        )
    )
    if res is not None:
        show_result(res, show_df=True)


def page_distributions(active: Active) -> None:
    """Ridgeline of the cross-sectional density + the entity-by-time heatmap."""
    import geometrics as gm

    st.header("The whole distribution over time")
    c1, c2, c3 = st.columns([2, 1, 1])
    with c1:
        var = _pick_level_var(active, key="dist_var")
    with c2:
        kind = cast(
            Literal["ridgeline", "animated"],
            st.selectbox("View", ("ridgeline", "animated"), key="dist_kind"),
        )
    with c3:
        relative = st.checkbox("Relative to the period mean", key="dist_rel")

    res = compute(
        lambda: gm.explore_distribution_over_time(
            active.df, var, kind=kind, relative=relative
        )
    )
    if res is not None:
        show_result(res)

    st.subheader("Every entity, every period")
    sort_by = cast(
        Literal["value", "name", "north_south", "east_west"],
        st.selectbox(
            "Sort rows by",
            ("value", "name", "north_south", "east_west"),
            key="dist_sort",
        ),
    )
    heat = compute(
        lambda: gm.explore_spacetime_heatmap(
            active.df, var, gdf=active.gdf, sort_by=sort_by, relative=relative
        )
    )
    if heat is not None:
        show_result(heat)

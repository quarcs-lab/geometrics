"""Frozen result dataclasses returned by the public analysis functions.

The ``explore_*`` / ``analyze_*`` functions return these typed wrappers: small, typed,
immutable dataclasses that expose the underlying :class:`pandas.DataFrame` alongside the
rendered object (a Plotly ``Figure``, a Great Tables ``GT``, or both).

Many result types also mix in :class:`geometrics.pedagogy.Interpretable`, which adds a
small broom-style surface: ``interpret()`` (plain-language reading of the result),
``explain()`` (the concept explainer for the method) and, where meaningful, ``tidy()`` /
``glance()``.

Spatial results carry ``w_spec`` — a human-readable, single-string description of the
spatial weights that produced them (method, island handling, standardization, n) — so a
result is always auditable without the ``W`` object in hand.

The ``interpret`` methods import their ``interpret_*`` implementation lazily (inside the
method) rather than at module top: the interpret functions live in per-domain modules
under :mod:`geometrics.pedagogy` and are duck-typed against these classes, so the lazy
import keeps this module importable independent of them and rules out import cycles.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from geometrics.pedagogy import Interpretable
from geometrics.pedagogy import explain as _explain

if TYPE_CHECKING:
    import geopandas as gpd
    import pandas as pd
    import plotly.graph_objects as go
    from great_tables import GT

    from geometrics.pedagogy import Explainer

__all__ = [
    # ===== EXPLORE =====
    "ChoroplethMapResult",
    "ConnectivityMapResult",
    "MoranPlotResult",
    "LisaClusterMapResult",
    "MoranOverTimeResult",
    "DistributionOverTimeResult",
    "SpacetimeHeatmapResult",
    # ===== ANALYZE =====
    "BetaConvergenceResult",
    "BetaComparisonResult",
    "SigmaConvergenceResult",
    "ConvergenceClubsResult",
    "SpatialModelResult",
    "SpatialDiagnosticsResult",
    "WeightsRobustnessResult",
    "SpatialPanelModelResult",
    "MarkovTransitionsResult",
    "SpatialMarkovResult",
    "InequalityOverTimeResult",
    "TheilDecompositionResult",
    "GWRResult",
    "MGWRResult",
    # ===== LEARN =====
    "SandboxResult",
]


# ---------------------------------------------------------------------------
# EXPLORE results
# ---------------------------------------------------------------------------


@dataclass(frozen=True, repr=False)
class ChoroplethMapResult(Interpretable):
    """Result of :func:`geometrics.explore_choropleth_map`.

    ``df`` is the per-entity frame behind the map (entity, value, class label);
    ``gdf_plotted`` is the WGS84 geometry actually drawn (values and class attached),
    ready for reuse. ``bins`` holds the upper class bounds when a classification
    ``scheme`` is applied (empty for continuous maps). ``animated`` flags a multi-period
    frame animation, in which case ``period`` is the first period drawn.
    """

    df: pd.DataFrame
    fig: go.Figure
    gdf_plotted: gpd.GeoDataFrame
    var: str
    period: Any
    scheme: str | None
    k: int
    bins: tuple[float, ...]
    animated: bool = False
    notes: tuple[str, ...] = ()

    def interpret(self, *, lang: str = "en") -> str:
        """Plain-language reading of the mapped distribution and its class breaks."""
        from geometrics.pedagogy._interpret import interpret_choropleth_map

        return interpret_choropleth_map(self, lang=lang)

    def explain(self, *, lang: str = "en") -> Explainer:
        """Concept explainer for choropleth classification schemes."""
        return _explain("choropleth_classification", lang=lang)


@dataclass(frozen=True, repr=False)
class ConnectivityMapResult(Interpretable):
    """Result of :func:`geometrics.explore_connectivity_map`.

    ``df`` is the per-entity neighbor-cardinality frame; ``fig`` draws the weights graph
    over the (grey) polygon layer and ``fig_hist`` the cardinality histogram. The scalars
    summarize the connectivity structure of the ``W`` described by ``w_spec``; ``islands``
    lists entity ids that had no neighbors before any island attachment.
    """

    df: pd.DataFrame
    fig: go.Figure
    fig_hist: go.Figure
    n_units: int
    mean_neighbors: float
    min_neighbors: int
    max_neighbors: int
    pct_nonzero: float
    n_components: int
    islands: tuple[Any, ...]
    w_spec: str
    notes: tuple[str, ...] = ()

    def interpret(self, *, lang: str = "en") -> str:
        """Plain-language reading of the connectivity health of the weights graph."""
        from geometrics.pedagogy._interpret import interpret_connectivity_map

        return interpret_connectivity_map(self, lang=lang)

    def explain(self, *, lang: str = "en") -> Explainer:
        """Concept explainer for spatial weights matrices."""
        return _explain("spatial_weights", lang=lang)


@dataclass(frozen=True, repr=False)
class MoranPlotResult(Interpretable):
    """Result of :func:`geometrics.explore_moran_plot`.

    ``df`` holds one row per entity (``entity``, ``value``, ``lag``, ``quadrant``) with
    the standardized variable and its spatial lag. ``moran_i`` is global Moran's I with
    its permutation-based pseudo p-value ``p_sim`` and standardized ``z_sim`` over
    ``permutations`` conditional permutations; ``expected_i`` is E[I] under the null.
    """

    df: pd.DataFrame
    fig: go.Figure
    moran_i: float
    expected_i: float
    p_sim: float
    z_sim: float
    permutations: int
    var: str
    period: Any
    w_spec: str
    notes: tuple[str, ...] = ()

    def interpret(self, *, lang: str = "en") -> str:
        """Plain-language reading of the strength and significance of clustering."""
        from geometrics.pedagogy._interpret import interpret_moran_plot

        return interpret_moran_plot(self, lang=lang)

    def explain(self, *, lang: str = "en") -> Explainer:
        """Concept explainer for spatial autocorrelation and Moran's I."""
        return _explain("spatial_autocorrelation", lang=lang)

    def glance(self) -> pd.DataFrame:
        """One-row summary of the global Moran test."""
        import pandas as pd

        return pd.DataFrame(
            [
                {
                    "var": self.var,
                    "moran_i": self.moran_i,
                    "expected_i": self.expected_i,
                    "z_sim": self.z_sim,
                    "p_sim": self.p_sim,
                    "permutations": self.permutations,
                    "n_obs": len(self.df),
                }
            ]
        )


@dataclass(frozen=True, repr=False)
class LisaClusterMapResult(Interpretable):
    """Result of :func:`geometrics.explore_lisa_cluster_map`.

    ``df`` holds one row per entity (``entity``, ``value``, ``lag``, ``local_i``,
    ``quadrant``, ``p_sim``, ``p_adj``, ``cluster``) where ``cluster`` is the
    significance-masked label (High-High, Low-Low, Low-High, High-Low, or Not
    significant): ``p_adj < alpha``, with ``p_adj`` the ``p_sim`` adjusted for multiple
    testing by ``adjust`` (``None``: unadjusted, ``p_adj == p_sim``; ``"fdr"``:
    Benjamini-Hochberg; ``"bonferroni"``). ``fig`` is what ``panels`` asked for (by
    default the Moran scatterplot and the cluster map side by side, linked through
    their legend); ``fig_map`` is the cluster map alone and ``fig_scatter`` the
    cluster-colored Moran scatterplot alone. ``moran_i`` / ``p_sim_global`` report the
    accompanying global test, and the ``n_*`` counts tally entities per significant
    cluster class (``n_ns`` = not significant).
    """

    df: pd.DataFrame
    fig: go.Figure
    fig_scatter: go.Figure
    fig_map: go.Figure
    moran_i: float
    p_sim_global: float
    alpha: float
    permutations: int
    n_hh: int
    n_ll: int
    n_hl: int
    n_lh: int
    n_ns: int
    var: str
    period: Any
    w_spec: str
    adjust: str | None = None
    notes: tuple[str, ...] = ()

    def interpret(self, *, lang: str = "en") -> str:
        """Plain-language reading of the local clusters and spatial outliers."""
        from geometrics.pedagogy._interpret import interpret_lisa_cluster_map

        return interpret_lisa_cluster_map(self, lang=lang)

    def explain(self, *, lang: str = "en") -> Explainer:
        """Concept explainer for local Moran statistics (LISA)."""
        return _explain("local_moran", lang=lang)

    def tidy(self) -> pd.DataFrame:
        """Return the per-entity LISA frame."""
        return self.df


@dataclass(frozen=True, repr=False)
class MoranOverTimeResult(Interpretable):
    """Result of :func:`geometrics.explore_moran_over_time`.

    ``df`` holds one row per period (``period``, ``moran_i``, ``z_sim``, ``p_sim``,
    ``n_obs``) tracking how global spatial dependence in ``var`` evolves under the
    weights described by ``w_spec``.
    """

    df: pd.DataFrame
    fig: go.Figure
    var: str
    permutations: int
    w_spec: str
    notes: tuple[str, ...] = ()

    def interpret(self, *, lang: str = "en") -> str:
        """Plain-language reading of the trajectory of spatial dependence."""
        from geometrics.pedagogy._interpret import interpret_moran_over_time

        return interpret_moran_over_time(self, lang=lang)

    def explain(self, *, lang: str = "en") -> Explainer:
        """Concept explainer for spatial autocorrelation and Moran's I."""
        return _explain("spatial_autocorrelation", lang=lang)


@dataclass(frozen=True, repr=False)
class DistributionOverTimeResult(Interpretable):
    """Result of :func:`geometrics.explore_distribution_over_time`.

    ``df`` is the tidy evaluation frame behind the densities (``time``, ``value``,
    ``density``). When ``relative`` is ``True`` the variable was divided by its
    cross-sectional mean per period before density estimation (the distribution-dynamics
    convention), so 1.0 marks the period average.
    """

    df: pd.DataFrame
    fig: go.Figure
    var: str
    kind: str
    relative: bool
    notes: tuple[str, ...] = ()

    def interpret(self, *, lang: str = "en") -> str:
        """Plain-language reading of how the cross-sectional distribution evolves."""
        from geometrics.pedagogy._interpret import interpret_distribution_over_time

        return interpret_distribution_over_time(self, lang=lang)

    def explain(self, *, lang: str = "en") -> Explainer:
        """Concept explainer for distribution dynamics."""
        return _explain("distribution_dynamics", lang=lang)


@dataclass(frozen=True, repr=False)
class SpacetimeHeatmapResult(Interpretable):
    """Result of :func:`geometrics.explore_spacetime_heatmap`.

    ``df`` is the entity-by-time pivot actually drawn (rows in display order).
    ``sort_by`` records the row ordering used (``"value"``, ``"name"``,
    ``"north_south"`` or ``"east_west"``; the geographic orderings need a ``gdf``).
    """

    df: pd.DataFrame
    fig: go.Figure
    var: str
    sort_by: str
    relative: bool
    notes: tuple[str, ...] = ()

    def interpret(self, *, lang: str = "en") -> str:
        """Plain-language reading of the space-time value surface."""
        from geometrics.pedagogy._interpret import interpret_spacetime_heatmap

        return interpret_spacetime_heatmap(self, lang=lang)

    def explain(self, *, lang: str = "en") -> Explainer:
        """Concept explainer for distribution dynamics."""
        return _explain("distribution_dynamics", lang=lang)


# ---------------------------------------------------------------------------
# ANALYZE results — convergence
# ---------------------------------------------------------------------------


@dataclass(frozen=True, repr=False)
class BetaConvergenceResult(Interpretable):
    """Result of :func:`geometrics.analyze_beta_convergence`.

    ``df`` is the per-unit growth cross-section the analysis is built on (``entity``,
    ``initial``, ``final``, annualized ``growth``, and any initial-period controls).
    ``fig`` is the growth-vs-initial scatter with the fitted line; ``fig_conditional``
    the Frisch-Waugh-Lovell partial scatter once controls are partialled out (``None``
    without controls); ``fig_map`` the growth choropleth (``None`` without a ``gdf``).
    ``gt`` / ``summary`` hold the estimate table.

    ``model`` records the estimator (``"ols"``, ``"sar"``, ``"sem"``, ``"slx"`` or
    ``"sdm"``). The scalar triple ``beta_direct`` / ``beta_indirect`` / ``beta_total``
    reports the LeSage-Pace impact decomposition of the initial-level coefficient (for
    OLS the three collapse to β with ``beta_indirect`` = ``nan``), with matching
    ``se_*`` from ``n_draws`` Monte-Carlo draws for the spatial models. ``rho`` is the
    spatial-lag parameter (``nan`` where absent) and ``lam`` the spatial-error parameter.
    ``speed`` and ``half_life`` derive from the **total** effect over horizon ``T``
    (Barro-Sala-i-Martin). ``impacts`` is the per-regressor impact table for spatial
    models (``None`` for OLS). ``controls`` and ``fixed_effects`` record the
    conditioning set, ``start`` / ``end`` the growth window and ``var_label`` the
    variable's display label, so fits can be stacked into one table with
    :func:`geometrics.compare_beta_convergence`. ``alpha`` is the significance level of
    the scatter's confidence band and of the reading's significance sentence.
    """

    df: pd.DataFrame
    fig: go.Figure
    fig_conditional: go.Figure | None
    fig_map: go.Figure | None
    gt: GT
    summary: pd.DataFrame
    models: list[Any]
    model: str
    var: str
    controls: tuple[str, ...]
    horizon: float
    beta_direct: float
    beta_indirect: float
    beta_total: float
    se_direct: float
    se_indirect: float
    se_total: float
    rho: float
    lam: float
    r2: float
    aic: float
    n_obs: int
    speed: float
    half_life: float
    impacts: pd.DataFrame | None = None
    n_draws: int = 0
    w_spec: str | None = None
    notes: tuple[str, ...] = ()
    fixed_effects: tuple[str, ...] = ()
    start: float = float("nan")
    end: float = float("nan")
    var_label: str = ""
    alpha: float = 0.05

    def interpret(self, *, lang: str = "en") -> str:
        """Plain-language reading of the convergence slope, spillovers, speed."""
        from geometrics.pedagogy._interpret import interpret_beta_convergence

        return interpret_beta_convergence(self, lang=lang)

    def explain(self, *, lang: str = "en") -> Explainer:
        """Concept explainer for β-convergence (spatial variant when applicable)."""
        topic = "beta_convergence" if self.model == "ols" else "spatial_convergence"
        return _explain(topic, lang=lang)

    def tidy(self) -> pd.DataFrame:
        """Return the estimate table (direct/indirect/total where spatial)."""
        return self.summary

    def glance(self) -> pd.DataFrame:
        """One-row summary of the convergence fit."""
        import pandas as pd

        return pd.DataFrame(
            [
                {
                    "model": self.model,
                    "var": self.var,
                    "beta_total": self.beta_total,
                    "se_total": self.se_total,
                    "rho": self.rho,
                    "r2": self.r2,
                    "aic": self.aic,
                    "n_obs": self.n_obs,
                    "horizon": self.horizon,
                    "speed": self.speed,
                    "half_life": self.half_life,
                }
            ]
        )


@dataclass(frozen=True, repr=False)
class BetaComparisonResult(Interpretable):
    """Result of :func:`geometrics.compare_beta_convergence`.

    ``summary`` has one row per compared column (``column``, ``spec``, ``model``, the
    ``direct`` / ``indirect`` / ``total`` effects of the initial log level with their
    ``se_*``, ``rho``, ``lam``, ``r2``, ``aic``, ``n_obs``, ``speed``, ``half_life``,
    ``w_spec``, ``var``, ``horizon``, ``start``, ``end``, ``controls``,
    ``fixed_effects``); ``df`` is its tidy long form (one row per column and effect:
    ``column``, ``spec``, ``model``, ``effect``, ``estimate``, ``se``, ``pvalue``).
    ``gt`` is the paper-style table (estimates with stars, standard errors underneath)
    and ``fig`` the three-facet dot-whisker chart with ``1 - alpha`` confidence
    intervals. ``columns`` lists the column labels in order; ``include_ols`` records
    whether each spatial fit was paired with its OLS baseline; ``alpha`` is the
    significance level of the intervals and of the reading's significance sentence.
    """

    df: pd.DataFrame
    summary: pd.DataFrame
    gt: GT
    fig: go.Figure
    columns: tuple[str, ...]
    include_ols: bool = True
    notes: tuple[str, ...] = ()
    alpha: float = 0.05

    def interpret(self, *, lang: str = "en") -> str:
        """Plain-language reading of how the convergence estimate moves across fits."""
        from geometrics.pedagogy._interpret import interpret_beta_comparison

        return interpret_beta_comparison(self, lang=lang)

    def explain(self, *, lang: str = "en") -> Explainer:
        """Concept explainer for (spatial) β-convergence."""
        spatial = bool((self.summary["model"] != "ols").any())
        return _explain(
            "spatial_convergence" if spatial else "beta_convergence", lang=lang
        )

    def tidy(self) -> pd.DataFrame:
        """Return the tidy effects table (one row per column and effect)."""
        return self.df

    def glance(self) -> pd.DataFrame:
        """Return the one-row-per-column summary."""
        return self.summary


@dataclass(frozen=True, repr=False)
class SigmaConvergenceResult(Interpretable):
    """Result of :func:`geometrics.analyze_sigma_convergence`.

    ``df`` is the per-period dispersion table (one row per period: ``time``,
    ``n_units``, ``mean`` and ``std`` of the log values, ``gini`` and ``cv`` of the
    levels). ``method`` records the comparison (``"trend"`` or ``"endpoints"``) and
    ``start`` / ``end`` the first and last period compared.

    With ``method="trend"``, ``fig`` is the dual-axis time series with fitted trend
    overlays; ``gt`` / ``summary`` the trend table (one row per measure: ``measure``,
    ``slope``, ``se``, ``pvalue``, ``r2``, ``n_periods_used``, ``converging``);
    ``models`` holds the fitted statsmodels trend model(s); and the ``*_slope`` /
    ``*_se`` / ``*_pvalue`` / ``*_r2`` scalars report the OLS trend of each measure's
    **log dispersion** on time: a **negative** slope is σ-convergence. A measure's
    scalars are ``nan`` when its trend could not be estimated (see ``notes``).

    With ``method="endpoints"``, ``fig`` has two panels (overlaid log distributions in
    the two periods; a start-vs-end dumbbell per measure); ``gt`` / ``summary`` the
    comparison (``measure``, ``start``, ``end``, ``change``, ``converging``); and the
    ``*_start`` / ``*_end`` / ``*_change`` scalars give each measure in the two periods
    and its proportional change ``end / start - 1`` (a **fall** is σ-convergence). The
    trend scalars are ``nan`` in this mode, and the endpoint scalars ``nan`` in the
    trend mode.
    """

    df: pd.DataFrame
    fig: go.Figure
    gt: GT
    summary: pd.DataFrame
    models: list[Any]
    var: str
    entity: str
    time: str
    n_periods: int
    n_units: int
    std_slope: float
    std_se: float
    std_pvalue: float
    std_r2: float
    gini_slope: float = float("nan")
    gini_se: float = float("nan")
    gini_pvalue: float = float("nan")
    gini_r2: float = float("nan")
    cv_slope: float = float("nan")
    cv_se: float = float("nan")
    cv_pvalue: float = float("nan")
    cv_r2: float = float("nan")
    notes: tuple[str, ...] = ()
    method: str = "trend"
    start: float = float("nan")
    end: float = float("nan")
    std_start: float = float("nan")
    std_end: float = float("nan")
    std_change: float = float("nan")
    gini_start: float = float("nan")
    gini_end: float = float("nan")
    gini_change: float = float("nan")
    cv_start: float = float("nan")
    cv_end: float = float("nan")
    cv_change: float = float("nan")

    def interpret(self, *, lang: str = "en") -> str:
        """Plain-language reading of whether and how fast dispersion narrows."""
        from geometrics.pedagogy._interpret import interpret_sigma_convergence

        return interpret_sigma_convergence(self, lang=lang)

    def explain(self, *, lang: str = "en") -> Explainer:
        """Concept explainer for σ-convergence."""
        return _explain("sigma_convergence", lang=lang)

    def tidy(self) -> pd.DataFrame:
        """Return the per-measure trend (or endpoint comparison) table."""
        return self.summary


@dataclass(frozen=True, repr=False)
class ConvergenceClubsResult(Interpretable):
    """Result of :func:`geometrics.analyze_convergence_clubs`.

    ``df`` is the tidy long panel behind the analysis: one row per (unit, period) with
    ``value`` (the HP-filtered trend, or the raw variable when unfiltered), ``relative``
    (the relative transition ``h_it``) and ``club`` (``0`` = divergent group). ``fig``
    is the within-club average transition-path figure; ``fig_paths`` overlays every
    unit's path colored by club; ``fig_clubs`` is the per-club small-multiples panel;
    ``fig_map`` the club-membership choropleth (``None`` without a ``gdf``). ``gt`` /
    ``summary`` hold the classification table and ``membership`` the tidy
    entity-to-club frame.

    The scalars report the panel dimensions, the whole-panel log(t) test
    (``global_beta``, ``global_tstat``, ``converged``), the club counts, and the run
    parameters (``hp_lambda``, ``trim``, ``tcrit``, ``method``, ``merge``).
    """

    df: pd.DataFrame
    fig: go.Figure
    fig_paths: go.Figure
    fig_clubs: go.Figure
    fig_map: go.Figure | None
    gt: GT
    summary: pd.DataFrame
    membership: pd.DataFrame
    var: str
    entity: str
    time: str
    n_units: int
    n_periods: int
    n_clubs: int
    n_divergent: int
    global_beta: float
    global_tstat: float
    converged: bool
    hp_lambda: float
    trim: float
    tcrit: float
    method: str
    merge: str
    notes: tuple[str, ...] = ()

    def interpret(self, *, lang: str = "en") -> str:
        """Plain-language reading of how the panel splits into convergence clubs."""
        from geometrics.pedagogy._interpret import interpret_convergence_clubs

        return interpret_convergence_clubs(self, lang=lang)

    def explain(self, *, lang: str = "en") -> Explainer:
        """Concept explainer for club convergence."""
        return _explain("convergence_clubs", lang=lang)

    def tidy(self) -> pd.DataFrame:
        """Return the per-club classification table."""
        return self.summary


# ---------------------------------------------------------------------------
# ANALYZE results — spatial econometric models (spreg)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, repr=False)
class SpatialModelResult(Interpretable):
    """Result of :func:`geometrics.analyze_spatial_model`.

    ``df`` is the tidy coefficient frame (``term``, ``estimate``, ``se``, ``z``,
    ``p``); ``model_obj`` the fitted spreg object. ``model`` is one of ``"ols"``,
    ``"sar"``, ``"sem"``, ``"slx"``, ``"sdm"``, ``"sdem"`` and ``method``
    is ``"ml"`` or ``"gm"``. ``rho`` / ``lam`` are the spatial parameters (``nan``
    where absent). ``impacts`` holds the per-regressor LeSage-Pace direct/indirect/total
    table with Monte-Carlo standard errors from ``n_draws`` draws (``None`` where
    impacts are undefined for the model); ``impact_method`` records how lag/Durbin
    impacts were split (``"exact"`` or ``"legacy"``).
    """

    df: pd.DataFrame
    gt: GT
    model_obj: Any
    model: str
    method: str
    rho: float
    lam: float
    r2: float
    log_likelihood: float
    aic: float
    n_obs: int
    outcome: str
    covariates: tuple[str, ...]
    period: Any
    w_spec: str
    impacts: pd.DataFrame | None = None
    n_draws: int = 0
    notes: tuple[str, ...] = ()
    impact_method: str = "exact"

    def interpret(self, *, lang: str = "en") -> str:
        """Plain-language reading of the spatial parameters and impacts."""
        from geometrics.pedagogy._interpret import interpret_spatial_model

        return interpret_spatial_model(self, lang=lang)

    def explain(self, *, lang: str = "en") -> Explainer:
        """Concept explainer for the estimated spatial model."""
        topic = {
            "ols": "lm_diagnostics",
            "sar": "spatial_lag_model",
            "sem": "spatial_error_model",
            "slx": "slx_model",
            "sdm": "spatial_durbin_model",
            "sdem": "spatial_durbin_model",
        }.get(self.model, "spatial_durbin_model")
        return _explain(topic, lang=lang)

    def tidy(self) -> pd.DataFrame:
        """Return the tidy coefficient frame."""
        return self.df

    def glance(self) -> pd.DataFrame:
        """One-row model-level summary."""
        import pandas as pd

        return pd.DataFrame(
            [
                {
                    "model": self.model,
                    "method": self.method,
                    "rho": self.rho,
                    "lam": self.lam,
                    "r2": self.r2,
                    "log_likelihood": self.log_likelihood,
                    "aic": self.aic,
                    "n_obs": self.n_obs,
                }
            ]
        )


@dataclass(frozen=True, repr=False)
class SpatialDiagnosticsResult(Interpretable):
    """Result of :func:`geometrics.analyze_spatial_diagnostics`.

    ``df`` holds one row per test (Moran's I on residuals, LM lag, LM error, robust LM
    lag, robust LM error, LM SARMA) with ``statistic``, ``df`` and ``p``.
    ``recommendation`` applies the Anselin-Florax decision rule (``"ols"``, ``"sar"``
    or ``"sem"``) and ``reasoning`` spells out
    why, pointing to the spatial Durbin model when both robust tests reject.
    """

    df: pd.DataFrame
    gt: GT
    moran_i_resid: float
    recommendation: str
    reasoning: str
    ols_model: Any
    alpha: float
    w_spec: str
    notes: tuple[str, ...] = ()

    def interpret(self, *, lang: str = "en") -> str:
        """Plain-language reading of the LM diagnostics and the model they point to."""
        from geometrics.pedagogy._interpret import interpret_spatial_diagnostics

        return interpret_spatial_diagnostics(self, lang=lang)

    def explain(self, *, lang: str = "en") -> Explainer:
        """Concept explainer for Lagrange-multiplier specification tests."""
        return _explain("lm_diagnostics", lang=lang)

    def tidy(self) -> pd.DataFrame:
        """Return the per-test frame."""
        return self.df


@dataclass(frozen=True, repr=False)
class WeightsRobustnessResult(Interpretable):
    """Result of :func:`geometrics.analyze_spatial_model_by_weights`.

    ``df`` holds one row per weights specification (``weights``, ``rho``, ``direct``,
    ``indirect``, ``total`` with their Monte-Carlo standard errors, ``aic``, ``n_obs``)
    for the focal regressor ``focal``. ``fig`` is the three-facet dot-whisker figure
    with the ``baseline`` specification marked. ``impact_method`` records how
    lag/Durbin impacts were split (``"exact"`` or ``"legacy"``); ``alpha`` is the
    significance level of the figure's ``1 - alpha`` intervals and of the reading.
    """

    df: pd.DataFrame
    fig: go.Figure
    gt: GT
    baseline: str
    focal: str
    model: str
    notes: tuple[str, ...] = ()
    impact_method: str = "exact"
    alpha: float = 0.05

    def interpret(self, *, lang: str = "en") -> str:
        """Plain-language reading of how stable the impacts are across weights."""
        from geometrics.pedagogy._interpret import interpret_weights_robustness

        return interpret_weights_robustness(self, lang=lang)

    def explain(self, *, lang: str = "en") -> Explainer:
        """Concept explainer for weights-choice robustness."""
        return _explain("weights_robustness", lang=lang)

    def tidy(self) -> pd.DataFrame:
        """Return the per-weights impact frame."""
        return self.df


@dataclass(frozen=True, repr=False)
class SpatialPanelModelResult(Interpretable):
    """Result of :func:`geometrics.analyze_spatial_panel_model`.

    ``df`` is the tidy coefficient frame (``equation``, ``term``, ``estimate``, ``se``,
    ``z``, ``p``) in xsmle's layout: ``Main`` (dynamic lags ``tau``/``psi``, then the
    covariates), ``Wx`` (spatially lagged covariates), ``Spatial`` (``rho``/``lambda``)
    and ``Variance`` (``sigma2_e``). Dynamic models report the bias-corrected estimates
    (``uncorrected`` holds the QML ones) with the QML standard errors.

    ``impacts`` has one row per horizon (``"static"``, or ``"short_run"``/``"long_run"``
    for dynamic models) and covariate, with direct/indirect/total impacts and their
    standard errors (``None`` for ``sem``/``ols``). ``wald`` holds the SDM restriction
    tests (``None`` for other models). ``fixed_effects`` (``entity``, ``alpha``) and
    ``time_effects`` (``time``, ``gamma``) are the recovered effects; with two-way
    effects ``alpha`` carries the level and ``gamma`` the deviations from it.
    ``intercept`` is the mean fixed effect. ``fig`` is the impacts dot-whisker (``None``
    without impacts) and ``fig_map`` maps ``alpha`` when a ``gdf`` was given.
    ``vcov_type`` is the standard-error option used and ``vcov`` the labelled
    covariance matrix; ``options`` records ``impacts_vcov``, ``n_draws``, ``seed``,
    ``dkraay_lags`` and ``durbin``. The field ``alpha`` (not the fixed-effects column
    of the same xsmle name) is the significance level of ``fig``'s ``1 - alpha``
    intervals and of the reading's significance sentence.
    """

    df: pd.DataFrame
    gt: GT
    fig: go.Figure | None
    fig_map: go.Figure | None
    model: str
    fe_type: str
    leeyu: bool
    dlag: int
    vcov_type: str
    rho: float
    lam: float
    tau: float
    psi: float
    sigma2_e: float
    log_likelihood: float
    n_params: int
    aic: float
    bic: float
    aicc: float
    r2_within: float
    r2_between: float
    r2_overall: float
    intercept: float
    n_obs: int
    n_units: int
    n_periods: int
    outcome: str
    covariates: tuple[str, ...]
    durbin: tuple[str, ...]
    vcov: pd.DataFrame
    w_spec: str
    impacts: pd.DataFrame | None = None
    wald: pd.DataFrame | None = None
    fixed_effects: pd.DataFrame | None = None
    time_effects: pd.DataFrame | None = None
    uncorrected: pd.DataFrame | None = None
    converged: bool = True
    options: dict[str, Any] | None = None
    notes: tuple[str, ...] = ()
    alpha: float = 0.05

    def interpret(self, *, lang: str = "en") -> str:
        """Plain-language reading of the spatial parameters and impacts."""
        from geometrics.pedagogy._interpret import interpret_spatial_panel_model

        return interpret_spatial_panel_model(self, lang=lang)

    def explain(self, *, lang: str = "en") -> Explainer:
        """Concept explainer for (dynamic) spatial panel models."""
        topic = "dynamic_spatial_panel" if self.dlag else "spatial_panel_model"
        return _explain(topic, lang=lang)

    def tidy(self) -> pd.DataFrame:
        """Return the tidy coefficient frame."""
        return self.df

    def glance(self) -> pd.DataFrame:
        """One-row model-level summary."""
        import pandas as pd

        return pd.DataFrame(
            [
                {
                    "model": self.model,
                    "fe_type": self.fe_type,
                    "leeyu": self.leeyu,
                    "dlag": self.dlag,
                    "vcov_type": self.vcov_type,
                    "rho": self.rho,
                    "lam": self.lam,
                    "tau": self.tau,
                    "psi": self.psi,
                    "sigma2_e": self.sigma2_e,
                    "log_likelihood": self.log_likelihood,
                    "n_params": self.n_params,
                    "aic": self.aic,
                    "bic": self.bic,
                    "aicc": self.aicc,
                    "r2_within": self.r2_within,
                    "r2_between": self.r2_between,
                    "r2_overall": self.r2_overall,
                    "n_obs": self.n_obs,
                    "n_units": self.n_units,
                    "n_periods": self.n_periods,
                }
            ]
        )


# ---------------------------------------------------------------------------
# ANALYZE results — distribution dynamics (giddy)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, repr=False)
class MarkovTransitionsResult(Interpretable):
    """Result of :func:`geometrics.analyze_markov_transitions`.

    ``df`` is the long panel with the discretized ``state`` per (entity, time); ``p``
    the K-by-K transition-probability matrix (labelled by ``states``) and ``counts``
    the raw transition counts. ``steady_state`` is the ergodic distribution and
    ``sojourn`` the expected time in each state. ``shorrocks`` / ``prais`` /
    ``bartholomew`` are mobility indices of ``p``.
    """

    df: pd.DataFrame
    p: pd.DataFrame
    counts: pd.DataFrame
    fig: go.Figure
    gt: GT
    states: tuple[str, ...]
    steady_state: pd.Series
    sojourn: pd.Series
    shorrocks: float
    prais: float
    bartholomew: float
    n_transitions: int
    k: int
    scheme: str
    var: str
    notes: tuple[str, ...] = ()

    def interpret(self, *, lang: str = "en") -> str:
        """Plain-language reading of persistence, mobility and the long-run mix."""
        from geometrics.pedagogy._interpret import interpret_markov_transitions

        return interpret_markov_transitions(self, lang=lang)

    def explain(self, *, lang: str = "en") -> Explainer:
        """Concept explainer for Markov transition analysis."""
        return _explain("markov_chains", lang=lang)

    def tidy(self) -> pd.DataFrame:
        """Return the transition-probability matrix as a tidy long frame."""
        long = self.p.melt(
            ignore_index=False, var_name="state_to", value_name="probability"
        ).reset_index(names="state_from")
        return long[["state_from", "state_to", "probability"]]


@dataclass(frozen=True, repr=False)
class SpatialMarkovResult(Interpretable):
    """Result of :func:`geometrics.analyze_spatial_markov`.

    ``df`` is the long panel with each entity's ``state`` and its neighbors'
    ``neighbor_state``; ``p_global`` the unconditional K-by-K matrix and
    ``p_conditional`` the tuple of m neighbor-conditioned matrices (``steady_states``
    stacks their ergodic distributions). ``lr_stat`` / ``q_stat`` (with p-values and
    ``dof``) test whether transition dynamics are homogeneous across neighbor classes —
    rejection means neighbors condition mobility.
    """

    df: pd.DataFrame
    p_global: pd.DataFrame
    p_conditional: tuple[pd.DataFrame, ...]
    steady_states: pd.DataFrame
    fig: go.Figure
    gt: GT
    lr_stat: float
    lr_p: float
    q_stat: float
    q_p: float
    dof: int
    k: int
    m: int
    relative: bool
    var: str
    w_spec: str
    notes: tuple[str, ...] = ()

    def interpret(self, *, lang: str = "en") -> str:
        """Plain-language reading of how neighbors condition transition dynamics."""
        from geometrics.pedagogy._interpret import interpret_spatial_markov

        return interpret_spatial_markov(self, lang=lang)

    def explain(self, *, lang: str = "en") -> Explainer:
        """Concept explainer for the spatial Markov chain."""
        return _explain("spatial_markov", lang=lang)


# ---------------------------------------------------------------------------
# ANALYZE results — regional inequality (PySAL inequality)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, repr=False)
class InequalityOverTimeResult(Interpretable):
    """Result of :func:`geometrics.analyze_inequality_over_time`.

    ``df`` holds one row per period with the requested measures (``gini``, ``theil``,
    ``cv``; plus ``gini_spatial`` and ``gini_spatial_p`` when a ``w`` enables the
    spatial Gini decomposition). ``gt`` / ``summary`` hold the per-measure log-trend
    table (``measure``, ``slope``, ``se``, ``pvalue``, ``r2``, ``converging``) —
    the inequality-narrative complement of σ-convergence.
    """

    df: pd.DataFrame
    fig: go.Figure
    gt: GT
    summary: pd.DataFrame
    models: list[Any]
    var: str
    n_periods: int
    n_units: int
    w_spec: str | None = None
    notes: tuple[str, ...] = ()

    def interpret(self, *, lang: str = "en") -> str:
        """Plain-language reading of the inequality level and trend."""
        from geometrics.pedagogy._interpret import interpret_inequality_over_time

        return interpret_inequality_over_time(self, lang=lang)

    def explain(self, *, lang: str = "en") -> Explainer:
        """Concept explainer for the Gini index."""
        return _explain("gini", lang=lang)

    def tidy(self) -> pd.DataFrame:
        """Return the per-measure trend table."""
        return self.summary


@dataclass(frozen=True, repr=False)
class TheilDecompositionResult(Interpretable):
    """Result of :func:`geometrics.analyze_theil_decomposition`.

    ``df`` holds one row per period (``time``, ``theil``, ``between``, ``within``,
    ``between_share``; plus ``p_between`` when permutation inference is requested).
    ``group`` is the partition column (e.g. states) with ``n_groups`` groups.
    """

    df: pd.DataFrame
    fig: go.Figure
    gt: GT
    group: str
    n_groups: int
    permutations: int
    var: str
    notes: tuple[str, ...] = ()

    def interpret(self, *, lang: str = "en") -> str:
        """Plain-language reading of the between/within inequality split."""
        from geometrics.pedagogy._interpret import interpret_theil_decomposition

        return interpret_theil_decomposition(self, lang=lang)

    def explain(self, *, lang: str = "en") -> Explainer:
        """Concept explainer for the Theil between/within decomposition."""
        return _explain("theil_decomposition", lang=lang)

    def tidy(self) -> pd.DataFrame:
        """Return the per-period decomposition frame."""
        return self.df


# ---------------------------------------------------------------------------
# ANALYZE results — local models (mgwr)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, repr=False)
class GWRResult(Interpretable):
    """Result of :func:`geometrics.analyze_gwr`.

    ``df`` holds one row per entity with the local coefficient, standard error and
    t-value per term, ``local_r2``, and a ``<term>_significant`` flag applying the
    multiple-testing-corrected threshold (``adj_alpha`` → ``critical_t``). ``figs``
    maps each term to its local-coefficient map (non-significant entities greyed);
    ``fig`` is the local-R² map. ``bw`` is the selected bandwidth (``fixed`` distance
    or adaptive neighbor count).
    """

    df: pd.DataFrame
    figs: dict[str, go.Figure]
    fig: go.Figure
    gt: GT
    bw: float
    fixed: bool
    kernel: str
    aicc: float
    r2: float
    adj_alpha: float
    critical_t: float
    model_obj: Any
    outcome: str
    covariates: tuple[str, ...]
    period: Any
    notes: tuple[str, ...] = ()

    def interpret(self, *, lang: str = "en") -> str:
        """Plain-language reading of where and how associations vary over space."""
        from geometrics.pedagogy._interpret import interpret_gwr

        return interpret_gwr(self, lang=lang)

    def explain(self, *, lang: str = "en") -> Explainer:
        """Concept explainer for geographically weighted regression."""
        return _explain("gwr", lang=lang)

    def tidy(self) -> pd.DataFrame:
        """Return the per-entity local-coefficient frame."""
        return self.df

    def glance(self) -> pd.DataFrame:
        """One-row model-level summary."""
        import pandas as pd

        return pd.DataFrame(
            [
                {
                    "bw": self.bw,
                    "fixed": self.fixed,
                    "kernel": self.kernel,
                    "aicc": self.aicc,
                    "r2": self.r2,
                    "adj_alpha": self.adj_alpha,
                    "critical_t": self.critical_t,
                    "n_obs": len(self.df),
                }
            ]
        )


@dataclass(frozen=True, repr=False)
class MGWRResult(Interpretable):
    """Result of :func:`geometrics.analyze_mgwr`.

    Like :class:`GWRResult` but multiscale: ``bw`` maps each term to its own
    bandwidth and ``gt_bw`` renders the bandwidth table. Variables are always
    z-standardized for MGWR, so local coefficients are on the standardized scale
    (recorded in ``notes``).
    """

    df: pd.DataFrame
    figs: dict[str, go.Figure]
    fig: go.Figure
    gt: GT
    gt_bw: GT
    bw: dict[str, float]
    kernel: str
    aicc: float
    r2: float
    adj_alpha: dict[str, float]
    critical_t: dict[str, float]
    model_obj: Any
    outcome: str
    covariates: tuple[str, ...]
    period: Any
    notes: tuple[str, ...] = ()

    def interpret(self, *, lang: str = "en") -> str:
        """Plain-language reading of the per-term operating scales and local patterns."""
        from geometrics.pedagogy._interpret import interpret_mgwr

        return interpret_mgwr(self, lang=lang)

    def explain(self, *, lang: str = "en") -> Explainer:
        """Concept explainer for multiscale GWR."""
        return _explain("mgwr", lang=lang)

    def tidy(self) -> pd.DataFrame:
        """Return the per-entity local-coefficient frame."""
        return self.df


# ---------------------------------------------------------------------------
# LEARN results
# ---------------------------------------------------------------------------


@dataclass(frozen=True, repr=False)
class SandboxResult(Interpretable):
    """Result of a ``geometrics.learn_*`` teaching sandbox.

    The ``learn_*`` functions simulate data from a known data-generating process so a
    learner can watch an estimator recover a planted parameter. ``df`` is the
    estimated-vs-truth comparison table, ``fig`` the headline figure, ``summary`` the
    scalar facts the demonstration turns on (planted values, estimates, errors), and
    ``topic`` the concept-explainer key the sandbox illustrates. ``data`` is the raw
    simulated frame the demonstration was built from, ready to re-analyse with the
    regular ``explore_*`` / ``analyze_*`` functions. ``w_spec`` describes the lattice
    weights for the spatial sandboxes (``None`` for the aspatial ones).
    """

    df: pd.DataFrame
    fig: go.Figure
    summary: dict[str, float]
    topic: str
    data: pd.DataFrame
    w_spec: str | None = None
    notes: tuple[str, ...] = ()

    def interpret(self, *, lang: str = "en") -> str:
        """Plain-language takeaway of the demonstration."""
        from geometrics.pedagogy._interpret import interpret_sandbox

        return interpret_sandbox(self, lang=lang)

    def explain(self, *, lang: str = "en") -> Explainer:
        """Concept explainer for the demonstrated topic."""
        return _explain(self.topic, lang=lang)

    def tidy(self) -> pd.DataFrame:
        """Return the estimated-vs-truth comparison table."""
        return self.df

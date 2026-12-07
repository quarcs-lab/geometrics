"""Plain-language interpretation for the spatial panel vertical (xsmle family).

Duck-typed against :class:`geometrics._types.SpatialPanelModelResult` (this module never
imports the result class): it reads the result's frames and scalars and returns Markdown
describing associations, never causal language.
"""

from __future__ import annotations

import math
from typing import Any

from geometrics.pedagogy._format import (
    effects_significance_sentence,
    fmt_num,
    significance_phrase,
)
from geometrics.pedagogy._interpret._shared import _ASSOC_NOTE

__all__ = ["interpret_spatial_panel_model"]

_MODEL_PHRASES = {
    "sar": "spatial lag (SAR)",
    "sdm": "spatial Durbin (SDM)",
    "sem": "spatial error (SEM)",
    "sdem": "spatial Durbin error (SDEM)",
    "sac": "spatial lag and error (SAC)",
    "ols": "non-spatial fixed-effects",
}
_FE_PHRASES = {
    "ind": "unit fixed effects",
    "time": "time fixed effects",
    "both": "unit and time (two-way) fixed effects",
}
_HORIZON_PHRASES = {
    "static": "",
    "short_run": " in the short run",
    "long_run": " in the long run",
}
_MAX_IMPACT_ROWS = 4


def _p_of(df: Any, eq: str, term: str) -> float:
    """p-value of the ``(equation, term)`` row of the tidy frame (NaN if absent)."""
    try:
        rows = df[(df["equation"] == eq) & (df["term"] == term)]
        if len(rows):
            return float(rows.iloc[0]["p"])
    except (KeyError, TypeError, ValueError):
        pass
    return float("nan")


def _z_p(est: float, se: float) -> float:
    """Two-sided normal p-value of ``est / se`` (NaN for a degenerate ``se``)."""
    if not (math.isfinite(est) and math.isfinite(se)) or se <= 0:
        return float("nan")
    z = abs(est / se)
    return 2.0 * (1.0 - 0.5 * (1.0 + math.erf(z / math.sqrt(2.0))))


def interpret_spatial_panel_model(result: Any, *, lang: str = "en") -> str:
    """Interpret a fitted spatial panel model: dependence, dynamics, impacts and tests.

    Parameters
    ----------
    result
        A spatial-panel result exposing ``df`` (equation/term/estimate/se/z/p),
        ``model``, ``fe_type``, ``leeyu``, ``dlag``, ``rho``, ``lam``, ``tau``, ``psi``,
        ``n_units``, ``n_periods``, ``outcome``, ``w_spec``, ``r2_within``, the
        optional ``impacts`` and ``wald`` frames and ``alpha``, the significance level
        of the impacts' significance sentence (default 0.05).
    lang
        Language code (only ``"en"`` is shipped).

    Returns
    -------
    str
        A Markdown reading of the estimates as associations.
    """
    model = str(getattr(result, "model", "sdm"))
    fe_type = str(getattr(result, "fe_type", "both"))
    dlag = int(getattr(result, "dlag", 0))
    outcome = str(getattr(result, "outcome", "the outcome"))
    df = getattr(result, "df", None)
    rho = float(getattr(result, "rho", float("nan")))
    lam = float(getattr(result, "lam", float("nan")))
    tau = float(getattr(result, "tau", float("nan")))
    psi = float(getattr(result, "psi", float("nan")))
    impacts = getattr(result, "impacts", None)
    wald = getattr(result, "wald", None)

    phrase = _MODEL_PHRASES.get(model, model)
    fe = _FE_PHRASES.get(fe_type, fe_type)
    if getattr(result, "leeyu", False):
        fe += " (Lee-Yu transformation)"
    kind = f"dynamic {phrase}" if dlag else phrase
    lines = [
        f"A **{kind}** panel model of **{outcome}** was estimated with {fe} on "
        f"{int(getattr(result, 'n_units', 0)):,} units over "
        f"{int(getattr(result, 'n_periods', 0))} periods "
        f"(weights: {getattr(result, 'w_spec', 'the spatial weights')}). The fixed "
        "effects absorb level differences between units"
        + (" and shocks common to all units in a period" if fe_type != "ind" else "")
        + ", so the estimates describe how deviations co-move."
    ]

    if dlag:
        bits = []
        if math.isfinite(tau):
            bits.append(
                f"persistence **τ = {fmt_num(tau)}** "
                f"({significance_phrase(_p_of(df, 'Main', 'tau (y, t-1)'))})"
            )
        if math.isfinite(psi):
            bits.append(
                f"diffusion from neighbors' past outcomes **ψ = {fmt_num(psi)}** "
                f"({significance_phrase(_p_of(df, 'Main', 'psi (Wy, t-1)'))})"
            )
        lines.append(
            "Over time, the model shows "
            + " and ".join(bits)
            + ". These are bias-corrected estimates ("
            + {
                "ind": "Yu, de Jong & Lee 2008",
                "time": "Lee & Yu 2010b",
                "both": "Yu, de Jong & Lee 2008; Lee & Yu 2010b",
            }.get(fe_type, "Yu, de Jong & Lee 2008")
            + ")."
        )
    if math.isfinite(rho):
        lines.append(
            f"Contemporaneous spatial dependence is **ρ = {fmt_num(rho)}** "
            f"({significance_phrase(_p_of(df, 'Spatial', 'rho'))}): a unit's outcome "
            + ("moves with" if rho > 0 else "moves opposite to")
            + " its neighbors' outcomes in the same period, so local differences "
            "propagate through the neighborhood multiplier."
        )
    if math.isfinite(lam):
        lines.append(
            f"The spatial error parameter is **λ = {fmt_num(lam)}** "
            f"({significance_phrase(_p_of(df, 'Spatial', 'lambda'))}): unmodeled "
            "shocks are spatially correlated across neighbors."
        )
    if model == "ols":
        lines.append(
            "No spatial parameter enters this baseline; compare its fit with the "
            "spatial specifications on the same sample."
        )

    if impacts is not None and len(impacts):
        alpha = float(getattr(result, "alpha", 0.05))
        for _, row in impacts.head(_MAX_IMPACT_ROWS).iterrows():
            horizon = _HORIZON_PHRASES.get(str(row.get("horizon", "static")), "")
            total = float(row["total"])
            lines.append(
                f"For **{row['term']}**{horizon}, a one-unit higher value is associated "
                f"with a direct change of {fmt_num(float(row['direct']))} in the same "
                f"unit's {outcome} and an indirect (spillover) change of "
                f"{fmt_num(float(row['indirect']))} summed across neighbors — a total "
                f"association of **{fmt_num(total)}** "
                f"({significance_phrase(_z_p(total, float(row['se_total'])))})."
            )
            effects = effects_significance_sentence(
                [
                    (key, float(row[key]), float(row[f"se_{key}"]))
                    for key in ("direct", "indirect", "total")
                ],
                alpha,
                noun="impact",
                context=f"**{row['term']}**{horizon}",
            )
            if effects:
                lines.append(effects)
        if len(impacts) > _MAX_IMPACT_ROWS:
            lines.append(
                f"(The remaining {len(impacts) - _MAX_IMPACT_ROWS} impact row(s) are "
                "in `result.impacts`.)"
            )
    elif model in ("sem", "ols"):
        lines.append(
            "This specification has no spillover multiplier, so each coefficient reads "
            "directly as the within-unit association."
        )

    if wald is not None and len(wald):
        verdicts = []
        for _, row in wald.iterrows():
            p = float(row["p"])
            verdicts.append(
                f"`{row['test']}` χ²({int(row['df'])}) = {fmt_num(float(row['statistic']))}, "
                + ("rejected" if p < 0.05 else "not rejected")
                + f" at 5% (p = {fmt_num(p, 3)})"
            )
        lines.append(
            "Restriction tests on the SDM: "
            + "; ".join(verdicts)
            + ". A rejected restriction means the simpler model (SAR, SLX or SEM) "
            "fits these data worse."
        )

    r2w = float(getattr(result, "r2_within", float("nan")))
    if math.isfinite(r2w):
        lines.append(
            f"Within R² = {fmt_num(r2w)} (squared correlation of the within-unit "
            "deviations with the model's reduced-form prediction)."
        )
    return "\n\n".join([*lines, _ASSOC_NOTE])

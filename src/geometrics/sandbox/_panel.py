"""Spatial-panel sandbox: common shocks masquerading as spillovers.

Simulates a fixed-effects spatial lag panel on a lattice with unit effects and common
period shocks that also move the regressor, then estimates it with
:func:`geometrics.analyze_spatial_panel_model` twice: unit effects only and two-way
effects.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from geometrics._theme import apply_default_layout, color_for
from geometrics._types import SandboxResult
from geometrics.sandbox._dgp import dense_w, lattice_w, spatial_panel
from geometrics.sandbox._validate import check_float, check_int

__all__ = ["learn_spatial_panel_effects"]

_SPECS = (("ind", "unit effects only"), ("both", "unit + time effects"))


def learn_spatial_panel_effects(
    *,
    side: int = 8,
    n_periods: int = 10,
    beta: float = 1.0,
    rho: float = 0.4,
    time_shock_sd: float = 1.0,
    noise: float = 0.5,
    seed: int = 0,
) -> SandboxResult:
    """Show how ignoring common shocks makes them look like spatial spillovers.

    Simulates ``y_t = rho W y_t + beta x_t + mu + gamma_t + eps_t`` on a lattice. The
    unit effects ``mu`` and the period shocks ``gamma_t`` both load on ``x``. A shock
    that hits every region at once moves each region together with its neighbours.
    A model with unit effects only therefore reads that co-movement as spatial
    dependence and overstates ``rho``. Adding time effects removes the common shock
    and recovers the planted ``rho``, ``beta`` and total impact ``beta / (1 - rho)``.
    Both fits use the Lee-Yu transformation, so the comparison isolates the choice of
    effects.

    Parameters
    ----------
    side
        Lattice side length (n = side²; queen contiguity, row-standardized).
    n_periods
        Number of periods T.
    beta
        Planted coefficient on ``x``.
    rho
        Planted spatial-lag parameter, |ρ| < 1.
    time_shock_sd
        Standard deviation of the common period shocks (0 removes them).
    noise
        Standard deviation of the idiosyncratic innovation.
    seed
        Random seed.

    Returns
    -------
    SandboxResult
        ``df`` (``quantity``, ``effects``, ``estimate``, ``se``, ``true``), ``fig``,
        ``summary``, ``topic`` and the simulated long panel in ``data``.

    Examples
    --------
    ```python
    import geometrics as gm

    res = gm.learn_spatial_panel_effects(time_shock_sd=1.5)
    res.df
    ```
    """
    from geometrics._validation import GeometricsWarning
    from geometrics.spatial_panel import analyze_spatial_panel_model

    func = "learn_spatial_panel_effects"
    side = check_int("side", side, minimum=5, func=func)
    n_periods = check_int("n_periods", n_periods, minimum=3, func=func)
    beta = check_float("beta", beta, func=func)
    rho = check_float("rho", rho, minimum=-1.0, maximum=1.0, inclusive=False, func=func)
    time_shock_sd = check_float("time_shock_sd", time_shock_sd, minimum=0.0, func=func)
    noise = check_float("noise", noise, minimum=0.0, inclusive=False, func=func)

    w, w_spec = lattice_w(side)
    ids = list(w.id_order)
    y, x, _, _ = spatial_panel(
        dense_w(w, ids),
        n_periods=n_periods,
        beta=(beta,),
        rho=rho,
        sigma=noise,
        time_sd=time_shock_sd,
        seed=seed,
    )
    n = len(ids)
    data = pd.DataFrame(
        {
            "unit": np.tile(ids, n_periods),
            "year": np.repeat(np.arange(1, n_periods + 1), n),
            "x": x[:, :, 0].ravel(),
            "y": y.ravel(),
        }
    )

    true_total = beta / (1.0 - rho)
    rows = []
    fits = {}
    for fe, label in _SPECS:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", GeometricsWarning)
            res = analyze_spatial_panel_model(
                data,
                "y",
                "x",
                w=w,
                model="sar",
                fe_type=fe,
                leeyu=True,
                vceeffects="dm",
                entity="unit",
                time="year",
            )
        fits[fe] = res
        coef = dict(
            zip(
                zip(res.df["equation"], res.df["term"], strict=True),
                res.df[["estimate", "se"]].to_numpy(dtype=float).tolist(),
                strict=True,
            )
        )
        assert res.impacts is not None
        total = res.impacts.iloc[0]
        rows += [
            ("rho", label, res.rho, coef[("Spatial", "rho")][1], rho),
            ("beta", label, *coef[("Main", "x")], beta),
            (
                "total impact",
                label,
                float(total["total"]),
                float(total["se_total"]),
                true_total,
            ),
        ]
    df = pd.DataFrame(rows, columns=["quantity", "effects", "estimate", "se", "true"])

    fig = go.Figure()
    for k, (_, label) in enumerate(_SPECS):
        sub = df[df["effects"] == label]
        fig.add_trace(
            go.Bar(
                x=sub["quantity"],
                y=sub["estimate"],
                error_y={"type": "data", "array": 1.96 * sub["se"], "visible": True},
                name=label,
                marker={"color": color_for(k)},
                customdata=np.column_stack([sub["se"], sub["true"]]),
                hovertemplate=(
                    "%{x}: %{y:.3f} (SE %{customdata[0]:.3f}; planted "
                    "%{customdata[1]:.3f})<extra>" + label + "</extra>"
                ),
            )
        )
    truth = df.drop_duplicates("quantity")
    fig.add_trace(
        go.Scatter(
            x=truth["quantity"],
            y=truth["true"],
            mode="markers",
            marker={"symbol": "line-ew", "size": 36, "line": {"width": 3}},
            marker_color=color_for(9),
            name="planted truth",
            hovertemplate="%{x}: planted %{y:.3f}<extra></extra>",
        )
    )
    apply_default_layout(
        fig,
        title="Common shocks look like spillovers until time effects absorb them",
        subtitle=(
            f"SAR panel on a {side}x{side} lattice, T = {n_periods}, planted "
            f"ρ = {rho:g}, β = {beta:g}, common-shock SD = {time_shock_sd:g}; 95% CIs"
        ),
        barmode="group",
        xaxis={"title": ""},
        yaxis={"title": "Estimate"},
    )

    ind, both = fits["ind"], fits["both"]
    summary = {
        "rho": float(rho),
        "beta": float(beta),
        "true_total": float(true_total),
        "time_shock_sd": float(time_shock_sd),
        "rho_ind": float(ind.rho),
        "rho_both": float(both.rho),
        "beta_ind": float(df.iloc[1]["estimate"]),
        "beta_both": float(df.iloc[4]["estimate"]),
        "total_ind": float(df.iloc[2]["estimate"]),
        "total_both": float(df.iloc[5]["estimate"]),
    }
    return SandboxResult(
        df=df,
        fig=fig,
        summary=summary,
        topic="spatial_panel_model",
        data=data,
        w_spec=w_spec,
        notes=(
            "Both fits use the Lee-Yu transformation; only the fixed effects differ.",
        ),
    )

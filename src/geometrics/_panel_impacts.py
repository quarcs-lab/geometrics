"""Direct, indirect and total impacts of fixed-effects spatial panel models.

Implements Table 2 of Belotti, Hughes & Piano Mortari (2017): for a regressor ``k``
with coefficient ``beta_k`` and spatial-lag coefficient ``theta_k`` the static impact
matrix is ``(I - rho W)^-1 (beta_k I + theta_k W)``. The direct impact is its mean
diagonal and the total impact its mean row sum; the indirect impact is the difference.
Dynamic models report short-run impacts with the same matrix and long-run impacts with
``((1 - tau) I - (rho + psi) W)^-1 (beta_k I + theta_k W)``, which equals
``(I - rho* W)^-1 (beta_k I + theta_k W) / (1 - tau)`` with
``rho* = (rho + psi) / (1 - tau)``. The SDEM's impacts are read straight off the
coefficients (direct ``beta_k``, indirect ``theta_k`` for a row-standardized ``W``).

Point impacts are evaluated analytically at the estimates. Standard errors come from
the delta method (numerical Jacobian) or from Monte-Carlo draws of the parameters from
``N(theta_hat, V_hat)``, discarding draws outside the stationary region. Parameters are
always located by their ``(equation, term)`` labels, never by position.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from geometrics._impacts import _exact_multipliers

__all__ = ["IMPACT_COLUMNS", "panel_impacts", "impact_values"]

IMPACT_COLUMNS = [
    "horizon",
    "term",
    "direct",
    "se_direct",
    "indirect",
    "se_indirect",
    "total",
    "se_total",
]


def _get(
    names: Sequence[tuple[str, str]], params: np.ndarray, eq: str, term: str
) -> np.ndarray:
    """Parameter column(s) for ``(eq, term)``; zeros when the model lacks it."""
    try:
        return params[..., list(names).index((eq, term))]
    except ValueError:
        return np.zeros(params.shape[:-1])


def _multipliers(w: np.ndarray, rho: np.ndarray, mean_diag_w: float, mean_row_w: float):
    """``(mean diag A, mean diag AW, mean rowsum A, mean rowsum AW)`` per rho value."""
    rho = np.atleast_1d(np.asarray(rho, dtype=float))
    if np.all(rho == 0.0):
        ones = np.ones_like(rho)
        return ones, ones * mean_diag_w, ones, ones * mean_row_w
    return _exact_multipliers(w, rho)


def impact_values(
    params: np.ndarray,
    names: Sequence[tuple[str, str]],
    w: np.ndarray,
    terms: Sequence[str],
    *,
    model: str,
    dynamic: bool,
) -> np.ndarray:
    """Impacts for one or many parameter vectors.

    ``params`` has shape ``(K,)`` or ``(R, K)``. Returns an array of shape
    ``(R, H, len(terms), 3)`` (``H = 2`` horizons for dynamic models, else 1) holding
    direct, indirect and total impacts.
    """
    p = np.atleast_2d(np.asarray(params, dtype=float))
    n_draw = p.shape[0]
    mean_diag_w = float(np.mean(np.diag(w)))
    mean_row_w = float(np.mean(w.sum(axis=1)))
    rho = (
        _get(names, p, "Spatial", "rho")
        if model in ("sar", "sdm", "sac")
        else np.zeros(n_draw)
    )
    horizons: list[tuple[np.ndarray, np.ndarray]] = [(rho, np.ones(n_draw))]
    if dynamic:
        tau = _get(names, p, "Main", "tau")
        psi = _get(names, p, "Main", "psi")
        horizons.append(((rho + psi) / (1.0 - tau), 1.0 / (1.0 - tau)))
    out = np.empty((n_draw, len(horizons), len(terms), 3))
    for h, (r, scale) in enumerate(horizons):
        md, mdw, tot, totw = _multipliers(w, r, mean_diag_w, mean_row_w)
        for j, term in enumerate(terms):
            beta = _get(names, p, "Main", term)
            theta = _get(names, p, "Wx", term)
            direct = scale * (beta * md + theta * mdw)
            total = scale * (beta * tot + theta * totw)
            out[:, h, j, 0] = direct
            out[:, h, j, 1] = total - direct
            out[:, h, j, 2] = total
    return out


def _stationary(
    p: np.ndarray,
    names: Sequence[tuple[str, str]],
    bounds: tuple[float, float],
    dynamic: bool,
) -> np.ndarray:
    """Mask of parameter draws inside the stationary region."""
    lo, hi = bounds
    keep = np.ones(p.shape[0], dtype=bool)
    for eq, term in (("Spatial", "rho"), ("Spatial", "lambda")):
        if (eq, term) in names:
            v = _get(names, p, eq, term)
            keep &= (v > lo) & (v < hi)
    if dynamic:
        tau = _get(names, p, "Main", "tau")
        rho = _get(names, p, "Spatial", "rho")
        psi = _get(names, p, "Main", "psi")
        keep &= tau < 1.0
        rho_star = (rho + psi) / np.where(tau < 1.0, 1.0 - tau, np.nan)
        keep &= (rho_star > lo) & (rho_star < hi)
    return keep


def panel_impacts(
    params: np.ndarray,
    vcov: np.ndarray,
    names: Sequence[tuple[str, str]],
    w: np.ndarray,
    terms: Sequence[str],
    *,
    model: str,
    dynamic: bool,
    bounds: tuple[float, float],
    method: str = "sim",
    nsim: int = 999,
    seed: int | None = 20250620,
) -> pd.DataFrame | None:
    """Tidy impact table (one row per horizon and term) or ``None`` when undefined.

    ``method`` is ``"dm"`` (delta method) or ``"sim"`` (Monte-Carlo standard errors from
    ``nsim`` stationary draws). Point impacts are always analytic at ``params``.
    """
    if model in ("sem", "ols"):
        return None
    point = impact_values(params, names, w, terms, model=model, dynamic=dynamic)[0]
    n_h, n_t, _ = point.shape
    if method == "dm":
        k = len(params)
        jac = np.empty((n_h * n_t * 3, k))
        for i in range(k):
            step = 1e-6 * max(abs(float(params[i])), 1.0)
            up = np.array(params, dtype=float)
            dn = np.array(params, dtype=float)
            up[i] += step
            dn[i] -= step
            f_up = impact_values(up, names, w, terms, model=model, dynamic=dynamic)[0]
            f_dn = impact_values(dn, names, w, terms, model=model, dynamic=dynamic)[0]
            jac[:, i] = ((f_up - f_dn) / (2 * step)).reshape(-1)
        cov = jac @ vcov @ jac.T
        se = np.sqrt(np.clip(np.diag(cov), 0.0, None)).reshape(n_h, n_t, 3)
    elif method == "sim":
        rng = np.random.default_rng(seed)
        vals, vecs = np.linalg.eigh((vcov + vcov.T) / 2)
        root = vecs * np.sqrt(np.clip(vals, 0.0, None))
        kept: list[np.ndarray] = []
        n_kept, tries = 0, 0
        while n_kept < nsim and tries < 20:
            draws = params + rng.standard_normal((nsim, len(params))) @ root.T
            draws = draws[_stationary(draws, names, bounds, dynamic)]
            kept.append(draws)
            n_kept += len(draws)
            tries += 1
        all_draws = np.vstack(kept)[:nsim]
        if len(all_draws) < nsim:
            import warnings

            from geometrics._validation import GeometricsWarning, find_stack_level

            warnings.warn(
                f"only {len(all_draws)} of {nsim} Monte-Carlo draws fell inside the "
                "stationary region; the impact standard errors rest on those draws"
                + (" (none: use vceeffects='dm')" if len(all_draws) < 2 else ""),
                GeometricsWarning,
                stacklevel=find_stack_level(),
            )
        if len(all_draws) < 2:
            se = np.full(point.shape, np.nan)
        else:
            sims = impact_values(
                all_draws, names, w, terms, model=model, dynamic=dynamic
            )
            se = sims.std(axis=0, ddof=1)
    else:
        raise ValueError(f"unknown impact standard-error method {method!r}")

    labels = ["short_run", "long_run"] if dynamic else ["static"]
    rows = []
    for h in range(n_h):
        for j, term in enumerate(terms):
            rows.append(
                {
                    "horizon": labels[h],
                    "term": term,
                    "direct": float(point[h, j, 0]),
                    "se_direct": float(se[h, j, 0]),
                    "indirect": float(point[h, j, 1]),
                    "se_indirect": float(se[h, j, 1]),
                    "total": float(point[h, j, 2]),
                    "se_total": float(se[h, j, 2]),
                }
            )
    return pd.DataFrame(rows, columns=IMPACT_COLUMNS)

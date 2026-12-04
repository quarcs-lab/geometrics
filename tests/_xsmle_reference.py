"""Test-side reference for Stata ``xsmle`` 1.4.5 conventions that geometrics does not adopt.

geometrics keeps the exact concentrated likelihood and the textbook bias correction. Two
xsmle conventions differ, and this module reproduces them so the parity tests can show
the engine's building blocks reproduce xsmle when fed xsmle's choices:

* **Time and two-way effects (static).** xsmle demeans the outcome first and applies
  ``W`` to the demeaned outcome inside the likelihood, while ``W X`` is formed on the raw
  regressors and then demeaned. :func:`xsmle_design` builds that design.
* **Dynamic bias correction.** xsmle forms ``(I - rho W)^-1`` and ``(I - B)^-1`` with a
  symmetric-matrix routine, which reads only one triangle (exact for symmetric ``W``).
  It also adds the unit-root term ``T m / (2 n (1 - rho))`` to every parameter and omits
  the Lee-Yu time-effects term. :func:`xsmle_bias_correction` reproduces this.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from geometrics._panel_ml import _Design, _flat, demean, spatial_lag

FIXTURES = Path(__file__).parent / "fixtures" / "xsmle"


# ---------------------------------------------------------------------------
# fixture readers
# ---------------------------------------------------------------------------


def read_w(name: str, ids: Sequence[object], *, file_order: bool = False) -> np.ndarray:
    """Dense ``W`` from an edge-list fixture.

    By default, rows and columns follow ``ids``. With ``file_order=True`` they follow
    the order of first appearance of the row ids in the file. That is the order of a
    Stata matrix passed to ``wmatrix()``, whatever the data's sort order.
    """
    edges = pd.read_csv(FIXTURES / name)
    order = list(dict.fromkeys(edges.iloc[:, 0])) if file_order else list(ids)
    pos = {v: i for i, v in enumerate(order)}
    w = np.zeros((len(order), len(order)))
    for r, c, v in edges.itertuples(index=False):
        w[pos[r], pos[c]] = v
    return w


def read_panel(
    name: str, idcol: str, tcol: str, ycol: str, xcols: Sequence[str]
) -> tuple[np.ndarray, np.ndarray, list[object], pd.DataFrame]:
    """Time-major ``(y, X, ids, frame)`` arrays from a panel fixture (ids ascending)."""
    d = pd.read_csv(FIXTURES / name)
    ids = sorted(d[idcol].unique().tolist())
    d = d.sort_values([tcol, idcol])
    n_t = d[tcol].nunique()
    y = d[ycol].to_numpy(dtype=float).reshape(n_t, len(ids))
    x = np.stack(
        [d[c].to_numpy(dtype=float).reshape(n_t, len(ids)) for c in xcols], axis=2
    )
    return y, x, ids, d


def estimates(run: str) -> pd.DataFrame:
    """Coefficient rows (``eq, term, b, se``) of one xsmle run, impact rows excluded."""
    est = pd.read_csv(FIXTURES / "estimates.csv")
    est = est[est["run"] == run]
    return est[~est["eq"].str.contains("_")].reset_index(drop=True)


def impacts(run: str) -> pd.DataFrame:
    """Impact rows (``eq`` = ``[SR_|LR_]Direct/Indirect/Total``) of one xsmle run."""
    est = pd.read_csv(FIXTURES / "estimates.csv")
    est = est[est["run"] == run]
    return est[est["eq"].str.contains("_")].reset_index(drop=True)


def scalars(run: str) -> dict[str, float]:
    """``e()`` scalars of one xsmle run."""
    s = pd.read_csv(FIXTURES / "scalars.csv")
    s = s[s["run"] == run]
    return dict(zip(s["name"], s["value"].astype(float), strict=True))


def converged(run: str) -> bool:
    """Whether xsmle reported convergence for ``run``."""
    runs = pd.read_csv(FIXTURES / "runs.csv")
    row = runs.loc[runs["name"] == run, "converged"]
    return bool(len(row)) and str(row.iloc[0]).strip() == "1"


# ---------------------------------------------------------------------------
# xsmle conventions
# ---------------------------------------------------------------------------


def xsmle_design(
    y: np.ndarray,
    x: np.ndarray,
    w: np.ndarray,
    *,
    model: str,
    fe_type: str,
) -> tuple[_Design, list[tuple[str, str]]]:
    """Static design with xsmle's time/two-way convention (demean, then lag ``y``)."""
    k = x.shape[2]
    n_t, n = y.shape
    y_d = demean(y, fe_type)
    cols = [demean(x[:, :, j], fe_type) for j in range(k)]
    names = [("Main", f"x{j}") for j in range(k)]
    if model in ("sdm", "sdem"):
        for j in range(k):
            cols.append(demean(spatial_lag(w, x[:, :, j]), fe_type))
            names.append(("Wx", f"x{j}"))
    z = np.stack(cols, axis=2)
    design = _Design(
        y=_flat(y_d),
        wy=_flat(spatial_lag(w, y_d)),
        wwy=_flat(spatial_lag(w, spatial_lag(w, y_d))),
        z=_flat(z),
        wz=_flat(spatial_lag(w, z)),
        eig=np.linalg.eigvals(w).astype(complex),
        n_lik=n * n_t,
        c_logdet=float(n_t),
        ly_time=False,
        has_rho=model in ("sar", "sdm", "sac"),
        has_lam=model in ("sem", "sdem", "sac"),
    )
    return design, names


def _upper_symmetric(a: np.ndarray) -> np.ndarray:
    return np.triu(a) + np.triu(a, 1).T


def xsmle_bias_correction(
    params: np.ndarray,
    names: Sequence[tuple[str, str]],
    w: np.ndarray,
    hess: np.ndarray,
    *,
    n_periods: int,
) -> tuple[np.ndarray, int]:
    """xsmle 1.4.5's ``_xsmle_bias_correction_dyn`` (reverse-engineered)."""
    n = w.shape[0]
    eye = np.eye(n)
    p = dict(zip(names, params, strict=True))
    tau = float(p.get(("Main", "tau"), 0.0))
    psi = float(p.get(("Main", "psi"), 0.0))
    rho = float(p[("Spatial", "rho")])
    sigma2 = float(p[("Variance", "sigma2_e")])
    s_inv = np.linalg.inv(_upper_symmetric(eye - rho * w))
    g = w @ s_inv
    a_mat = s_inv @ (tau * eye + psi * w)
    eigval, eigvec = np.linalg.eig(a_mat)
    big = eigval.real > 1.0 - 1.0 / n
    m = int(big.sum())
    if m:
        a_mat = (
            a_mat - (eigvec[:, big] * eigval[big]) @ np.linalg.inv(eigvec)[big, :]
        ).real
    ms = np.linalg.inv(_upper_symmetric(eye - a_mat)) @ s_inv
    idx = {nm: i for i, nm in enumerate(names)}
    a = np.zeros(len(params))
    if ("Main", "tau") in idx:
        a[idx[("Main", "tau")]] = np.trace(ms) / n
    if ("Main", "psi") in idx:
        a[idx[("Main", "psi")]] = np.trace(w @ ms) / n
    a[idx[("Spatial", "rho")]] = (
        tau * np.trace(g @ ms) + psi * np.trace(g @ w @ ms) + np.trace(g)
    ) / n
    a[idx[("Variance", "sigma2_e")]] = 1.0 / (2.0 * sigma2)
    if m:
        a += 0.5 * n_periods / (1.0 - rho) * m / n
    return params - n * np.linalg.solve(hess, a), m

"""Maximum-likelihood engine for fixed-effects spatial panel models (xsmle port).

This private module estimates the static and dynamic fixed-effects spatial panel models
of Belotti, Hughes & Piano Mortari (2017, *Stata Journal* 17(1)), the paper behind
Stata's ``xsmle``: SAR, SDM, SEM, SDEM (SEM plus spatially lagged regressors), SAC and
the non-spatial within baseline, with individual, time or two-way fixed effects, the
optional Lee & Yu (2010) transformation, and the Yu, de Jong & Lee (2008) bias-corrected
dynamic SAR/SDM.

Why not :mod:`spreg`? spreg 1.9 only covers individual-effects SAR/SEM panels: it has no
time or two-way effects, no Lee-Yu transformation, no SAC or dynamic panels, and no
cluster or Driscoll-Kraay variance. The likelihoods here are small (profile over one or
two spatial parameters, closed-form beta and sigma^2), so a dedicated numpy/scipy engine
keeps every convention auditable against genuine ``xsmle`` output
(``tests/fixtures/xsmle``).

Conventions (verified against xsmle 1.4.5):

* Data are stacked time-major: arrays have shape ``(T, n)`` or ``(T, n, p)`` with units
  in ``W`` row order. Spatial lags are taken on the raw data and the fixed-effects
  projection ``D`` is applied afterwards, which is the exact concentrated likelihood of
  the fixed effects (and the Lee-Yu orthonormal transformation in residual sums).
* The full log-likelihood is
  ``-N/2 ln(2 pi s2) + c [ln|I - rho W| + ln|I - lam W|] - e'e / (2 s2)`` with
  ``N = nT`` and ``c = T`` for the direct approach. Lee-Yu uses ``N = n(T-1)``,
  ``c = T-1`` for individual effects; ``N = (n-1)T`` and ``ln|I - rho W| - ln(1 - rho)``
  for time effects; and both adjustments for two-way effects.
* ``sigma2_e`` is a model parameter with its own standard error; the variance is the
  inverse observed information (OIM), the entity-clustered sandwich, or Driscoll-Kraay.
* Dynamic models drop the first period, estimate by QML treating ``y_{t-1}`` and
  ``W y_{t-1}`` as regressors, then bias-correct with ``H`` the observed Hessian (as xsmle
  does). Unit effects bring the Yu, de Jong & Lee (2008) term ``- n H^-1 a``; time effects
  bring the Lee & Yu (2010b) term ``- T H^-1 b`` (Elhorst's direct approach; xsmle 1.4.5
  omits it); two-way effects take both. The variance and log-likelihood are
  those of the uncorrected QML fit; fitted values, R-squared and fixed effects use the
  corrected coefficients (all as in xsmle).
* Fixed effects are the means of ``y - rho W y - Z beta`` (``Z`` holding lags, ``X`` and
  ``W X``): over periods for unit effects, over units for time effects. Two-way effects
  put the level in the unit effects and report the time effects as deviations.
  R-squared values are squared correlations of ``y`` with the reduced-form prediction
  ``(I - rho W)^-1 Z beta`` (within: unit-demeaned; between: unit means; overall: raw).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import optimize

__all__ = [
    "MODELS",
    "FE_TYPES",
    "PanelFit",
    "fit_spatial_panel",
    "dkraay_default_lags",
    "demean",
    "spatial_lag",
]

MODELS = ("sar", "sdm", "sem", "sdem", "sac", "ols")
FE_TYPES = ("ind", "time", "both")

#: Models with a spatially lagged outcome (rho) / spatially autocorrelated error (lambda).
_HAS_RHO = ("sar", "sdm", "sac")
_HAS_LAMBDA = ("sem", "sdem", "sac")
_LOG_2PI = math.log(2.0 * math.pi)


# ---------------------------------------------------------------------------
# array helpers
# ---------------------------------------------------------------------------


def spatial_lag(w: np.ndarray, a: np.ndarray) -> np.ndarray:
    """Apply ``W`` across the unit axis of a time-major ``(T, n[, p])`` array."""
    if a.ndim == 2:
        return a @ w.T
    return np.einsum("ij,tjp->tip", w, a)


def demean(a: np.ndarray, fe_type: str) -> np.ndarray:
    """Project out individual, time or two-way fixed effects from a ``(T, n[, p])`` array."""
    if fe_type == "ind":
        return a - a.mean(axis=0, keepdims=True)
    if fe_type == "time":
        return a - a.mean(axis=1, keepdims=True)
    if fe_type == "both":
        return (
            a
            - a.mean(axis=0, keepdims=True)
            - a.mean(axis=1, keepdims=True)
            + a.mean(axis=(0, 1), keepdims=True)
        )
    raise ValueError(f"unknown fe_type {fe_type!r}")


def _flat(a: np.ndarray) -> np.ndarray:
    """Flatten a time-major ``(T, n[, p])`` array to ``(T*n[, p])`` rows."""
    if a.ndim == 2:
        return a.reshape(-1)
    return a.reshape(-1, a.shape[-1])


# ---------------------------------------------------------------------------
# results
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PanelFit:
    """Estimates of one spatial panel model (private; wrapped by the public result).

    ``names`` are ``(equation, term)`` pairs in xsmle's layout: ``Main`` (dynamic lags
    ``tau``/``psi`` first, then the covariates), ``Wx`` (spatially lagged regressors),
    ``Spatial`` (``rho``/``lambda``) and ``Variance`` (``sigma2_e``). ``params`` and
    ``vcov`` follow that order. ``n_obs`` is the likelihood's sample size: ``n * T`` over
    the periods used (dynamic models drop the first period), smaller under the Lee-Yu
    transformation. ``unit_root`` counts eigenvalues of the dynamic multiplier at or above
    ``1 - 1/n`` (with unit effects, Yu, de Jong & Lee's unit-root adjustment was applied
    when positive).
    """

    names: tuple[tuple[str, str], ...]
    params: np.ndarray
    vcov: np.ndarray
    log_likelihood: float
    sigma2: float
    n_units: int
    n_periods: int
    n_obs: int
    converged: bool
    resid: np.ndarray
    alpha: np.ndarray | None
    time_effects: np.ndarray | None
    intercept: float
    r2_within: float
    r2_between: float
    r2_overall: float
    params_uncorrected: np.ndarray | None = None
    unit_root: int = 0

    def index(self, eq: str, term: str) -> int:
        """Position of the ``(eq, term)`` parameter (``KeyError`` when absent)."""
        try:
            return self.names.index((eq, term))
        except ValueError:
            raise KeyError(f"no parameter {eq}:{term} in the fitted model") from None

    def get(self, eq: str, term: str, default: float = float("nan")) -> float:
        """Value of the ``(eq, term)`` parameter or ``default`` when absent."""
        try:
            return float(self.params[self.index(eq, term)])
        except KeyError:
            return default


# ---------------------------------------------------------------------------
# likelihood
# ---------------------------------------------------------------------------


@dataclass
class _Design:
    """Transformed arrays of one estimation problem (flattened to ``T*n`` rows)."""

    y: np.ndarray  # D(y)
    wy: np.ndarray  # D(W y)
    wwy: np.ndarray  # D(W W y)
    z: np.ndarray  # D(Z), Z = [lags, X, W X_durbin]
    wz: np.ndarray  # D(W Z)
    eig: np.ndarray  # eigenvalues of W (complex)
    n_lik: int  # likelihood sample size
    c_logdet: float  # weight of the log-determinant terms
    ly_time: bool  # Lee-Yu time transformation: subtract ln(1 - rho)
    has_rho: bool
    has_lam: bool

    def logdet(self, a: float) -> tuple[float, float, float]:
        """Return ``(ld, ld', ld'')`` of ``c * [ln|I - aW| (- ln(1 - a))]``."""
        one = 1.0 - a * self.eig
        ld = np.log(one).sum().real
        d1 = (-(self.eig / one)).sum().real
        d2 = (-((self.eig / one) ** 2)).sum().real
        if self.ly_time:
            ld -= math.log(1.0 - a)
            d1 += 1.0 / (1.0 - a)
            d2 += 1.0 / (1.0 - a) ** 2
        c = self.c_logdet
        return c * ld, c * d1, c * d2


def _profile_parts(
    d: _Design, rho: float, lam: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Concentrated beta for given spatial parameters.

    Returns ``(beta, e, ystar_rho_part, zstar)`` where ``e = y* - Z* beta`` with
    ``y* = (y - lam wy) - rho (wy - lam wwy)`` and ``Z* = z - lam wz``.
    """
    ystar = (d.y - lam * d.wy) - rho * (d.wy - lam * d.wwy)
    zstar = d.z - lam * d.wz if lam != 0.0 else d.z
    if zstar.shape[1]:
        beta, *_ = np.linalg.lstsq(zstar, ystar, rcond=None)
        e = ystar - zstar @ beta
    else:
        beta = np.zeros(0)
        e = ystar
    return beta, e, d.wy - lam * d.wwy, zstar


def _profile_ll(d: _Design, rho: float, lam: float) -> float:
    """Concentrated (beta, sigma^2 profiled out) log-likelihood."""
    _, e, _, _ = _profile_parts(d, rho, lam)
    ssr = float(e @ e)
    ll = -0.5 * d.n_lik * (_LOG_2PI + math.log(ssr / d.n_lik) + 1.0)
    if d.has_rho:
        ll += d.logdet(rho)[0]
    if d.has_lam:
        ll += d.logdet(lam)[0]
    return ll


def _bounds(eig: np.ndarray) -> tuple[float, float]:
    """Open interval of spatial parameters keeping ``I - a W`` non-singular."""
    real = eig[np.abs(eig.imag) < 1e-10].real
    lo_eig = float(real.min()) if real.size else -1.0
    hi_eig = float(real.max()) if real.size else 1.0
    lo = 1.0 / lo_eig if lo_eig < 0 else -1e6
    hi = 1.0 / hi_eig if hi_eig > 0 else 1e6
    return lo, hi


def _optimize(d: _Design) -> tuple[float, float, bool]:
    """Maximize the profile likelihood over (rho, lambda)."""
    lo, hi = _bounds(d.eig)
    eps = 1e-7
    a, b = lo + eps * abs(lo), hi - eps * abs(hi)
    if d.has_rho and d.has_lam:

        def neg(v: np.ndarray) -> float:
            return -_profile_ll(d, float(v[0]), float(v[1]))

        best = None
        for start in ((0.0, 0.0), (0.4, 0.0), (0.0, 0.4), (0.4, 0.4), (-0.3, 0.3)):
            res = optimize.minimize(
                neg,
                np.array(start),
                method="L-BFGS-B",
                bounds=[(a, b), (a, b)],
                options={"ftol": 1e-15, "gtol": 1e-10, "maxiter": 2000},
            )
            if best is None or res.fun < best.fun:
                best = res
        assert best is not None
        rho, lam = (float(v) for v in best.x)
        rho, lam, ok = _newton_polish_2d(d, rho, lam, (a, b))
        return rho, lam, ok
    if d.has_rho or d.has_lam:

        def neg1(v: float) -> float:
            return -(_profile_ll(d, v, 0.0) if d.has_rho else _profile_ll(d, 0.0, v))

        res1 = optimize.minimize_scalar(
            neg1, bounds=(a, b), method="bounded", options={"xatol": 1e-13}
        )
        v = float(res1.x)
        ok = bool(res1.success) and (a + 1e-6 < v < b - 1e-6)
        return (v, 0.0, ok) if d.has_rho else (0.0, v, ok)
    return 0.0, 0.0, True


def _newton_polish_2d(
    d: _Design, rho: float, lam: float, box: tuple[float, float]
) -> tuple[float, float, bool]:
    """Refine a 2-D profile maximum with a few safeguarded Newton steps."""
    x = np.array([rho, lam])
    h = 1e-5

    def f(v: np.ndarray) -> float:
        return _profile_ll(d, float(v[0]), float(v[1]))

    for _ in range(20):
        g = np.zeros(2)
        hess = np.zeros((2, 2))
        f0 = f(x)
        for i in range(2):
            ei = np.eye(2)[i] * h
            fp, fm = f(x + ei), f(x - ei)
            g[i] = (fp - fm) / (2 * h)
            hess[i, i] = (fp - 2 * f0 + fm) / h**2
        ep = np.array([h, h])
        em = np.array([h, -h])
        hess[0, 1] = hess[1, 0] = (f(x + ep) - f(x + em) - f(x - em) + f(x - ep)) / (
            4 * h**2
        )
        try:
            step = -np.linalg.solve(hess, g)
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(step)):
            break
        t = 1.0
        accepted = None
        while t > 1e-4:
            cand = np.clip(x + t * step, box[0], box[1])
            if f(cand) >= f0 - 1e-12:
                accepted = cand
                break
            t /= 2
        if accepted is None:  # no step improves the likelihood: keep the current point
            break
        x = accepted
        if np.max(np.abs(t * step)) < 1e-11:
            break
    ok = bool(np.all((x > box[0] + 1e-6) & (x < box[1] - 1e-6)))
    return float(x[0]), float(x[1]), ok


def _score_hessian(
    d: _Design, beta: np.ndarray, rho: float, lam: float, sigma2: float
) -> tuple[np.ndarray, np.ndarray]:
    """Per-observation scores (``N x K``) and the analytic Hessian (``K x K``).

    Parameter order: ``beta``, ``rho`` (if any), ``lambda`` (if any), ``sigma2``. The
    log-determinant and the ``-N/2 ln sigma2`` terms are split equally over the
    ``T*n`` transformed observations.
    """
    rows = d.y.shape[0]
    zstar = d.z - lam * d.wz
    ystar = (d.y - lam * d.wy) - rho * (d.wy - lam * d.wwy)
    e = ystar - zstar @ beta
    q_rho = d.wy - lam * d.wwy  # -de/drho
    # -de/dlam = D(W r) with r = y - rho W y - Z beta (raw)
    q_lam = d.wy - rho * d.wwy - d.wz @ beta
    share_n = d.n_lik / rows
    cols: list[np.ndarray] = [zstar * (e / sigma2)[:, None]]
    k = zstar.shape[1]
    blocks = []
    if d.has_rho:
        _, d1, _ = d.logdet(rho)
        cols.append((d1 / rows + e * q_rho / sigma2)[:, None])
        blocks.append("rho")
    if d.has_lam:
        _, d1, _ = d.logdet(lam)
        cols.append((d1 / rows + e * q_lam / sigma2)[:, None])
        blocks.append("lam")
    cols.append((-share_n / (2 * sigma2) + e**2 / (2 * sigma2**2))[:, None])
    scores = np.hstack(cols)

    kk = scores.shape[1]
    hess = np.zeros((kk, kk))
    s2, s4 = sigma2, sigma2**2
    hess[:k, :k] = -(zstar.T @ zstar) / s2
    pos = k
    idx: dict[str, int] = {}
    for blk in blocks:
        idx[blk] = pos
        pos += 1
    isg = kk - 1
    if "rho" in idx:
        r = idx["rho"]
        hess[:k, r] = hess[r, :k] = -(zstar.T @ q_rho) / s2
        hess[r, r] = d.logdet(rho)[2] - float(q_rho @ q_rho) / s2
        hess[r, isg] = hess[isg, r] = -float(q_rho @ e) / s4
    if "lam" in idx:
        lm = idx["lam"]
        hess[:k, lm] = hess[lm, :k] = -(zstar.T @ q_lam + d.wz.T @ e) / s2
        hess[lm, lm] = d.logdet(lam)[2] - float(q_lam @ q_lam) / s2
        hess[lm, isg] = hess[isg, lm] = -float(q_lam @ e) / s4
    if "rho" in idx and "lam" in idx:
        r, lm = idx["rho"], idx["lam"]
        hess[r, lm] = hess[lm, r] = -(float(q_lam @ q_rho) + float(e @ d.wwy)) / s2
    hess[:k, isg] = hess[isg, :k] = -(zstar.T @ e) / s4
    hess[isg, isg] = d.n_lik / (2 * s4) - float(e @ e) / sigma2**3
    return scores, hess


def _full_ll(
    d: _Design, beta: np.ndarray, rho: float, lam: float, sigma2: float
) -> float:
    """Full log-likelihood at arbitrary parameters (used for parity checks)."""
    zstar = d.z - lam * d.wz
    ystar = (d.y - lam * d.wy) - rho * (d.wy - lam * d.wwy)
    e = ystar - zstar @ beta
    ll = -0.5 * d.n_lik * (_LOG_2PI + math.log(sigma2)) - float(e @ e) / (2 * sigma2)
    if d.has_rho:
        ll += d.logdet(rho)[0]
    if d.has_lam:
        ll += d.logdet(lam)[0]
    return ll


# ---------------------------------------------------------------------------
# variance estimators
# ---------------------------------------------------------------------------


def dkraay_default_lags(n_periods: int) -> int:
    """Default Bartlett lag truncation ``floor(4 (T/100)^(2/9))`` (as Stata's xtscc)."""
    return math.floor(4 * (n_periods / 100) ** (2 / 9))


def _vce(
    scores: np.ndarray,
    hess: np.ndarray,
    *,
    vce: str,
    n_units: int,
    n_periods: int,
    dkraay_lags: int | None,
) -> np.ndarray:
    """OIM, entity-clustered or Driscoll-Kraay covariance of the ML estimates."""
    hinv = np.linalg.inv(-hess)
    if vce == "oim":
        return hinv
    k = scores.shape[1]
    s = scores.reshape(n_periods, n_units, k)
    if vce == "cluster":
        g = s.sum(axis=0)  # (n_units, k)
        meat = g.T @ g
        factor = n_units / (n_units - 1)
        return factor * hinv @ meat @ hinv
    if vce == "dkraay":
        h = s.sum(axis=1)  # (T, k): cross-sectional sums per period
        lags = dkraay_default_lags(n_periods) if dkraay_lags is None else dkraay_lags
        meat = h.T @ h
        for j in range(1, lags + 1):
            wj = 1.0 - j / (lags + 1)
            gam = h[j:].T @ h[:-j]
            meat += wj * (gam + gam.T)
        return hinv @ meat @ hinv
    raise ValueError(f"unknown vce {vce!r}")


# ---------------------------------------------------------------------------
# design
# ---------------------------------------------------------------------------


@dataclass
class _Raw:
    """Untransformed arrays over the periods used (for fitted values and effects)."""

    y: np.ndarray  # (T, n)
    wy: np.ndarray  # (T, n)
    z: np.ndarray  # (T, n, k): [lags, X, W X_durbin]


def _build_design(
    y: np.ndarray,
    x: np.ndarray,
    w: np.ndarray,
    *,
    model: str,
    fe_type: str,
    leeyu: bool,
    dlag: int,
    names_x: Sequence[str],
    bmask: Sequence[bool],
    dmask: Sequence[bool],
) -> tuple[_Design, list[tuple[str, str]], _Raw]:
    """Build the transformed design; returns ``(design, names, raw arrays)``."""
    n_units = y.shape[1]
    k = x.shape[2]
    has_wx = model in ("sdm", "sdem")
    wy_raw = spatial_lag(w, y)
    cols = [x[:, :, j] for j in range(k) if bmask[j]]
    names: list[tuple[str, str]] = [("Main", names_x[j]) for j in range(k) if bmask[j]]
    if has_wx:
        for j in range(k):
            if dmask[j]:
                cols.append(spatial_lag(w, x[:, :, j]))
                names.append(("Wx", names_x[j]))

    if dlag:
        lag_cols: list[np.ndarray] = []
        lag_names: list[tuple[str, str]] = []
        if dlag in (1, 3):
            lag_cols.append(y[:-1])
            lag_names.append(("Main", "tau"))
        if dlag in (2, 3):
            lag_cols.append(wy_raw[:-1])
            lag_names.append(("Main", "psi"))
        y_use, wy_use = y[1:], wy_raw[1:]
        cols = lag_cols + [c[1:] for c in cols]
        names = lag_names + names
    else:
        y_use, wy_use = y, wy_raw
    n_periods = y_use.shape[0]

    z_raw = np.stack(cols, axis=2) if cols else np.zeros((n_periods, n_units, 0))
    wz_raw = spatial_lag(w, z_raw) if z_raw.shape[2] else z_raw
    wwy_raw = spatial_lag(w, wy_use)

    if leeyu:
        n_lik = {
            "ind": n_units * (n_periods - 1),
            "time": (n_units - 1) * n_periods,
            "both": (n_units - 1) * (n_periods - 1),
        }[fe_type]
        c_logdet = float(n_periods - 1 if fe_type in ("ind", "both") else n_periods)
        ly_time = fe_type in ("time", "both")
    else:
        n_lik = n_units * n_periods
        c_logdet = float(n_periods)
        ly_time = False

    d = _Design(
        y=_flat(demean(y_use, fe_type)),
        wy=_flat(demean(wy_use, fe_type)),
        wwy=_flat(demean(wwy_raw, fe_type)),
        z=_flat(demean(z_raw, fe_type)),
        wz=_flat(demean(wz_raw, fe_type)),
        eig=np.linalg.eigvals(w).astype(complex),
        n_lik=n_lik,
        c_logdet=c_logdet,
        ly_time=ly_time,
        has_rho=model in _HAS_RHO,
        has_lam=model in _HAS_LAMBDA,
    )
    return d, names, _Raw(y=y_use, wy=wy_use, z=z_raw)


_FE_WORDS = {"ind": "unit", "time": "time", "both": "unit and time"}


def _describe_term(name: tuple[str, str]) -> str:
    eq, term = name
    if (eq, term) == ("Main", "tau"):
        return "the lagged outcome y(t-1)"
    if (eq, term) == ("Main", "psi"):
        return "the lagged spatial lag Wy(t-1)"
    if eq == "Wx":
        return f"the spatial lag of {term!r} (W x)"
    return f"covariate {term!r}"


def _check_identified(
    d: _Design,
    raw: _Raw,
    names: Sequence[tuple[str, str]],
    *,
    fe_type: str,
    func: str = "",
) -> None:
    """Raise ``ValueError`` when a regressor is absorbed by the effects or collinear.

    A column is absorbed when the fixed-effects transformation leaves less than 1e-8 of
    its (centered) norm. A column is collinear when, after standardizing, less than
    1e-8 of it is left once the earlier columns are projected out (modified
    Gram-Schmidt, applied twice). Either way the coefficients are not identified, and
    the likelihood would return arbitrary estimates with exploding standard errors.
    """
    prefix = f"{func}: " if func else ""
    k = d.z.shape[1]
    if not k:
        return
    raw_flat = _flat(raw.z)
    absorbed, collinear = [], []
    basis: list[np.ndarray] = []
    for j in range(k):
        centered = raw_flat[:, j] - raw_flat[:, j].mean()
        scale = float(np.linalg.norm(centered))
        col = d.z[:, j]
        size = float(np.linalg.norm(col))
        if scale == 0.0 or size <= 1e-8 * scale:
            absorbed.append(names[j])
            continue
        v = col / size
        for _ in range(2):
            for q in basis:
                v = v - (q @ v) * q
        left = float(np.linalg.norm(v))
        if left <= 1e-8:
            collinear.append(names[j])
        else:
            basis.append(v / left)
    if absorbed:
        what = ", ".join(_describe_term(nm) for nm in absorbed)
        raise ValueError(
            f"{prefix}{what}: no variation left after removing the "
            f"{_FE_WORDS[fe_type]} fixed effects in the estimation sample (it is "
            "absorbed by them); drop it from the model"
        )
    if collinear:
        what = ", ".join(_describe_term(nm) for nm in collinear)
        hint = ""
        if any(eq == "Wx" for eq, _ in collinear):
            hint = (
                " (a covariate that varies only over time has W x = x under "
                "row-standardized weights; leave it out of durbin=)"
            )
        raise ValueError(
            f"{prefix}{what}: perfectly collinear with the other regressors after "
            f"removing the {_FE_WORDS[fe_type]} fixed effects{hint}"
        )


# ---------------------------------------------------------------------------
# dynamic bias correction
# ---------------------------------------------------------------------------


def _dynamic_bias_correction(
    params: np.ndarray,
    names: Sequence[tuple[str, str]],
    w: np.ndarray,
    hess: np.ndarray,
    *,
    n_periods: int,
    fe_type: str,
) -> tuple[np.ndarray, int]:
    """Bias-corrected QML estimates of a dynamic SAR/SDM and the unit-root count.

    Yu, de Jong & Lee (2008): ``theta - n H^-1 a`` with
    ``a_tau = tr((I - B)^-1 S^-1)/n``, ``a_psi = tr(W (I - B)^-1 S^-1)/n``,
    ``a_rho = [tau tr(G (I - B)^-1 S^-1) + psi tr(G W (I - B)^-1 S^-1) + tr(G)]/n`` and
    ``a_sigma2 = 1/(2 sigma2)``, where ``S = I - rho W``, ``G = W S^-1``,
    ``A = S^-1 (tau I + psi W)`` and ``B`` removes the eigenvalues of ``A`` at or above
    ``1 - 1/n``. When there are ``m`` such eigenvalues, ``T m / (2 n (1 - rho))`` is added
    to the ``tau``, ``psi`` and ``rho`` entries. This ``O(1/T)`` term comes from the unit
    effects, so it applies to ``"ind"`` and ``"both"``. Time effects (``"time"``/``"both"``)
    add the ``O(1/n)`` Lee & Yu (2010b) term ``- T H^-1 b`` with ``b_rho = 1'G1/n`` and
    ``b_sigma2 = 1/(2 sigma2)``. Estimating the period means removes
    ``tr(G 11'/n) = 1'G1/n`` from the expected score of ``rho``. That equals
    ``1/(1 - rho)`` (Elhorst's direct-approach code, ``sar_jihai_time``) only when
    every row of ``W`` sums to one. The general form keeps the correction right for
    binary or other weights, and for row-standardized weights with islands. With
    time effects only there is no within-unit demeaning and hence no Nickell-type bias,
    so only the ``b`` term applies. A Monte Carlo on a 7x7 lattice (T = 8) confirmed it:
    adding the ``a`` term there pushes the bias of ``tau`` from about 0 to +0.10.
    ``m`` is returned as a diagnostic in every case.
    """
    n = w.shape[0]
    eye = np.eye(n)
    idx = {nm: i for i, nm in enumerate(names)}
    p = dict(zip(names, params, strict=True))
    tau = float(p.get(("Main", "tau"), 0.0))
    psi = float(p.get(("Main", "psi"), 0.0))
    rho = float(p[("Spatial", "rho")])
    sigma2 = float(p[("Variance", "sigma2_e")])

    s_inv = np.linalg.inv(eye - rho * w)
    g = w @ s_inv
    a_mat = s_inv @ (tau * eye + psi * w)
    eigval, eigvec = np.linalg.eig(a_mat)
    big = eigval.real >= 1.0 - 1.0 / n
    m = int(big.sum())
    if m:
        b_mat = (
            a_mat - (eigvec[:, big] * eigval[big]) @ np.linalg.inv(eigvec)[big, :]
        ).real
    else:
        b_mat = a_mat
    ms = np.linalg.solve(eye - b_mat, s_inv)  # (I - B)^-1 S^-1

    a = np.zeros(len(params))
    dyn_slots = [idx[("Spatial", "rho")]]
    if ("Main", "tau") in idx:
        a[idx[("Main", "tau")]] = np.trace(ms) / n
        dyn_slots.append(idx[("Main", "tau")])
    if ("Main", "psi") in idx:
        a[idx[("Main", "psi")]] = np.trace(w @ ms) / n
        dyn_slots.append(idx[("Main", "psi")])
    a[idx[("Spatial", "rho")]] = (
        tau * np.trace(g @ ms) + psi * np.trace(g @ w @ ms) + np.trace(g)
    ) / n
    a[idx[("Variance", "sigma2_e")]] = 1.0 / (2.0 * sigma2)
    if m:
        a[dyn_slots] += 0.5 * n_periods / (1.0 - rho) * m / n
    corrected = np.asarray(params, dtype=float).copy()
    if fe_type in ("ind", "both"):
        corrected = corrected - n * np.linalg.solve(hess, a)

    if fe_type in ("time", "both"):
        b = np.zeros(len(params))
        b[idx[("Spatial", "rho")]] = float(g.sum()) / n  # 1'G1/n
        b[idx[("Variance", "sigma2_e")]] = 1.0 / (2.0 * sigma2)
        corrected = corrected - n_periods * np.linalg.solve(hess, b)
    return corrected, m


# ---------------------------------------------------------------------------
# post-estimation
# ---------------------------------------------------------------------------


def _corr2(a: np.ndarray, b: np.ndarray) -> float:
    """Squared Pearson correlation (``nan`` when either side is constant)."""
    a, b = a.ravel(), b.ravel()
    if np.std(a) == 0.0 or np.std(b) == 0.0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1] ** 2)


def _post_estimation(
    raw: _Raw,
    w: np.ndarray,
    beta: np.ndarray,
    rho: float,
    *,
    fe_type: str,
) -> tuple[np.ndarray | None, np.ndarray | None, float, tuple[float, float, float]]:
    """Return the fixed effects ``(alpha, time_effects, intercept)`` and R2 (w, b, o)."""
    zb = raw.z @ beta if raw.z.shape[2] else np.zeros_like(raw.y)
    r = raw.y - rho * raw.wy - zb
    level = float(r.mean())
    alpha: np.ndarray | None = None
    gamma: np.ndarray | None = None
    if fe_type == "ind":
        alpha = r.mean(axis=0)
    elif fe_type == "time":
        gamma = r.mean(axis=1)
    else:
        alpha = r.mean(axis=0)
        gamma = r.mean(axis=1) - level

    fitted = zb if rho == 0.0 else np.linalg.solve(np.eye(w.shape[0]) - rho * w, zb.T).T
    r2 = (
        _corr2(demean(raw.y, "ind"), demean(fitted, "ind")),
        _corr2(raw.y.mean(axis=0), fitted.mean(axis=0)),
        _corr2(raw.y, fitted),
    )
    return alpha, gamma, level, r2


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------


def fit_spatial_panel(
    y: np.ndarray,
    x: np.ndarray,
    w: np.ndarray,
    *,
    model: str,
    fe_type: str = "both",
    leeyu: bool = False,
    dlag: int = 0,
    x_names: Sequence[str],
    beta_mask: Sequence[bool] | None = None,
    durbin_mask: Sequence[bool] | None = None,
    vce: str = "oim",
    dkraay_lags: int | None = None,
    func: str = "",
) -> PanelFit:
    """Estimate a fixed-effects spatial panel model by (quasi) maximum likelihood.

    Parameters
    ----------
    y
        Outcome, time-major ``(T, n)`` with units in ``w`` row order.
    x
        Regressors ``(T, n, k)`` (no constant).
    w
        Dense ``(n, n)`` spatial weights.
    model, fe_type, leeyu, dlag
        Specification (see :data:`MODELS`, :data:`FE_TYPES`). ``dlag`` is 0 (static),
        1 (``tau y_{t-1}``), 2 (``psi W y_{t-1}``) or 3 (both); sar/sdm only.
    x_names
        Names of the ``k`` regressors.
    beta_mask
        Which regressors enter un-lagged (``False`` for spatial-lag-only regressors).
        Defaults to all.
    durbin_mask
        Which regressors enter spatially lagged in ``sdm``/``sdem``. Defaults to all.
    vce
        ``"oim"``, ``"cluster"`` (by unit) or ``"dkraay"``.
    dkraay_lags
        Bartlett lag truncation for Driscoll-Kraay (default ``floor(4 (T/100)^(2/9))``).
    func
        Caller name for error messages.

    Raises
    ------
    ValueError
        When a regressor is absorbed by the fixed effects or perfectly collinear with
        the others in the estimation sample.
    """
    model = model.lower()
    if model not in MODELS:
        raise ValueError(f"unknown model {model!r}")
    if fe_type not in FE_TYPES:
        raise ValueError(f"unknown fe_type {fe_type!r}")
    if dlag not in (0, 1, 2, 3):
        raise ValueError("dlag must be 0, 1, 2 or 3")
    if dlag and model not in ("sar", "sdm"):
        raise ValueError(
            "dynamic terms (dlag > 0) are available for model='sar' or 'sdm'"
        )
    if dlag and leeyu:
        raise ValueError("the Lee-Yu transformation is not available with dlag > 0")
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    w = np.asarray(w, dtype=float)
    n_units = y.shape[1]
    k = x.shape[2]
    names_x = list(x_names)
    bmask = [True] * k if beta_mask is None else [bool(v) for v in beta_mask]
    dmask = [True] * k if durbin_mask is None else [bool(v) for v in durbin_mask]
    has_rho = model in _HAS_RHO
    has_lam = model in _HAS_LAMBDA

    d, names, raw = _build_design(
        y,
        x,
        w,
        model=model,
        fe_type=fe_type,
        leeyu=leeyu,
        dlag=dlag,
        names_x=names_x,
        bmask=bmask,
        dmask=dmask,
    )
    _check_identified(d, raw, names, fe_type=fe_type, func=func)
    n_periods = raw.y.shape[0]
    rho, lam, ok = _optimize(d)
    beta, e, _, _ = _profile_parts(d, rho, lam)
    sigma2 = float(e @ e) / d.n_lik
    ll = _full_ll(d, beta, rho, lam, sigma2)

    scores, hess = _score_hessian(d, beta, rho, lam, sigma2)
    vcov = _vce(
        scores,
        hess,
        vce=vce,
        n_units=n_units,
        n_periods=n_periods,
        dkraay_lags=dkraay_lags,
    )
    params_list = list(beta)
    if has_rho:
        params_list.append(rho)
        names.append(("Spatial", "rho"))
    if has_lam:
        params_list.append(lam)
        names.append(("Spatial", "lambda"))
    params_list.append(sigma2)
    names.append(("Variance", "sigma2_e"))
    params = np.asarray(params_list, dtype=float)

    uncorrected: np.ndarray | None = None
    unit_root = 0
    if dlag:
        uncorrected = params
        params, unit_root = _dynamic_bias_correction(
            params, names, w, hess, n_periods=n_periods, fe_type=fe_type
        )
    kz = len(beta)
    beta_c = params[:kz]
    rho_c = float(params[names.index(("Spatial", "rho"))]) if has_rho else 0.0
    alpha, gamma, level, r2 = _post_estimation(raw, w, beta_c, rho_c, fe_type=fe_type)
    if dlag:  # residuals at the corrected estimates (no lambda in dynamic models)
        e = d.y - rho_c * d.wy - d.z @ beta_c
    resid = e.reshape(n_periods, n_units)

    return PanelFit(
        names=tuple(names),
        params=params,
        vcov=vcov,
        log_likelihood=ll,
        sigma2=float(params[-1]),
        n_units=n_units,
        n_periods=n_periods,
        n_obs=d.n_lik,
        converged=ok,
        resid=resid,
        alpha=alpha,
        time_effects=gamma,
        intercept=level,
        r2_within=r2[0],
        r2_between=r2[1],
        r2_overall=r2[2],
        params_uncorrected=uncorrected,
        unit_root=unit_root,
    )

"""Independent matrix checks for the exact SDM impacts and their uncertainty."""

from types import SimpleNamespace

import numpy as np
import pytest

from geometrics._impacts import _exact_multipliers, mc_impacts
from geometrics._validation import GeometricsWarning


def test_exact_multipliers_allow_islands_and_nonsymmetric_weights():
    w = np.array([[0, 0.5, 0.5, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 0, 0]])
    eye = np.eye(len(w))
    rhos = np.array([-0.3, 0, 0.45])
    expected = []
    for rho in rhos:
        a = np.linalg.solve(eye - rho * w, eye)
        aw = a @ w
        expected.append([np.trace(a), np.trace(aw), a.sum(), aw.sum()])
    np.testing.assert_allclose(
        np.array(_exact_multipliers(w, rhos)).T, np.array(expected) / len(w), atol=1e-12
    )


def test_exact_mc_uses_full_joint_covariance():
    w = np.array([[0, 0.5, 0.5], [1, 0, 0], [1, 0, 0]])
    betas = np.array([0, -0.3, 0.2, 0.4])
    chol = np.array(
        [[0.01, 0, 0, 0], [0, 0.03, 0, 0], [0, 0.015, 0.02, 0], [0, -0.012, 0.01, 0.03]]
    )
    vm = chol @ chol.T
    model = SimpleNamespace(
        betas=betas,
        vm=vm,
        name_x=["CONSTANT", "x", "W_x", "W_growth"],
        name_y="growth",
        rho=betas[-1],
    )
    out = mc_impacts(
        model, w, ["x"], has_slx=True, method="exact", n_draws=300, seed=19
    )
    simulated = np.random.default_rng(19).multivariate_normal(betas, vm, size=300)
    eye = np.eye(len(w))
    values = []
    for _, b, theta, rho in simulated:
        s = np.linalg.solve(eye - rho * w, b * eye + theta * w)
        direct, total = np.trace(s) / len(w), s.sum() / len(w)
        values.append((direct, total - direct, total))
    np.testing.assert_allclose(
        out.loc[0, ["se_direct", "se_indirect", "se_total"]].to_numpy(float),
        np.std(values, axis=0, ddof=1),
    )


def test_exact_mc_withholds_near_boundary_inference():
    w = np.array([[0, 1], [1, 0]])
    model = SimpleNamespace(
        betas=np.array([0, -0.3, 0.2, 0.99]),
        vm=np.diag([0.01, 0.01, 0.01, 0.05]),
        name_x=["CONSTANT", "x", "W_x", "W_growth"],
        name_y="growth",
        rho=0.99,
    )
    with pytest.warns(GeometricsWarning, match="withholding"):
        result = mc_impacts(
            model, w, ["x"], has_slx=True, method="exact", n_draws=300, seed=19
        )
    assert result.loc[0, ["se_direct", "se_indirect", "se_total"]].isna().all()
    assert result.loc[0, ["direct", "indirect", "total"]].notna().all()

"""Deprecated spellings keep working for one release, loudly, then go away.

The helpers in :mod:`geometrics._deprecation` are exercised here directly; the
renamed public arguments (model names, ``vce``/``nsim``/``vceeffects``, beta's
``weights=``) have their own tests next to the functions they belong to.
"""

from __future__ import annotations

import inspect
import pickle
import subprocess
import sys
import textwrap
import warnings

import pytest

import geometrics as gm
from geometrics._deprecation import (
    REMOVAL_VERSION,
    DeprecatedKeyDict,
    renamed_kwargs,
    renamed_value,
)


@renamed_kwargs(nsim="n_draws")
def _toy(x: int, *, n_draws: int = 10) -> int:
    return x + n_draws


def test_removal_message_names_the_release():
    with pytest.warns(
        gm.GeometricsDeprecationWarning,
        match=f"removed in geometrics {REMOVAL_VERSION}",
    ):
        assert _toy(1, nsim=5) == 6


def test_new_name_is_silent_and_signature_shows_only_new_names():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _toy(1, n_draws=5) == 6
    params = inspect.signature(_toy).parameters
    assert "n_draws" in params and "nsim" not in params
    assert _toy.__deprecated_kwargs__ == {"nsim": "n_draws"}  # type: ignore[attr-defined]


def test_old_and_new_together_is_a_type_error():
    with pytest.raises(TypeError, match="both nsim="):
        _toy(1, nsim=5, n_draws=5)


def test_warning_points_at_the_callers_line():
    with pytest.warns(gm.GeometricsDeprecationWarning) as record:
        _toy(1, nsim=2)
    assert record[0].filename == __file__


def test_warning_is_a_future_warning_and_a_geometrics_warning():
    assert issubclass(gm.GeometricsDeprecationWarning, FutureWarning)
    assert issubclass(gm.GeometricsDeprecationWarning, gm.GeometricsWarning)
    assert not issubclass(gm.GeometricsDeprecationWarning, DeprecationWarning)


def test_renamed_value_maps_and_warns():
    aliases = {"durbin": "sdm"}
    with pytest.warns(gm.GeometricsDeprecationWarning, match="model='durbin'"):
        assert renamed_value("durbin", aliases, arg="model", func="f") == "sdm"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert renamed_value("sdm", aliases, arg="model", func="f") == "sdm"
        assert renamed_value(None, aliases, arg="model", func="f") is None


def test_deprecated_key_dict_answers_to_old_keys():
    d = DeprecatedKeyDict(
        {"n_draws": 999}, aliases={"nsim": "n_draws"}, owner="options"
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert d["n_draws"] == 999 and "n_draws" in d and list(d) == ["n_draws"]
    with pytest.warns(gm.GeometricsDeprecationWarning, match=r"options\['nsim'\]"):
        assert d["nsim"] == 999
    with pytest.warns(gm.GeometricsDeprecationWarning):
        assert d.get("nsim") == 999
    with pytest.warns(gm.GeometricsDeprecationWarning):
        assert "nsim" in d
    assert d.get("missing", 3) == 3
    # Round-trip of an object built in this test (results get pickled by joblib/Streamlit).
    clone = pickle.loads(pickle.dumps(d))
    assert clone == d and isinstance(clone, DeprecatedKeyDict)
    with pytest.warns(gm.GeometricsDeprecationWarning):
        assert clone["nsim"] == 999


def test_warning_is_visible_without_any_filter():
    """FutureWarning is shown by default (DeprecationWarning would be hidden)."""
    code = textwrap.dedent(
        """
        from geometrics._deprecation import renamed_kwargs

        @renamed_kwargs(old="new")
        def f(*, new=1):
            return new

        f(old=2)
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert "GeometricsDeprecationWarning" in proc.stderr
    assert f"removed in geometrics {REMOVAL_VERSION}" in proc.stderr


def test_aliases_are_removed_on_schedule():
    """Fail the release that should have deleted the aliases (grep REMOVED IN)."""

    def _v(s: str) -> tuple[int, ...]:
        return tuple(int(p) for p in s.split(".")[:3])

    assert _v(gm.__version__) < _v(REMOVAL_VERSION), (
        f"geometrics {gm.__version__} >= {REMOVAL_VERSION}: delete every alias tagged "
        f"'# REMOVED IN {REMOVAL_VERSION}' and geometrics._deprecation's users"
    )


def test_public_renames_are_registered():
    """Every deprecated keyword maps onto a real parameter of its function."""
    import inspect

    expected = {
        "analyze_spatial_panel_model": {
            "vce": "vcov",
            "nsim": "n_draws",
            "vceeffects": "impacts_vcov",
        },
        "analyze_beta_convergence": {"weights": "w"},
    }
    for name, renames in expected.items():
        fn = getattr(gm, name)
        assert fn.__deprecated_kwargs__ == renames
        params = inspect.signature(fn).parameters
        for old, new in renames.items():
            assert new in params and old not in params

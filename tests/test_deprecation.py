"""Deprecated spellings keep working for one release, loudly, then go away.

The helpers in :mod:`geometrics._deprecation` are exercised here directly, on toy
functions: no public alias is registered since 0.2.3 removed the 0.2.2 renames (model
names, ``vce``/``nsim``/``vceeffects``, beta's ``weights=``), whose refusal is tested
next to the functions they belonged to.
"""

from __future__ import annotations

import inspect
import pickle
import re
import subprocess
import sys
import textwrap
import warnings
from pathlib import Path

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


_ROOT = Path(__file__).resolve().parents[1]
_TAG = re.compile(r"# REMOVED IN (\d+(?:\.\d+)+)")


def _v(s: str) -> tuple[int, ...]:
    return tuple(int(p) for p in s.split(".")[:3])


def _removal_tags() -> list[tuple[str, str]]:
    """Every ``# REMOVED IN <version>`` tag in the package and its tests."""
    tags = []
    for folder in ("src", "tests"):
        for path in sorted((_ROOT / folder).rglob("*.py")):
            text = path.read_text(encoding="utf-8")
            for n, line in enumerate(text.splitlines(), 1):
                match = _TAG.search(line)
                if match:
                    tags.append((f"{path.relative_to(_ROOT)}:{n}", match.group(1)))
    return tags


def test_aliases_are_removed_on_schedule():
    """Fail the release that reaches an alias's tag with the alias still there."""
    due = [
        f"{where} (REMOVED IN {version})"
        for where, version in _removal_tags()
        if _v(version) <= _v(gm.__version__)
    ]
    assert not due, f"geometrics {gm.__version__}: delete these aliases: {due}"


def test_tags_name_the_release_the_warnings_announce():
    stray = [(w, v) for w, v in _removal_tags() if v != REMOVAL_VERSION]
    assert not stray, f"tags disagree with REMOVAL_VERSION={REMOVAL_VERSION}: {stray}"


def test_the_announced_release_is_ahead():
    """A warning never says an alias goes in a release that has already shipped."""
    if _removal_tags():
        assert _v(REMOVAL_VERSION) > _v(gm.__version__)

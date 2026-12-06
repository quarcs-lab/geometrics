"""Results summarize themselves on one line and display figure + reading in notebooks."""

from __future__ import annotations

import sys
import types
from dataclasses import dataclass

import pandas as pd
import pytest

import geometrics as gm
from geometrics import _types
from geometrics.pedagogy import Interpretable


def test_no_result_class_overrides_the_compact_repr():
    for name in _types.__all__:
        cls = getattr(_types, name)
        assert "__repr__" not in cls.__dict__, f"{name}: declare it with repr=False"


def test_repr_is_one_compact_line(sar_field, grid_gdf, grid_w):
    res = gm.explore_moran_plot(sar_field, "y", gdf=grid_gdf, w=grid_w, entity="unit")
    text = repr(res)
    assert "\n" not in text
    assert text.startswith("MoranPlotResult(")
    rows, cols = res.df.shape
    assert f"df=<table {rows}x{cols}>" in text
    assert "fig=<Figure>" in text
    assert f"moran_i={res.moran_i:.4g}" in text
    assert "period=" not in text  # None fields are omitted


# --- notebook display, with a stand-in IPython ------------------------------------


@dataclass(frozen=True, repr=False)
class _Toy(Interpretable):
    df: pd.DataFrame
    fig: object = None
    gt: object = None
    reading: str | Exception = "A reading."
    notes: tuple[str, ...] = ()

    def interpret(self, *, lang: str = "en") -> str:
        if isinstance(self.reading, Exception):
            raise self.reading
        return self.reading


class _Markdown:
    def __init__(self, text: str) -> None:
        self.text = text


@pytest.fixture
def fake_ipython(monkeypatch):
    shown: list[object] = []
    shell = types.SimpleNamespace(kernel=object())
    ipython = types.ModuleType("IPython")
    ipython.get_ipython = lambda: shell  # type: ignore[attr-defined]
    display_mod = types.ModuleType("IPython.display")
    display_mod.display = shown.append  # type: ignore[attr-defined]
    display_mod.Markdown = _Markdown  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "IPython", ipython)
    monkeypatch.setitem(sys.modules, "IPython.display", display_mod)
    return shown, shell


def test_display_shows_figure_then_reading(fake_ipython):
    shown, _ = fake_ipython
    fig, gt = object(), object()
    _Toy(pd.DataFrame({"a": [1]}), fig=fig, gt=gt)._ipython_display_()
    assert shown[0] is fig
    assert isinstance(shown[1], _Markdown) and shown[1].text == "A reading."
    assert len(shown) == 2


def test_display_falls_back_to_table_then_frame(fake_ipython):
    shown, _ = fake_ipython
    gt = object()
    _Toy(pd.DataFrame({"a": [1]}), gt=gt)._ipython_display_()
    assert shown[0] is gt
    shown.clear()
    df = pd.DataFrame({"a": [1]})
    _Toy(df)._ipython_display_()
    assert shown[0] is df


def test_display_without_a_reading_shows_only_the_figure(fake_ipython):
    shown, _ = fake_ipython
    fig = object()
    _Toy(pd.DataFrame(), fig=fig, reading=NotImplementedError())._ipython_display_()
    assert shown == [fig]


def test_a_failing_reading_warns_but_never_breaks_display(fake_ipython):
    shown, _ = fake_ipython
    fig = object()
    toy = _Toy(pd.DataFrame(), fig=fig, reading=RuntimeError("boom"))
    with pytest.warns(gm.GeometricsWarning, match="interpret\\(\\) failed"):
        toy._ipython_display_()
    assert shown == [fig]


def test_terminal_ipython_prints_the_repr(fake_ipython, capsys):
    shown, shell = fake_ipython
    del shell.kernel
    _Toy(pd.DataFrame({"a": [1, 2]}), fig=object())._ipython_display_()
    assert shown == []
    assert "_Toy(df=<table 2x1>" in capsys.readouterr().out

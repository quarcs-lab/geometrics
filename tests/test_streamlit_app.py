"""Headless smoke tests for the three Streamlit apps.

The suite drives the pages with ``streamlit.testing.v1.AppTest`` on a synthetic
lattice dataset injected through the plain :data:`geometrics.streamlit_app._data
.DATASETS` registry — fully offline, so these run in the default ``make test`` pass.
``st.navigation`` cannot be driven by AppTest, so each test renders the sidebar + one
page function directly (the expdpy pattern).
"""

from __future__ import annotations

import textwrap

import pytest

pytest.importorskip("streamlit")

from streamlit.testing.v1 import AppTest

from geometrics.streamlit_app import (
    _data,
    build_command,
)
from geometrics.streamlit_app._pages import MODULE_OF, selected_specs

pytestmark = pytest.mark.app

_TOY = "Toy — 25 lattice units (test)"
_TOY_SINGLE = "Toy — single period (test)"


def _toy_loader():
    """A 5x5 lattice with a 6-period planted-convergence panel and a factor column."""
    import numpy as np

    import geometrics as gm
    from geometrics.sandbox._dgp import convergence_panel, lattice_gdf

    gdf = lattice_gdf(5, prefix="t", entity="unit")
    ids = list(gdf["unit"])
    df = convergence_panel(
        ids, periods=tuple(range(2000, 2006)), b=0.02, a=0.05, noise_sd=0.005, seed=7
    )
    # A second numeric column (covariate pickers need one besides the outcome) and a
    # three-valued grouping (two values would be typed "logical", not "factor").
    rng = np.random.default_rng(11)
    df["pop"] = rng.uniform(1e4, 1e6, len(df))
    df["zone"] = [("north", "center", "south")[int(u[1:]) // 9] for u in df["unit"]]
    df_dict = gm.build_data_dict(df, entity="unit", time="year")
    df_dict.loc[df_dict["var_name"] == "gdppc", "role"] = "outcome"
    return gdf, df, df_dict


def _toy_single_loader():
    """The same lattice observed in a single period (panel pages must hide)."""
    gdf, df, df_dict = _toy_loader()
    df = df[df["year"] == 2000].reset_index(drop=True)
    return gdf, df, df_dict


@pytest.fixture(autouse=True)
def _toy_datasets(monkeypatch):
    """Replace the bundled-dataset registry with offline synthetic entries."""
    monkeypatch.setattr(
        _data,
        "DATASETS",
        {
            _TOY: {"loader": _toy_loader, "note": "synthetic lattice (offline)"},
            _TOY_SINGLE: {"loader": _toy_single_loader, "note": "single period"},
        },
    )


def _active(name: str = _TOY, **kwargs) -> _data.Active:
    return _data.build_active(
        name, w_method=kwargs.get("w_method", "queen"), w_k=kwargs.get("w_k", 4)
    )


def _page_app(page_func: str, dataset: str = _TOY) -> AppTest:
    """An AppTest that builds the toy Active and renders one page function."""
    script = textwrap.dedent(
        f"""
        from geometrics.streamlit_app import _data
        from geometrics.streamlit_app import _pages_analyze, _pages_explore, _pages_learn

        active = _data.build_active({dataset!r}, w_method="queen", w_k=4)
        module, func = {page_func!r}.split(".")
        page = getattr(
            {{"e": _pages_explore, "a": _pages_analyze, "l": _pages_learn}}[module], func
        )
        page(active) if module != "l" else page()
        """
    )
    return AppTest.from_string(script, default_timeout=120)


# ---------------------------------------------------------------------------
# The page registry and gating
# ---------------------------------------------------------------------------


def test_selected_specs_partition_by_module():
    active = _active()
    urls = {m: [s[2] for s in selected_specs(active, m)] for m in MODULE_OF.values()}
    assert urls["explore"] == [
        "map",
        "connectivity",
        "autocorrelation",
        "moran_time",
        "distributions",
    ]
    assert "convergence" in urls["analyze"] and "inequality" in urls["analyze"]
    assert urls["learn"] == ["sandboxes", "explainers"]
    # No page belongs to two modules.
    all_urls = [u for urls_m in urls.values() for u in urls_m]
    assert len(all_urls) == len(set(all_urls))


def test_panel_pages_hide_on_a_single_period():
    single = _active(_TOY_SINGLE)
    urls = [s[2] for s in selected_specs(single, "explore")]
    assert "moran_time" not in urls and "distributions" not in urls
    assert "map" in urls
    analyze_urls = [s[2] for s in selected_specs(single, "analyze")]
    assert "convergence" not in analyze_urls and "clubs" not in analyze_urls
    assert "spatial_panel" not in analyze_urls


def test_gwr_gate_requires_enough_units():
    # 25 toy units < the 30-unit floor -> the GWR page hides itself.
    assert "gwr" not in [s[2] for s in selected_specs(_active(), "analyze")]


def test_learn_pages_need_no_dataset():
    assert [s[2] for s in selected_specs(None, "learn")] == ["sandboxes", "explainers"]
    assert selected_specs(None, "explore") == []


# ---------------------------------------------------------------------------
# Explore pages
# ---------------------------------------------------------------------------


def test_page_map_renders_figure_and_interpret():
    at = _page_app("e.page_map").run()
    assert not at.exception
    assert at.get("plotly_chart"), "the choropleth figure should render"
    assert any("class" in m.value.lower() for m in at.markdown)


def test_page_connectivity_renders():
    at = _page_app("e.page_connectivity").run()
    assert not at.exception
    assert len(at.get("plotly_chart")) >= 2  # graph + cardinality histogram


def test_page_autocorrelation_renders_moran_and_lisa():
    at = _page_app("e.page_autocorrelation").run()
    assert not at.exception
    assert len(at.get("plotly_chart")) >= 2
    text = " ".join(m.value for m in at.markdown).lower()
    assert "moran" in text


def test_page_distributions_renders():
    at = _page_app("e.page_distributions").run()
    assert not at.exception
    assert len(at.get("plotly_chart")) >= 2  # ridgeline + heatmap


# ---------------------------------------------------------------------------
# Analyze pages
# ---------------------------------------------------------------------------


def test_page_convergence_renders_beta_and_sigma():
    at = _page_app("a.page_convergence").run()
    assert not at.exception
    text = " ".join(m.value for m in at.markdown).lower()
    assert "converg" in text
    assert len(at.get("plotly_chart")) >= 2


def test_page_spatial_model_renders_with_diagnostics():
    at = _page_app("a.page_spatial_model").run()
    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "Recommendation" in text or "recommendation" in text.lower()


def test_page_spatial_panel_renders_impacts_wald_and_map():
    assert "spatial_panel" in [s[2] for s in selected_specs(_active(), "analyze")]
    at = _page_app("a.page_spatial_panel").run()
    assert not at.exception
    headers = " ".join(h.value for h in at.subheader)
    assert "impacts" in headers and "Wald" in headers and "fixed effects" in headers
    assert len(at.get("plotly_chart")) >= 2  # impacts dot-whisker + FE map


def test_page_inequality_renders_trend_and_theil():
    at = _page_app("a.page_inequality").run()
    assert not at.exception
    assert at.get("plotly_chart")
    # The toy factor column drives the Theil section.
    headers = " ".join(h.value for h in at.subheader)
    assert "Theil" in headers


@pytest.mark.dynamics
def test_page_markov_renders_with_giddy():
    pytest.importorskip("giddy")
    at = _page_app("a.page_markov").run()
    assert not at.exception
    text = " ".join(m.value for m in at.markdown).lower()
    assert "transition" in text or "markov" in text


# ---------------------------------------------------------------------------
# Learn pages
# ---------------------------------------------------------------------------


def test_page_sandboxes_lists_and_runs():
    at = _page_app("l.page_sandboxes").run()
    assert not at.exception
    picker = at.selectbox(key="sandbox_choice")
    assert len(picker.options) in (10, 12)  # 10 without giddy, 12 with
    assert at.get("plotly_chart"), "the default sandbox figure should render"
    assert any("sandbox shows" in m.value for m in at.markdown)


def test_page_sandboxes_slider_changes_output():
    at = _page_app("l.page_sandboxes").run()
    before = " ".join(m.value for m in at.markdown)
    at.slider(key="sa_rho").set_value(0.0).run()
    after = " ".join(m.value for m in at.markdown)
    assert not at.exception
    assert before != after


def test_page_explainers_search_filters():
    at = _page_app("l.page_explainers").run()
    assert not at.exception
    assert len(at.selectbox(key="explainer_topic").options) >= 25
    at.text_input(key="explainer_search").set_value("moran").run()
    filtered = at.selectbox(key="explainer_topic").options
    assert 0 < len(filtered) < 25


# ---------------------------------------------------------------------------
# Launchers
# ---------------------------------------------------------------------------


def test_build_command_flags():
    cmd = build_command("entry.py", {"port": 8601, "launch_browser": False})
    joined = " ".join(cmd)
    assert "streamlit run entry.py" in joined.replace(f"{cmd[0]} -m ", "")
    assert "--server.port 8601" in joined
    assert "--server.headless true" in joined


def test_launcher_returns_command_without_running():
    import geometrics.streamlit_app as apps

    cmd = apps.LearnApp(run=False, port=8765)
    assert cmd[-3].endswith("_run.py") or cmd[4].endswith("_run.py")
    assert "--server.port" in cmd


# ---------------------------------------------------------------------------
# The dark navy look
# ---------------------------------------------------------------------------


def _flag_pairs(flags: list[str]) -> dict[str, str]:
    return dict(zip(flags[::2], flags[1::2], strict=True))


def test_a_plain_uv_sync_installs_what_the_hosted_apps_need():
    """Community Cloud runs `uv sync` with no flags: default groups, no extras."""
    import tomllib
    from pathlib import Path

    project = tomllib.loads(
        (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text()
    )
    assert "apps" in project["tool"]["uv"]["default-groups"]
    apps = {r.split(">")[0].split("[")[0] for r in project["dependency-groups"]["apps"]}
    extras = project["project"]["optional-dependencies"]
    needed = {r.split(">")[0] for r in extras["streamlit"] + extras["dynamics"]}
    assert needed <= apps


def test_config_toml_and_launcher_flags_share_one_palette():
    import tomllib
    from pathlib import Path

    from streamlit import config as st_config

    from geometrics.streamlit_app._app_theme import (
        APP_SIDEBAR_THEME,
        APP_THEME,
        config_toml,
        theme_flags,
    )

    path = Path(__file__).resolve().parents[1] / ".streamlit" / "config.toml"
    text = path.read_text(encoding="utf-8")
    assert text == config_toml(), "regenerate .streamlit/config.toml from config_toml()"
    parsed = tomllib.loads(text)["theme"]
    assert parsed.pop("sidebar") == APP_SIDEBAR_THEME
    assert parsed == APP_THEME
    assert APP_THEME["base"] == "dark"

    pairs = _flag_pairs(theme_flags())
    assert len(pairs) == len(APP_THEME) + len(APP_SIDEBAR_THEME)
    assert pairs["--theme.backgroundColor"] == APP_THEME["backgroundColor"]
    assert (
        pairs["--theme.sidebar.backgroundColor"] == APP_SIDEBAR_THEME["backgroundColor"]
    )
    assert pairs["--theme.showSidebarBorder"] == "true"
    # every flag is an option this Streamlit knows (a typo would be silently ignored)
    known = set(st_config.get_config_options())
    assert {flag.removeprefix("--") for flag in pairs} <= known


def test_launchers_pass_the_theme():
    from geometrics.streamlit_app._app_theme import theme_flags

    cmd = build_command("entry.py", {"port": 8601})
    assert cmd[4] == "entry.py"
    assert cmd[5 : 5 + len(theme_flags())] == theme_flags()


def test_run_app_draws_in_the_dark_theme_for_its_session_only(monkeypatch):
    import geometrics as gm
    from geometrics.streamlit_app import _entry

    seen: dict[str, str] = {}

    class _Navigation:
        def run(self) -> None:
            seen["page"] = gm.get_theme()

    def _sidebar(module):
        seen["sidebar"] = gm.get_theme()

    monkeypatch.setattr(_entry.st, "set_page_config", lambda **kwargs: None)
    monkeypatch.setattr(_entry, "render_sidebar", _sidebar)
    monkeypatch.setattr(_entry, "build_pages", lambda active, module: [])
    monkeypatch.setattr(_entry.st, "navigation", lambda pages: _Navigation())
    _entry.run_app("explore")
    assert seen == {"sidebar": "dark", "page": "dark"}
    assert gm.get_theme() == "light"  # the caller's theme is untouched


def test_every_plotly_chart_keeps_the_figure_theme():
    """Streamlit restyles figures with its own template unless ``theme=None``."""
    import re
    from pathlib import Path

    import geometrics.streamlit_app as apps

    calls = []
    for path in sorted(Path(apps.__file__).parent.glob("*.py")):
        calls += [
            (path.name, call)
            for call in re.findall(r"st\.plotly_chart\([^\n]*\)", path.read_text())
        ]
    assert calls
    assert [c for c in calls if "theme=None" not in c[1]] == []


# ---------------------------------------------------------------------------
# The convergence pages' variable
# ---------------------------------------------------------------------------


def _with_columns(active: _data.Active, outcome: str, **columns) -> _data.Active:
    """The toy context with extra numeric columns and another outcome."""
    import dataclasses

    df = active.df.copy()
    for name, values in columns.items():
        df[name] = values
    df.attrs = dict(active.df.attrs)
    numeric = tuple(active.numeric_vars) + tuple(
        c for c in columns if c not in active.numeric_vars
    )
    return dataclasses.replace(active, df=df, numeric_vars=numeric, outcome=outcome)


def test_convergence_variable_is_the_level_behind_a_log_outcome():
    import numpy as np

    from geometrics.streamlit_app._pages_explore import _level_choices

    active = _active()
    df = active.df
    growth = df.groupby("unit")["gdppc"].transform(lambda s: s.iloc[-1] / s.iloc[0])
    variant = _with_columns(
        active, "ln_gdppc", ln_gdppc=np.log(df["gdppc"]), growth=growth
    )
    choices, default = _level_choices(variant)
    assert default == "gdppc"
    assert "ln_gdppc" in choices
    assert "growth" not in choices  # a cross-section has no growth to follow

    choices, default = _level_choices(active)
    assert default == active.outcome == "gdppc"


def test_convergence_variable_avoids_a_cross_section_outcome():
    from geometrics.streamlit_app._pages_explore import _level_choices

    active = _active()
    df = active.df
    growth = df.groupby("unit")["gdppc"].transform(lambda s: s.iloc[-1] / s.iloc[0])
    first = df["unit"].iloc[0]
    zeroed = df["gdppc"].where(~((df["unit"] == first) & (df["year"] == 2002)), 0.0)
    # India's shape: the outcome is a growth cross-section, and the first panel level
    # (gdppc) is zero for one unit while the next (pop) is always positive
    variant = _with_columns(active, "growth", growth=growth, gdppc=zeroed)
    choices, default = _level_choices(variant)
    assert "growth" not in choices
    assert choices.index("gdppc") < choices.index("pop")
    assert default == "pop"
    assert _data.nonpositive_units(variant.df, "gdppc", "unit") == [first]


def _toy_with_a_zero():
    gdf, df, df_dict = _toy_loader()
    first = df["unit"].iloc[0]
    df.loc[(df["unit"] == first) & (df["year"] == 2002), "gdppc"] = 0.0
    return gdf, df, df_dict


def test_page_convergence_leaves_out_units_that_are_ever_nonpositive(monkeypatch):
    zero = "Toy — one zero (test)"
    monkeypatch.setitem(_data.DATASETS, zero, {"loader": _toy_with_a_zero, "note": ""})
    at = _page_app("a.page_convergence", dataset=zero).run()
    assert not at.exception
    captions = " ".join(c.value for c in at.caption)
    assert "Left out: t" in captions and "zero or negative" in captions
    assert len(at.get("plotly_chart")) >= 2  # β and σ both estimated
    assert not at.error


def _toy_with_two_period_series():
    """The toy panel plus a level observed only in the first and last year (like ntl_pc)."""
    import numpy as np

    import geometrics as gm

    gdf, df, _ = _toy_loader()
    df["pc"] = np.where(df["year"].isin([2000, 2005]), df["gdppc"] / 10.0, np.nan)
    df_dict = gm.build_data_dict(df, entity="unit", time="year")
    df_dict.loc[df_dict["var_name"] == "gdppc", "role"] = "outcome"
    return gdf, df, df_dict


def test_page_convergence_prefers_the_dataset_variable_and_endpoints(monkeypatch):
    pc = "Toy — two-period series (test)"
    monkeypatch.setitem(
        _data.DATASETS,
        pc,
        {"loader": _toy_with_two_period_series, "note": "", "convergence_var": "pc"},
    )
    at = _page_app("a.page_convergence", dataset=pc).run()
    assert not at.exception
    assert at.selectbox(key="conv_var").value == "pc"
    radio = at.radio(key="conv_sigma_method_pc")
    assert radio.value == "endpoints"  # two periods: the trend is impossible
    assert len(at.get("plotly_chart")) >= 2
    assert not at.error
    # switching variables back to the six-period level re-enables the trend
    at.selectbox(key="conv_var").set_value("gdppc").run()
    assert at.radio(key="conv_sigma_method_gdppc").value == "trend"
    assert not at.exception


def test_generic_default_skips_partially_observed_series(monkeypatch):
    from geometrics.streamlit_app._pages_explore import _level_choices

    pc = "Toy — two-period series (test)"
    monkeypatch.setitem(
        _data.DATASETS, pc, {"loader": _toy_with_two_period_series, "note": ""}
    )
    active = _active(pc)
    choices, default = _level_choices(active)
    assert "pc" in choices and default == "gdppc"
    assert _level_choices(active, "pc")[1] == "pc"


def _toy_named_with_a_zero():
    import geometrics as gm

    gdf, df, df_dict = _toy_with_a_zero()
    df["place"] = "Place " + df["unit"]
    df_dict = gm.build_data_dict(df, entity="unit", time="year")
    df_dict.loc[df_dict["var_name"] == "gdppc", "role"] = "outcome"
    df_dict.loc[df_dict["var_name"] == "place", ["type", "role"]] = [
        "factor",
        "entity_name",
    ]
    return gdf, df, df_dict


def test_left_out_units_are_named_by_the_entity_name_column(monkeypatch):
    named = "Toy — one zero, named (test)"
    monkeypatch.setitem(
        _data.DATASETS, named, {"loader": _toy_named_with_a_zero, "note": ""}
    )
    at = _page_app("a.page_convergence", dataset=named).run()
    assert not at.exception
    captions = " ".join(c.value for c in at.caption)
    first = _toy_loader()[1]["unit"].iloc[0]
    assert f"Left out: Place {first}," in captions


def test_page_inequality_leaves_out_units_that_are_ever_nonpositive(monkeypatch):
    zero = "Toy — one zero (test)"
    monkeypatch.setitem(_data.DATASETS, zero, {"loader": _toy_with_a_zero, "note": ""})
    at = _page_app("a.page_inequality", dataset=zero).run()
    assert not at.exception
    assert not at.error  # the Theil index refuses the zero; the page leaves it out
    captions = " ".join(c.value for c in at.caption)
    assert "Left out: t" in captions and "Theil" in captions


def test_over_time_pages_skip_cross_sections():
    import numpy as np

    from geometrics.streamlit_app._pages_explore import _level_choices

    active = _active()
    baseline = active.df.groupby("unit")["gdppc"].transform("first")
    variant = _with_columns(active, "baseline", baseline=np.asarray(baseline))
    choices, default = _level_choices(variant)
    assert "baseline" not in choices and default == "gdppc"


# ---------------------------------------------------------------------------
# The confidence-interval choice (alpha=)
# ---------------------------------------------------------------------------


def _chart_specs(at: AppTest) -> str:
    return " ".join(str(c.proto.spec) for c in at.get("plotly_chart"))


def _markdown(at: AppTest) -> str:
    return " ".join(m.value for m in at.markdown)


def test_interval_choice_offers_90_95_99():
    at = _page_app("a.page_convergence").run()
    choice = at.select_slider(key="conv_alpha")
    assert choice.value == 0.05
    assert list(choice.options) == ["90% (α = 0.1)", "95% (α = 0.05)", "99% (α = 0.01)"]
    assert "95% CI band" in _chart_specs(at)
    choice.set_value(0.10).run()
    assert not at.exception
    assert "90% CI band" in _chart_specs(at)


def test_page_spatial_panel_interval_choice_reaches_the_reading():
    at = _page_app("a.page_spatial_panel").run()
    assert "At the 5% level" in _markdown(at)
    at.select_slider(key="sp_alpha").set_value(0.10).run()
    assert not at.exception
    assert "At the 10% level" in _markdown(at)
    assert "90% CIs" in _chart_specs(at)


def test_page_by_weights_interval_choice_reaches_figure_and_reading():
    at = _page_app("a.page_by_weights").run()
    assert not at.exception
    at.select_slider(key="byw_alpha").set_value(0.10).run()
    assert not at.exception
    assert "At the 10% level" in _markdown(at)
    assert "90% interval" in _markdown(at)
    assert "90% CIs" in _chart_specs(at)


@pytest.mark.parametrize(
    ("sandbox", "key"),
    [
        ("Spillovers — impacts vs a known truth", "sp_alpha"),
        ("Panel effects — common shocks vs spillovers", "pe_alpha"),
    ],
)
def test_learn_interval_choice_reaches_the_sandbox(sandbox, key):
    at = _page_app("l.page_sandboxes").run()
    at.selectbox(key="sandbox_choice").set_value(sandbox).run()
    assert "At the 5% level" in _markdown(at)
    at.select_slider(key=key).set_value(0.10).run()
    assert not at.exception
    assert "At the 10% level" in _markdown(at)
    assert "90% CIs" in _chart_specs(at)

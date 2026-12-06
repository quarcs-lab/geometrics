"""Tests for the shared Plotly theme (palette, fonts, template, export config)."""

from __future__ import annotations

import plotly.graph_objects as go
import plotly.io as pio

from geometrics._theme import (
    COLOR_SEQUENCE,
    DIVERGING_SCALE,
    FONT_FAMILY,
    FONT_SIZE_AXIS_TITLE,
    FONT_SIZE_BASE,
    FONT_SIZE_TICK,
    FONT_SIZE_TITLE,
    PLOTLY_CONFIG,
    SEQUENTIAL_SCALE,
    TEMPLATE_NAME,
    annotation_corner,
    apply_default_layout,
    color_for,
    compact_number,
    diverging_color,
)


def test_palette_is_tableau_10():
    assert len(COLOR_SEQUENCE) == 10
    assert COLOR_SEQUENCE[0] == "#4E79A7"  # Tableau 10 blue
    assert COLOR_SEQUENCE[1] == "#F28E2B"  # Tableau 10 orange


def test_color_for_wraps_around():
    assert color_for(0) == COLOR_SEQUENCE[0]
    assert color_for(len(COLOR_SEQUENCE)) == COLOR_SEQUENCE[0]


def test_template_registered():
    # The template is registered; note a third-party import may later override the
    # *global* default, which is why apply_default_layout applies the geometrics
    # template explicitly to every figure (see test below).
    assert TEMPLATE_NAME in pio.templates
    tmpl = pio.templates[TEMPLATE_NAME]
    assert list(tmpl.layout.colorway) == COLOR_SEQUENCE


def test_apply_default_layout_uses_geometrics_template():
    fig = apply_default_layout(go.Figure())
    # The combined template carries the geometrics colorway regardless of the global default.
    assert list(fig.layout.template.layout.colorway) == COLOR_SEQUENCE


def test_apply_default_layout_sets_presentation_fonts():
    fig = apply_default_layout(go.Figure())
    assert FONT_FAMILY.split(",")[0] in fig.layout.template.layout.font.family
    assert fig.layout.template.layout.font.size == FONT_SIZE_BASE
    assert fig.layout.template.layout.title.font.size == FONT_SIZE_TITLE
    assert fig.layout.template.layout.xaxis.title.font.size == FONT_SIZE_AXIS_TITLE
    assert fig.layout.template.layout.yaxis.tickfont.size == FONT_SIZE_TICK


def test_apply_default_layout_forwards_kwargs():
    fig = apply_default_layout(go.Figure(), xaxis={"title": "x"}, bargap=0)
    assert fig.layout.xaxis.title.text == "x"
    assert fig.layout.bargap == 0


def test_plotly_config_high_res_export():
    assert PLOTLY_CONFIG["toImageButtonOptions"]["scale"] == 2
    assert PLOTLY_CONFIG["toImageButtonOptions"]["format"] == "png"


def test_continuous_scales_are_explicit_stops():
    for scale in (DIVERGING_SCALE, SEQUENTIAL_SCALE):
        assert scale[0][0] == 0.0
        assert scale[-1][0] == 1.0
        assert all(str(color).startswith("#") for _, color in scale)


def test_diverging_color_endpoints_and_midpoint():
    assert diverging_color(-1.0) == "rgb(225,87,89)"  # Tableau red
    assert diverging_color(1.0) == "rgb(78,121,167)"  # Tableau blue
    assert diverging_color(0.0) == "rgb(245,245,245)"  # near-white midpoint


def test_apply_default_layout_title_and_subtitle():
    fig = apply_default_layout(go.Figure(), title="Main", subtitle="Sub")
    assert fig.layout.title.text == "Main"
    sub = getattr(fig.layout.title, "subtitle", None)
    if sub is not None and sub.text:  # native subtitle (Plotly >= 5.22)
        assert sub.text == "Sub"
    else:  # emulated fallback on older Plotly
        assert "Sub" in fig.layout.title.text


def test_apply_default_layout_no_title_by_default():
    fig = apply_default_layout(go.Figure())
    assert fig.layout.title.text is None


def test_map_color_constants():
    from geometrics._theme import (
        CLUB_COLORS,
        LISA_COLORS,
        MAP_DIVERGING,
        MAP_SEQUENTIAL,
    )

    # LISA colors follow the splot/GeoDa convention.
    assert LISA_COLORS["High-High"] == "#d7191c"
    assert LISA_COLORS["Low-Low"] == "#2c7bb6"
    assert LISA_COLORS["Not significant"] == "#d3d3d3"
    assert CLUB_COLORS == COLOR_SEQUENCE
    assert MAP_SEQUENTIAL == SEQUENTIAL_SCALE
    assert MAP_DIVERGING == DIVERGING_SCALE


def test_compact_number_uses_si_suffixes_not_scientific():
    # SI suffixes for large magnitudes; no scientific notation like "2.654e+04".
    assert compact_number(26540) == "26.5k"
    assert compact_number(151700) == "151.7k"
    assert compact_number(1_200_000) == "1.2M"
    assert compact_number(-1800) == "-1.8k"
    # sub-thousand magnitudes stay as trimmed fixed-point
    assert compact_number(78.01) == "78.01"
    assert compact_number(0) == "0"
    assert "e" not in compact_number(2.654e4).lower()


def test_annotation_corner_avoids_the_data_mass():
    # Points clustered in the bottom-left -> box goes to an empty (top) corner.
    x = [0.0, 0.1, 0.2, 0.05, 0.15]
    y = [0.0, 0.1, 0.2, 0.05, 0.15]
    corner = annotation_corner(x, y)
    assert corner["yanchor"] == "top"  # data is low, so the box sits high
    assert set(corner) == {"x", "y", "xanchor", "yanchor"}
    # Empty input falls back to the top-left default.
    assert annotation_corner([], []) == {
        "x": 0.02,
        "y": 0.98,
        "xanchor": "left",
        "yanchor": "top",
    }


# --- light / dark themes -------------------------------------------------------------


def test_light_theme_keeps_todays_template_values():
    from geometrics._theme import LIGHT, _build_template

    tmpl = _build_template(LIGHT)
    assert tmpl.layout.font.color == "#2a2a2a"
    assert tmpl.layout.xaxis.gridcolor == "rgba(0,0,0,0.06)"
    assert tmpl.layout.legend.bgcolor == "rgba(255,255,255,0.6)"
    # The light template never sets backgrounds: plotly_white's white shows through.
    assert tmpl.layout.paper_bgcolor is None and tmpl.layout.plot_bgcolor is None


def test_dark_template_is_navy():
    from geometrics._theme import TEMPLATE_NAME_DARK

    tmpl = pio.templates[TEMPLATE_NAME_DARK]
    assert tmpl.layout.paper_bgcolor == "#0f2140"
    assert tmpl.layout.plot_bgcolor == "#0f2140"
    assert tmpl.layout.font.color == "#e2e8f0"
    assert list(tmpl.layout.colorway) == COLOR_SEQUENCE  # data colors do not change


def test_set_theme_switches_default_template_and_validates():
    import pytest

    import geometrics as gm

    assert gm.get_theme() == "light"
    gm.set_theme("dark")
    assert gm.get_theme() == "dark"
    assert pio.templates.default == "plotly_dark+geometrics_dark"
    fig = apply_default_layout(go.Figure())
    assert fig.layout.template.layout.paper_bgcolor == "#0f2140"
    gm.set_theme("light")
    assert pio.templates.default == f"plotly_white+{TEMPLATE_NAME}"
    with pytest.raises(ValueError, match="theme must be one of"):
        gm.set_theme("blue")


def test_use_theme_overrides_one_block_and_none_inherits():
    from geometrics._theme import get_theme, use_theme

    with use_theme("dark"):
        assert get_theme() == "dark"
        with use_theme(None):
            assert get_theme() == "dark"
        with use_theme("light"):
            assert get_theme() == "light"
        assert get_theme() == "dark"
    assert get_theme() == "light"


def test_override_does_not_leak_into_other_threads():
    from concurrent.futures import ThreadPoolExecutor

    from geometrics._theme import get_theme, use_theme

    with use_theme("dark"), ThreadPoolExecutor(1) as pool:
        assert pool.submit(get_theme).result() == "light"


def test_theme_tokens_follow_the_active_theme():
    import geometrics as gm
    from geometrics._theme import LISA_COLORS, ink, lisa_colors, resolve_tiles

    assert resolve_tiles("auto") == "carto-positron"
    assert (
        resolve_tiles(None) is None
        and resolve_tiles("open-street-map") == "open-street-map"
    )
    assert lisa_colors() == LISA_COLORS
    assert ink(0.5) == "rgba(0,0,0,0.5)"
    gm.set_theme("dark")
    assert resolve_tiles("auto") == "carto-darkmatter"
    assert lisa_colors()["Not significant"] == "#3b4a63"
    assert {k: v for k, v in lisa_colors().items() if k != "Not significant"} == {
        k: v for k, v in LISA_COLORS.items() if k != "Not significant"
    }
    assert ink(0.5) == "rgba(226,232,240,0.5)"


def test_palette_and_theme_are_independent():
    import geometrics as gm
    from geometrics._theme import COLOR_SEQUENCE_COLORBLIND, TEMPLATE_NAME_DARK

    try:
        gm.set_palette("colorblind")
        gm.set_theme("dark")
        assert list(pio.templates[TEMPLATE_NAME_DARK].layout.colorway) == (
            COLOR_SEQUENCE_COLORBLIND
        )
        assert pio.templates[TEMPLATE_NAME_DARK].layout.paper_bgcolor == "#0f2140"
    finally:
        gm.set_palette("default")


def test_style_gt_is_a_noop_in_light_and_navy_in_dark():
    import pandas as pd
    from great_tables import GT

    import geometrics as gm
    from geometrics._theme import style_gt

    gt = GT(pd.DataFrame({"a": [1.0]}))
    assert style_gt(gt) is gt
    gm.set_theme("dark")
    assert "#0f2140" in style_gt(gt).as_raw_html()


# --- the theme reaches every public figure / table --------------------------------


def _public(prefixes):
    import inspect

    import geometrics as gm

    return {
        n: getattr(gm, n)
        for n in gm.__all__
        if n.startswith(prefixes) and inspect.isfunction(getattr(gm, n))
    }


def test_every_explore_and_analyze_function_takes_theme():
    import inspect

    fns = _public(("explore_", "analyze_"))
    assert len(fns) == 20
    for name, fn in fns.items():
        param = inspect.signature(fn).parameters.get("theme")
        assert param is not None, name
        assert param.kind is inspect.Parameter.KEYWORD_ONLY and param.default is None


def test_learn_sandboxes_follow_the_global_theme_only():
    import inspect

    for name, fn in _public(("learn_",)).items():
        assert "theme" not in inspect.signature(fn).parameters, name


def test_every_map_defaults_to_auto_tiles():
    import inspect

    fns = _public(("explore_", "analyze_"))
    with_tiles = {
        n: inspect.signature(f).parameters["tiles"].default
        for n, f in fns.items()
        if "tiles" in inspect.signature(f).parameters
    }
    assert set(with_tiles) == {
        "explore_choropleth_map",
        "explore_connectivity_map",
        "explore_lisa_cluster_map",
        "analyze_beta_convergence",
        "analyze_convergence_clubs",
        "analyze_spatial_panel_model",
        "analyze_gwr",
        "analyze_mgwr",
    }
    assert set(with_tiles.values()) == {"auto"}


def test_theme_kwarg_styles_one_call_only(sar_field, grid_gdf, grid_w):
    import pytest

    import geometrics as gm

    res = gm.explore_moran_plot(
        sar_field, "y", gdf=grid_gdf, w=grid_w, entity="unit", theme="dark"
    )
    assert res.fig.layout.template.layout.paper_bgcolor == "#0f2140"
    assert {s.line.color for s in res.fig.layout.shapes} == {"rgba(226,232,240,0.35)"}
    assert gm.get_theme() == "light"
    light = gm.explore_moran_plot(sar_field, "y", gdf=grid_gdf, w=grid_w, entity="unit")
    assert light.fig.layout.template.layout.paper_bgcolor == "white"  # plotly_white
    with pytest.raises(ValueError, match="explore_moran_plot: theme must be one of"):
        gm.explore_moran_plot(
            sar_field, "y", gdf=grid_gdf, w=grid_w, entity="unit", theme="navy"
        )


def test_dark_maps_use_darkmatter_and_slate_neutral(sar_field, grid_gdf, grid_w):
    import geometrics as gm

    gm.set_theme("dark")
    res = gm.explore_lisa_cluster_map(
        sar_field, "y", gdf=grid_gdf, w=grid_w, entity="unit", permutations=99
    )
    fig_map = getattr(res, "fig_map", res.fig)
    assert fig_map.layout.map.style == "carto-darkmatter"
    ns = {t.name: t for t in fig_map.data}["Not significant"]
    assert ns.colorscale[0][1] == "#3b4a63"
    assert {t.marker.line.color for t in fig_map.data} == {"#0f2140"}


def test_dark_theme_styles_great_tables(sar_field, grid_gdf, grid_w):
    import geometrics as gm

    res = gm.analyze_spatial_model(
        sar_field,
        "y",
        ["x1"],
        gdf=grid_gdf,
        w=grid_w,
        entity="unit",
        time="year",
        model="ols",
        theme="dark",
    )
    assert "#0f2140" in res.gt.as_raw_html()


def test_continuous_map_keeps_the_vector_default():
    """GWR-style continuous maps are drawn by callers that pass tiles explicitly."""
    import inspect

    from geometrics._mapping import categorical_map, classified_map, continuous_map

    assert inspect.signature(continuous_map).parameters["tiles"].default is None
    for builder in (classified_map, categorical_map):
        assert inspect.signature(builder).parameters["tiles"].default == "auto"

"""Shared Plotly styling for geometrics figures.

This module centralizes the visual identity of every geometrics figure so the look is
consistent across notebooks, scripts, static exports and the apps:

* a **Tableau 10** qualitative palette for grouped series (:data:`COLOR_SEQUENCE`),
* cohesive Tableau-style continuous scales (:data:`DIVERGING_SCALE`,
  :data:`SEQUENTIAL_SCALE`),
* a presentation-friendly font stack and sizes (Arial/Helvetica, larger labels),
* a registered Plotly template (``"geometrics"``) layered on ``plotly_white`` and set as the
  default, so figures are styled even when a caller forgets :func:`apply_default_layout`,
* a high-resolution export config for crisp slide-ready PNGs (:data:`PLOTLY_CONFIG`),
* a light (default) and a dark navy **theme** (:func:`set_theme`, or ``theme=`` per call):
  every non-data color a figure or table uses (backgrounds, text, gridlines, reference
  lines, stat boxes, polygon edges, the "not significant" grey, map tiles) is a token of
  the active :class:`ThemeSpec`, read through :func:`active`.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ParamSpec, TypeVar, cast

import numpy as np
import plotly.graph_objects as go
import plotly.io as pio

if TYPE_CHECKING:
    from great_tables import GT

__all__ = [
    "COLOR_SEQUENCE",
    "COLOR_SEQUENCE_COLORBLIND",
    "DIVERGING_SCALE",
    "DIVERGING_SCALE_COLORBLIND",
    "FONT_FAMILY",
    "FONT_SIZE_AXIS_TITLE",
    "FONT_SIZE_BASE",
    "FONT_SIZE_LEGEND",
    "FONT_SIZE_TICK",
    "FONT_SIZE_TITLE",
    "PLOTLY_CONFIG",
    "SEQUENTIAL_SCALE",
    "SEQUENTIAL_SCALE_COLORBLIND",
    "TEMPLATE_NAME",
    "TEMPLATE_NAME_DARK",
    "active_colorway",
    "active_diverging_scale",
    "active_sequential_scale",
    "annotation_corner",
    "apply_default_layout",
    "color_for",
    "compact_number",
    "diverging_color",
    "get_palette",
    "set_palette",
    "THEMES",
    "ThemeSpec",
    "active",
    "get_theme",
    "ink",
    "lisa_colors",
    "resolve_tiles",
    "set_theme",
    "style_gt",
    "themed",
    "use_theme",
    "LISA_COLORS",
    "CLUB_COLORS",
    "MAP_SEQUENTIAL",
    "MAP_DIVERGING",
]

# A stat-box / caption sitting on top of the data is the single most common figure defect;
# this floor keeps in-plot annotation boxes readable while still letting the data show
# through faintly.
ANNOTATION_BG = "rgba(255,255,255,0.72)"
# Top margin (px) reserved for a two-line title + subtitle so descenders (e.g. the "β" in a
# convergence title) are not clipped and, in subplot figures, the subtitle clears the
# per-panel titles. See :func:`apply_default_layout`.
_SUBTITLE_TOP_MARGIN = 92

# --- Qualitative palette -------------------------------------------------------------
# The classic Tableau 10 palette: distinct, muted, and well-suited to projection on
# presentation slides. Used for grouped series via :func:`color_for`.
COLOR_SEQUENCE: list[str] = [
    "#4E79A7",  # blue
    "#F28E2B",  # orange
    "#59A14F",  # green
    "#E15759",  # red
    "#76B7B2",  # teal
    "#EDC948",  # yellow
    "#B07AA1",  # purple
    "#FF9DA7",  # pink
    "#9C755F",  # brown
    "#BAB0AC",  # gray
]

# --- Continuous color scales ---------------------------------------------------------
# A Tableau-flavoured diverging scale (red <-> light neutral <-> blue), anchored at a
# near-white midpoint. Drives the correlation heatmap and the ellipse fill (see
# :func:`diverging_color`) so both styles look the same.
DIVERGING_SCALE: list[list[float | str]] = [
    [0.0, "#E15759"],  # strong negative -> Tableau red
    [0.25, "#F1A7A9"],
    [0.5, "#F5F5F5"],  # zero -> near-white
    [0.75, "#9FB8D4"],
    [1.0, "#4E79A7"],  # strong positive -> Tableau blue
]

# A Tableau-flavoured sequential blue ramp (light -> Tableau blue) for magnitude-only
# encodings such as the missing-values heatmap and continuous scatter color.
SEQUENTIAL_SCALE: list[list[float | str]] = [
    [0.0, "#F7FBFF"],
    [0.25, "#C6DBEF"],
    [0.5, "#90B5D6"],
    [0.75, "#5C8FBC"],
    [1.0, "#2E5C8A"],
]

# --- Colorblind-safe palette (opt-in via set_palette("colorblind")) -------------------
# The Okabe-Ito qualitative set (8 colors): the canonical colorblind-safe categorical
# palette (Okabe & Ito 2008). ``color_for`` wraps modulo its length, so 8 < 10 is fine.
COLOR_SEQUENCE_COLORBLIND: list[str] = [
    "#0072B2",  # blue
    "#E69F00",  # orange
    "#009E73",  # bluish green
    "#D55E00",  # vermillion
    "#56B4E9",  # sky blue
    "#F0E442",  # yellow
    "#CC79A7",  # reddish purple
    "#999999",  # gray
]

# A colorblind-safe single-hue blue sequential ramp (monotonic in lightness).
SEQUENTIAL_SCALE_COLORBLIND: list[list[float | str]] = [
    [0.0, "#F7FBFF"],
    [0.25, "#C6DBEF"],
    [0.5, "#6BAED6"],
    [0.75, "#2171B5"],
    [1.0, "#08306B"],
]

# A colorblind-safe diverging scale (orange <-> neutral <-> blue), avoiding red/green so
# protan/deutan viewers can read sign.
DIVERGING_SCALE_COLORBLIND: list[list[float | str]] = [
    [0.0, "#D55E00"],  # strong negative -> Okabe-Ito vermillion
    [0.25, "#F0B488"],
    [0.5, "#F5F5F5"],  # zero -> near-white
    [0.75, "#80B1D3"],
    [1.0, "#0072B2"],  # strong positive -> Okabe-Ito blue
]

# --- Active-palette state ------------------------------------------------------------
# The public COLOR_SEQUENCE / SEQUENTIAL_SCALE / DIVERGING_SCALE constants are the frozen
# "default" snapshot. The *active* palette is chosen at runtime by :func:`set_palette` and
# read through the accessor functions below — so a toggle reaches modules that imported the
# scale constants by value at import time (they must call the accessors, not the constants).
_QUALITATIVE: dict[str, list[str]] = {
    "default": COLOR_SEQUENCE,
    "colorblind": COLOR_SEQUENCE_COLORBLIND,
}
_SEQUENTIAL: dict[str, list[list[float | str]]] = {
    "default": SEQUENTIAL_SCALE,
    "colorblind": SEQUENTIAL_SCALE_COLORBLIND,
}
_DIVERGING: dict[str, list[list[float | str]]] = {
    "default": DIVERGING_SCALE,
    "colorblind": DIVERGING_SCALE_COLORBLIND,
}
_ACTIVE_PALETTE: str = "default"


def active_colorway() -> list[str]:
    """Return the currently active qualitative palette (list of hex strings)."""
    return _QUALITATIVE[_ACTIVE_PALETTE]


def active_sequential_scale() -> list[list[float | str]]:
    """Return the currently active sequential color scale."""
    return _SEQUENTIAL[_ACTIVE_PALETTE]


def active_diverging_scale() -> list[list[float | str]]:
    """Return the currently active diverging color scale."""
    return _DIVERGING[_ACTIVE_PALETTE]


# --- Fonts -------------------------------------------------------------------------
# A modern sans (Inter) with system + Arial/Helvetica fallbacks: browsers and notebooks pick
# up the refreshed look, while the Arial fallback keeps static (Kaleido) exports identical
# across machines. Sizes follow a "presentation" tier so labels stay legible on slides.
FONT_FAMILY: str = (
    "Inter, -apple-system, 'Segoe UI', Roboto, Arial, Helvetica, sans-serif"
)
FONT_SIZE_BASE: int = 16
FONT_SIZE_TICK: int = 15
FONT_SIZE_AXIS_TITLE: int = 18
FONT_SIZE_TITLE: int = 22
FONT_SIZE_LEGEND: int = 15

TEMPLATE_NAME: str = "geometrics"
TEMPLATE_NAME_DARK: str = "geometrics_dark"

# Modebar / export config: emit crisp 2x PNGs suitable for slides.
PLOTLY_CONFIG: dict[str, object] = {
    "displaylogo": False,
    "toImageButtonOptions": {
        "format": "png",
        "filename": "geometrics_figure",
        "scale": 2,
    },
}


@dataclass(frozen=True)
class ThemeSpec:
    """The non-data colors of one theme (light or dark).

    Data encodings (the qualitative palette, continuous scales, LISA cluster colors) do
    not change with the theme; everything around them does. ``paper``/``plot`` of
    ``None`` leave the base template's white background in place (the light theme).
    """

    name: str
    base_template: str
    template_name: str
    paper: str | None
    plot: str | None
    text: str
    muted: str
    grid: str
    zeroline: str
    legend_bg: str
    hover_bg: str
    annotation_bg: str
    annotation_border: str
    refline: str
    fit_line: str
    edge: str
    neutral: str
    outline: str
    ink_rgb: str
    band: str
    connect_fill: str
    connect_line: str
    connect_edge: str
    tiles: str
    table_bg: str | None
    table_head_bg: str | None
    table_border: str | None


#: Today's light look, byte-for-byte: tests pin these literals.
LIGHT = ThemeSpec(
    name="light",
    base_template="plotly_white",
    template_name=TEMPLATE_NAME,
    paper=None,
    plot=None,
    text="#2a2a2a",
    muted="#888",
    grid="rgba(0,0,0,0.06)",
    zeroline="rgba(0,0,0,0.18)",
    legend_bg="rgba(255,255,255,0.6)",
    hover_bg="rgba(255,255,255,0.95)",
    annotation_bg=ANNOTATION_BG,
    annotation_border="rgba(0,0,0,0.2)",
    refline="rgba(0,0,0,0.35)",
    fit_line="#2a2a2a",
    edge="white",
    neutral="#d3d3d3",
    outline="black",
    ink_rgb="0,0,0",
    band="rgba(0,0,0,0.12)",
    connect_fill="#e8e8e8",
    connect_line="#ffffff",
    connect_edge="rgba(78,121,167,0.45)",
    tiles="carto-positron",
    table_bg=None,
    table_head_bg=None,
    table_border=None,
)

#: The dark navy look of the geometrics website (navy surfaces, cyan and amber accents).
DARK = ThemeSpec(
    name="dark",
    base_template="plotly_dark",
    template_name=TEMPLATE_NAME_DARK,
    paper="#0f2140",
    plot="#0f2140",
    text="#e2e8f0",
    muted="#94a3b8",
    grid="rgba(148,163,184,0.14)",
    zeroline="rgba(148,163,184,0.35)",
    legend_bg="rgba(15,33,64,0.6)",
    hover_bg="#16294d",
    annotation_bg="rgba(10,22,40,0.82)",
    annotation_border="rgba(148,163,184,0.35)",
    refline="rgba(226,232,240,0.35)",
    fit_line="#f5b453",
    edge="#0f2140",
    neutral="#3b4a63",
    outline="#e2e8f0",
    ink_rgb="226,232,240",
    band="rgba(226,232,240,0.10)",
    connect_fill="#16294d",
    connect_line="#0a1628",
    connect_edge="rgba(56,189,248,0.45)",
    tiles="carto-darkmatter",
    table_bg="#0f2140",
    table_head_bg="#16294d",
    table_border="rgba(148,163,184,0.25)",
)

THEMES: dict[str, ThemeSpec] = {"light": LIGHT, "dark": DARK}

# The process-wide theme (set_theme) and a per-call override (theme= / use_theme). The
# override lives in a ContextVar so concurrent sessions (Streamlit threads) stay isolated.
_ACTIVE_THEME: str = "light"
_OVERRIDE: ContextVar[str | None] = ContextVar("geometrics_theme", default=None)


def get_theme() -> str:
    """Return the name of the theme new figures are drawn in (``"light"`` / ``"dark"``).

    Inside a call made with ``theme=...`` this is that call's theme; otherwise the
    process-wide theme chosen with :func:`set_theme`.
    """
    return _OVERRIDE.get() or _ACTIVE_THEME


def active() -> ThemeSpec:
    """Return the :class:`ThemeSpec` of the theme new figures are drawn in."""
    return THEMES[get_theme()]


def _check_theme(theme: object, func: str = "") -> str:
    if theme not in THEMES:
        prefix = f"{func}: " if func else ""
        valid = ", ".join(repr(t) for t in THEMES)
        raise ValueError(
            f"{prefix}theme must be one of {valid} (or None); got {theme!r}"
        )
    return cast(str, theme)


def _build_template(spec: ThemeSpec) -> go.layout.Template:
    """Construct the ``geometrics`` Plotly template for ``spec`` (light or dark)."""
    axis = {
        "title": {"font": {"family": FONT_FAMILY, "size": FONT_SIZE_AXIS_TITLE}},
        "tickfont": {"family": FONT_FAMILY, "size": FONT_SIZE_TICK},
        "automargin": True,
        "gridcolor": spec.grid,
        "zerolinecolor": spec.zeroline,
        "zerolinewidth": 1,
    }
    title: dict[str, Any] = {
        "font": {"family": FONT_FAMILY, "size": FONT_SIZE_TITLE},
        "x": 0.02,
    }
    extra: dict[str, Any] = {}
    if spec.paper is not None:
        # Dark only: the light template keeps plotly_white's backgrounds untouched.
        extra = {
            "paper_bgcolor": spec.paper,
            "plot_bgcolor": spec.plot,
            "geo": {"bgcolor": spec.paper, "lakecolor": spec.paper},
            "polar": {"bgcolor": spec.plot},
        }
        if _supports_native_subtitle():
            title["subtitle"] = {"font": {"color": spec.muted}}
    template = go.layout.Template()
    template.layout = go.Layout(
        font={"family": FONT_FAMILY, "size": FONT_SIZE_BASE, "color": spec.text},
        title=title,
        colorway=active_colorway(),
        colorscale={
            "sequential": active_sequential_scale(),
            "diverging": active_diverging_scale(),
        },
        margin={"l": 70, "r": 30, "t": 72, "b": 60},
        legend={
            "bgcolor": spec.legend_bg,
            "borderwidth": 0,
            "itemsizing": "constant",
            "font": {"family": FONT_FAMILY, "size": FONT_SIZE_LEGEND},
            "title": {"font": {"family": FONT_FAMILY, "size": FONT_SIZE_LEGEND}},
        },
        hoverlabel={
            "bgcolor": spec.hover_bg,
            "bordercolor": spec.grid,
            "align": "left",
            "font": {
                "family": FONT_FAMILY,
                "size": FONT_SIZE_TICK,
                "color": spec.text,
            },
        },
        xaxis=dict(axis),
        yaxis=dict(axis),
        **extra,
    )
    # Shared colorbar geometry so heatmaps (correlation / missing / value) look uniform.
    template.data.heatmap = [
        go.Heatmap(colorbar={"thickness": 14, "len": 0.85, "outlinewidth": 0})
    ]
    return template


def _combined(spec: ThemeSpec) -> str:
    return f"{spec.base_template}+{spec.template_name}"


def _register_templates() -> None:
    for spec in THEMES.values():
        pio.templates[spec.template_name] = _build_template(spec)


def _supports_native_subtitle() -> bool:
    """Return ``True`` if the installed Plotly accepts ``title.subtitle`` (Plotly >= 5.22)."""
    try:
        go.layout.Title(subtitle={"text": "x"})
    except (ValueError, TypeError):
        return False
    return True


_NATIVE_SUBTITLE = _supports_native_subtitle()

# Register the light + dark templates and make ``plotly_white + geometrics`` the process-wide
# default so even figures that bypass ``apply_default_layout`` pick up the geometrics look.
_register_templates()
pio.templates.default = _combined(LIGHT)

# The combined template strings applied to every figure for belt-and-suspenders styling.
_COMBINED_TEMPLATE = _combined(LIGHT)
_COMBINED_TEMPLATE_DARK = _combined(DARK)


def set_theme(mode: str) -> None:
    """Switch geometrics figures and tables between the light and the dark navy theme.

    The theme is **process-global** (like :func:`set_palette`): every figure and Great
    Tables table built afterwards uses it, and Plotly's default template follows, so
    figures you build yourself match. One call to an ``explore_*`` / ``analyze_*``
    function can still pick the other theme with its ``theme=`` argument.

    The dark theme draws on navy surfaces with light text, dark-safe reference lines and
    stat boxes, a slate "not significant" class on LISA maps, dark tables, and
    ``carto-darkmatter`` tiles for maps left at ``tiles="auto"``. Data colors (palettes,
    scales, LISA cluster colors) are the same in both themes.

    Parameters
    ----------
    mode
        ``"light"`` (the default look) or ``"dark"``.

    Raises
    ------
    ValueError
        If ``mode`` is not a known theme.
    """
    global _ACTIVE_THEME
    _ACTIVE_THEME = _check_theme(mode, "set_theme")
    pio.templates.default = _combined(THEMES[_ACTIVE_THEME])


@contextmanager
def use_theme(theme: str | None, *, func: str = "") -> Iterator[None]:
    """Draw everything built inside the ``with`` block in ``theme`` (``None`` = inherit)."""
    if theme is None:
        yield
        return
    token = _OVERRIDE.set(_check_theme(theme, func))
    try:
        yield
    finally:
        _OVERRIDE.reset(token)


_P = ParamSpec("_P")
_R = TypeVar("_R")


def themed(fn: Callable[_P, _R]) -> Callable[_P, _R]:
    """Apply a public function's ``theme=`` keyword to everything it builds.

    ``theme`` is validated on entry (before the data checks): it is a presentation
    setting, so a typo fails before any estimation runs.
    """

    @functools.wraps(fn)
    def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        with use_theme(cast("str | None", kwargs.get("theme")), func=fn.__name__):
            return fn(*args, **kwargs)

    return wrapper


def resolve_tiles(tiles: str | None) -> str | None:
    """Resolve ``tiles="auto"`` to the active theme's base map (else pass through)."""
    return active().tiles if tiles == "auto" else tiles


def ink(alpha: float) -> str:
    """Return the theme's foreground ink (black on light, near-white on dark) at ``alpha``."""
    return f"rgba({active().ink_rgb},{alpha})"


def style_gt(gt: GT) -> GT:
    """Give a Great Tables table the active theme's surfaces (a no-op in the light theme)."""
    spec = active()
    if spec.table_bg is None:
        return gt
    border = spec.table_border
    return gt.tab_options(
        table_background_color=spec.table_bg,
        table_font_color=spec.text,
        table_font_color_light=spec.text,
        heading_background_color=spec.table_bg,
        column_labels_background_color=spec.table_head_bg,
        row_group_background_color=spec.table_head_bg,
        stub_background_color=spec.table_bg,
        source_notes_background_color=spec.table_bg,
        table_border_top_color=border,
        table_border_bottom_color=border,
        heading_border_bottom_color=border,
        column_labels_border_top_color=border,
        column_labels_border_bottom_color=spec.fit_line,
        row_group_border_top_color=border,
        row_group_border_bottom_color=border,
        table_body_hlines_color=border,
        table_body_border_top_color=border,
        table_body_border_bottom_color=border,
        stub_border_color=border,
        source_notes_border_bottom_color=border,
    )


def set_palette(mode: str) -> None:
    """Switch the global geometrics color palette.

    The palette is **process-global**: it affects every subsequent geometrics figure —
    grouped series colors (via :func:`color_for`), the heatmap / scatter color scales, and
    the registered Plotly template's colorway. The default look is unchanged until you opt
    in, so existing figures keep their colors unless you call this.

    Parameters
    ----------
    mode
        ``"default"`` (the Tableau 10 palette, today's look) or ``"colorblind"`` (the
        Okabe-Ito colorblind-safe qualitative palette plus colorblind-safe sequential and
        diverging scales).

    Raises
    ------
    ValueError
        If ``mode`` is not a known palette.
    """
    global _ACTIVE_PALETTE
    if mode not in _QUALITATIVE:
        valid = ", ".join(sorted(_QUALITATIVE))
        raise ValueError(f"unknown palette {mode!r}; choose from {valid}")
    _ACTIVE_PALETTE = mode
    # Rebuild and re-register the templates so their baked-in colorway/colorscale reflect the
    # new palette; apply_default_layout applies these by name, so this makes the change take
    # effect for every subsequent figure.
    _register_templates()


def get_palette() -> str:
    """Return the name of the currently active palette (``"default"`` / ``"colorblind"``)."""
    return _ACTIVE_PALETTE


def _make_title(title: str | None, subtitle: str | None) -> dict:
    """Build a Plotly ``title`` dict, using a native subtitle when supported else emulating it."""
    text = title or ""
    if subtitle is None:
        return {"text": text}
    if _NATIVE_SUBTITLE:
        return {"text": text, "subtitle": {"text": subtitle}}
    sub_size = int(FONT_SIZE_TITLE * 0.65)
    return {
        "text": f"{text}<br>"
        f"<span style='font-size:{sub_size}px;color:{active().muted}'>{subtitle}</span>"
    }


def apply_default_layout(
    fig: go.Figure,
    *,
    dark: bool | None = None,
    title: str | None = None,
    subtitle: str | None = None,
    **layout_kwargs: object,
) -> go.Figure:
    """Apply geometrics' default layout (Tableau theme, presentation fonts) to ``fig``.

    The geometrics template carries the palette, continuous scales, fonts and sizes; this
    function applies it explicitly (so per-figure output is correct regardless of the
    global default) and then forwards any extra ``layout_kwargs`` to
    :meth:`plotly.graph_objects.Figure.update_layout`.

    Parameters
    ----------
    fig
        The figure to style (modified in place and returned).
    dark
        Force the dark (``True``) or light (``False``) template; ``None`` (default)
        follows the active theme (:func:`set_theme` / a function's ``theme=``).
    title
        Optional main title for the figure. When both ``title`` and ``subtitle`` are
        ``None`` no title is set (the chart relies on its labelled axes, as before).
    subtitle
        Optional subtitle, rendered under the title (native when the installed Plotly
        supports ``title.subtitle``, otherwise emulated as a smaller second line).
    **layout_kwargs
        Extra keyword arguments forwarded to
        :meth:`plotly.graph_objects.Figure.update_layout`.
    """
    if dark is None:
        dark = active().name == "dark"
    fig.update_layout(template=_COMBINED_TEMPLATE_DARK if dark else _COMBINED_TEMPLATE)
    if title is not None or subtitle is not None:
        fig.update_layout(title=_make_title(title, subtitle))
    # A subtitle renders as a second title line inside the top margin; reserve room for it
    # so the title's descenders aren't clipped (and, in subplot figures, so it clears the
    # per-panel titles). An explicit margin in ``layout_kwargs`` always wins — applied last.
    if subtitle is not None and not _has_margin_override(layout_kwargs):
        fig.update_layout(margin_t=_SUBTITLE_TOP_MARGIN)
    if layout_kwargs:
        fig.update_layout(**layout_kwargs)
    return fig


def _has_margin_override(layout_kwargs: dict[str, object]) -> bool:
    """Return ``True`` if ``layout_kwargs`` sets the top margin (``margin`` dict or ``margin_t``)."""
    if "margin_t" in layout_kwargs:
        return True
    margin = layout_kwargs.get("margin")
    return isinstance(margin, dict) and "t" in margin


def compact_number(value: float) -> str:
    """Format ``value`` compactly for axis/legend labels — no scientific notation.

    Large magnitudes use SI-style suffixes (``27k``, ``152k``, ``1.2M``, ``3.4B``); small
    magnitudes fall back to a trimmed fixed-point (``0.44``, ``-1.8``). Used for classified
    choropleth bin labels so ranges read as ``"27k - 69k"`` rather than ``"2.654e+04"``.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "—"
    v = float(value)
    sign = "-" if v < 0 else ""
    a = abs(v)
    for cutoff, suffix in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "k")):
        if a >= cutoff:
            scaled = a / cutoff
            text = f"{scaled:.1f}".rstrip("0").rstrip(".")
            return f"{sign}{text}{suffix}"
    if a == 0:
        return "0"
    if a >= 100:
        return f"{sign}{a:.0f}"
    if a >= 1:
        return f"{sign}{a:.2f}".rstrip("0").rstrip(".")
    # sub-unit: keep enough significant digits to distinguish bin edges
    return f"{sign}{a:.3g}"


def annotation_corner(x: Iterable[float], y: Iterable[float]) -> dict[str, float | str]:
    """Pick the emptiest paper corner for an in-plot annotation box, given the plotted data.

    Returns a dict with ``x``/``y`` (paper coordinates) and matching ``xanchor``/``yanchor``
    so a stat box lands where the fewest data points are, instead of pinned to the top-left
    on top of the line. Falls back to the top-left corner when there is no finite data.
    """
    xa = np.asarray(list(x), dtype=float)
    ya = np.asarray(list(y), dtype=float)
    mask = np.isfinite(xa) & np.isfinite(ya)
    xa, ya = xa[mask], ya[mask]
    default: dict[str, float | str] = {
        "x": 0.02,
        "y": 0.98,
        "xanchor": "left",
        "yanchor": "top",
    }
    if xa.size == 0:
        return default
    xr = float(xa.max() - xa.min()) or 1.0
    yr = float(ya.max() - ya.min()) or 1.0
    nx = (xa - xa.min()) / xr
    ny = (ya - ya.min()) / yr
    regions = {
        ("left", "top"): (nx < 0.35) & (ny > 0.65),
        ("right", "top"): (nx > 0.65) & (ny > 0.65),
        ("left", "bottom"): (nx < 0.35) & (ny < 0.35),
        ("right", "bottom"): (nx > 0.65) & (ny < 0.35),
    }
    # Prefer top corners on ties (labels read more naturally near the top).
    order = [("left", "top"), ("right", "top"), ("right", "bottom"), ("left", "bottom")]
    best = min(order, key=lambda k: int(regions[k].sum()))
    xanchor, yanchor = best
    placed: dict[str, float | str] = {
        "x": 0.02 if xanchor == "left" else 0.98,
        "y": 0.98 if yanchor == "top" else 0.02,
        "xanchor": xanchor,
        "yanchor": yanchor,
    }
    return placed


def color_for(index: int) -> str:
    """Return the active-palette color for a 0-based series ``index`` (wraps around)."""
    cw = active_colorway()
    return cw[index % len(cw)]


def diverging_color(value: float) -> str:
    """Map a value in ``[-1, 1]`` to an ``rgb(...)`` string on :data:`DIVERGING_SCALE`.

    Used for the correlation ellipse fills so they match the heatmap's diverging scale.
    ``-1`` is Tableau red, ``0`` near-white, ``+1`` Tableau blue, with linear
    interpolation between the scale's anchor stops.
    """
    v = max(-1.0, min(1.0, value))
    pos = (v + 1.0) / 2.0  # map [-1, 1] -> [0, 1]
    stops = active_diverging_scale()
    for i in range(len(stops) - 1):
        p0, c0 = float(stops[i][0]), str(stops[i][1])
        p1, c1 = float(stops[i + 1][0]), str(stops[i + 1][1])
        if pos <= p1:
            t = 0.0 if p1 == p0 else (pos - p0) / (p1 - p0)
            r0, g0, b0 = _hex_to_rgb(c0)
            r1, g1, b1 = _hex_to_rgb(c1)
            r = round(r0 + (r1 - r0) * t)
            g = round(g0 + (g1 - g0) * t)
            b = round(b0 + (b1 - b0) * t)
            return f"rgb({r},{g},{b})"
    return f"rgb{_hex_to_rgb(str(stops[-1][1]))}"


def _hex_to_rgb(value: str) -> tuple[int, int, int]:
    """Convert a ``#rrggbb`` hex string to an ``(r, g, b)`` integer tuple."""
    h = value.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


# Fixed categorical semantics for spatial-analysis maps. LISA colors follow the
# splot/GeoDa convention so cluster maps read identically across the ecosystem.
LISA_COLORS = {
    "High-High": "#d7191c",
    "Low-Low": "#2c7bb6",
    "Low-High": "#abd9e9",
    "High-Low": "#fdae61",
    "Not significant": "#d3d3d3",
}
CLUB_COLORS = (
    COLOR_SEQUENCE  # clubs are ordinal-categorical; reuse the qualitative cycle
)


def lisa_colors() -> dict[str, str]:
    """Return :data:`LISA_COLORS` with the active theme's "Not significant" neutral."""
    return {**LISA_COLORS, "Not significant": active().neutral}


MAP_SEQUENTIAL = SEQUENTIAL_SCALE
MAP_DIVERGING = DIVERGING_SCALE

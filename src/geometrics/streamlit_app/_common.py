"""Shared result-rendering helpers for the app pages.

Every geometrics result renders the same way — the figure, the plain-language
``.interpret()`` right under it (the apps' teaching contract), and expanders for the
publication table / tidy frame / concept explainer. Estimation errors degrade to a
friendly ``st.info`` so an ungated edge case never crashes a page.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import suppress
from typing import Any

import streamlit as st

from geometrics._impacts import ci_label
from geometrics._theme import PLOTLY_CONFIG

__all__ = ["compute", "interval_alpha", "show_result", "show_sandbox"]

#: Significance levels offered by the interval choice: 90%, 95% and 99% intervals.
_ALPHAS = (0.10, 0.05, 0.01)


def interval_alpha(key: str) -> float:
    """Offer a 90/95/99% confidence-interval choice and return its significance level."""
    alpha = st.select_slider(
        "Confidence interval",
        options=_ALPHAS,
        value=0.05,
        format_func=lambda a: f"{ci_label(a)} (α = {a:g})",
        key=key,
        help=(
            "Width of the intervals drawn in the figure: a 90% interval (α = 0.10) "
            "excludes zero exactly when the estimate is significant at the 10% level. "
            "The reading names the estimates significant at the chosen level."
        ),
    )
    return float(alpha)


def compute(make: Callable[[], Any]) -> Any:
    """Run ``make()`` and turn estimation errors into a friendly message (returns None)."""
    try:
        return make()
    except ImportError as exc:
        st.info(f"Missing optional dependency: {exc}")
    except (KeyError, TypeError, ValueError) as exc:
        st.info(f"Not available for this selection: {exc}")
    return None


def show_result(
    res: Any,
    *,
    fig: Any = None,
    show_gt: bool = False,
    show_df: bool = False,
) -> None:
    """Render one result: figure -> interpret -> notes -> expanders."""
    figure = fig if fig is not None else getattr(res, "fig", None)
    if figure is not None:
        st.plotly_chart(figure, width="stretch", theme=None, config=PLOTLY_CONFIG)
    with suppress(NotImplementedError):
        st.markdown(res.interpret())
    for note in getattr(res, "notes", ()):  # advisory degradation, surfaced
        st.caption(f"⚠️ {note}")
    if show_gt and getattr(res, "gt", None) is not None:
        with st.expander("📋 Publication table"):
            st.html(res.gt.as_raw_html())
    if show_df and getattr(res, "df", None) is not None:
        with st.expander("🧮 Tidy data behind the figure"):
            st.dataframe(res.df, width="stretch", hide_index=True)
    with suppress(NotImplementedError):
        explainer_md = res.explain().to_markdown()
        with st.expander("❓ What is this? (method explainer)"):
            st.markdown(explainer_md)


def show_sandbox(res: Any) -> None:
    """Render one learn_* sandbox result: figure -> summary -> interpret -> extras."""
    st.plotly_chart(res.fig, width="stretch", theme=None, config=PLOTLY_CONFIG)
    st.dataframe(res.df, width="stretch", hide_index=True)
    st.markdown(res.interpret())
    for note in getattr(res, "notes", ()):
        st.caption(f"⚠️ {note}")
    st.download_button(
        "Download the simulated data (CSV)",
        res.data.to_csv(index=False).encode(),
        file_name=f"{res.topic}_simulated.csv",
        mime="text/csv",
    )
    with st.expander("❓ What is this? (method explainer)"):
        st.markdown(res.explain().to_markdown())

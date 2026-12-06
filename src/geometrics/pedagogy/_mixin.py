"""The ``Interpretable`` mixin shared by geometrics' result dataclasses.

It declares a small, uniform, broom-style surface — ``interpret`` (plain-language reading of
*these* results), ``explain`` (the concept explainer for the method), and ``tidy`` /
``glance`` (per-term and one-row summary frames). Concrete result classes override the
methods that make sense for them; the defaults raise an informative ``NotImplementedError``.

It also makes results pleasant to look at: a compact one-line ``repr`` (tables and
figures are summarized, not dumped), and, in a notebook, a bare result displays its
figure (else its table, else its data frame) followed by its ``interpret()`` reading.
Result dataclasses are declared with ``repr=False`` so this ``__repr__`` is used.
"""

from __future__ import annotations

import dataclasses
import warnings
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import pandas as pd

    from geometrics.pedagogy._registry import Explainer

__all__ = ["Interpretable"]

_DISPLAY_ORDER = ("fig", "gt", "df")
_MAX_STR = 60


def _summarize(value: Any) -> str:
    """One short token per field: numbers rounded, tables/figures by shape or kind."""
    kind = type(value).__name__
    if value is None or isinstance(value, bool | int):
        return repr(value)
    if kind.startswith(("int", "uint", "bool")) and hasattr(value, "item"):
        return repr(value.item())  # numpy scalars
    if isinstance(value, float) or kind.startswith("float"):
        return f"{float(value):.4g}"
    if isinstance(value, str):
        return repr(value if len(value) <= _MAX_STR else value[: _MAX_STR - 1] + "…")
    if kind in ("DataFrame", "GeoDataFrame"):
        rows, cols = value.shape
        return f"<table {rows}x{cols}>"
    if kind == "Series":
        return f"<series {len(value)}>"
    if kind == "ndarray":
        return f"<array {'x'.join(str(d) for d in value.shape)}>"
    if isinstance(value, dict):
        return f"<dict {len(value)}>"
    if isinstance(value, list):
        return f"<list {len(value)}>"
    if isinstance(value, tuple):
        if len(value) <= 4 and all(
            v is None or isinstance(v, bool | int | float | str) for v in value
        ):
            return repr(value)
        return f"<tuple {len(value)}>"
    return f"<{kind}>"


class Interpretable:
    """Mixin adding ``interpret`` / ``explain`` / ``tidy`` / ``glance`` to result objects."""

    def __repr__(self) -> str:
        """Summarize the result on one line (``None`` fields and empty notes omitted)."""
        if not dataclasses.is_dataclass(self):
            return object.__repr__(self)
        parts = []
        for field in dataclasses.fields(self):
            value = getattr(self, field.name)
            if value is None:
                continue
            if field.name == "notes":
                if value:
                    parts.append(f"notes=<{len(value)} note{'s' * (len(value) != 1)}>")
                continue
            parts.append(f"{field.name}={_summarize(value)}")
        return f"{type(self).__name__}({', '.join(parts)})"

    def _ipython_display_(self) -> None:
        """Show the figure (else table, else data) and then the plain-language reading."""
        try:
            from IPython import get_ipython
            from IPython.display import Markdown, display
        except ImportError:  # pragma: no cover - IPython is what calls this hook
            print(repr(self))
            return
        shell = get_ipython()
        if shell is None or not hasattr(shell, "kernel"):
            # Terminal IPython: displaying a figure would open a browser window.
            print(repr(self))
            return
        shown = next(
            (
                getattr(self, name)
                for name in _DISPLAY_ORDER
                if getattr(self, name, None) is not None
            ),
            None,
        )
        if shown is not None:
            display(shown)
        try:
            reading = self.interpret()
        except NotImplementedError:
            return
        except Exception as exc:  # a reading must never break display
            from geometrics._warnings import GeometricsWarning, find_stack_level

            warnings.warn(
                f"{type(self).__name__}.interpret() failed ({exc!r}); showing the "
                "result without its reading",
                GeometricsWarning,
                stacklevel=find_stack_level(),
            )
            return
        display(Markdown(reading))

    def interpret(self, *, lang: str = "en") -> str:
        """Return a plain-language, Markdown reading of these results."""
        raise NotImplementedError(
            f"interpret() is not available for {type(self).__name__}"
        )

    def explain(self, *, lang: str = "en") -> Explainer:
        """Return the concept explainer for the method that produced these results."""
        raise NotImplementedError(
            f"explain() is not available for {type(self).__name__}"
        )

    def tidy(self) -> pd.DataFrame:
        """Return a tidy, per-term/row data frame (broom-style ``tidy``)."""
        raise NotImplementedError(f"tidy() is not available for {type(self).__name__}")

    def glance(self) -> pd.DataFrame:
        """Return a one-row, model-level summary data frame (broom-style ``glance``)."""
        raise NotImplementedError(
            f"glance() is not available for {type(self).__name__}"
        )

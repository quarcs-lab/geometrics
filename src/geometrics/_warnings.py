"""Warning classes and stack-level helper (standard library only, cheap to import).

Kept apart from :mod:`geometrics._validation` (which imports geopandas) so the public
``geometrics.GeometricsWarning`` names, the theme module and the deprecation helpers
load without pulling in the geospatial stack.
"""

from __future__ import annotations

import inspect
import os
from pathlib import Path

__all__ = ["GeometricsDeprecationWarning", "GeometricsWarning", "find_stack_level"]


class GeometricsWarning(UserWarning):
    """Advisory warning raised by geometrics (e.g. dropped rows, sampling).

    A subclass of :class:`UserWarning`, so existing ``pytest.warns(UserWarning)``
    callers keep matching while users can silence *only* geometrics' advisory notices
    with ``warnings.filterwarnings("ignore", category=geometrics.GeometricsWarning)``.
    """


class GeometricsDeprecationWarning(GeometricsWarning, FutureWarning):
    """A renamed argument or value that still works but will be removed.

    A :class:`FutureWarning` (not a :class:`DeprecationWarning`) so it is shown by
    default in notebooks, Colab and scripts, where a deprecation in third-party code
    would otherwise stay hidden; and a :class:`GeometricsWarning`, so filtering
    geometrics' advisories also covers it. The message names the replacement and the
    release that removes the old spelling.
    """


_PACKAGE_DIR = str(Path(__file__).resolve().parent) + os.sep


def find_stack_level() -> int:
    """Return the ``stacklevel`` that points a warning at the first frame outside geometrics.

    Counting the package's own frames (this one included, standing in for the
    :func:`warnings.warn` call) keeps every warning attributed to the user's line no
    matter how many internal helpers or decorators sit in between.
    """
    frame = inspect.currentframe()
    level = 0
    try:
        while frame is not None and frame.f_code.co_filename.startswith(_PACKAGE_DIR):
            level += 1
            frame = frame.f_back
    finally:
        del frame
    return max(level, 1)

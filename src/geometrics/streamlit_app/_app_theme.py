"""The apps' dark navy look: one palette, two consumers.

Streamlit reads its theme from ``.streamlit/config.toml`` in the folder it is started
from, which is the repository root on Community Cloud but anything at all when a user
runs ``geometrics-explore``. So the same palette reaches the apps twice:

* :func:`config_toml` renders the repository's ``.streamlit/config.toml`` (for the
  hosted apps, run from the repository root), and
* :func:`theme_flags` renders the ``--theme.*`` command-line flags the launchers pass
  to ``streamlit run`` (for local launches from any folder).

``tests/test_streamlit_app.py`` keeps the committed ``config.toml`` equal to
:func:`config_toml`. The colours are the docs site's (``docs/theme-dark.scss``) and the
figures' (``geometrics._theme.DARK``). This module imports nothing from Streamlit, so
the launchers can use it before the extra is checked.
"""

from __future__ import annotations

__all__ = ["APP_THEME", "APP_SIDEBAR_THEME", "config_toml", "theme_flags"]

_INTER = "Inter:https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap"
_MONO = (
    "JetBrains Mono:https://fonts.googleapis.com/css2?"
    "family=JetBrains+Mono:wght@400;600&display=swap"
)

#: ``[theme]``: navy surfaces, slate text, amber accent, cyan links. The primary colour
#: is the site's amber taken deeper (``#b45309``): Streamlit always writes primary-button
#: labels and selected chips in white, which the light amber ``#f5b453`` would leave at
#: 1.9:1 contrast; ``#b45309`` gives 5.0:1 against white and 3.6:1 against the navy page.
APP_THEME: dict[str, str | bool] = {
    "base": "dark",
    "primaryColor": "#b45309",
    "backgroundColor": "#0a1628",
    "secondaryBackgroundColor": "#0f2140",
    "textColor": "#e2e8f0",
    "linkColor": "#38bdf8",
    "borderColor": "#1e3a66",
    "codeBackgroundColor": "#081120",
    "font": _INTER,
    "headingFont": _INTER,
    "codeFont": _MONO,
    "baseRadius": "0.6rem",
    "showSidebarBorder": True,
}

#: ``[theme.sidebar]``: a shade darker than the page, like the docs' navbar.
APP_SIDEBAR_THEME: dict[str, str | bool] = {
    "backgroundColor": "#081120",
    "secondaryBackgroundColor": "#0f2140",
}

_SECTIONS = (("theme", APP_THEME), ("theme.sidebar", APP_SIDEBAR_THEME))


def _toml_value(value: str | bool) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _flag_value(value: str | bool) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return value


def config_toml() -> str:
    """Render the palette as the text of ``.streamlit/config.toml``."""
    lines = [
        "# Generated from geometrics.streamlit_app._app_theme (the launchers pass the same",
        "# values as --theme.* flags); tests/test_streamlit_app.py keeps the two in sync.",
    ]
    for section, values in _SECTIONS:
        lines += ["", f"[{section}]"]
        lines += [f"{key} = {_toml_value(value)}" for key, value in values.items()]
    return "\n".join(lines) + "\n"


def theme_flags() -> list[str]:
    """Render the palette as ``streamlit run`` flags (``--theme.base dark ...``)."""
    flags: list[str] = []
    for section, values in _SECTIONS:
        for key, value in values.items():
            flags += [f"--{section}.{key}", _flag_value(value)]
    return flags

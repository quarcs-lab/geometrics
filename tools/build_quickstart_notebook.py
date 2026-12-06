#!/usr/bin/env python
"""Build the Google Colab notebooks from the docs pages.

The docs pages (the three module pages ``docs/explore.qmd`` / ``docs/analyze.qmd`` /
``docs/learn.qmd``, the articles under ``docs/articles/`` and the home page) are the
single source of truth for the code-along walkthroughs. This script regenerates one
notebook per page under ``notebooks/`` so the two never drift — each can be opened
straight from GitHub in Google Colab (the code boxes of each page link to its notebook).
``bolivia343_construction.ipynb`` is authored by hand and not generated here.

The conversion is ``quarto convert`` (the canonical ``.qmd`` -> ``.ipynb`` mapping:
prose -> markdown cells, ``{python}`` blocks -> code cells) followed by light
post-processing with ``nbformat``: the YAML front-matter, site-only raw HTML, Quarto
cell options (``#|``) and div fences (``:::``) are stripped, links to other pages become
absolute site URLs, and three cells are prepended — a title cell, a GitHub ``pip
install`` so the notebook is runnable from a cold Colab runtime, and a setup cell that
forces Plotly's ``colab`` renderer and the docs' dark theme. The home notebook is built
from the home page's executed code only.

Run it through uv (quarto must be on PATH)::

    uv run python tools/build_quickstart_notebook.py

or simply ``make notebooks``.
"""

from __future__ import annotations

import posixpath
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell

REPO = Path(__file__).resolve().parents[1]
SITE = "https://quarcs-lab.github.io/geometrics"

_RESTART_NOTE = (
    "> The first cell installs everything and then **restarts the Colab runtime "
    "once** so upgraded packages load cleanly. When it reconnects, run the cells "
    "again (Runtime > Run all) — the install cell skips the restart the second "
    "time."
)

PAGES = [
    {
        "qmd": "docs/explore.qmd",
        "slug": "explore",
        "title_md": (
            "# Explore regional data — the geometrics Explore module\n"
            "\n"
            "_Notebook version: built {BUILD_STAMP} — re-open this notebook from GitHub "
            "if yours is older, to get the latest version._\n"
            "\n"
            "A cloud-runnable walkthrough of the **Explore** module of "
            "[geometrics](https://github.com/quarcs-lab/geometrics): choropleths, "
            "spatial weights, Moran and LISA, and space-time views of the regional "
            "distribution, on 520 Indian districts observed by satellite nighttime "
            "lights (1996-2010). Run the install cell below first, then run the rest "
            "top to bottom.\n"
            "\n"
            f"{_RESTART_NOTE}\n"
            "\n"
            "This notebook mirrors the [Explore page]"
            "(https://quarcs-lab.github.io/geometrics/explore.html) of the docs."
        ),
    },
    {
        "qmd": "docs/analyze.qmd",
        "slug": "analyze",
        "title_md": (
            "# Analyze convergence and inequality — the geometrics Analyze module\n"
            "\n"
            "_Notebook version: built {BUILD_STAMP} — re-open this notebook from GitHub "
            "if yours is older, to get the latest version._\n"
            "\n"
            "A cloud-runnable walkthrough of the **Analyze** module of "
            "[geometrics](https://github.com/quarcs-lab/geometrics): beta/sigma/club "
            "convergence, spatial models with LeSage-Pace impacts and diagnostics, "
            "Markov dynamics, and inequality decomposition, on the Bolivia "
            "PWT-anchored GDP panel (112 provinces, 2012-2022). Run the install cell "
            "below first, then run the rest top to bottom.\n"
            "\n"
            f"{_RESTART_NOTE}\n"
            "\n"
            "This notebook mirrors the [Analyze page]"
            "(https://quarcs-lab.github.io/geometrics/analyze.html) of the docs."
        ),
    },
    {
        "qmd": "docs/learn.qmd",
        "slug": "learn",
        "title_md": (
            "# Learn spatial analysis — the geometrics Learn module\n"
            "\n"
            "_Notebook version: built {BUILD_STAMP} — re-open this notebook from GitHub "
            "if yours is older, to get the latest version._\n"
            "\n"
            "A cloud-runnable walkthrough of the **Learn** module of "
            "[geometrics](https://github.com/quarcs-lab/geometrics): plain-language "
            "`.interpret()` / `.explain()` on real results, the 30-topic concept "
            "index, and the `learn_*` sandboxes that simulate data from a known truth "
            "so you can watch each estimator recover it. Run the install cell below "
            "first, then run the rest top to bottom.\n"
            "\n"
            f"{_RESTART_NOTE}\n"
            "\n"
            "This notebook mirrors the [Learn page]"
            "(https://quarcs-lab.github.io/geometrics/learn.html) of the docs."
        ),
    },
    {
        "qmd": "docs/articles/india-case-study.qmd",
        "slug": "india_case_study",
        "title_md": (
            "# The India case study — regional growth, convergence, and inequality "
            "from outer space\n"
            "\n"
            "_Notebook version: built {BUILD_STAMP} — re-open this notebook from GitHub "
            "if yours is older, to get the latest version._\n"
            "\n"
            "An end-to-end replication arc with "
            "[geometrics](https://github.com/quarcs-lab/geometrics): 520 Indian "
            "districts observed by satellite nighttime lights (1996-2010), following "
            "the analysis of [Mendez, Kabiraj & Li]"
            "(https://github.com/quarcs-lab/project2025s-py) — maps, spatial "
            "dependence, beta/sigma/club convergence, spatial spillovers (SDM), "
            "distribution dynamics, and inequality decomposition. Run the install cell "
            "below first, then run the rest top to bottom.\n"
            "\n"
            "> The first cell installs everything and then **restarts the Colab runtime "
            "once** so upgraded packages load cleanly. When it reconnects, run the cells "
            "again (Runtime > Run all) — the install cell skips the restart the second "
            "time.\n"
            "\n"
            "This notebook mirrors the [India case study article]"
            "(https://quarcs-lab.github.io/geometrics/articles/india-case-study.html) "
            "of the docs."
        ),
    },
]

#: Articles with a generated notebook (``bolivia343-construction`` is hand-authored).
ARTICLES = (
    ("data-model", "data_model"),
    ("convergence", "convergence"),
    ("spatial-dependence", "spatial_dependence"),
    ("spillovers", "spillovers"),
    ("spatial-panel", "spatial_panel"),
    ("inequality", "inequality"),
    ("dynamics", "dynamics"),
    ("bolivia-dataset", "bolivia_dataset"),
)


def _front_matter(qmd: Path) -> dict[str, str]:
    """Read the ``title`` / ``subtitle`` strings of a page's YAML front matter."""
    match = re.match(r"\s*---\n(.*?)\n---", qmd.read_text(encoding="utf-8"), re.DOTALL)
    fields = {}
    for line in (match.group(1) if match else "").splitlines():
        key, sep, value = line.partition(":")
        if sep and key in ("title", "subtitle"):
            fields[key] = value.strip().strip('"')
    return fields


def article_page(page: str, slug: str) -> dict:
    meta = _front_matter(REPO / "docs" / "articles" / f"{page}.qmd")
    title = meta.get("title", page)
    subtitle = meta.get("subtitle", "")
    lead = f"{subtitle.rstrip('.')}. " if subtitle else ""
    return {
        "qmd": f"docs/articles/{page}.qmd",
        "slug": slug,
        "title_md": (
            f"# {title}\n"
            "\n"
            "_Notebook version: built {BUILD_STAMP} — re-open this notebook from GitHub "
            "if yours is older, to get the latest version._\n"
            "\n"
            f"{lead}A cloud-runnable version of the [{title}]"
            f"({SITE}/articles/{page}.html) article of the "
            "[geometrics](https://github.com/quarcs-lab/geometrics) docs. Run the "
            "install cell below first, then run the rest top to bottom.\n"
            "\n"
            f"{_RESTART_NOTE}"
        ),
    }


PAGES += [article_page(page, slug) for page, slug in ARTICLES]

HOME = {
    "qmd": "docs/index.qmd",
    "slug": "home",
    "title_md": (
        "# geometrics — regional growth, convergence and inequality, spatially\n"
        "\n"
        "_Notebook version: built {BUILD_STAMP} — re-open this notebook from GitHub "
        "if yours is older, to get the latest version._\n"
        "\n"
        "The code of the [geometrics home page](" + SITE + "/): load the bundled "
        "India case study, build spatial weights, and map local clusters of night "
        "lights beside their Moran scatterplot, with a plain-language reading. Run the "
        "install cell below first, then run the rest top to bottom.\n"
        "\n"
        f"{_RESTART_NOTE}"
    ),
}

# The [all] extra brings giddy (distribution dynamics) and kaleido (PNG export). The
# second pip line force-refreshes only the geometrics code to the latest main commit
# (pip skips a git reinstall when the version string is unchanged, so a warm runtime
# would otherwise keep stale code). The cell then restarts the Colab runtime ONCE
# (guarded by a /tmp flag so "Run all" does not loop): Colab pre-imports plotly/numpy at
# startup, so without a restart the kernel can keep stale modules in sys.modules.
INSTALL_CELL = """import importlib.util
import os

!pip install -q "geometrics[all] @ git+https://github.com/quarcs-lab/geometrics.git"
!pip install -q --force-reinstall --no-deps "geometrics @ git+https://github.com/quarcs-lab/geometrics.git"

_RESTART_FLAG = "/tmp/.geometrics_runtime_restarted"
_ON_COLAB = importlib.util.find_spec("google.colab") is not None
if _ON_COLAB and not os.path.exists(_RESTART_FLAG):
    with open(_RESTART_FLAG, "w"):
        pass
    print("Install complete - restarting the runtime once so packages load cleanly.")
    print("After it reconnects, run the cells again (Runtime > Run all).")
    os.kill(os.getpid(), 9)"""

# Colab does not always pick a Plotly renderer that draws figures returned as the last
# cell expression, so force the dedicated "colab" renderer there. A no-op in Jupyter.
SETUP_CELL = (
    "# Ensure Plotly figures render in Google Colab (a no-op elsewhere).\n"
    "import plotly.io as pio\n"
    "\n"
    "import geometrics as gm\n"
    "\n"
    "try:\n"
    "    import google.colab  # noqa: F401  (present only on Colab)\n"
    "\n"
    '    pio.renderers.default = "colab"\n'
    "except ImportError:\n"
    "    pass\n"
    "\n"
    'gm.set_theme("dark")  # the docs\' look; "light" (the default) suits white pages'
)

KERNELSPEC = {"display_name": "Python 3", "language": "python", "name": "python3"}


def _strip_front_matter(source: str) -> str:
    """Remove a leading ``---\\n...\\n---`` YAML block, keeping any prose after it."""
    match = re.match(r"\s*---\n.*?\n---\n?", source, flags=re.DOTALL)
    return source[match.end() :].lstrip("\n") if match else source


def _strip_raw_html(source: str) -> str:
    """Remove ```` ```{=html} ... ``` ```` raw blocks (site-only)."""
    return re.sub(r"```\{=html\}\n.*?\n```\n?", "", source, flags=re.DOTALL).lstrip(
        "\n"
    )


_LINK = re.compile(r"\]\((?!https?://|#|mailto:)([^)\s]+?)\.qmd(#[^)\s]*)?\)")


def _absolute_links(source: str, page: str) -> str:
    """Point ``[text](other.qmd)`` links at the published site."""
    base = posixpath.dirname(page)

    def absolute(match: re.Match[str]) -> str:
        target = posixpath.normpath(posixpath.join(base, match.group(1)))
        return f"]({SITE}/{target}.html{match.group(2) or ''})"

    return _LINK.sub(absolute, source)


def _strip_fences(source: str) -> str:
    """Drop Quarto div fences (``::: {.callout-note}`` / ``:::``), keeping their text."""
    return re.sub(r"(?m)^:::+.*\n?", "", source)


def _strip_cell_options(source: str) -> str:
    """Drop Quarto cell options (``#| ...`` lines) from a code cell."""
    return re.sub(r"(?m)^#\|.*\n?", "", source)


def convert_with_quarto(qmd: Path, dest: Path) -> None:
    """Run ``quarto convert`` to turn ``qmd`` into the notebook ``dest``."""
    quarto = shutil.which("quarto")
    if quarto is None:
        sys.exit("quarto not found on PATH — install it or run inside CI's docs job")
    subprocess.run([quarto, "convert", str(qmd), "--output", str(dest)], check=True)


def build_one(page: dict, build_stamp: str) -> Path:
    """Generate ``notebooks/<slug>.ipynb`` from the page's qmd source."""
    src_qmd = REPO / page["qmd"]
    out_ipynb = REPO / "notebooks" / f"{page['slug']}.ipynb"
    with tempfile.TemporaryDirectory() as tmp:
        converted = Path(tmp) / "converted.ipynb"
        convert_with_quarto(src_qmd, converted)
        nb = nbformat.read(converted, as_version=4)

    cells = list(nb.cells)
    if cells and cells[0].source.lstrip().startswith("---"):
        cells[0]["cell_type"] = "markdown"
        cells[0]["source"] = _strip_front_matter(cells[0].source)
    page_path = str(Path(page["qmd"]).relative_to("docs"))
    for cell in cells:
        if cell.cell_type == "markdown":
            cell["source"] = _absolute_links(
                _strip_fences(_strip_raw_html(cell.source)), page_path
            )
        elif cell.cell_type == "code":
            cell["source"] = _strip_cell_options(cell.source)
    if page.get("code_only"):
        cells = [c for c in cells if c.cell_type == "code"]
    cells = [c for c in cells if c.source.strip()]

    rendered_title = page["title_md"].replace("{BUILD_STAMP}", build_stamp)
    title_cell = new_markdown_cell(rendered_title)
    install = new_code_cell(INSTALL_CELL)
    setup = new_code_cell(SETUP_CELL)
    nb.cells = [title_cell, install, setup, *cells]

    if nb.nbformat_minor >= 5:
        title_cell["id"], install["id"], setup["id"] = "title", "install", "setup"
    else:
        for cell in nb.cells:
            cell.pop("id", None)

    nb.metadata["kernelspec"] = KERNELSPEC
    for cell in nb.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None

    nbformat.validate(nb)
    out_ipynb.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, out_ipynb)
    print(f"wrote {out_ipynb.relative_to(REPO)}  ({len(nb.cells)} cells)")
    return out_ipynb


def build() -> None:
    """Generate one Colab notebook per docs page."""
    build_stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    for page in PAGES:
        build_one(page, build_stamp)
    build_one({**HOME, "code_only": True}, build_stamp)


if __name__ == "__main__":
    build()

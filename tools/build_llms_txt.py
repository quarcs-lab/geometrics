#!/usr/bin/env python
"""Build llms.txt (committed, drift-checked) and llms-full.txt (site-only).

``docs/llms.txt`` is the curated, stable index that LLMs and agents fetch first: what
the package is, the three-input contract, and where everything lives. It is committed
and drift-checked in CI, so regenerate it whenever the public API changes::

    uv run python tools/build_llms_txt.py

``llms-full.txt`` concatenates the docs sources (qmd prose + code) plus every public
signature, docstring and runnable example (the recipes in ``tools/reference_examples.py``,
which the reference pages execute); it is emitted into ``docs/_site`` at docs-build time only
(pass ``--full`` after the site exists). ``--canonical-only`` (CI drift check) writes
just ``docs/llms.txt``.
"""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DOCS = REPO / "docs"
SITE = DOCS / "_site"
BASE = "https://quarcs-lab.github.io/geometrics"

PAGES = [
    ("Explore", "explore", "maps, weights, Moran/LISA, space-time views — India"),
    (
        "Analyze",
        "analyze",
        "beta/sigma/club convergence (India paper replication), spatial models with "
        "impacts, Markov, inequality — India and Bolivia",
    ),
    ("Learn", "learn", "the learn_* concept sandboxes and the explainer registry"),
    ("The data model", "articles/data-model", "the (gdf, df, df_dict) contract"),
    (
        "Convergence",
        "articles/convergence",
        "beta/sigma convergence and clubs; the India paper's Fig. 2 and Tables 2-3",
    ),
    ("Spatial dependence", "articles/spatial-dependence", "weights, Moran, LISA"),
    ("Spatial spillovers", "articles/spillovers", "the spreg suite and impacts"),
    (
        "Spatial panel models",
        "articles/spatial-panel",
        "fixed-effects SAR/SDM/SEM/SDEM/SAC panels (xsmle)",
    ),
    ("Regional inequality", "articles/inequality", "Gini/Theil and decompositions"),
    ("Distribution dynamics", "articles/dynamics", "Markov and spatial Markov"),
    (
        "The India case study",
        "articles/india-case-study",
        "the full replication arc, Tables 2-4 and sigma",
    ),
    (
        "The Bolivia dataset",
        "articles/bolivia-dataset",
        "PWT-anchored local GDP at three scales",
    ),
    (
        "For AI / LLMs",
        "use-with-llms",
        "how AI agents should install and call geometrics",
    ),
    ("Changelog", "changelog", "release notes"),
]


def _api_groups() -> list[tuple[str, list[str]]]:
    import geometrics as gm

    names = [n for n in gm.__all__ if n[0].islower() and n != "data"]
    return [
        ("explore_*", [n for n in names if n.startswith("explore_")]),
        ("analyze_*", [n for n in names if n.startswith("analyze_")]),
        ("learn_*", [n for n in names if n.startswith("learn_")]),
        (
            "utilities",
            [n for n in names if not n.startswith(("explore_", "analyze_", "learn_"))],
        ),
        (
            "geometrics.data",
            [
                "load_india",
                "load_india_states",
                "load_india_raw",
                "load_bolivia",
                "load_bolivia343",
                "load_bolivia_harmonized",
                "load_bolivia_departments",
                "load_bolivia_grid",
                "load_bolivia_raw",
                "load_cigarettes",
                "clear_cache",
            ],
        ),
    ]


def build_canonical() -> str:
    lines = [
        "# geometrics",
        "",
        "> Regional growth, convergence, and inequality analysis on the PySAL stack",
        "> (libpysal, esda, giddy, inequality, mapclassify, spreg, mgwr) with Plotly",
        "> figures, Great Tables, and plain-language interpretation on every result.",
        "",
        "Three inputs: gdf (geometry with ONLY the entity ID; shapefile / zipped",
        "shapefile / GeoJSON / GeoPackage via read_gdf), df (long-form panel declared",
        "with set_panel / set_labels), df_dict (6-column data dictionary: var_name,",
        "var_def, label, type, role, can_be_na). Every public function returns a frozen",
        "result dataclass with .df, .fig and/or .gt, .interpret() and .explain(); in a",
        "notebook a bare result displays its figure, then its plain-language reading.",
        "",
        "Conventions: DataFrame first, focal variable(s) next, everything else",
        "keyword-only; gdf= and w= are explicit keywords. Spatial-model names are",
        "ols|sar|sem|slx|sdm|sdem|sac. Monte-Carlo functions default to seed=12345.",
        "Figures follow gm.set_theme('light'|'dark') (light by default); every",
        "explore_*/analyze_* call also takes theme= for that call only, and every map",
        "takes tiles='auto' (tiles=None gives a tile-free vector map).",
        "",
        "Install: pip install geometrics  (extras: [dynamics] for Markov via giddy,",
        "[png] for static export, [all]).",
        "",
        "## Docs",
        "",
    ]
    lines += [f"- [{t}]({BASE}/{slug}.html): {desc}" for t, slug, desc in PAGES]
    lines += ["", "## API", ""]
    for group, names in _api_groups():
        lines.append(f"- {group}: " + ", ".join(names))
    lines += [
        "",
        "## Source",
        "",
        "- [Repository](https://github.com/quarcs-lab/geometrics)",
        f"- [API reference]({BASE}/reference/index.html)",
        f"- [llms-full.txt]({BASE}/llms-full.txt): full docs text, signatures and examples",
        "",
    ]
    return "\n".join(lines)


def _recipes() -> dict:
    """The runnable example of every reference entry (tools/reference_examples.py)."""
    sys.path.insert(0, str(REPO / "tools"))
    from reference_examples import EXAMPLES

    return EXAMPLES


def _example(recipe) -> str:
    imports = "import geometrics as gm\nfrom IPython.display import Markdown, display"
    code = "\n\n".join(
        part.strip() for part in (imports, recipe.setup, recipe.run) if part.strip()
    )
    return f"Example ({recipe.note})\n\n```python\n{code}\n```\n"


def build_full() -> str:
    import geometrics as gm

    recipes = _recipes()

    parts = [build_canonical(), "\n\n# ===== Docs pages (source) =====\n"]
    for _, slug, _ in PAGES:
        qmd = DOCS / f"{slug}.qmd"
        if qmd.exists():
            parts.append(f"\n\n## ----- {slug}.qmd -----\n\n{qmd.read_text()}")
    parts.append("\n\n# ===== Public API signatures =====\n")
    for group, names in _api_groups():
        parts.append(f"\n\n## {group}\n")
        for name in names:
            obj = (
                getattr(gm.data, name, None)
                if group == "geometrics.data"
                else getattr(gm, name, None)
            )
            if obj is None or not callable(obj):
                continue
            try:
                sig = str(inspect.signature(obj))
            except (TypeError, ValueError):
                sig = "(...)"
            doc = inspect.getdoc(obj) or ""
            parts.append(f"\n### {name}{sig}\n\n{doc}\n")
            if name in recipes:
                parts.append(f"\n{_example(recipes[name])}")
    return "".join(parts)


def main() -> None:
    canonical = build_canonical()
    (DOCS / "llms.txt").write_text(canonical)
    print(f"wrote docs/llms.txt ({len(canonical.splitlines())} lines)")
    if "--canonical-only" in sys.argv:
        return
    if SITE.exists():
        full = build_full()
        (SITE / "llms.txt").write_text(canonical)
        (SITE / "llms-full.txt").write_text(full)
        print(f"wrote docs/_site/llms-full.txt ({len(full.splitlines())} lines)")


if __name__ == "__main__":
    main()

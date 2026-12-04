#!/usr/bin/env python
"""Build standalone reference notebooks, add Quarto links, and check coverage.

Run after `quartodoc build` with --add-links to decorate generated pages.
Run with --execute in an environment with the project and all extras installed.
"""

from __future__ import annotations

import argparse
import contextlib
import io
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import quote

import nbformat
import yaml
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook
from reference_checks import CHECKS
from reference_examples import APPS, EXAMPLES

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
NOTEBOOKS = ROOT / "notebooks" / "reference"
VERIFICATION = NOTEBOOKS / "verification"
BUTTONS = {
    "usage": ("Open in Colab", "btn-outline-primary"),
    "verification": ("Verify in Colab", "btn-outline-secondary"),
}
REPO = "quarcs-lab/geometrics"
SITE = "https://quarcs-lab.github.io/geometrics"
# Tested package revision: the v0.2.1 release commit (adds the spatial panel model).
# Update the pin and execute the reference notebooks when their examples change API.
PACKAGE_REF = "dca35e7fa1089d4a20e41ba4b1243ea72ccc3ca2"
OPENING = "<!-- geometrics-reference-colab -->"
CLOSING = "<!-- /geometrics-reference-colab -->"
SETUP = """\
import geometrics as gm
from IPython.display import display

try:
    import google.colab  # Only present in Colab.
except ImportError:
    pass
else:
    import plotly.io as pio

    pio.renderers.default = "colab"
"""


def reference_names() -> list[str]:
    """Use the same inventory as the website rather than a second page list."""
    config = yaml.safe_load((DOCS / "_quarto.yml").read_text(encoding="utf-8"))
    names = [
        name
        for section in config["quartodoc"]["sections"]
        for name in section["contents"]
    ]
    if len(names) != len(set(names)):
        raise SystemExit("Duplicate API reference names")
    for label, recipes in (("usage", EXAMPLES), ("verification", CHECKS)):
        missing, extra = set(names) - recipes.keys(), recipes.keys() - set(names)
        if missing or extra:
            raise SystemExit(
                f"{label} notebook coverage mismatch: missing={sorted(missing)}, "
                f"extra={sorted(extra)}"
            )
    return names


def install_cell(extra: str) -> nbformat.NotebookNode:
    suffix = f"[{extra}]" if extra else ""
    install = (
        "import subprocess\nimport sys\n\n"
        "subprocess.check_call([\n"
        '    sys.executable, "-m", "pip", "install", "--quiet",\n'
        f'    "geometrics{suffix} @ git+https://github.com/{REPO}.git@{PACKAGE_REF}",\n'
        "])"
    )
    return new_code_cell(install, metadata={"tags": ["reference-install"]})


def make_notebook(name: str) -> str:
    example = EXAMPLES[name]
    cells = [
        new_markdown_cell(
            f"# `{name}()`\n\n{example.note}\n\n"
            f"[GeoMetrics API reference]({SITE}/reference/{name}.html)\n\n"
            "Use **Runtime → Run all** in a fresh Colab session. The first cell "
            "installs a pinned GeoMetrics revision. Case-study loaders download "
            "and cache public data when first needed."
        ),
        install_cell(example.extra),
        new_code_cell(SETUP.rstrip()),
    ]
    if example.setup:
        cells += [
            new_markdown_cell("## Prepare the example data"),
            new_code_cell(example.setup.strip()),
        ]
    cells += [
        new_markdown_cell(f"## Use `{name}()`"),
        new_code_cell(example.run.strip()),
    ]
    if name in APPS:
        cells.append(
            new_markdown_cell(
                "## Open the full app locally\n\n"
                "Run the following in a local Python session with the "
                "`geometrics[streamlit]` extra installed, then open the URL "
                "printed by Streamlit. The app has its own bundled dataset chooser.\n\n"
                f"```python\nfrom geometrics.streamlit_app import {name}\n\n"
                f"app = {name}(port=8501)\n```\n\n"
                "Use `app.terminate()` when finished."
            )
        )
    return finish_notebook(cells)


def make_verification_notebook(name: str) -> str:
    check = CHECKS[name]
    cells = [
        new_markdown_cell(
            f"# Verify `{name}()` against a known answer\n\n"
            f"{check.lesson}\n\n"
            f"[GeoMetrics API reference]({SITE}/reference/{name}.html)\n\n"
            "In a fresh Colab session, choose **Runtime → Run all**. The first "
            "cell installs a pinned GeoMetrics revision. Read the expected result "
            "before running the check. An assertion fails if the output differs "
            "from the expectation or exceeds the stated tolerance."
        ),
        install_cell(check.extra),
        new_code_cell(SETUP.rstrip()),
    ]
    if check.data:
        cells += [
            new_markdown_cell("## Setup for the check"),
            new_code_cell(check.data.strip()),
        ]
    cells += [
        new_markdown_cell("## Run the function and check the answer"),
        new_code_cell(check.verify.strip() + '\nprint("Known-answer check passed.")'),
        new_markdown_cell(f"## Try it yourself\n\n{check.experiment}"),
    ]
    return finish_notebook(cells)


def finish_notebook(cells: list[nbformat.NotebookNode]) -> str:
    for i, cell in enumerate(cells, 1):
        cell["id"] = f"reference-{i:02d}"
    notebook = new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python"},
        },
    )
    nbformat.validate(notebook)
    return nbformat.writes(notebook) + "\n"


def notebook_path(name: str, kind: str) -> Path:
    directory = NOTEBOOKS if kind == "usage" else VERIFICATION
    return directory / f"{name}.ipynb"


def colab_url(name: str, ref: str, kind: str) -> str:
    path = notebook_path(name, kind).relative_to(ROOT).as_posix()
    return f"https://colab.research.google.com/github/{REPO}/blob/{quote(ref, safe='/')}/{path}"


def add_links(names: list[str], ref: str) -> None:
    """Insert two top-of-page links without hand-editing generated files."""
    for name in names:
        page = DOCS / "reference" / f"{name}.qmd"
        content = page.read_text(encoding="utf-8")
        if OPENING in content:
            before, rest = content.split(OPENING, 1)
            _, after = rest.split(CLOSING, 1)
            content = before.rstrip("\n") + "\n\n" + after.lstrip("\n")
        heading, separator, body = content.partition("\n")
        if not separator or not heading.startswith(f"# {name} "):
            raise SystemExit(f"Unexpected Quartodoc page title in {page}")
        links = " ".join(
            f"[{label}]({colab_url(name, ref, kind)}){{.btn .{style} .btn-sm}}"
            for kind, (label, style) in BUTTONS.items()
        )
        page.write_text(
            f"{heading}\n\n{OPENING}\n{links}\n{CLOSING}\n\n{body.lstrip()}",
            encoding="utf-8",
        )


def check_rendered(names: list[str], ref: str) -> None:
    """Verify each rendered page's button points at the matching notebook."""

    class Links(HTMLParser):
        def __init__(self) -> None:
            super().__init__()
            self.colab: list[tuple[str, set[str]]] = []

        def handle_starttag(
            self, tag: str, attrs: list[tuple[str, str | None]]
        ) -> None:
            attrs_by_name = dict(attrs)
            href = attrs_by_name.get("href") or ""
            if tag == "a" and href.startswith(
                f"https://colab.research.google.com/github/{REPO}/"
            ):
                classes = set((attrs_by_name.get("class") or "").split())
                self.colab.append((href, classes))

    for name in names:
        page = DOCS / "_site" / "reference" / f"{name}.html"
        links = Links()
        links.feed(page.read_text(encoding="utf-8"))
        for kind, (_, style) in BUTTONS.items():
            expected = colab_url(name, ref, kind)
            matches = [classes for href, classes in links.colab if href == expected]
            if len(matches) != 1 or not {"btn", style} <= matches[0]:
                raise SystemExit(f"Missing or duplicate {kind} Colab button in {page}")


def execute(names: list[str]) -> None:
    """Run every usage and verification cell with dependencies preinstalled."""
    from unittest.mock import patch

    for kind in BUTTONS:
        for name in names:
            notebook = nbformat.read(notebook_path(name, kind), as_version=4)
            namespace: dict = {}
            # Build figures and tables normally; only mute the frontend output.
            with (
                patch("IPython.display.display"),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                for cell in notebook.cells:
                    if (
                        cell.cell_type == "code"
                        and "reference-install" not in cell.metadata.get("tags", [])
                    ):
                        exec(
                            compile(cell.source, f"{kind}/{name}:{cell.id}", "exec"),
                            namespace,
                        )
            print(f"PASS {kind}/{name}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="Fail instead of rewriting notebooks"
    )
    parser.add_argument(
        "--add-links", action="store_true", help="Decorate generated Quarto pages"
    )
    parser.add_argument(
        "--colab-ref", default="main", help="Notebook git ref in button links"
    )
    parser.add_argument(
        "--execute", action="store_true", help="Smoke-test example cells"
    )
    parser.add_argument(
        "--check-rendered", action="store_true", help="Check rendered buttons"
    )
    args = parser.parse_args()
    names = reference_names()
    VERIFICATION.mkdir(parents=True, exist_ok=True)
    expected_paths = {
        notebook_path(name, kind): builder(name)
        for name in names
        for kind, builder in (
            ("usage", make_notebook),
            ("verification", make_verification_notebook),
        )
    }
    if args.check:
        stale = [
            str(p.relative_to(NOTEBOOKS))
            for p, expected in expected_paths.items()
            if not p.exists() or p.read_text(encoding="utf-8") != expected
        ]
        stale += [
            str(p.relative_to(NOTEBOOKS))
            for directory in (NOTEBOOKS, VERIFICATION)
            for p in directory.glob("*.ipynb")
            if p not in expected_paths
        ]
        if stale:
            raise SystemExit(
                f"Missing or stale reference notebooks: {', '.join(sorted(stale))}"
            )
    else:
        for path, content in expected_paths.items():
            path.write_text(content, encoding="utf-8")
    if args.add_links:
        add_links(names, args.colab_ref)
    if args.check_rendered:
        check_rendered(names, args.colab_ref)
    if args.execute:
        execute(names)
    print(f"Covered {len(names)} GeoMetrics reference entries with two notebooks each")


if __name__ == "__main__":
    main()

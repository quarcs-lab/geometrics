#!/usr/bin/env python
"""Build standalone reference notebooks, enrich the reference pages, and check coverage.

Run after `quartodoc build` with --add-links to decorate the generated pages: the Open
in Colab / Verify in Colab buttons at the top, the signature marked as such for the code
boxes, and an executed Example section (the function's recipe from
tools/reference_examples.py, with its figure and plain-language reading).
Run with --execute in an environment with the project and all extras installed.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import re
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import quote

import nbformat
import yaml
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook
from reference_checks import CHECKS, PAPER_DATA, PAPER_INTRO
from reference_examples import APPS, EXAMPLES, WIDE

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
NOTEBOOKS = ROOT / "notebooks" / "reference"
VERIFICATION = NOTEBOOKS / "verification"
BUTTONS = {
    "usage": ("Open in Colab", "gm-btn--colab"),
    "verification": ("Verify in Colab", "gm-btn--verify"),
}
REPO = "quarcs-lab/geometrics"
SITE = "https://quarcs-lab.github.io/geometrics"
# Tested package revision: the v0.2.3 merge commit (0.2.2 deprecations removed).
# Update the pin and execute the reference notebooks when their examples change API.
PACKAGE_REF = "79c7b989af90b816bc065d22d54f02b08d7b24e1"
OPENING = "<!-- geometrics-reference-colab -->"
CLOSING = "<!-- /geometrics-reference-colab -->"
EXAMPLE_OPENING = "<!-- geometrics-reference-example -->"
EXAMPLE_CLOSING = "<!-- /geometrics-reference-example -->"
SIGNATURE_FENCE = "```{.python .gm-signature}"
APP_COMMANDS = {
    "ExploreApp": ("geometrics-explore", "https://geometrics-explore.streamlit.app/"),
    "AnalyzeApp": ("geometrics-analyze", "https://geometrics-analyze.streamlit.app/"),
    "LearnApp": ("geometrics-learn", "https://geometrics-learn.streamlit.app/"),
}
SETUP = """\
import geometrics as gm
from IPython.display import Markdown, display

gm.set_theme("dark")  # the docs' look; "light" (the default) suits white pages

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
    ]
    if check.paper:
        cells += [
            new_markdown_cell(f"## Replicate the published paper\n\n{PAPER_INTRO}"),
            new_code_cell(
                PAPER_DATA
                + "\n"
                + check.paper.strip()
                + '\nprint("The published results are reproduced.")'
            ),
        ]
    cells.append(new_markdown_cell(f"## Try it yourself\n\n{check.experiment}"))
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


def _strip_block(content: str, opening: str, closing: str) -> str:
    """Remove a previously inserted marker block, so enrichment is idempotent."""
    if opening not in content:
        return content
    before, rest = content.split(opening, 1)
    _, after = rest.split(closing, 1)
    return before.rstrip("\n") + "\n\n" + after.lstrip("\n")


SPHINX_ROLE = re.compile(
    r":(?:py:)?(?:class|func|meth|attr|mod|data|exc|obj):`~?([^`]+)`"
)


def _plain_roles(text: str) -> str:
    """Render Sphinx cross-reference roles as code (quartodoc prints them verbatim).

    ``:class:`~esda.moran.Moran``` becomes ```Moran``` (the ``~`` form shows the last
    component, as Sphinx does); ``:func:`geometrics.set_theme``` stays fully qualified.
    """

    def plain(match: re.Match[str]) -> str:
        target = match.group(1)
        if match.group(0).split("`", 1)[1].startswith("~"):
            target = target.rsplit(".", 1)[-1]
        return f"`{target}`"

    return SPHINX_ROLE.sub(plain, text)


def example_section(name: str) -> str:
    """The page's Example section: the recipe as one executed cell (apps: static)."""
    example = EXAMPLES[name]
    heading = "## Example {.doc-section .doc-section-example}"
    if name in APPS:
        command, url = APP_COMMANDS[name]
        return (
            f"{heading}\n\n"
            f"Start the no-code app for {APPS[name]} on your computer (it opens in "
            "your browser), or use the hosted version.\n\n"
            f"```python\nfrom geometrics.streamlit_app import {name}\n\n"
            f"app = {name}(port=8501)  # starts the app and opens it in your browser\n"
            "# ... explore ...\n"
            "app.terminate()  # stops the server when finished\n```\n\n"
            "Or from a terminal:\n\n"
            f'```bash\npip install "geometrics[streamlit]"\n{command}\n```\n\n'
            f"[Launch the hosted app]({url}){{.gm-btn .gm-btn--app .gm-btn--sm "
            'target="_blank" rel="noopener"}\n'
        )
    options = ["#| warning: false"]
    if name in WIDE:
        options.append("#| classes: gm-wide")
    code = "\n".join(
        [
            *options,
            "import geometrics as gm",
            "from IPython.display import Markdown, display",
            "",
            *([example.setup.strip(), ""] if example.setup.strip() else []),
            example.run.strip(),
        ]
    )
    return f"{heading}\n\n{example.note}\n\n```{{python}}\n{code}\n```\n"


def add_links(names: list[str], ref: str) -> None:
    """Decorate each generated page: buttons, signature box, executed Example."""
    for name in names:
        page = DOCS / "reference" / f"{name}.qmd"
        content = page.read_text(encoding="utf-8")
        content = _strip_block(content, OPENING, CLOSING)
        content = _strip_block(content, EXAMPLE_OPENING, EXAMPLE_CLOSING)
        heading, separator, body = content.partition("\n")
        if not separator or not heading.startswith(f"# {name} "):
            raise SystemExit(f"Unexpected Quartodoc page title in {page}")
        body = _plain_roles(body.lstrip())
        if body.startswith("```python\n"):
            body = SIGNATURE_FENCE + body[len("```python") :]
        elif not body.startswith(SIGNATURE_FENCE):
            raise SystemExit(f"No signature block under the title of {page}")
        usage, verification = (
            f"[{label}]({colab_url(name, ref, kind)})"
            f"{{.gm-btn .{style} .gm-btn--sm"
            + (' data-gm-notebook="usage"' if kind == "usage" else "")
            + ' target="_blank" rel="noopener"}'
            for kind, (label, style) in BUTTONS.items()
        )
        actions = f"::: {{.gm-ref-actions}}\n{usage} {verification}\n:::"
        page.write_text(
            f"{heading}\n\n{OPENING}\n{actions}\n{CLOSING}\n\n{body.rstrip()}\n\n"
            f"{EXAMPLE_OPENING}\n{example_section(name)}{EXAMPLE_CLOSING}\n",
            encoding="utf-8",
        )
    index = DOCS / "reference" / "index.qmd"
    index.write_text(_plain_roles(index.read_text(encoding="utf-8")), encoding="utf-8")


EXAMPLE_SECTION = re.compile(r'<section[^>]*class="[^"]*\bdoc-section-example(?![\w-])')


def check_rendered(names: list[str], ref: str) -> None:
    """Verify each rendered page: buttons, signature, and an executed Example."""

    class Links(HTMLParser):
        def __init__(self) -> None:
            super().__init__()
            self.colab: list[tuple[str, set[str], dict[str, str | None]]] = []

        def handle_starttag(
            self, tag: str, attrs: list[tuple[str, str | None]]
        ) -> None:
            attrs_by_name = dict(attrs)
            href = attrs_by_name.get("href") or ""
            if tag == "a" and href.startswith(
                f"https://colab.research.google.com/github/{REPO}/"
            ):
                classes = set((attrs_by_name.get("class") or "").split())
                self.colab.append((href, classes, attrs_by_name))

    problems: list[str] = []
    for name in names:
        page = DOCS / "_site" / "reference" / f"{name}.html"
        html = page.read_text(encoding="utf-8")
        links = Links()
        links.feed(html)
        for kind, (_, style) in BUTTONS.items():
            expected = colab_url(name, ref, kind)
            matches = [
                (classes, attrs)
                for href, classes, attrs in links.colab
                if href == expected
            ]
            if len(matches) != 1 or not {"gm-btn", style} <= matches[0][0]:
                problems.append(f"{name}: missing or duplicate {kind} Colab button")
            elif kind == "usage" and matches[0][1].get("data-gm-notebook") != "usage":
                problems.append(f"{name}: the usage button lacks data-gm-notebook")
        if "gm-signature" not in html:
            problems.append(f"{name}: the signature is not marked .gm-signature")
        if "doc-section-examples" in html:
            problems.append(f"{name}: a docstring Examples section came back")
        sections = EXAMPLE_SECTION.findall(html)
        if len(sections) != 1:
            problems.append(f"{name}: {len(sections)} Example sections (want 1)")
            continue
        example = html[EXAMPLE_SECTION.search(html).start() :]
        if 'class="sourceCode' not in example:
            problems.append(f"{name}: the Example has no code box")
        if "cell-output-error" in example:
            problems.append(f"{name}: the Example raised an error")
        if name in APPS:
            continue
        run = EXAMPLES[name].run
        if "cell-output" not in example:
            problems.append(f"{name}: the Example produced no output")
        if "interpret()" in run and "cell-output-markdown" not in example:
            problems.append(f"{name}: the Example's reading is missing")
        if ".fig)" in run and "plotly-graph-div" not in example:
            problems.append(f"{name}: the Example's figure is missing")
    if problems:
        raise SystemExit("Rendered reference pages:\n  " + "\n  ".join(problems))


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

"""Docstring conventions that the API reference relies on.

The reference site executes one recipe per function (``tools/reference_examples.py``),
so docstrings carry no ``Examples`` section: a second, unexecuted example would drift
from the tested one. Every keyword that changes how a figure looks (``theme``,
``tiles``) must be documented wherever it is a parameter.
"""

from __future__ import annotations

import ast
import inspect
import re
from pathlib import Path

import pytest

import geometrics as gm

SRC = Path(gm.__file__).resolve().parent
_SECTION = re.compile(r"^\s*Examples\s*\n\s*-{3,}\s*$", re.MULTILINE)


def _docstrings(path: Path):
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(
            node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        ):
            doc = ast.get_docstring(node, clean=False)
            if doc:
                yield getattr(node, "name", "<module>"), getattr(node, "lineno", 1), doc


def test_no_docstring_has_an_examples_section():
    offenders = [
        f"{path.relative_to(SRC)}:{lineno} {name}"
        for path in sorted(SRC.rglob("*.py"))
        for name, lineno, doc in _docstrings(path)
        if _SECTION.search(doc)
    ]
    assert not offenders, (
        "Examples sections belong in tools/reference_examples.py:\n"
        + "\n".join(offenders)
    )


def _public_callables():
    for name in gm.__all__:
        obj = getattr(gm, name)
        if inspect.isfunction(obj):
            yield name, obj


@pytest.mark.parametrize("param", ["theme", "tiles"])
def test_appearance_parameters_are_documented(param):
    missing = []
    for name, fn in _public_callables():
        if param not in inspect.signature(fn).parameters:
            continue
        doc = inspect.getdoc(fn) or ""
        if not re.search(rf"^{param}\b", doc, re.MULTILINE):
            missing.append(name)
    assert not missing, f"undocumented `{param}` parameter in: {missing}"

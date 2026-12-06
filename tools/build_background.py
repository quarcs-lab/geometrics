#!/usr/bin/env python
"""Generate the docs site's page background: a faint network constellation over navy.

Two square SVG tiles, each a small spatial network: nodes placed by Mitchell's
best-candidate sampling (evenly spread, never gridded) and each node linked to its two
nearest neighbours by *toroidal* distance, so a link that leaves one edge of the tile
re-enters on the opposite edge and the tiles repeat without visible seams. Most nodes are
a faint cyan; about one in eight is amber with a soft glow. Two tiles of different sizes
are layered so the pattern does not visibly repeat, over a navy gradient with two soft
glows (cyan top right, amber bottom left). The light theme gets the same network in deep
blue and ochre at about a third of the opacity, over white.

The result is written as the ``$gm-page-bg`` SCSS value between the generated-block
markers of ``docs/theme-dark.scss`` and ``docs/theme-light.scss``. Seeded and stdlib-only,
so the output is reproducible byte for byte.

    uv run python tools/build_background.py            # rewrite both theme files
    uv run python tools/build_background.py --check    # fail if they are stale
    uv run python tools/build_background.py --preview  # write a preview page to tune it
"""

from __future__ import annotations

import argparse
import math
import random
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
SEED = 12345
MAX_TILE_BYTES = 8 * 1024
NEIGHBOURS = 2
AMBER_SHARE = 0.12


@dataclass(frozen=True)
class Palette:
    name: str
    node: str
    accent: str
    line: str
    node_opacity: tuple[float, float]
    accent_opacity: float
    glow_opacity: float
    line_opacity: float
    under: str


DARK = Palette(
    name="dark",
    node="#7dd3fc",
    accent="#f5b453",
    line="#7dd3fc",
    node_opacity=(0.18, 0.42),
    accent_opacity=0.65,
    glow_opacity=0.12,
    line_opacity=0.07,
    under=(
        "radial-gradient(60rem 40rem at 100% 0%, rgba(56,189,248,0.10), transparent 70%), "
        "radial-gradient(55rem 38rem at 0% 100%, rgba(245,180,83,0.07), transparent 70%), "
        "linear-gradient(180deg, #081120 0%, #0a1628 55%, #0c1a33 100%)"
    ),
)
LIGHT = Palette(
    name="light",
    node="#0369a1",
    accent="#b7791f",
    line="#0369a1",
    node_opacity=(0.06, 0.14),
    accent_opacity=0.22,
    glow_opacity=0.05,
    line_opacity=0.035,
    under=(
        "radial-gradient(60rem 40rem at 100% 0%, rgba(3,105,161,0.05), transparent 70%), "
        "radial-gradient(55rem 38rem at 0% 100%, rgba(183,121,31,0.04), transparent 70%), "
        "linear-gradient(180deg, #ffffff 0%, #f8fafc 55%, #f1f5f9 100%)"
    ),
)
#: (tile size in px, number of nodes, background-position offset)
TILES = ((880, 34, "0 0"), (560, 20, "211px 137px"))


def _torus_delta(a: float, b: float, size: float) -> float:
    """Signed shortest displacement from ``a`` to ``b`` on a circle of length ``size``."""
    d = (b - a) % size
    return d - size if d > size / 2 else d


def _torus_dist(p: tuple[float, float], q: tuple[float, float], size: float) -> float:
    return math.hypot(_torus_delta(p[0], q[0], size), _torus_delta(p[1], q[1], size))


def best_candidate(rng: random.Random, n: int, size: float, k: int = 18) -> list:
    """Mitchell's best-candidate sampling on the torus: evenly spread random points."""
    points = [(rng.uniform(0, size), rng.uniform(0, size))]
    while len(points) < n:
        candidates = [(rng.uniform(0, size), rng.uniform(0, size)) for _ in range(k)]
        points.append(
            max(
                candidates,
                key=lambda c: min(_torus_dist(c, p, size) for p in points),
            )
        )
    return points


def tile_svg(palette: Palette, size: int, n: int, rng: random.Random) -> str:
    points = best_candidate(rng, n, size)
    edges: set[tuple[int, int]] = set()
    for i, p in enumerate(points):
        nearest = sorted(
            (j for j in range(n) if j != i),
            key=lambda j: _torus_dist(p, points[j], size),
        )[:NEIGHBOURS]
        edges.update((min(i, j), max(i, j)) for j in nearest)

    lines = []
    for i, j in sorted(edges):
        (x1, y1), (x2, y2) = points[i], points[j]
        dx, dy = _torus_delta(x1, x2, size), _torus_delta(y1, y2, size)
        # Drawn from both ends, so a link across the tile edge appears on both sides.
        for (ax, ay), sign in (((x1, y1), 1), ((x2, y2), -1)):
            bx, by = ax + sign * dx, ay + sign * dy
            inside = 0 <= bx <= size and 0 <= by <= size
            if inside and sign == -1:
                continue  # an interior link is drawn once
            lines.append(f"<path d='M{ax:.0f} {ay:.0f}L{bx:.0f} {by:.0f}'/>")

    lo, hi = palette.node_opacity
    nodes, glows = [], []
    for x, y in points:
        if rng.random() < AMBER_SHARE:
            glows.append(f"<circle cx='{x:.0f}' cy='{y:.0f}' r='7'/>")
            nodes.append(
                f"<circle cx='{x:.0f}' cy='{y:.0f}' r='1.9' fill='{palette.accent}' "
                f"fill-opacity='{palette.accent_opacity:.2f}'/>"
            )
        else:
            r = rng.uniform(1.0, 1.7)
            nodes.append(
                f"<circle cx='{x:.0f}' cy='{y:.0f}' r='{r:.1f}' "
                f"fill-opacity='{rng.uniform(lo, hi):.2f}'/>"
            )
    return (
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{size}' height='{size}'>"
        f"<g stroke='{palette.line}' stroke-opacity='{palette.line_opacity}' "
        f"stroke-width='0.8' fill='none'>{''.join(lines)}</g>"
        f"<g fill='{palette.accent}' fill-opacity='{palette.glow_opacity}'>"
        f"{''.join(glows)}</g>"
        f"<g fill='{palette.node}'>{''.join(nodes)}</g></svg>"
    )


def data_uri(svg: str) -> str:
    return "data:image/svg+xml," + quote(svg, safe=" =:/',.-")


def page_bg(palette: Palette) -> str:
    rng = random.Random(SEED)  # the same network in both themes
    layers = []
    for size, n, position in TILES:
        uri = data_uri(tile_svg(palette, size, n, rng))
        if len(uri) > MAX_TILE_BYTES:
            raise SystemExit(f"{palette.name} {size}px tile is {len(uri)} bytes")
        layers.append(f'url("{uri}") {position}/{size}px {size}px')
    return ", ".join([*layers, palette.under])


def block(palette: Palette) -> str:
    return (
        f"// BEGIN generated by tools/build_background.py ({palette.name}) — do not edit "
        f"by hand\n$gm-page-bg: {page_bg(palette)};\n"
        f"// END generated by tools/build_background.py ({palette.name})"
    )


def rewrite(path: Path, palette: Palette) -> str:
    text = path.read_text(encoding="utf-8")
    pattern = re.compile(
        rf"// BEGIN generated by tools/build_background\.py \({palette.name}\).*?"
        rf"// END generated by tools/build_background\.py \({palette.name}\)",
        flags=re.DOTALL,
    )
    if not pattern.search(text):
        raise SystemExit(f"No generated $gm-page-bg block in {path}")
    return pattern.sub(lambda _: block(palette), text)


def preview() -> Path:
    out = ROOT / "docs" / "_site" / "background-preview.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    panes = "".join(
        f'<div style="height:100vh;background:{page_bg(p)}"></div>'
        for p in (DARK, LIGHT)
    )
    out.write_text(f"<!doctype html><body style='margin:0'>{panes}</body>")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="Fail if stale")
    parser.add_argument("--preview", action="store_true", help="Write a preview page")
    args = parser.parse_args()
    if args.preview:
        print(f"wrote {preview()}")
        return
    stale = []
    for name, palette in (("theme-dark.scss", DARK), ("theme-light.scss", LIGHT)):
        path = DOCS / name
        updated = rewrite(path, palette)
        if updated != path.read_text(encoding="utf-8"):
            if args.check:
                stale.append(name)
            else:
                path.write_text(updated, encoding="utf-8")
                print(f"wrote {path.relative_to(ROOT)}")
    if stale:
        sys.exit(
            f"Stale page background in {', '.join(stale)}: "
            "run `uv run python tools/build_background.py`"
        )


if __name__ == "__main__":
    main()

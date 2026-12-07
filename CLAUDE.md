# geometrics — development conventions

geometrics studies regional growth, convergence, and inequality with explicit spatial
methods, built on the PySAL stack (libpysal, esda, giddy, inequality, mapclassify,
spreg, mgwr) plus geopandas. It mirrors the design language of
[expdpy](https://github.com/cmg777/expdpy) by the same author.

## Toolchain

- **uv** manages the environment (`uv sync --locked --all-extras --group dev --group docs`).
  The lockfile `uv.lock` is committed. Dev tasks run through the `Makefile`
  (`make test`, `make lint`, `make typecheck`, `make docs`).
- Python floor is **3.11** (current PySAL line). `.python-version` pins local dev to 3.12.
- On Intel macs, giddy's numba chain needs `numba<0.61` + `numpy<2.1`; this is handled by
  `[tool.uv] constraint-dependencies` — do not remove it.

## The three-input data contract

Users provide:
1. `gdf` — geometry (shapefile / zipped shapefile / GeoJSON / GeoPackage or a
   GeoDataFrame) with ONLY the entity ID (+ optional name) and geometry → `read_gdf()`
2. `df` — a long-form panel (entity, time, variables) → declared via `set_panel()` /
   `set_labels(df, df_dict, set_panel=True)`
3. `df_dict` — a 6-column data dictionary: `var_name, var_def, label, type, role, can_be_na`
   (`type` ∈ entity/time/factor/logical/numeric; `role` ∈ ""/outcome/covariate/entity_name)

## Function conventions (the expdpy rulebook)

- Public functions are module-prefixed: `explore_*` (ESDA, maps, space-time descriptives)
  and `analyze_*` (estimation/inference). Cross-cutting helpers are unprefixed utilities.
- Signatures: DataFrame first, focal variable(s) next, everything else keyword-only after
  `*`. `entity`/`time` default to `None` and resolve from `df.attrs` (explicit arg wins).
  `gdf` and `w` are always explicit keyword arguments — geometry is data, never attrs.
- Every public function returns a **frozen dataclass** from `_types.py` exposing `.df`
  (tidy frame), `.fig` (Plotly) and/or `.gt` (Great Tables), named scalars, `notes`,
  and `w_spec` (human-readable weights description) where spatial. Most mix in
  `Interpretable` → `.interpret()` (plain-language, association-only: never "causes" or
  "effect of") and `.explain()` (concept explainer).
- Figures: Plotly only, themed via `_theme.apply_default_layout`; entity hover through
  `customdata`; never call `.show()`. Maps: `go.Choroplethmap` (MapLibre tiles) or
  `tiles=None` → `go.Choropleth` vector (deterministic PNG export). No matplotlib/splot.
  Every public map takes `tiles="auto"` (positron in the light theme, darkmatter in the
  dark one, via `_theme.resolve_tiles`); `_mapping.continuous_map` keeps `None`.
- Themes: `gm.set_theme("light"|"dark")` is package-wide; every `explore_*`/`analyze_*`
  is decorated `@themed` and takes a keyword-only `theme: str | None = None` (just
  before `title`) that styles that call only (a ContextVar, thread-safe for Streamlit).
  `learn_*` follow the global theme. Colors come only from `_theme.active()` tokens
  (`ink()`, `lisa_colors()`, `.neutral`, `.refline`, ...) — never a hard-coded light
  color — and every Great Table is built as `style_gt(GT(...))`. The light theme must
  stay byte-identical (tests/test_theme.py guards the tokens).
- Results print as one compact line and, in a notebook, display figure (else gt, else
  df) followed by the `interpret()` Markdown — both from the `Interpretable` mixin, so
  result dataclasses are declared `@dataclass(frozen=True, repr=False)`.
- Spatial-model names are the acronyms `ols|sar|sem|slx|sdm|sdem|sac` everywhere.
- Renames go through `_deprecation` (`renamed_kwargs`, `renamed_value`,
  `DeprecatedKeyDict`, `warn_deprecated`): the old spelling keeps working for one
  release with a `GeometricsDeprecationWarning` (a FutureWarning, so users see it) and
  is deleted at `REMOVAL_VERSION` (set it to the release after the next one when you
  add an alias). Tag every alias line `# REMOVED IN <that version>`;
  tests/test_deprecation.py checks the tags match it and fails the release that
  reaches them with the aliases still there. None is registered since 0.2.3. pytest
  turns these warnings into errors, so internal code and tests use only new names.
- Warnings use `stacklevel=find_stack_level()` (never a hard-coded number), so they
  point at the user's line whatever decorators sit in between.
- Monte-Carlo defaults: `seed=12345` in explore_*/analyze_* (sandboxes keep 0).
- Docstrings have no `Examples` section (tests/test_docstrings.py): the runnable
  examples are the recipes in `tools/reference_examples.py`.
- Validation order in every function body: `ensure_dataframe`/`ensure_geodataframe` →
  `resolve_panel(...)` → missing column `KeyError` → non-numeric `TypeError` → too few
  rows / zero variance `ValueError` → estimate → build themed figure → frozen result.
  (`@themed` validates `theme=` on entry, before all of these.) Advisory degradation
  uses `GeometricsWarning` only.
- All df/gdf/W alignment goes through `_geo._align_cross_section` / `_align_panel_wide`
  / `_align_panel_long` (gdf/W row order; `_restrict_weights` keeps edge values and
  re-standardizes when rows drop). `_align_panel_long` is the spatial-panel path: it
  follows `w.id_order`, works without a gdf, and balances the panel by dropping gapped
  units with a warning. Never hand-align.
- spreg impacts are computed in-package from `betas` + `vm` (term lookup by `name_x`
  labels), never scraped from printed summaries. SDM impacts use the exact LeSage-Pace
  split everywhere (`analyze_spatial_model(_by_weights)` default
  `impact_method="exact"`; `"legacy"` is the pre-0.2.4 adi·b direct effect).
- Interval plots take a keyword-only `alpha: float = 0.05` (any value strictly between
  0 and 1, validated by `_impacts.check_alpha`; recorded on the result) and draw
  `1 - alpha` intervals with `_impacts.critical_z(alpha)` and `ci_label(alpha)` in
  hover/subtitle text. Never hard-code 1.96 or "95%". The readings name the estimates
  significant at that level (`pedagogy._format.significance_across_sentence` /
  `effects_significance_sentence`); table stars keep the 1/5/10% levels.
- σ-convergence: the SD is on logs, the Gini/CV on levels; `method="trend"` (default,
  3+ periods) or `"endpoints"` (first vs last period). Spatial panel impacts
  (`_panel_impacts`) likewise come from the engine's estimates + VCV, looked up by
  `(equation, term)` label, never by position.

## Function documentation and Colab

- Every public function in the API reference must have **two runnable Google Colab
  notebooks**. Update both in the same change as the API or its documentation.
- Put the **Open in Colab** and **Verify in Colab** buttons at the top of each
  reference page. The usage notebook loads example data, calls the function,
  and explains its outputs. It may generate seeded data for a simulation or
  explain why the function needs no data.
- The verification notebook states a known answer, constructs repeatable data,
  runs the public function, and asserts the result. Derive estimator targets
  from planted parameters or an independent calculation; use stated tolerances
  for noisy estimates. For loaders, plots, and helpers, check a concrete
  invariant or expected behavior instead of inventing a parameter. Include a
  short exercise learners can try by changing one assumption.
- Maintain the recipes in `tools/reference_examples.py` and
  `tools/reference_checks.py`. Regenerate and commit `notebooks/reference/`
  with `uv run python tools/build_reference_colab.py`. Use `make reference` to
  regenerate both buttons and run
  `uv run python tools/build_reference_colab.py --check --execute` before publishing.
- `make reference` also gives every reference page a live **Example** section: the
  function's recipe, executed, showing its figure and `display(Markdown(...interpret()))`
  reading (recipes in the `WIDE` set get the 760px `gm-wide` class). A recipe is the
  page's example, the notebook's code and the `llms-full.txt` example at once.

## Docs site

- The site opens dark navy (`docs/theme-dark.scss`) with a light toggle
  (`theme-light.scss`); shared rules live in `gm-common.scss` and use only the `$gm-*`
  tokens. The network page background is generated: edit `tools/build_background.py`,
  then `make background` (CI runs `--check`).
- Every code block is wrapped by `docs/code-boxes.html` (Copy; Open in Colab pointing at
  the page's own notebook, found from its `a[data-gm-notebook]` marker). Give every new
  executed page a banner or button carrying `data-gm-notebook`, and a notebook: module
  pages and articles are generated by `tools/build_quickstart_notebook.py` (add new
  articles to `ARTICLES`), and CI fails on untracked or stale notebooks.
- Pages execute locally in the `geometrics-docs` kernel (`make kernel`), whose IPython
  startup file calls `gm.set_theme("dark")`, so site figures are dark in both toggle
  states. Readings use `display(Markdown(res.interpret()))`, never `print`.
- The site builds on GitHub from the committed `docs/_freeze` and never re-executes.
  Quarto reuses a page's result only while the md5 of its source matches, so any change
  to an executed page (a reference page changes with its docstring or recipe) needs
  `make docs` locally and a commit of `docs/_freeze`; `tools/check_docs.py freeze` fails
  CI otherwise. `check_docs.py rendered` also fails on light figures or local paths.
- The Streamlit apps share the palette in `streamlit_app/_app_theme.py`: it generates
  `.streamlit/config.toml` (hosted apps) and the launchers' `--theme.*` flags (local
  launches from any folder); a test keeps them equal. `run_app` draws in
  `use_theme("dark")`, and every `st.plotly_chart` passes `theme=None`.

## Tests

- `make test` = offline suite (`-m "not network"`). Markers: `network` (real data
  download), `dynamics` (giddy extra), `slow`.
- Known-answer style: synthetic lattice DGPs with planted parameters (SAR field, planted
  β-convergence, planted Markov chain); result-surface tests (frozen, fig traces,
  interpret() has no causal words); paper-parity tests (`-m network`) against the
  India paper (Mendez, Kabiraj & Li 2026, accepted-manuscript numbering): its Fig. 2,
  Tables 2-3 (Models 1-4, OLS vs SDM), Table 4 (seven weights) and the σ endpoints
  (SD of log NTL per capita 1.09 -> 0.95). The paper's per-capita series is
  `load_india()["ntl_pc"]` (1996 and 2010 only); its weights are
  `make_weights(gdf, method="knn", k=6, crs=None)` (distance bands in EPSG:7755).
- `analyze_spatial_panel_model` is pinned to genuine Stata `xsmle` 1.4.5 output in
  `tests/fixtures/xsmle`, including the paper's section 4.1 simulated data and its
  printed tables (regenerate with the do-files there, then
  `uv run python tools/build_xsmle_fixtures.py`); `tests/_xsmle_reference.py`
  reproduces the xsmle conventions geometrics deliberately does not adopt.
- `lattice_gdf` computes every cell edge from its index (`lon0 + i * step`), so
  neighbouring cells share bit-identical vertices and `Queen`/`Rook` see the full
  lattice graph. Never build edges as `x0 + step`: the float drift silently drops
  most contiguity links (an 8x8 queen lattice kept 192 of its 420).

## Version sync

The version lives in THREE files: `pyproject.toml`, `src/geometrics/__init__.py`
(`__version__`) and `CITATION.cff` (with `date-released`). Run `uv lock` after
bumping so the lockfile records it too. Keep them in sync.

The hosted Streamlit apps do not install from PyPI: Community Cloud prefers `uv.lock` to
`requirements.txt` and builds the repository's `main` with a plain `uv sync` (default
groups `dev` + `apps`, no extras; the `apps` group supplies streamlit and giddy). It
builds only on deploy, reboot or wake, so after merging app-visible changes to main,
reboot the three apps (Manage app -> ⋮ -> Reboot app, as the owner).

## Case-study data

`geometrics.data.load_india()` fetches the paper's files from GitHub raw URLs pinned to
a commit SHA (see `data/_registry.py`), cached via pooch. Never point loaders at
branches, never bundle the heavy files in the wheel. The authored dictionary CSVs in
`src/geometrics/data/` ARE bundled and are user-facing documentation — keep them precise.

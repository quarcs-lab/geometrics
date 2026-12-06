# Development tasks for geometrics. Everything runs through uv.

.PHONY: sync test test-network lint format typecheck notebooks reference llms kernel \
	background docs docs-check preview build

UV_RUN ?= uv run

sync:
	uv sync --locked --all-extras --group dev --group docs

test:
	uv run pytest -n auto --cov=geometrics --cov-report=term-missing -m "not network"

test-network:
	uv run pytest -m network

lint:
	uv run ruff check src tests tools
	uv run ruff format --check src tests tools

format:
	uv run ruff format src tests tools
	uv run ruff check --fix src tests tools

typecheck:
	uv run mypy src

notebooks:
	$(UV_RUN) python tools/build_quickstart_notebook.py
	$(UV_RUN) python tools/build_reference_colab.py

llms:
	uv run python tools/build_llms_txt.py

reference:
	$(UV_RUN) quartodoc build --config docs/_quarto.yml
	$(UV_RUN) python tools/build_reference_colab.py --check --add-links

# The docs execute in a venv-scoped kernel whose IPython startup file
# (docs/_ipython/profile_default/startup) calls gm.set_theme("dark") for the site's look.
kernel:
	$(UV_RUN) python -m ipykernel install --sys-prefix --name geometrics-docs \
		--display-name "geometrics (docs)" --env IPYTHONDIR "$(CURDIR)/docs/_ipython"

# The page background (docs/theme-*.scss) is generated; see tools/build_background.py.
background:
	$(UV_RUN) python tools/build_background.py

# Re-executes every page whose source changed since its committed docs/_freeze result
# (a reference page changes with its docstring or recipe); commit docs/_freeze after.
docs: notebooks
	$(MAKE) reference
	$(MAKE) kernel
	$(UV_RUN) quarto render docs
	$(UV_RUN) python tools/build_llms_txt.py
	$(MAKE) docs-check

docs-check:
	$(UV_RUN) python tools/check_docs.py freeze rendered pages
	$(UV_RUN) python tools/build_reference_colab.py --check --check-rendered

preview: kernel
	$(UV_RUN) quarto preview docs

# AGENTS.md

Instructions for coding agents working in this repository.

## Project overview

pygeoops is a Python library (BSD-3-Clause) with less common or extended
geospatial operations, built on shapely/geopandas: centerline/medial axis,
view angles, polygon simplification (Lang, RDP, Visvalingam-Whyatt,
topological), grid utilities, and general geometry helpers.

- `pygeoops/` — the package. Implementation lives in underscore-prefixed
  private modules (`_centerline.py`, `_general.py`, ...); the public API is
  re-exported from `pygeoops/__init__.py` via
  `from pygeoops._module import *`. Add new public functions following that
  pattern so they are importable from `pygeoops` directly.
- `pygeoops/version.txt` — single source of the version, read dynamically by
  `pyproject.toml` via setuptools.
- `pygeoops/py.typed` — the package ships type information; keep annotations
  accurate.
- `tests/` — pytest suite; test files mirror module names
  (`tests/test_centerline.py` covers `pygeoops/_centerline.py`).
- `benchmark/` — benchmark scripts, not part of the installed package.
- `docs/` — Sphinx documentation. `docs/code/` holds example scripts that are
  rendered into the docs, so keep them simple; they are excluded from ty.
- `tmp/` — gitignored local scratch space.

## Development environment

Create and activate the conda env (all commands below assume it is active):

    conda env create -f environment-dev.yml
    conda activate pygeoops-dev

The env pins several dependencies (geopandas-base, numpy, shapely, ruff, ty,
types-geopandas, types-shapely) to keep ty output stable — change pins
deliberately, not incidentally.

## Commands

- Run all tests: `pytest tests/`
- Run a single file or case: `pytest tests/test_general.py -k test_collect`
- Lint + format: `pre-commit run --all-files` (ruff-format and ruff hooks;
  config in `pyproject.toml`, line length 88)
- Type check: `ty check`, run inside the conda env — the pre-commit hook uses
  `language: system` for this reason. CI runs `pre-commit run ty --all-files`.
- Build the docs: `make html` in `docs/`.

## Conventions

- Python >= 3.10.
- Google-style docstrings; ruff enforces pydocstyle (D rules) on the package,
  tests are exempt.
- Ruff lint families enabled include pyflakes, pycodestyle, pyupgrade,
  bugbear, flake8-pathlib, pylint, isort and pydocstyle — see
  `[tool.ruff.lint]` in `pyproject.toml`. Fix findings rather than adding
  inline suppressions.
- Prefer extending existing parametrized tests with new cases over adding
  near-duplicate test functions.
- When adding new functions or helpers to a module, place new public functions
  before existing private helpers, and new private helpers after existing public
  functions. Don't reorder existing code — only apply this to additions.
- User-facing changes get an entry in `CHANGELOG.md` under the unreleased
  section (categories such as "Improvements" and "Bugs fixed").

## CI

- `.github/workflows/tests.yml` — pytest with coverage across Python
  3.10–3.15 and the dependency sets in `ci/envs/*.yml` (latest, minimal,
  latest-no-optional-deps, dev-deps); also runs weekly on Mondays.
- `.github/workflows/ty.yml` — runs the ty pre-commit hook in the
  `pygeoops-dev` env on changes to `pygeoops/**`, `tests/**`, `benchmark/**`,
  `pyproject.toml` and `environment-dev.yml`.
- `.github/workflows/release_tag_to_pypi.yml` — pushing a `v*` tag builds and
  publishes to PyPI.

## Releases

When preparing a pygeoops release, follow the release checklist in the
"Release process" section of `docs/development.rst`. In particular, don't
forget to update `CITATION.cff` after the release is published: its DOI is
version-pinned and goes stale at every release.

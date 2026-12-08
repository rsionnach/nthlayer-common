# nthlayer-common — agent-facing commands and conventions

Shared utilities for the NthLayer ecosystem. Pure library; no console
scripts.

## Stack

- Python ≥3.11, managed via `uv`.
- Tests: `pytest`, `pytest-asyncio`.
- Lint: `ruff` (floor frozen — see below).
- Typecheck: **not configured** (no `mypy.ini`, no `pyrightconfig.json`,
  no `[tool.mypy]`/`[tool.pyright]` in `pyproject.toml`). The package
  ships `py.typed` (PEP 561) — consumers run their own typecheck against
  this package's annotations. TODO: wire mypy or pyright for in-repo CI.

## Build / test / lint commands

```bash
uv sync                                # set up .venv
uv run pytest                          # run all tests (~758 at last count)
uv run pytest tests/test_<name>.py     # single file
uv run pytest -k "<expr>"              # single test by name
uv run ruff check src/ tests/          # lint
```

Ecosystem testing conventions: [../nthlayer/docs/testing.md](../nthlayer/docs/testing.md).

Tests that read the OpenSRM spec find its checkout through
`tests/conftest.py` (opensrm-47tt): `../opensrm` by default (the
`opensrm_spec_dir` ini option in `pyproject.toml`), or `OPENSRM_SPEC_DIR`,
an absolute path, for a checkout or worktree somewhere else. A missing
checkout is a collection error, never a skip. Only
`tests/test_manifest_v2_archetypes.py` uses the finder so far; the other
spec-reading test files still resolve `<ecosystem>/opensrm` from their own
location (opensrm-xt9b).

## Lint floor (frozen)

```
ruff select = ["E4", "E7", "E9", "F", "I", "UP", "SIM", "B"]
```

- Frozen post-opensrm-c5j6 (ecosystem-wide ruff-floor-parity series;
  matches nthlayer-workers' opensrm-po23 floor).
- `E501` (line-too-long) and the full `W` family are **separate hygiene
  calls**, not part of the floor — do not add them to `select` without
  ecosystem-wide alignment.
- **No `per-file-ignores`.** Tests place all imports above
  `pytestmark` / `pytest.importorskip` blocks, so `E402` doesn't fire.
  Keep that layout when adding new tests.

## Conventional Commits + release-please

Commits land on `main`; `release.yml` + `release-please-action@v4`
maintain the release PR. Taxonomy:

- Surfaces in changelog: `feat` / `fix` / `perf` / `deps` / `refactor` / `docs`
- Hidden: `chore` / `test` / `ci` / `build` / `style`

PyPI publish via trusted-publishing; a Docker-based smoke gate runs
`tests/smoke/test_imports.py` against the freshly-built wheel before
publish.

**When to merge the release PR.** Merge it only when a ready downstream
bead needs a change that is in it. Until then leave it open: release-please
keeps adding commits to it. Each common release moves the version that
workers, generate, core and bench test against, and their floor guards
then require a floor bump in all four, so a release nobody needs yet costs
four PRs. From 1 Nov to 8 Dec 2026 common released 17 times and the
consumers' floors were raised 44 times, 26 of those in PRs that changed
nothing else [opensrm-nkve].

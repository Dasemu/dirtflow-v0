# Cobbleflow

Text- and image-conditioned Minecraft world editing with continuous flow models (PyTorch research codebase). Independent fork of Dirtflow (`IvanBanny/dirtflow-v0`, Apache 2.0); the package is `cobbleflow`. The fork diverges from upstream on purpose (own bundle format, engine and mod planned), but it must keep loading upstream's released weights: do not rename the on-disk identifiers that still say `dirtflow` (bundle and checkpoint format strings, cache directory, the `IvanBanny/dirtflow-v0` model id, `DIRTFLOW_*` test variables). Keep the upstream attribution in `README.md` and `NOTICE`.

## Commands
- Install: `bash .github/scripts/ci.sh install` (creates `.venv` with Python 3.12 unless `VIRTUAL_ENV` is set; installs CPU torch 2.12.1, falling back to PyPI when the CPU index is unreachable, then `pip install -e '.[dev]'`).
- Run locally: see `README.md` (`train.py`, `sample.py`, `prepare.py`, `export.py`, `initialize.py`).
- Quick checks (before commit): `bash .github/scripts/ci.sh quick` (ruff, mypy, `pytest -m 'not integration'`).
- Full CI (same as the `ci` job): `bash .github/scripts/ci.sh full` (quick plus `uv lock --check` and `python -m build`).

## Structure
- `cobbleflow/`: model, training and sampling code.
- `configs/`, `tests/`: configuration and tests.
- `*.py` at the root: command-line entry points.
- `.github/workflows/checks.yml`: CI inherited from upstream. `ci.sh` wraps the same checks.

## Git workflow
- Forge: GitHub. Remote: `origin` (`Dasemu/dirtflow-v0`, repository not renamed yet); upstream is `IvanBanny/dirtflow-v0`.
- Branches: `feat/*` and `fix/*` from `development`, PR into `development`; `hotfix/*` from `main`, PR into `main`; release = PR `development` → `main`, merge commit only.
- `main` and `development` are protected: no direct commits, no force push, no deletion; required check: `ci`.
- Versions are bumped only by `.github/workflows/version.yml`; files with the version: see `.github/version-files` (`pyproject.toml`, plus `uv.lock` kept in sync).
- No packages are released: there is no `release.yml`.
- Hooks in `.claude/` block commits when quick CI fails or the branch name is wrong, block pushes to protected branches and run full CI before finishing. In cloud sessions they also install dependencies at start and require the branch to be pushed at the end.
- Cloud sessions: reachable (GitHub). `download.pytorch.org/whl/cpu` may be blocked there; `ci.sh install` falls back to PyPI torch.
- `uv.lock` pins the CUDA 13.2 torch build, so the CI environment is not created from it; only `uv lock --check` uses it.

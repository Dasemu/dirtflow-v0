# dirtflow-v0

Text-conditioned Minecraft world editing with continuous flow models (PyTorch research codebase). Fork of `IvanBanny/dirtflow-v0` (Apache 2.0): keep the diff against upstream small so upstream changes can be pulled. Do not reformat or rename upstream files, and keep workflow changes out of model code (`dirtflow/`, `configs/`, `tests/`, top-level `*.py`) unless a task requires them.

## Commands
- Install: `bash .github/scripts/ci.sh install` (creates `.venv` with Python 3.12 unless `VIRTUAL_ENV` is set; installs CPU torch 2.12.1, falling back to PyPI when the CPU index is unreachable, then `pip install -e '.[dev]'`).
- Run locally: see `README.md` (`train.py`, `sample.py`, `prepare.py`, `export.py`, `initialize.py`).
- Quick checks (before commit): `bash .github/scripts/ci.sh quick` (ruff, mypy, `pytest -m 'not integration'`).
- Full CI (same as the `ci` job): `bash .github/scripts/ci.sh full` (quick plus `uv lock --check` and `python -m build`).

## Structure
- `dirtflow/`: model, training and sampling code.
- `configs/`, `tests/`: configuration and tests.
- `*.py` at the root: command-line entry points.
- `.github/workflows/checks.yml`: upstream CI, kept as is. `ci.sh` wraps the same checks.

## Git workflow
- Forge: GitHub. Remote: `origin` (`Dasemu/dirtflow-v0`); upstream is `IvanBanny/dirtflow-v0`.
- Branches: `feat/*` and `fix/*` from `development`, PR into `development`; `hotfix/*` from `main`, PR into `main`; release = PR `development` → `main`, merge commit only.
- `main` and `development` are protected: no direct commits, no force push, no deletion; required check: `ci`.
- Versions are bumped only by `.github/workflows/version.yml`; files with the version: see `.github/version-files` (`pyproject.toml`, plus `uv.lock` kept in sync).
- No packages are released: there is no `release.yml`.
- Hooks in `.claude/` block commits when quick CI fails or the branch name is wrong, block pushes to protected branches and run full CI before finishing. In cloud sessions they also install dependencies at start and require the branch to be pushed at the end.
- Cloud sessions: reachable (GitHub). `download.pytorch.org/whl/cpu` may be blocked there; `ci.sh install` falls back to PyPI torch.
- `uv.lock` pins the CUDA 13.2 torch build, so the CI environment is not created from it; only `uv lock --check` uses it.

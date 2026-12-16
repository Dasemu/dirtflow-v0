#!/usr/bin/env bash
# Single source of the CI checks, used by .github/workflows/ci.yml and by the
# Claude Code hooks in .claude/hooks/.
#
# Usage: ci.sh [install|quick|full]
#   install  install dependencies (CI only)
#   quick    lint, type checks and fast tests (before every commit)
#   full     everything in quick plus the full test suite and build (CI, end of task)
#
# Detects the stacks at the repository root: Node (package.json), Python
# (pyproject.toml / requirements.txt), Go (go.mod), Rust (Cargo.toml).
# Exit codes: 0 ok, 1 a check failed, 2 bad usage, 3 no known stack.
set -uo pipefail

MODE="${1:-full}"
case "$MODE" in install|quick|full) ;; *) echo "usage: $0 [install|quick|full]" >&2; exit 2 ;; esac

cd "$(git rev-parse --show-toplevel 2>/dev/null || pwd)"

FAILED=()
DETECTED=()

run() {
  local name="$1"; shift
  [[ -n "${CI:-}" ]] && echo "::group::$name"
  echo "+ $*"
  "$@"
  local rc=$?
  [[ -n "${CI:-}" ]] && echo "::endgroup::"
  if [[ $rc -ne 0 ]]; then
    echo "FAILED: $name (exit $rc)" >&2
    FAILED+=("$name")
  fi
}

# pytest exits 5 when no test is collected or all are deselected: not an error here.
pytest_ok() { "$@"; local rc=$?; [[ $rc -eq 5 ]] && return 0; return $rc; }

# ---------- Node ----------
if [[ -f package.json ]]; then
  DETECTED+=(node)
  if   [[ -f pnpm-lock.yaml ]]; then PM=pnpm
  elif [[ -f yarn.lock ]]; then PM=yarn
  elif [[ -f bun.lock || -f bun.lockb ]]; then PM=bun
  else PM=npm; fi

  has_script() { node -e 'const s=require("./package.json").scripts||{};process.exit(s[process.argv[1]]?0:1)' "$1"; }

  if [[ $MODE == install ]]; then
    case $PM in
      pnpm) run node:install pnpm install --frozen-lockfile ;;
      yarn) if [[ -f .yarnrc.yml ]]; then run node:install yarn install --immutable
            else run node:install yarn install --frozen-lockfile; fi ;;
      bun)  run node:install bun install --frozen-lockfile ;;
      npm)  if [[ -f package-lock.json ]]; then run node:install npm ci
            else run node:install npm install; fi ;;
    esac
  else
    scripts=(lint typecheck test)
    if [[ $MODE == quick ]] && has_script test:quick; then scripts=(lint typecheck test:quick); fi
    [[ $MODE == full ]] && scripts+=(build)
    for s in "${scripts[@]}"; do
      if has_script "$s"; then run "node:$s" "$PM" run "$s"; fi
    done
  fi
fi

# ---------- Python ----------
# Project specifics: the checks mirror the upstream workflow (checks.yml). uv.lock pins
# the CUDA 13.2 torch build, so the environment is not created from it: torch is installed
# separately (CPU build) and the project with `pip install -e '.[dev]'`; `uv lock --check`
# only verifies the lockfile. Checks run in the active Python environment (VIRTUAL_ENV, or
# ./.venv when it exists).
if [[ -f pyproject.toml || -f requirements.txt ]]; then
  DETECTED+=(python)
  if [[ -z "${VIRTUAL_ENV:-}" && -x .venv/bin/python ]]; then PATH="$PWD/.venv/bin:$PATH"; fi
  PYTARGETS=(cobbleflow tests configs *.py)

  # Torch from the CPU index (GitHub runners); falls back to PyPI where that index is blocked.
  install_torch() {
    local py; py="$(command -v python)"
    uv pip install --python "$py" torch==2.12.1 --index-url https://download.pytorch.org/whl/cpu \
      || uv pip install --python "$py" torch==2.12.1
  }
  install_project() { uv pip install --python "$(command -v python)" -e '.[dev]'; }

  if [[ $MODE == install ]]; then
    if [[ -z "${VIRTUAL_ENV:-}" && -z "${CI:-}" && ! -x .venv/bin/python ]]; then
      run py:venv uv venv --python 3.12 .venv
      PATH="$PWD/.venv/bin:$PATH"
    fi
    run py:install-torch install_torch
    run py:install install_project
  else
    export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=""
    if [[ $MODE == full ]]; then run py:lock-check uv lock --check; fi
    run py:ruff-check ruff check --no-cache "${PYTARGETS[@]}"
    run py:ruff-format ruff format --check --no-cache "${PYTARGETS[@]}"
    run py:mypy mypy cobbleflow
    run py:pytest pytest_ok pytest -q -m "not integration"
    if [[ $MODE == full ]]; then run py:build python -m build; fi
  fi
fi

# ---------- Go ----------
if [[ -f go.mod ]]; then
  DETECTED+=(go)
  if [[ $MODE == install ]]; then
    run go:install go mod download
  else
    run go:gofmt bash -c 'out=$(gofmt -l .); [[ -z "$out" ]] || { echo "Not gofmt-ed:"; echo "$out"; exit 1; }'
    run go:vet go vet ./...
    if [[ -f .golangci.yml || -f .golangci.yaml || -f .golangci.toml ]]; then
      run go:golangci-lint golangci-lint run
    fi
    if [[ $MODE == quick ]]; then run go:test go test -short ./...
    else run go:test go test ./...; fi
    [[ $MODE == full ]] && run go:build go build ./...
  fi
fi

# ---------- Rust ----------
if [[ -f Cargo.toml ]]; then
  DETECTED+=(rust)
  if [[ $MODE == install ]]; then
    run rust:install cargo fetch
  else
    run rust:fmt cargo fmt --all -- --check
    run rust:clippy cargo clippy --all-targets -- -D warnings
    run rust:test cargo test
    [[ $MODE == full ]] && run rust:build cargo build --release
  fi
fi

# ---------- Result ----------
if [[ ${#DETECTED[@]} -eq 0 ]]; then
  echo "ci.sh: no known stack at the repo root (package.json, pyproject.toml, requirements.txt, go.mod, Cargo.toml)" >&2
  exit 3
fi
if [[ ${#FAILED[@]} -gt 0 ]]; then
  echo "ci.sh $MODE: FAILED: ${FAILED[*]}" >&2
  exit 1
fi
echo "ci.sh $MODE: ok (${DETECTED[*]})"

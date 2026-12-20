#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$HERE"
if [[ ! -x .venv/bin/pytest ]]; then
  python3 -m venv .venv
  .venv/bin/pip install -e '.[dev]'
fi
cargo fmt --all -- --check
cargo check
cargo test
.venv/bin/pytest -q tests
.venv/bin/ruff check tools tests

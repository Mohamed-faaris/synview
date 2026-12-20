#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
TWIN="$(dirname "$HERE")"
cd "$HERE"
cargo fmt --all -- --check
cargo check
cargo test
if [[ -x "$TWIN/seg-test/.venv/bin/pytest" ]]; then
  "$TWIN/seg-test/.venv/bin/pytest" -q
  "$TWIN/seg-test/.venv/bin/ruff" check tools tests
fi

#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export LOCAL_CODE_TWIN="${LOCAL_CODE_TWIN:-$(dirname "$HERE")}"
cd "$HERE"
exec cargo run -- "$@"

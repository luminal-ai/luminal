#!/bin/bash
# Build reference, then run CPU runtime and shared translator parity tests.
set -euo pipefail
cd "$(dirname "$0")"
export LUMINAL_TEST_BACKEND=reference
export LUMINAL_TEST_DEVICE=cpu
# Build in the dev profile throughout, so the runtime package, which uv builds,
# and this one, which maturin builds, share their dependencies. uv builds in
# release by default, and a plain `uv run` would build this package too.
MATURIN_PEP517_ARGS="--profile dev" uv sync --inexact --group dev --no-install-project
uv run --no-sync maturin develop
for suite in tests ../utils/tests; do
    uv run --no-sync pytest -c pyproject.toml "$suite" "$@"
done

#!/usr/bin/env bash
# This example's environment, in .venv: vLLM 0.34 and PyTorch 2.14.0 (CPU
# builds, from uv.lock) and this repository's reference backend, editable.
set -euo pipefail
cd "$(dirname "$0")"
# The container's LD_LIBRARY_PATH names another PyTorch's libraries.
unset LD_LIBRARY_PATH
uv sync --inexact --group dev
uv pip install --python .venv/bin/python --no-deps \
  -e ../utils -e ../reference_runtime -e ../reference

#!/usr/bin/env bash
# This example's environment, in .venv: vLLM 0.34 and PyTorch 2.14.0, their
# CUDA 13 builds (the only ones vLLM 0.34 publishes), and this repository's
# CUDA backend, editable.
#
# A CUDA 13 build needs an NVIDIA driver of 580 or later. On an older data
# center driver (570 and up, per NVIDIA's forward-compatibility matrix)
# NVIDIA's CUDA 13.0 forward-compatibility driver library is fetched into
# .compat, without installing anything; env.sh puts it first on
# LD_LIBRARY_PATH.
set -euo pipefail
cd "$(dirname "$0")"
# The container's LD_LIBRARY_PATH names another PyTorch's libraries.
unset LD_LIBRARY_PATH

driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
if [ "${driver%%.*}" -lt 580 ]; then
  deb=cuda-compat-13-0_580.196.11-1ubuntu1_amd64.deb
  mkdir -p .compat
  [ -f ".compat/$deb" ] || curl -sSfL -o ".compat/$deb" \
    "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/$deb"
  dpkg -x ".compat/$deb" .compat/root
fi

[ -x .venv/bin/python ] || uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python "vllm==0.34.0" "torch==2.14.0" "pytest>=9,<9.2" \
  --extra-index-url https://wheels.vllm.ai/0.34.0/cu130 \
  --extra-index-url https://download.pytorch.org/whl/cu130 \
  --index-strategy unsafe-best-match
# The CUDA backend's extension is built for CUDA 12.8 (cudarc), which the
# CUDA 13 driver runs.
CUDARC_CUDA_VERSION=12080 uv pip install --python .venv/bin/python --no-deps \
  -e ../utils -e ../cuda_lite_runtime -e ../cuda_lite -e .

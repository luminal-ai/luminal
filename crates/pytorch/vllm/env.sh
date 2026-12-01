# Source before running anything in .venv: the libraries the CUDA 13 builds
# and the CUDA backend load, and vLLM settings for this example.
_here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_compat="$_here/.compat/root/usr/local/cuda-13.0/compat"
# NVRTC and cuBLASLt for the CUDA backend's CUDA 12.8 build.
_cuda12=/usr/local/cuda-12.8/lib64
export LD_LIBRARY_PATH="$([ -d "$_compat" ] && echo "$_compat:")$_cuda12"
export CUDARC_CUDA_VERSION=12080
# vLLM's engine in this process (the container's /dev/shm is small), no
# usage statistics, and flashinfer's sampler off: it JIT-builds against the
# system CUDA toolkit, which is not the CUDA 13 of these builds.
export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export VLLM_USE_FLASHINFER_SAMPLER=0 HF_HUB_OFFLINE=1

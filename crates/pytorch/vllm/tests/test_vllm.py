"""vLLM serving a tiny Llama on the GPU, with Luminal's platform plugin.

Each run is its own process (``serve_tiny.py``): vLLM resolves its platform
once per process, and its engine runs in that process. The reference is
vLLM's own CUDA platform, uncompiled, with its own attention backend.

vLLM's attention is a Triton kernel whose products, in float32, default to
TF32 on Ampere and later: ten mantissa bits, which moves a log probability by
about 4e-4. Every run here asks Triton for full float32 products
(``TRITON_F32_DEFAULT=ieee``), as the Luminal CUDA backend computes them, so a
difference past the tolerance is a real divergence, not the reference's
rounding.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
SERVE = HERE / "serve_tiny.py"
COMPAT = HERE.parent / ".compat/root/usr/local/cuda-13.0/compat"


def _serve(workdir: Path, how: str, luminal: bool) -> dict:
    """``env.sh``'s settings (the CUDA 13 forward-compatibility driver
    library when setup.sh fetched it, CUDA 12.8's NVRTC and cuBLASLt for the
    CUDA backend, and vLLM in this process with no usage statistics), and
    full float32 products in Triton."""
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in ("LD_LIBRARY_PATH", "LUMINAL_VLLM", "TORCH_LOGS")
    }
    library_path = "/usr/local/cuda-12.8/lib64"
    if COMPAT.is_dir():
        library_path = f"{COMPAT}:{library_path}"
    env.update(
        LD_LIBRARY_PATH=library_path,
        CUDARC_CUDA_VERSION="12080",
        HF_HUB_OFFLINE="1",
        VLLM_ENABLE_V1_MULTIPROCESSING="0",
        VLLM_NO_USAGE_STATS="1",
        DO_NOT_TRACK="1",
        VLLM_USE_FLASHINFER_SAMPLER="0",
        VLLM_CACHE_ROOT=str(workdir / "cache"),
        TRITON_F32_DEFAULT="ieee",
    )
    if luminal:
        env["LUMINAL_VLLM"] = "cuda_lite"
        env["TORCH_LOGS"] = "luminal"
    result = subprocess.run(
        [sys.executable, "-I", str(SERVE), str(workdir), how],
        env=env,
        capture_output=True,
        text=True,
        timeout=3600,
    )
    assert result.returncode == 0, result.stderr[-6000:]
    (line,) = [
        line for line in result.stdout.splitlines() if line.startswith('{"attention"')
    ]
    served = json.loads(line)
    served["log"] = result.stderr
    return served


def _assert_same_generation(expected: dict, actual: dict, atol: float) -> None:
    for want, got in zip(expected["outputs"], actual["outputs"], strict=True):
        assert got["tokens"] == want["tokens"]
        for w, g in zip(want["logprobs"], got["logprobs"], strict=True):
            assert abs(w - g) <= atol, (want["logprobs"], got["logprobs"])


@pytest.fixture(scope="module")
def vllms_own(tmp_path_factory) -> dict:
    served = _serve(tmp_path_factory.mktemp("vllm"), "eager", luminal=False)
    assert served["attention"] != "LuminalAttentionImpl"
    return served


def test_luminal_attention_matches_vllms(vllms_own, tmp_path):
    """The plain-PyTorch attention backend, uncompiled, generates what
    vLLM's own CUDA attention does, through prefill and decoding (which
    reads the cache it wrote)."""
    served = _serve(tmp_path, "eager", luminal=True)
    assert served["attention"] == "LuminalAttentionImpl"
    _assert_same_generation(vllms_own, served, atol=1e-5)


@pytest.mark.slow
def test_luminal_compiles_the_whole_model(vllms_own, tmp_path):
    """Luminal compiles the whole model, attention included, and it
    generates what vLLM's own does."""
    served = _serve(tmp_path, "compiled", luminal=True)
    assert served["attention"] == "LuminalAttentionImpl"
    compiled = [
        line for line in served["log"].splitlines() if "cuda_lite compiled the" in line
    ]
    # vLLM's profiling run (no attention), then a step with attention.
    assert len(compiled) >= 2, served["log"][-4000:]
    _assert_same_generation(vllms_own, served, atol=1e-5)

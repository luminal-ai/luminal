"""vLLM serving a tiny Llama on CPU, with Luminal's platform plugin.

Each run is its own process (``serve_tiny.py``): vLLM resolves its platform
once per process, and its engine runs in that process. The reference is
vLLM's own CPU platform, uncompiled, with its own attention backend.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

SERVE = Path(__file__).with_name("serve_tiny.py")


def _serve(workdir: Path, how: str, luminal: bool) -> dict:
    env = {
        key: value
        for key, value in os.environ.items()
        if key
        not in ("LD_LIBRARY_PATH", "LUMINAL_VLLM", "TORCH_LOGS", "VLLM_CPU_KVCACHE_SPACE")
    }
    env.update(
        CUDA_VISIBLE_DEVICES="",
        HF_HUB_OFFLINE="1",
        # vLLM's engine in this process: the container's /dev/shm is too
        # small for its message queues between processes.
        VLLM_ENABLE_V1_MULTIPROCESSING="0",
        VLLM_CACHE_ROOT=str(workdir / "cache"),
    )
    if luminal:
        env["LUMINAL_VLLM"] = "reference"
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
    assert served["attention"] == "CPUAttentionBackendImpl"
    return served


def test_luminal_attention_matches_vllms(vllms_own, tmp_path):
    """The plain-PyTorch attention backend, uncompiled, generates what
    vLLM's CPU attention does, through prefill and decoding (which reads
    the cache it wrote)."""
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
        line for line in served["log"].splitlines() if "reference compiled the" in line
    ]
    # vLLM's profiling run (no attention), then a step with attention.
    assert len(compiled) >= 2, served["log"][-4000:]
    _assert_same_generation(vllms_own, served, atol=1e-4)

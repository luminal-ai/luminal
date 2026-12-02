"""CUDA backend tests compare against eager at full float32 with
deterministic kernels (``backend_test_utils.eager_at_full_precision``), set
for each test and restored after it, and every test must leave torch's
settings as it found them (``torch_settings_restored``)."""

import os

import pytest
import torch
from backend_test_utils import eager_at_full_precision, torch_settings_restored

__all__ = ["torch_settings_restored"]


@pytest.fixture(autouse=True)
def deterministic_full_precision_eager(torch_settings_restored):
    with eager_at_full_precision(cuda=True, deterministic_algorithms=True):
        yield


@pytest.fixture
def device():
    if not torch.cuda.is_available():
        pytest.skip("CUDA backend tests require a CUDA GPU")
    return torch.device("cuda")


def pytest_configure(config):
    os.environ["LUMINAL_TEST_BACKEND"] = "cuda_lite"
    os.environ["LUMINAL_TEST_DEVICE"] = "cuda"

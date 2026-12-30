"""CUDA backend tests compare against eager at full float32 with
deterministic kernels (``backend_test_utils.eager_at_full_precision``), set
for each test on top of the settings every test starts from
(``initial_torch_settings``)."""

import os

import pytest
import torch
from backend_test_utils import eager_at_full_precision, initial_torch_settings

__all__ = ["initial_torch_settings"]


@pytest.fixture(autouse=True)
def deterministic_full_precision_eager(initial_torch_settings):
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

"""Compiling and running a model leaves torch's process-wide settings alone."""

import torch
from backend_test_utils import TORCH_CONFIGS, luminal_backend


def test_compiling_leaves_torch_settings_unchanged(device):
    model = torch.nn.Linear(4, 3).to(device)
    x = torch.ones(2, 4, device=device)
    configs = [config.get_config_copy() for config in TORCH_CONFIGS]
    state = torch._C._dynamo.guards.GlobalStateGuard()

    torch.compile(model, backend=luminal_backend, fullgraph=True)(x)

    assert state.check(), state.reason()
    assert [config.get_config_copy() for config in TORCH_CONFIGS] == configs

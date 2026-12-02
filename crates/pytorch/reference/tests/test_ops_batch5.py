"""Translator batch 6: attention (SDPA) and upsample / resize."""

import luminal_torch_reference_compiler
import torch
import torch.nn as nn
import torch.nn.functional as F


def _check(model: nn.Module, *inputs: torch.Tensor, atol: float = 1e-4) -> None:
    torch.manual_seed(0)
    eager = model(*inputs)
    compiled = torch.compile(model, backend=luminal_torch_reference_compiler.Compiler())
    out = compiled(*inputs)
    assert out.shape == eager.shape, f"{out.shape} != {eager.shape}"
    assert torch.allclose(out.to(torch.float32), eager.to(torch.float32), atol=atol), (
        f"{out} != {eager}"
    )


class SdpaCausal(nn.Module):
    def forward(self, q, k, v):
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)


class SdpaMasked(nn.Module):
    def __init__(self, mask: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("mask", mask)

    def forward(self, q, k, v):
        return F.scaled_dot_product_attention(q, k, v, attn_mask=self.mask)


class SdpaGqa(nn.Module):
    def forward(self, q, k, v):
        return F.scaled_dot_product_attention(q, k, v, enable_gqa=True)


class UpNearest(nn.Module):
    def forward(self, x):
        return F.interpolate(x, scale_factor=2, mode="nearest")


class UpBilinear(nn.Module):
    def forward(self, x):
        return F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)


class UpBilinearAA(nn.Module):
    def forward(self, x):
        return F.interpolate(
            x, scale_factor=2, mode="bilinear", align_corners=False, antialias=True
        )


def test_sdpa_causal() -> None:
    shape = (2, 5, 8)
    _check(
        SdpaCausal(),
        torch.randn(*shape),
        torch.randn(*shape),
        torch.randn(*shape),
    )


def test_sdpa_additive_mask() -> None:
    mask = torch.zeros(5, 5)
    _check(
        SdpaMasked(mask),
        torch.randn(2, 5, 8),
        torch.randn(2, 5, 8),
        torch.randn(2, 5, 8),
    )


def test_sdpa_gqa() -> None:
    _check(
        SdpaGqa(),
        torch.randn(2, 2, 5, 8),
        torch.randn(2, 2, 5, 8),
        torch.randn(2, 2, 5, 8),
    )


def test_sdpa_tensor_scale_stays_runtime_bound(monkeypatch) -> None:
    """A scale read out of a tensor (`scale.item()`) is a value of each
    call, not a constant of the compile."""
    monkeypatch.setattr(torch._dynamo.config, "capture_scalar_outputs", True)
    torch.manual_seed(0)
    q, k, v = (torch.randn(2, 5, 8) for _ in range(3))

    def attend(q, k, v, scale):
        return F.scaled_dot_product_attention(q, k, v, scale=scale.item())

    compiled = torch.compile(
        attend, backend=luminal_torch_reference_compiler.Compiler(), fullgraph=True
    )
    outputs = []
    for value in (0.125, 0.75):
        scale = torch.tensor(value)
        actual = compiled(q, k, v, scale)
        torch.testing.assert_close(actual, attend(q, k, v, scale))
        outputs.append(actual)
    assert not torch.equal(outputs[0], outputs[1])


def test_upsample_nearest() -> None:
    _check(UpNearest(), torch.randn(1, 2, 4, 4))


def test_upsample_bilinear() -> None:
    _check(UpBilinear(), torch.randn(1, 2, 4, 4))


def test_upsample_bilinear_antialias() -> None:
    _check(UpBilinearAA(), torch.randn(1, 2, 4, 4), atol=1e-4)

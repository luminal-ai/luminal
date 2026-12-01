import luminal_torch_cuda_lite_compiler
import pytest
import torch


class ComplexLogcumsumexpEdges(torch.nn.Module):
    def forward(self, value):
        return torch.ops.aten.logcumsumexp.default(value, 0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
@pytest.mark.xfail(
    strict=True,
    reason="LUM-1865: the CUDA boundary has no storage dtype for complex64",
)
def test_complex_logcumsumexp_preserves_ieee_edges():
    value = torch.tensor(
        [
            0.0 + 0.0j,
            80.0 + 1.0j,
            complex(float("inf"), 0.0),
            complex(float("-inf"), 2.0),
            complex(float("nan"), 0.0),
            1.0 - 2.0j,
        ],
        dtype=torch.complex64,
        device="cuda",
    )
    module = ComplexLogcumsumexpEdges()
    compiled = torch.compile(
        module,
        backend=luminal_torch_cuda_lite_compiler.Compiler(search_iterations=1),
        fullgraph=True,
    )
    torch.testing.assert_close(
        compiled(value),
        module(value),
        rtol=5e-4,
        atol=5e-5,
        equal_nan=True,
    )

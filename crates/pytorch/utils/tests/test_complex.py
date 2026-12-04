"""Complex PT2 values lower to pairs of ordinary real HLIR tensors."""

import warnings

import pytest
import torch
from backend_test_utils import compile_for_test as luminal_compile
from backend_test_utils import luminal_backend


def _compile_and_run(module: torch.nn.Module, *inputs: torch.Tensor):
    example = inputs if len(inputs) > 1 else inputs[0]
    compiled = luminal_compile(module, example, search_iterations=1)
    return compiled(*inputs)


def _assert_close(actual, expected, *, rtol=2e-4, atol=2e-5):
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)


def _assert_ieee_equal(actual, expected, *, check_zero_sign=True):
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
    if check_zero_sign and (actual.is_floating_point() or actual.is_complex()):
        actual = torch.view_as_real(actual) if actual.is_complex() else actual
        expected = torch.view_as_real(expected) if expected.is_complex() else expected
        zeros = (actual == 0) & (expected == 0)
        assert torch.equal(torch.signbit(actual)[zeros], torch.signbit(expected)[zeros])


class ComplexArithmetic(torch.nn.Module):
    def forward(self, a, b):
        return (
            a + b,
            a - b,
            a * b,
            a / b,
            a.abs(),
            a.sum(1),
            a.mean(0),
            a.prod(1),
            a.prod(),
            a @ b,
        )


@pytest.mark.parametrize(
    ("dtype", "rtol", "atol"),
    [
        (torch.complex64, 2e-4, 2e-5),
        (torch.complex128, 1e-10, 1e-12),
    ],
)
def test_complex_arithmetic_reductions_and_matmul(dtype, rtol, atol):
    torch.manual_seed(0)
    a = torch.randn(3, 3, dtype=dtype)
    b = torch.randn(3, 3, dtype=dtype) + (0.25 + 0.125j)
    expected = ComplexArithmetic()(a, b)
    actual = _compile_and_run(ComplexArithmetic(), a, b)
    for result, reference in zip(actual, expected):
        _assert_close(result, reference, rtol=rtol, atol=atol)


class ComplexViews(torch.nn.Module):
    def forward(self, value):
        return (
            value.real,
            value.imag,
            value.conj(),
            torch.view_as_real(value),
            torch.view_as_complex(torch.view_as_real(value)),
            value.reshape(3, 2).permute(1, 0),
            value.unsqueeze(0).expand(2, -1, -1),
            value[:, 1],
            torch.cat((value, value), dim=1),
        )


def test_complex_components_and_shape_operations():
    value = torch.randn(2, 3, dtype=torch.complex64)
    expected = ComplexViews()(value)
    actual = _compile_and_run(ComplexViews(), value)
    for result, reference in zip(actual, expected):
        _assert_close(result, reference, rtol=0, atol=0)


class ComplexSlices(torch.nn.Module):
    """Slices of a complex value, read and returned through real tensors."""

    def forward(self, parts):
        value = torch.view_as_complex(parts)
        return (
            value[:, :-2].abs(),
            value[:, -3:-1].abs(),
            value[:, 1::2].abs(),
            value[:, -100:100].abs(),
        )


def test_complex_slices_read_endpoints_and_steps_as_real_slices_do():
    """A negative end counts from the axis's end, out-of-range endpoints
    clamp, and a step strides, exactly as for a real tensor."""
    parts = torch.randn(3, 7, 2)
    expected = ComplexSlices()(parts)
    actual = _compile_and_run(ComplexSlices(), parts)
    for result, reference in zip(actual, expected):
        _assert_close(result, reference)


class ComplexSplitWithSizes(torch.nn.Module):
    def forward(self, value):
        return tuple(torch.ops.aten.split_with_sizes.default(value, [1, 3, 2], -1))


@pytest.mark.parametrize("dtype", (torch.complex32, torch.complex64, torch.complex128))
def test_complex_split_with_sizes_preserves_all_outputs(dtype):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        value = torch.randn(6, 4, dtype=dtype).T
        expected = ComplexSplitWithSizes()(value)
        actual = _compile_and_run(ComplexSplitWithSizes(), value)
    for result, reference in zip(actual, expected):
        _assert_close(result, reference, rtol=0, atol=0)


class ComplexPredicateAliases(torch.nn.Module):
    def forward(self, value, other, condition):
        return (
            torch.ops.aten.any.default(value),
            torch.ops.aten.any.dim(value, -1, True),
            torch.ops.aten.any.dims(value, [], False),
            torch.ops.aten.where.self(condition, value, other),
            torch.ops.aten.angle.default(value),
            torch.ops.aten.isinf.default(value),
            torch.ops.aten.isnan.default(value),
            torch.ops.aten.eq.Scalar(value, 0.5 - 0.25j),
            torch.ops.aten.ne.Scalar(value, 0.5 - 0.25j),
            torch.ops.aten.logical_and.default(value, other),
            torch.ops.aten.logical_not.default(value),
            torch.ops.aten.logical_or.default(value, other),
            torch.ops.aten.logical_xor.default(value, other),
        )


class ComplexUnaryAlias(torch.nn.Module):
    def __init__(self, op):
        super().__init__()
        self.op = op

    def forward(self, value):
        return self.op(value)


class ComplexPowerAndScaleAliases(torch.nn.Module):
    def forward(self, value, other, magnitude, phase, exponent):
        return (
            torch.ops.aten.polar.default(magnitude, phase),
            torch.ops.aten.pow.Tensor_Scalar(value, 1.5 - 0.25j),
            torch.ops.aten.pow.Tensor_Tensor(value, other),
            torch.ops.aten.ldexp.Tensor(value, exponent),
        )


class ComplexCopyAliases(torch.nn.Module):
    def forward(self, value):
        permuted = torch.ops.aten.permute_copy.default(value, [1, 0])
        unbound = torch.ops.aten.unbind_copy.int(permuted, 0)
        return (
            torch.ops.aten.view_copy.default(value, [3, 2]),
            permuted,
            torch.ops.aten.narrow_copy.default(permuted, -1, 0, 1),
            *unbound,
        )


class ComplexScatterAliases(torch.nn.Module):
    def forward(self, value, index, source):
        return (
            torch.ops.aten.scatter.src(value, 1, index, source),
            torch.ops.aten.scatter.value(value, 1, index, 0.5 - 0.25j),
            torch.ops.aten.scatter.reduce(value, 1, index, source, reduce="add"),
            torch.ops.aten.scatter.reduce(value, 1, index, source, reduce="multiply"),
            torch.ops.aten.scatter.value_reduce(
                value, 1, index, 0.5 - 0.25j, reduce="add"
            ),
            torch.ops.aten.scatter_add.default(value, 1, index, source),
        )


def _complex_alias_inputs():
    value = torch.tensor(
        [
            [0.5 + 0.25j, 1.0 - 0.5j, -0.25 + 0.75j],
            [0.75 - 0.2j, 1.5 + 0.1j, 0.2 + 0.4j],
        ],
        dtype=torch.complex64,
    )
    other = torch.tensor(
        [[1.25 - 0.5j, 0.5 + 0.3j, 0.75 - 0.1j], [0.4 + 0.6j, 1.1 - 0.7j, 0.8 + 0.2j]],
        dtype=torch.complex64,
    )
    condition = torch.tensor([[True, False, True], [False, True, False]])
    magnitude = torch.tensor([[0.5, 1.0, 1.5], [2.0, 0.75, 0.25]])
    phase = torch.tensor([[0.0, 0.5, -0.25], [1.0, -1.5, 2.0]])
    exponent = torch.tensor([[0, 1, -1], [2, -2, 3]], dtype=torch.int32)
    return value, other, condition, magnitude, phase, exponent


def _assert_complex_alias_module(module, *inputs):
    expected = module(*inputs)
    actual = _compile_and_run(module, *inputs)
    for result, reference in zip(actual, expected):
        _assert_close(result, reference, rtol=5e-4, atol=5e-5)


def test_complex_predicate_aliases_lower_through_real_components():
    value, other, condition, _, _, _ = _complex_alias_inputs()
    _assert_complex_alias_module(ComplexPredicateAliases(), value, other, condition)


@pytest.mark.parametrize(
    "op",
    (
        torch.ops.aten.exp2.default,
        torch.ops.aten.expm1.default,
        torch.ops.aten.log.default,
        torch.ops.aten.log1p.default,
        torch.ops.aten.log2.default,
        torch.ops.aten.log10.default,
        torch.ops.aten.reciprocal.default,
        torch.ops.aten.rsqrt.default,
        torch.ops.aten.sigmoid.default,
        torch.ops.aten.sin.default,
        torch.ops.aten.sinh.default,
        torch.ops.aten.sqrt.default,
        torch.ops.aten.tan.default,
        torch.ops.aten.tanh.default,
    ),
    ids=lambda op: op.name().replace("aten::", "").replace(".", "_"),
)
def test_complex_unary_aliases_lower_through_real_components(op):
    value, _, _, _, _, _ = _complex_alias_inputs()
    module = ComplexUnaryAlias(op)
    expected = module(value)
    (actual,) = _compile_and_run(module, value)
    _assert_close(actual, expected, rtol=5e-4, atol=5e-5)


def test_complex_power_and_scale_aliases_lower_through_real_components():
    value, other, _, magnitude, phase, exponent = _complex_alias_inputs()
    _assert_complex_alias_module(
        ComplexPowerAndScaleAliases(),
        value,
        other,
        magnitude,
        phase,
        exponent,
    )


def test_complex_copy_aliases_materialize_every_output():
    value = torch.randn(2, 3, dtype=torch.complex64)
    module = ComplexCopyAliases()
    expected = module(value)
    actual = _compile_and_run(module, value)
    for result, reference in zip(actual, expected):
        _assert_close(result, reference, rtol=0, atol=0)


def test_complex_scatter_aliases_preserve_duplicate_updates():
    value = torch.tensor(
        [[2.0 + 0.5j, 3.0 - 0.25j, 5.0 + 1.0j]],
        dtype=torch.complex64,
    )
    index = torch.tensor([[0, 0]])
    source = torch.tensor(
        [[2.0 + 1.0j, 3.0 - 0.5j]],
        dtype=torch.complex64,
    )
    module = ComplexScatterAliases()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        # Eager CUDA does not implement complex scatter reductions. CPU eager
        # is the authored ATen semantic reference; the compiled path still
        # receives the original CUDA tensors.
        expected = module(value.cpu(), index.cpu(), source.cpu())
        actual = _compile_and_run(module, value, index, source)
    for result, reference in zip(actual, expected):
        _assert_close(result, reference.to(result.device), rtol=3e-4, atol=3e-5)


class MixedComplexReal(torch.nn.Module):
    def forward(self, z, x):
        return (
            z + x,
            z * x,
            z / x,
            z + 2.0,
            z * 3.0,
            z / 2.0,
            z + (2.0 + 3.0j),
            z * (2.0 - 1.0j),
            z / (1.0 + 2.0j),
            z == x,
            z != x,
        )


def test_mixed_real_complex_and_real_scalars():
    z = torch.randn(2, 3, dtype=torch.complex64)
    x = torch.randn(2, 3, dtype=torch.float32) + 0.5
    expected = MixedComplexReal()(z, x)
    actual = _compile_and_run(MixedComplexReal(), z, x)
    for result, reference in zip(actual, expected):
        _assert_close(result, reference)


class StableComplexMath(torch.nn.Module):
    def forward(self, numerator, denominator):
        return numerator.abs(), numerator / denominator


def test_abs_and_division_avoid_naive_overflow_and_underflow():
    numerator = torch.tensor(
        [3.0e30 + 4.0e30j, 3.0e-30 + 4.0e-30j], dtype=torch.complex64
    )
    denominator = torch.tensor(
        [1.0e30 + 2.0e30j, 1.0e-30 + 2.0e-30j], dtype=torch.complex64
    )
    expected = StableComplexMath()(numerator, denominator)
    actual = _compile_and_run(StableComplexMath(), numerator, denominator)
    for result, reference in zip(actual, expected):
        assert torch.isfinite(result).all()
        _assert_close(result, reference, rtol=3e-5, atol=0)


class ComplexBuffer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("weight", torch.randn(2, 3, dtype=torch.complex64))

    def forward(self, value):
        return value * self.weight


def test_complex_buffer_uses_component_storage_at_weight_boundary():
    module = ComplexBuffer()
    value = torch.randn(2, 3, dtype=torch.complex64)
    expected = module(value)
    (actual,) = _compile_and_run(module, value)
    _assert_close(actual, expected)


class ComplexHalfAdd(torch.nn.Module):
    def forward(self, a, b):
        return a + b


def test_complex32_boundary_uses_f16_components():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        a = torch.randn(2, 3, dtype=torch.complex32)
    b = torch.randn(2, 3, dtype=torch.complex32)
    expected = ComplexHalfAdd()(a, b)
    (actual,) = _compile_and_run(ComplexHalfAdd(), a, b)
    _assert_close(actual, expected, rtol=0, atol=0)


class ComplexSpecialValues(torch.nn.Module):
    def forward(self, a, b):
        return (
            a.abs(),
            a.conj(),
            a.real,
            a.imag,
            a + b,
            a - b,
            a * b,
            a / b,
            a.bool(),
            a == b,
            a != b,
        )


class ComplexInverseFunctions(torch.nn.Module):
    def forward(self, value):
        return torch.acos(value), torch.acosh(value)


class ComplexAsinAsinh(torch.nn.Module):
    def forward(self, value):
        return torch.asin(value), torch.asinh(value)


def test_complex_asin_asinh_avoid_cancellation():
    value = torch.tensor([-0.2327 - 0.0001j, 0.0378 + 3.5795j], dtype=torch.complex64)
    expected = ComplexAsinAsinh()(value)
    actual = _compile_and_run(ComplexAsinAsinh(), value)
    for result, reference in zip(actual, expected):
        _assert_close(result, reference, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    ("dtype", "component_dtype", "rtol", "atol"),
    (
        (torch.complex64, torch.float32, 2e-4, 2e-5),
        (torch.complex128, torch.float64, 1e-8, 1e-10),
    ),
)
def test_complex_acos_acosh_branch_cuts_and_special_values(
    dtype, component_dtype, rtol, atol
):
    parts = torch.tensor(
        [
            [0.0, 0.0],
            [0.0, -0.0],
            [0.5, 0.0],
            [0.5, -0.0],
            [2.0, 0.0],
            [2.0, -0.0],
            [-2.0, 0.0],
            [-2.0, -0.0],
            [0.25, 0.75],
            [-0.25, -0.75],
            [0.0, float("inf")],
            [0.0, -float("inf")],
            [float("inf"), 0.0],
            [-float("inf"), -0.0],
            [float("inf"), float("inf")],
            [-float("inf"), -float("inf")],
            [float("inf"), float("nan")],
            [0.0, float("nan")],
        ],
        dtype=component_dtype,
    )
    value = torch.view_as_complex(parts).to(dtype)
    expected = ComplexInverseFunctions()(value)
    actual = _compile_and_run(ComplexInverseFunctions(), value)

    for result, reference in zip(actual, expected):
        result_parts = torch.view_as_real(result)
        reference_parts = torch.view_as_real(reference)
        assert torch.equal(torch.isnan(result_parts), torch.isnan(reference_parts))
        assert torch.equal(torch.isinf(result_parts), torch.isinf(reference_parts))
        finite = torch.isfinite(result_parts) & torch.isfinite(reference_parts)
        torch.testing.assert_close(
            result_parts[finite],
            reference_parts[finite],
            rtol=rtol,
            atol=atol,
            equal_nan=True,
        )
        signed_edges = ((result_parts == 0) & (reference_parts == 0)) | (
            torch.isinf(result_parts) & torch.isinf(reference_parts)
        )
        assert torch.equal(
            torch.signbit(result_parts)[signed_edges],
            torch.signbit(reference_parts)[signed_edges],
        )


@pytest.mark.parametrize(
    ("dtype", "component_dtype"),
    ((torch.complex64, torch.float32), (torch.complex128, torch.float64)),
)
def test_complex_ieee_special_values(dtype, component_dtype):
    subnormal = torch.nextafter(
        torch.tensor(0.0, dtype=component_dtype),
        torch.tensor(1.0, dtype=component_dtype),
    ).item()
    parts = torch.tensor(
        [
            [0.0, 0.0],
            [-0.0, 0.0],
            [0.0, -0.0],
            [-0.0, -0.0],
            [1.0, 2.0],
            [-1.0, -2.0],
            [float("inf"), 1.0],
            [-float("inf"), 1.0],
            [1.0, float("inf")],
            [float("inf"), float("inf")],
            [float("nan"), 1.0],
            [1.0, float("nan")],
            [subnormal, -subnormal],
        ],
        dtype=component_dtype,
    )
    values = torch.view_as_complex(parts).to(dtype)
    a = values[:, None].expand(-1, len(values)).clone()
    b = values[None, :].expand(len(values), -1).clone()
    expected = ComplexSpecialValues()(a, b)
    actual = _compile_and_run(ComplexSpecialValues(), a, b)
    for result, reference in zip(actual, expected):
        _assert_ieee_equal(result.resolve_conj(), reference.resolve_conj())


class ComplexEmpty(torch.nn.Module):
    def forward(self, value):
        return value + value, value.abs(), value.sum(0), value.mean(0), value.prod(0)


def test_complex_empty_dimensions():
    value = torch.empty(0, 3, dtype=torch.complex64)
    expected = ComplexEmpty()(value)
    actual = _compile_and_run(ComplexEmpty(), value)
    for result, reference in zip(actual, expected):
        torch.testing.assert_close(result, reference, equal_nan=True)


class ComplexStructuralEdges(torch.nn.Module):
    def forward(self, value):
        scalar = value[-1, -1]
        return (
            value[-4:-1, 1:],
            value.select(-1, -1),
            scalar,
            scalar.bool(),
            scalar.float(),
        )


def test_complex_scalar_casts_and_noncontiguous_negative_views():
    value = torch.randn(3, 5, dtype=torch.complex64).T
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        expected = ComplexStructuralEdges()(value)
        actual = _compile_and_run(ComplexStructuralEdges(), value)
    for result, reference in zip(actual, expected):
        _assert_close(result, reference, rtol=0, atol=0)


# These cases build complex values in-graph to exercise branch-cut behavior
# independently of the interleaved complex input boundary.


class NegativeRealAxis(torch.nn.Module):
    def forward(self, real, imag):
        value = torch.complex(real, imag)
        root = torch.sqrt(value)
        log = torch.log(value)
        return root.real, root.imag, torch.angle(value), log.real, log.imag


def _assert_parts_close(actual, expected, *, zero_signs):
    for index, (result, reference) in enumerate(zip(actual, expected)):
        torch.testing.assert_close(result, reference, rtol=1e-6, atol=1e-6)
        if index in zero_signs:
            zeros = reference == 0
            assert torch.equal(
                torch.signbit(result)[zeros], torch.signbit(reference)[zeros]
            ), (index, result, reference)


@pytest.mark.parametrize("dtype", (torch.float32, torch.float64), ids=str)
def test_sqrt_angle_and_log_take_the_side_of_the_cut_from_a_signed_zero(dtype):
    """On the negative real axis the sign of a zero imaginary part picks the
    side of the branch cut: sqrt(-4 +- 0j) = +-2j, and angle and log's
    imaginary part are +-pi. These copy the sign of `imag` onto a magnitude;
    multiplying by an approximate sign(+-0) = 0 put both sides on the cut
    (0), and sign(+-inf) = NaN made angle(-0 +- 1j) NaN."""
    inf = float("inf")
    real = torch.tensor([-4.0, -4.0, -0.0, -0.0, -inf, 4.0], dtype=dtype)
    imag = torch.tensor([0.0, -0.0, 1.0, -1.0, 0.0, 3.0], dtype=dtype)
    expected = NegativeRealAxis()(real, imag)
    actual = torch.compile(NegativeRealAxis(), backend=luminal_backend)(real, imag)
    # The zero sign of sqrt's REAL part is not checked: it divides |imag|
    # computed by `abs()`, which keeps -0.0 (LUM-1106).
    _assert_parts_close(actual, expected, zero_signs={1, 2, 4})


class InverseCosines(torch.nn.Module):
    def forward(self, real, imag):
        value = torch.complex(real, imag)
        acos = torch.acos(value)
        acosh = torch.acosh(value)
        return acos.real, acos.imag, acosh.real, acosh.imag


@pytest.mark.parametrize("dtype", (torch.float32, torch.float64), ids=str)
def test_acos_and_acosh_take_the_side_of_the_cut_from_a_signed_zero(dtype):
    """acos(+-2 +- 0j) has imaginary part -+acosh(2), and acosh's imaginary
    part copies the sign of the zero onto acos(beta). Both are copysign onto
    a nonzero magnitude, which the old `|m| * sign(+-0)` flattened to 0."""
    real = torch.tensor([2.0, 2.0, -2.0, -2.0, 0.5, 0.5, 0.0, 0.0], dtype=dtype)
    imag = torch.tensor([0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0], dtype=dtype)
    expected = InverseCosines()(real, imag)
    actual = torch.compile(InverseCosines(), backend=luminal_backend)(real, imag)
    _assert_parts_close(actual, expected, zero_signs={0, 1, 2, 3})

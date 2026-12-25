from collections.abc import Callable

import pytest
import torch
import torch._dynamo
from backend_test_utils import (
    CompileCounter,
    eager_or_skip_unsupported,
    luminal_backend,
)
from test_models import (
    AcoshTestModel,
    AcosTestModel,
    AddAddTestModel,
    AddConstantTestModel,
    AddTestModel,
    # And model
    AndTestModel,
    ArgsortStableDuplicatesModel,
    CastBoolToFloatModel,
    # Cast models
    CastDoubleToFloatModel,
    CastInComputationGraphModel,
    CastInt32ToFloatModel,
    CastInt64ToFloatModel,
    CastNegativeValuesModel,
    CastScalarValueModel,
    CastWith2DTensorModel,
    CeilInExpressionModel,
    CeilNegativeModel,
    # Ceil models
    CeilTestModel,
    ClipMinOnlyTestModel,
    # Clip models
    ClipTestModel,
    # Concat models
    ConcatAxis0Model,
    ConcatAxis1Model,
    ConcatInExpressionModel,
    ConcatNegativeAxisModel,
    ConcatThreeTensorsModel,
    Constant1DArrayFloatModel,
    Constant2DMatrixFloatModel,
    ConstantBoolConversionModel,
    ConstantFloat64ConversionModel,
    ConstantInt32ConversionModel,
    ConstantInt64ConversionModel,
    ConstantInt64RawDataModel,
    ConstantMultipleInGraphModel,
    ConstantNegativeValuesModel,
    ConstantRawDataFloatModel,
    # Constant models
    ConstantScalarFloatModel,
    ConstantZeroValueModel,
    Conv1dBiasModel,
    Conv1dFloorDivPositionalModel,
    # Conv models
    Conv1dNoPadModel,
    Conv1dSamePadModel,
    Conv2dBiasModel,
    Conv2dDilationModel,
    Conv2dNoPadModel,
    Conv2dSamePadModel,
    Conv2dStrideModel,
    Conv3dSamePadModel,
    # LayerNormalization model
    ConvGroupNormSiLUModel,
    CosTestModel,
    DepthwiseConv1dModel,
    DepthwiseConv2dModel,
    DepthwiseMultiplierConv2dModel,
    DivTestModel,
    # Equal models
    EqualBroadcastModel,
    EqualTestModel,
    EqualWithConstantModel,
    # Erf model
    ErfTestModel,
    # Expand model
    ExpandTestModel,
    FloorInExpressionModel,
    FloorNegativeModel,
    # Floor models
    FloorTestModel,
    # Gather models
    Gather1DModel,
    Gather2DAxis0Model,
    Gather2DAxis1Model,
    GatherConstantFoldModel,
    GatherElementsLargeTestModel,
    # GatherElements model
    GatherElementsTestModel,
    GatherEmbeddingModel,
    GatherNegativeIndicesModel,
    GeluTanhModel,
    # GELU models
    GeluTestModel,
    # Gemm model
    GemmTestModel,
    Gpt2ApproxGeluModel,
    # GreaterOrEqual models
    GreaterOrEqualTestModel,
    GreaterOrEqualWithConstantModel,
    # Greater models
    GreaterTestModel,
    GreaterWithConstantModel,
    GroupedConv2dGroups3Model,
    GroupedConv2dModel,
    GroupNorm3DModel,
    GroupNormGroups1Model,
    GroupNormGroupsEqChannelsModel,
    GroupNormNoAffineModel,
    GroupNormTestModel,
    # IsNaN model
    IsNaNTestModel,
    LayerNormTestModel,
    LessBroadcastModel,
    # LessOrEqual models
    LessOrEqualTestModel,
    LessOrEqualWithConstantModel,
    # Less models
    LessTestModel,
    LessWithConstantModel,
    LinearGeluBatchedModel,
    LinearLayerModel,
    MambaConvBlockModel,
    # Multi-op chain models
    ManualLayerNormModel,
    # MatMul models
    MatMul2DModel,
    MatMulBatchedModel,
    # Max models
    MaxTestModel,
    MaxWithConstantModel,
    # Min models
    MinTestModel,
    MinWithConstantModel,
    MLPBlockModel,
    ModByConstantModel,
    # Mod models
    ModTestModel,
    MulTestModel,
    # Not model
    NotTestModel,
    # OneHot model
    OneHotTestModel,
    # Or model
    OrTestModel,
    PowByConstantModel,
    PowByScalarModel,
    # Pow models
    PowTestModel,
    ReduceMax3DAxis1Model,
    ReduceMaxAllAxesModel,
    # ReduceMax models
    ReduceMaxAxis0Model,
    ReduceMaxAxis1Model,
    ReduceMaxInExpressionModel,
    ReduceMaxKeepDimsModel,
    ReduceMaxMultiAxisKeepDimsModel,
    ReduceMaxMultiAxisModel,
    ReduceMaxNegativeAxisModel,
    ReduceMean3DAxis1Model,
    ReduceMeanAllAxesModel,
    # ReduceMean models
    ReduceMeanAxis0Model,
    ReduceMeanAxis1Model,
    ReduceMeanInExpressionModel,
    ReduceMeanKeepDimsModel,
    ReduceMeanMultiAxisKeepDimsModel,
    ReduceMeanMultiAxisModel,
    ReduceMeanNegativeAxisModel,
    ReduceMin3DAxis1Model,
    ReduceMinAllAxesModel,
    # ReduceMin models
    ReduceMinAxis0Model,
    ReduceMinAxis1Model,
    ReduceMinInExpressionModel,
    ReduceMinKeepDimsModel,
    ReduceMinMultiAxisKeepDimsModel,
    ReduceMinMultiAxisModel,
    ReduceMinNegativeAxisModel,
    ReduceSum3DAxis1Model,
    ReduceSumAllAxesModel,
    # ReduceSum models
    ReduceSumAxis0Model,
    ReduceSumAxis1Model,
    ReduceSumInExpressionModel,
    ReduceSumKeepDimsModel,
    ReduceSumMultiAxisKeepDimsModel,
    ReduceSumMultiAxisModel,
    ReduceSumNegativeAxisModel,
    # Activation function models
    ReluTestModel,
    Reshape3Dto2DModel,
    ReshapeAfterOpsModel,
    ReshapeInExpressionModel,
    ReshapeInferFirstDimModel,
    ReshapeInferLastDimModel,
    ReshapeRoundtripModel,
    ReshapeTo3DModel,
    # Reshape models
    ReshapeToFlatModel,
    ReshapeToMatrixModel,
    ScaledDotProductModel,
    ScatterElementsAxis0TestModel,
    # ScatterElements models
    ScatterElementsTestModel,
    # ScatterND model
    ScatterNDTestModel,
    # Dtype round-trip model
    SelfAddModel,
    ShapeReshapeBatchFlattenModel,
    ShapeReshapeKeepBatchModel,
    SigmoidTestModel,
    SinTestModel,
    SliceMultiAxisTestModel,
    # Slice models
    SliceTestModel,
    SoftmaxDim0TestModel,
    # Softmax models
    SoftmaxTestModel,
    # Split model
    SplitTestModel,
    SqrtTestModel,
    SqueezeAllDimsModel,
    # Squeeze models
    SqueezeAxisModel,
    SqueezeInExpressionModel,
    SqueezeMultipleAxesModel,
    SqueezeNegativeAxisModel,
    SubTestModel,
    TanhTestModel,
    TinyMoERoutingModel,
    TopKIndicesTestModel,
    # TopK models
    TopKValuesTestModel,
    Transpose3DTestModel,
    Transpose4DTestModel,
    TransposeInExpressionModel,
    TransposeReverseTestModel,
    TransposeTestModel,
    TrilDiagonalTestModel,
    # Trilu models
    TrilTestModel,
    TriuDiagonalTestModel,
    TriuTestModel,
    # Unsqueeze models
    UnsqueezeAxis0Model,
    UnsqueezeMiddleModel,
    # Where models
    WhereSelfSelectModel,
    WhereTestModel,
    WhereWithConstantModel,
    # Xor model
    XorTestModel,
)


def test_add(device: torch.device):
    add_test_model: torch.nn.Module = AddTestModel().to(device)
    add_test_mode_compiled: Callable = torch.compile(
        add_test_model, backend=luminal_backend
    )
    x: torch.Tensor = torch.rand((5, 5), device=device)
    original: torch.Tensor = add_test_model(x)
    output: torch.Tensor = add_test_mode_compiled(x)
    assert torch.allclose(output, original)


@pytest.mark.parametrize("alpha", [None, True, False, 2, -1])
def test_bool_add_matches_pytorch(device: torch.device, alpha: int | bool | None):
    class BoolAdd(torch.nn.Module):
        def forward(self, lhs: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
            if alpha is None:
                return torch.add(lhs, rhs)
            return torch.add(lhs, rhs, alpha=alpha)

    model = BoolAdd().to(device)
    compiled = torch.compile(model, backend=luminal_backend)
    # Transposed inputs cover noncontiguous bool tensors while the unequal
    # leading dimensions exercise broadcasting.
    lhs = torch.tensor([[False, True], [True, False], [False, False]], device=device).T
    rhs = torch.tensor([[True, False, True]], device=device)
    expected = model(lhs, rhs)
    actual = compiled(lhs, rhs)
    assert actual.dtype == torch.bool
    assert torch.equal(actual, expected)


def test_linear_layer(device: torch.device):
    add_test_model: torch.nn.Module = LinearLayerModel().to(device)
    add_test_mode_compiled: Callable = torch.compile(
        add_test_model, backend=luminal_backend
    )
    x: torch.Tensor = torch.rand((5, 5), device=device)
    original: torch.Tensor = add_test_model(x)
    output: torch.Tensor = add_test_mode_compiled(x)
    assert torch.allclose(output, original)


def test_mul(device: torch.device):
    add_test_model: torch.nn.Module = MulTestModel().to(device)
    add_test_mode_compiled: Callable = torch.compile(
        add_test_model, backend=luminal_backend
    )

    x: torch.Tensor = torch.rand((5, 5), device=device)
    original: torch.Tensor = add_test_model(x)
    output: torch.Tensor = add_test_mode_compiled(x)
    assert torch.allclose(output, original)


def test_div(device: torch.device):
    div_test_model: torch.nn.Module = DivTestModel().to(device)
    div_test_mode_compiled: Callable = torch.compile(
        div_test_model, backend=luminal_backend
    )

    x: torch.Tensor = torch.rand((5, 5), device=device)
    original: torch.Tensor = div_test_model(x)
    output: torch.Tensor = div_test_mode_compiled(x)
    assert torch.allclose(output, original)


def test_add_add(device: torch.device):
    add_test_model: torch.nn.Module = AddAddTestModel().to(device)
    add_test_mode_compiled: Callable = torch.compile(
        add_test_model, backend=luminal_backend
    )
    x: torch.Tensor = torch.rand((5, 5), device=device)
    original: torch.Tensor = add_test_model(x)
    output: torch.Tensor = add_test_mode_compiled(x)
    assert torch.allclose(output, original)
    other_x: torch.Tensor = torch.rand((5), device=device)
    assert torch.allclose(add_test_mode_compiled(other_x), add_test_model(other_x))


def test_add_broadcast(device: torch.device):
    add_test_model: torch.nn.Module = AddTestModel().to(device)
    add_test_mode_compiled: Callable = torch.compile(
        add_test_model, backend=luminal_backend
    )
    x: torch.Tensor = torch.rand(5, device=device)
    original: torch.Tensor = add_test_model(x)
    output: torch.Tensor = add_test_mode_compiled(x)
    assert torch.allclose(output, original)


def test_add_constant(device: torch.device):
    add_test_model: torch.nn.Module = AddConstantTestModel().to(device)
    add_test_mode_compiled: Callable = torch.compile(
        add_test_model, backend=luminal_backend
    )
    x: torch.Tensor = torch.rand(5, device=device)
    original: torch.Tensor = add_test_model(x)
    output: torch.Tensor = add_test_mode_compiled(x)
    assert torch.allclose(output, original)


def test_sub(device: torch.device):
    sub_test_model: torch.nn.Module = SubTestModel().to(device)
    sub_test_mode_compiled = torch.compile(sub_test_model, backend=luminal_backend)
    x = torch.rand((10, 10), device=device)
    output = sub_test_mode_compiled(x)
    original = sub_test_model(x)
    assert torch.allclose(output, original)


def test_sub_broadcast(device: torch.device):
    sub_test_model: torch.nn.Module = SubTestModel().to(device)
    sub_test_mode_compiled = torch.compile(sub_test_model, backend=luminal_backend)
    x = torch.rand((10, 10), device=device)
    output = sub_test_mode_compiled(x)
    original = sub_test_model(x)
    assert torch.allclose(output, original)


def test_sqrt(device: torch.device):
    sqrt_test_model: torch.nn.Module = SqrtTestModel().to(device)
    sqrt_test_model_compiled = torch.compile(sqrt_test_model, backend=luminal_backend)
    x = torch.rand(100, device=device)
    output = sqrt_test_model_compiled(x)
    original = sqrt_test_model(x)
    assert torch.allclose(output, original)


@pytest.mark.parametrize("model_type", (SinTestModel, CosTestModel), ids=("sin", "cos"))
@pytest.mark.parametrize("dtype", (torch.float32, torch.int32))
def test_trig(
    device: torch.device, model_type: type[torch.nn.Module], dtype: torch.dtype
):
    model = model_type().to(device)
    compiled = torch.compile(model, backend=luminal_backend)
    x = torch.tensor(
        [-30000.0, -3500.0, 0.0, 1.5707963267948966, 10.0, 300.0, 3500.0, 30000.0],
        device=device,
        dtype=dtype,
    )
    torch.testing.assert_close(compiled(x), model(x), rtol=1e-6, atol=1e-8)


def test_acos(device: torch.device):
    model = AcosTestModel().to(device)
    compiled = torch.compile(model, backend=luminal_backend)
    x = torch.cat(
        (
            torch.linspace(-1.0, 1.0, 257, device=device),
            torch.tensor([-1.5, 1.5, torch.nan], device=device),
        )
    )
    torch.testing.assert_close(
        compiled(x), model(x), rtol=1e-5, atol=1e-6, equal_nan=True
    )


@pytest.mark.parametrize("dtype", (torch.bool, torch.int32, torch.int64))
def test_acos_promotes_integral_input(device: torch.device, dtype: torch.dtype):
    model = AcosTestModel().to(device)
    compiled = torch.compile(model, backend=luminal_backend)
    values = [False, True] if dtype == torch.bool else [-1, 0, 1]
    x = torch.tensor(values, device=device, dtype=dtype)
    output = compiled(x)
    assert output.dtype == torch.float32
    torch.testing.assert_close(output, model(x), rtol=0, atol=0)


def test_acosh(device: torch.device):
    model = AcoshTestModel().to(device)
    compiled = torch.compile(model, backend=luminal_backend)
    x = torch.cat(
        (
            torch.linspace(1.0, 10.0, 257, device=device),
            torch.tensor([0.0, 0.5, torch.inf, -torch.inf, torch.nan], device=device),
        )
    )
    torch.testing.assert_close(
        compiled(x), model(x), rtol=1e-5, atol=1e-5, equal_nan=True
    )


@pytest.mark.parametrize("dtype", (torch.bool, torch.int32, torch.int64))
def test_acosh_promotes_integral_input(device: torch.device, dtype: torch.dtype):
    model = AcoshTestModel().to(device)
    compiled = torch.compile(model, backend=luminal_backend)
    values = [False, True] if dtype == torch.bool else [1, 2, 4, 8]
    x = torch.tensor(values, device=device, dtype=dtype)
    output = compiled(x)
    assert output.dtype == torch.float32
    torch.testing.assert_close(output, model(x), rtol=1e-5, atol=1e-5, equal_nan=True)


def test_transpose_2d(device: torch.device):
    """Test basic 2D matrix transpose."""
    transpose_test_model: torch.nn.Module = TransposeTestModel().to(device)
    transpose_test_model_compiled = torch.compile(
        transpose_test_model, backend=luminal_backend
    )
    x: torch.Tensor = torch.rand((5, 10), device=device)
    output: torch.Tensor = transpose_test_model_compiled(x)
    original: torch.Tensor = transpose_test_model(x)
    assert torch.allclose(output, original)


def test_transpose_3d(device: torch.device):
    """Test 3D transpose with dimension permutation."""
    transpose_test_model: torch.nn.Module = Transpose3DTestModel().to(device)
    transpose_test_model_compiled = torch.compile(
        transpose_test_model, backend=luminal_backend
    )
    x: torch.Tensor = torch.rand((2, 3, 4), device=device)
    output: torch.Tensor = transpose_test_model_compiled(x)
    original: torch.Tensor = transpose_test_model(x)
    assert torch.allclose(output, original)


def test_transpose_4d(device: torch.device):
    """Test 4D transpose (common in conv nets: NCHW -> NHWC)."""
    transpose_test_model: torch.nn.Module = Transpose4DTestModel().to(device)
    transpose_test_model_compiled = torch.compile(
        transpose_test_model, backend=luminal_backend
    )
    x: torch.Tensor = torch.rand((1, 3, 224, 224), device=device)
    output: torch.Tensor = transpose_test_model_compiled(x)
    original: torch.Tensor = transpose_test_model(x)
    assert torch.allclose(output, original)


def test_transpose_reverse(device: torch.device):
    """Test default transpose (reverse all dimensions)."""
    transpose_test_model: torch.nn.Module = TransposeReverseTestModel().to(device)
    transpose_test_model_compiled = torch.compile(
        transpose_test_model, backend=luminal_backend
    )
    x: torch.Tensor = torch.rand((2, 3, 4, 5), device=device)
    output: torch.Tensor = transpose_test_model_compiled(x)
    original: torch.Tensor = transpose_test_model(x)
    assert torch.allclose(output, original)


def test_transpose_in_expression(device: torch.device):
    """Test transpose within a larger computational graph."""
    transpose_test_model: torch.nn.Module = TransposeInExpressionModel().to(device)
    transpose_test_model_compiled = torch.compile(
        transpose_test_model, backend=luminal_backend
    )
    x: torch.Tensor = torch.rand((5, 10), device=device)
    output: torch.Tensor = transpose_test_model_compiled(x)
    original: torch.Tensor = transpose_test_model(x)
    assert torch.allclose(output, original)


def test_transpose_square_matrix(device: torch.device):
    """Test transpose of square matrix (edge case)."""
    transpose_test_model: torch.nn.Module = TransposeTestModel().to(device)
    transpose_test_model_compiled = torch.compile(
        transpose_test_model, backend=luminal_backend
    )
    x: torch.Tensor = torch.rand((5, 5), device=device)
    output: torch.Tensor = transpose_test_model_compiled(x)
    original: torch.Tensor = transpose_test_model(x)
    assert torch.allclose(output, original)


# ========== PT2 Constant Node Tests ==========
# These tests verify the parse_constant_node function in ops_parse.rs
# which handles PT2 Constant nodes (nodes with embedded data in attributes)


def test_constant_scalar_float(device: torch.device):
    """Test scalar constant (broadcasts to input shape)."""
    model: torch.nn.Module = ConstantScalarFloatModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0]).to(device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


def test_constant_1d_array_float(device: torch.device):
    """Test 1D array constant."""
    model: torch.nn.Module = Constant1DArrayFloatModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.tensor([2.0, 3.0, 4.0, 5.0, 6.0]).to(device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


def test_constant_2d_matrix_float(device: torch.device):
    """Test 2D matrix constant."""
    model: torch.nn.Module = Constant2DMatrixFloatModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]).to(device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


def test_constant_raw_data_float(device: torch.device):
    """Test raw binary data format (chunks_exact(4) code path)."""
    model: torch.nn.Module = ConstantRawDataFloatModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.tensor([1.0, 2.0, 3.0]).to(device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


def test_constant_int32_conversion(device: torch.device):
    """Test INT32 -> f32 conversion."""
    model: torch.nn.Module = ConstantInt32ConversionModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.tensor([10.0, 20.0, 30.0, 40.0, 50.0]).to(device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


def test_constant_int64_conversion(device: torch.device):
    """Test INT64 -> f32 conversion."""
    model: torch.nn.Module = ConstantInt64ConversionModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.tensor([2.0, 3.0, 4.0]).to(device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


def test_constant_float64_conversion(device: torch.device):
    """Test FLOAT64 -> f32 conversion."""
    model: torch.nn.Module = ConstantFloat64ConversionModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.tensor([10.0, 20.0, 30.0]).to(device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


def test_constant_bool_conversion(device: torch.device):
    """Test BOOL -> f32 conversion (0.0/1.0)."""
    model: torch.nn.Module = ConstantBoolConversionModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0]).to(device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


def test_constant_int64_raw_data(device: torch.device):
    """Test raw binary format for INT64 (chunks_exact(8) code path)."""
    model: torch.nn.Module = ConstantInt64RawDataModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.tensor([10.0, 20.0, 30.0]).to(device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


def test_constant_negative_values(device: torch.device):
    """Test negative constants."""
    model: torch.nn.Module = ConstantNegativeValuesModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.tensor([100.0, 200.0, 300.0]).to(device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


def test_constant_zero_value(device: torch.device):
    """Test all-zero constant."""
    model: torch.nn.Module = ConstantZeroValueModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.tensor([1.0, 2.0, 3.0, 4.0]).to(device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


def test_constant_multiple_in_graph(device: torch.device):
    """Test multiple Constant nodes in one graph."""
    model: torch.nn.Module = ConstantMultipleInGraphModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.tensor([5.0, 6.0, 7.0]).to(device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


# ========== PT2 Cast Node Tests ==========
# These tests verify the parse_cast_node function in ops_parse.rs
# which handles PT2 Cast nodes (type conversion operations)


def test_cast_double_to_float(device: torch.device):
    """Test downcast: Double (FLOAT64) -> Float."""
    model: torch.nn.Module = CastDoubleToFloatModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.tensor(
        [1.123456789, 2.987654321, 3.555555555, 4.111111111], dtype=torch.float64
    ).to(device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


def test_cast_int32_to_float(device: torch.device):
    """Test INT32 -> Float conversion."""
    model: torch.nn.Module = CastInt32ToFloatModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.tensor([1, 2, 3, 4, 5], dtype=torch.int32).to(device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


def test_cast_int64_to_float(device: torch.device):
    """Test INT64 -> Float conversion."""
    model: torch.nn.Module = CastInt64ToFloatModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.tensor([100, 200, 300, 400], dtype=torch.int64).to(device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


def test_cast_bool_to_float(device: torch.device):
    """Test BOOL -> Float conversion (non-zero -> 1.0, zero -> 0.0)."""
    model: torch.nn.Module = CastBoolToFloatModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.tensor(
        [True, False, True, False, True, False], dtype=torch.bool
    ).to(device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


def test_cast_in_computation_graph(device: torch.device):
    """Test Cast node followed by an operation (Cast + Add)."""
    model: torch.nn.Module = CastInComputationGraphModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.tensor([10, 20, 30], dtype=torch.int32).to(device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


def test_cast_with_2d_tensor(device: torch.device):
    """Test Cast with 2D tensor (matrix)."""
    model: torch.nn.Module = CastWith2DTensorModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.int64).to(device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


def test_cast_negative_values(device: torch.device):
    """Test Cast with negative integer values."""
    model: torch.nn.Module = CastNegativeValuesModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.tensor([-10, -5, 0, 5, 10], dtype=torch.int32).to(device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


def test_cast_scalar_value(device: torch.device):
    """Test Cast with scalar (single element)."""
    model: torch.nn.Module = CastScalarValueModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.tensor([42.123456], dtype=torch.float64).to(device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


# ========== PT2 Mod Node Tests ==========


def test_mod(device: torch.device):
    """Test basic element-wise modulo."""
    model: torch.nn.Module = ModTestModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((5, 5), device=device) * 10.0
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


def test_mod_broadcast(device: torch.device):
    """Test modulo with broadcasting (1D input vs 2D weight)."""
    model: torch.nn.Module = ModTestModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand(5, device=device) * 10.0
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


def test_mod_by_constant(device: torch.device):
    """Test modulo by a constant tensor (exercises Mod + Constant nodes)."""
    model: torch.nn.Module = ModByConstantModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.tensor([7.0, 9.0, 11.0]).to(device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


# ========== PT2 Floor Node Tests ==========


def test_floor(device: torch.device):
    """Test element-wise floor on positive floats."""
    model: torch.nn.Module = FloorTestModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.tensor([1.2, 2.7, 3.0, 4.9, 5.5]).to(device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


def test_floor_negative(device: torch.device):
    """Test floor with negative values."""
    model: torch.nn.Module = FloorNegativeModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.tensor([-1.2, -2.7, -0.1, 0.9, -3.5]).to(device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


def test_floor_in_expression(device: torch.device):
    """Test floor followed by mul (floor as part of a larger graph)."""
    model: torch.nn.Module = FloorInExpressionModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.tensor([1.5, 2.8, 3.3, 4.1]).to(device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


# ========== PT2 Ceil Node Tests ==========


def test_ceil(device: torch.device):
    """Test element-wise ceil on positive floats."""
    model: torch.nn.Module = CeilTestModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.tensor([1.2, 2.7, 3.0, 4.9, 5.5]).to(device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


def test_ceil_negative(device: torch.device):
    """Test ceil with negative values."""
    model: torch.nn.Module = CeilNegativeModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.tensor([-1.2, -2.7, -0.1, 0.9, -3.5]).to(device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


def test_ceil_in_expression(device: torch.device):
    """Test ceil followed by mul (ceil as part of a larger graph)."""
    model: torch.nn.Module = CeilInExpressionModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.tensor([1.5, 2.8, 3.3, 4.1]).to(device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


# ========== PT2 Reshape Node Tests ==========
# These tests verify parse_reshape_node and parse_shape_node in ops_parse.rs


def test_reshape_2d_to_1d(device: torch.device):
    """Reshape (3, 4) -> (12,) via reshape(-1)."""
    model: torch.nn.Module = ReshapeToFlatModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((3, 4), device=device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


def test_reshape_1d_to_2d(device: torch.device):
    """Reshape (12,) -> (3, 4) with explicit target shape."""
    model: torch.nn.Module = ReshapeToMatrixModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand(12, device=device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


def test_reshape_1d_to_3d(device: torch.device):
    """Reshape (24,) -> (2, 3, 4) with explicit 3D target shape."""
    model: torch.nn.Module = ReshapeTo3DModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand(24, device=device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


def test_reshape_infer_last_dim(device: torch.device):
    """Reshape (12,) -> (3, 4) with -1 inferring last dimension."""
    model: torch.nn.Module = ReshapeInferLastDimModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand(12, device=device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


def test_reshape_infer_first_dim(device: torch.device):
    """Reshape (12,) -> (3, 4) with -1 inferring first dimension."""
    model: torch.nn.Module = ReshapeInferFirstDimModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand(12, device=device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


def test_reshape_3d_to_2d(device: torch.device):
    """Reshape (2, 3, 4) -> (2, 12) collapsing last two dims."""
    model: torch.nn.Module = Reshape3Dto2DModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((2, 3, 4), device=device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


def test_reshape_in_expression(device: torch.device):
    """Reshape (12,) -> (2, 6) then add weight tensor."""
    model: torch.nn.Module = ReshapeInExpressionModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand(12, device=device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


def test_reshape_roundtrip(device: torch.device):
    """Reshape (3, 4) -> (12,) -> (3, 4) via two Reshape nodes."""
    model: torch.nn.Module = ReshapeRoundtripModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((3, 4), device=device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


def test_reshape_after_ops(device: torch.device):
    """Multiply by 2.0 then reshape (2, 3, 4) -> (24,)."""
    model: torch.nn.Module = ReshapeAfterOpsModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((2, 3, 4), device=device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


def test_shape_reshape_batch_flatten(device: torch.device):
    """Dynamic batch flatten: x.reshape(x.shape[0], -1) on (2, 3, 4) -> (2, 12)."""
    model: torch.nn.Module = ShapeReshapeBatchFlattenModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((2, 3, 4), device=device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


def test_shape_reshape_view_batch(device: torch.device):
    """Dynamic batch flatten via view: x.view(x.size(0), -1) on (2, 3, 4) -> (2, 12)."""
    model: torch.nn.Module = ShapeReshapeKeepBatchModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((2, 3, 4), device=device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


# A view of a zero-element tensor reads no element, so torch accepts any
# zero-element target: a strict prefix of the source shape, a zero extent past
# the first axis, unit axes inside the rest. The non-empty cases pin the
# unchanged-prefix lowering those share a helper with. Each view feeds an add,
# so the output is a computed tensor rather than an alias of the input.
_VIEW_CASES = [
    ("flatten_0x3", lambda x: x.flatten(), [(0, 3)]),
    ("reshape_neg1_0x3", lambda x: x.reshape(-1), [(0, 3)]),
    ("view_0_0x3", lambda x: x.view(0), [(0, 3)]),
    ("ravel_0x3", lambda x: x.ravel(), [(0, 3)]),
    ("view_as_0x3_to_0", lambda x, o: x.view_as(o), [(0, 3), (0,)]),
    ("reshape_as_0x3_to_0", lambda x, o: x.reshape_as(o), [(0, 3), (0,)]),
    ("reshape_0x3_to_3x0", lambda x: x.reshape(3, 0), [(0, 3)]),
    ("reshape_0x6_to_0x3x2", lambda x: x.reshape(0, 3, 2), [(0, 6)]),
    ("flatten_2x0", lambda x: x.flatten(), [(2, 0)]),
    ("reshape_0_to_0x1x5", lambda x: x.reshape(0, 1, 5), [(0,)]),
    ("reshape_2x3x4_to_2x12", lambda x: x.reshape(2, 12), [(2, 3, 4)]),
    ("reshape_2x3x1_to_2x3", lambda x: x.reshape(2, 3), [(2, 3, 1)]),
    ("view_2x1x1_to_2", lambda x: x.view(2), [(2, 1, 1)]),
    ("view_2x3x4_to_2x3x2x2", lambda x: x.view(2, 3, 2, 2), [(2, 3, 4)]),
]


class _ViewThenAdd(torch.nn.Module):
    def __init__(self, view: Callable[..., torch.Tensor]) -> None:
        super().__init__()
        self.view = view

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        return self.view(*inputs) + 1


@pytest.mark.parametrize(
    ("view", "shapes"),
    [pytest.param(view, shapes, id=name) for name, view, shapes in _VIEW_CASES],
)
def test_view_then_add_matches_eager(
    device: torch.device,
    view: Callable[..., torch.Tensor],
    shapes: list[tuple[int, ...]],
) -> None:
    generator = torch.Generator(device=device).manual_seed(0)
    inputs = [torch.rand(shape, generator=generator, device=device) for shape in shapes]
    model = _ViewThenAdd(view)
    expected = model(*inputs)
    actual = torch.compile(model, backend=luminal_backend)(*inputs)
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert torch.allclose(actual, expected)


# ========== PT2 Less Node Tests ==========
# These tests verify parse_less_node in ops_parse.rs


def test_less(device: torch.device):
    """Test element-wise less-than comparison against a weight tensor."""
    model: torch.nn.Module = LessTestModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((5, 5), device=device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


def test_less_broadcast(device: torch.device):
    """Test less-than with broadcasting (1D input broadcasts against 2D weight)."""
    model: torch.nn.Module = LessBroadcastModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand(5, device=device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


def test_less_with_constant(device: torch.device):
    """Test less-than against an inline constant (exercises Less + Constant nodes)."""
    model: torch.nn.Module = LessWithConstantModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.tensor([0.1, 0.5, 0.9]).to(device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


# ========== PT2 Equal Node Tests ==========
# These tests verify parse_equal_node in ops_parse/binary.rs


def test_equal(device: torch.device):
    """Test element-wise equality against a stored weight tensor."""
    model: torch.nn.Module = EqualTestModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.randint(0, 3, (5, 5)).float().to(device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


def test_equal_broadcast(device: torch.device):
    """Test equality with broadcasting (1D input broadcasts against 2D weight)."""
    model: torch.nn.Module = EqualBroadcastModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.randint(0, 3, (5,)).float().to(device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


def test_equal_with_constant(device: torch.device):
    """Test equality against an inline constant (exercises Equal + Constant nodes)."""
    model: torch.nn.Module = EqualWithConstantModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.tensor([1.0, 0.5, 3.0]).to(device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


# ========== PT2 Gather Node Tests ==========
# These tests verify parse_gather_node in ops_parse.rs


def test_gather_1d(device: torch.device):
    """Test Gather on 1D data with constant indices (exercises 1D flat gather path)."""
    model: torch.nn.Module = Gather1DModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand(6, device=device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


def test_gather_embedding(device: torch.device):
    """Test Gather via nn.Embedding (axis=0 gather on 2D weight with integer indices)."""
    model: torch.nn.Module = GatherEmbeddingModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.tensor([0, 2, 5, 1]).to(device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


def test_gather_2d_axis0(device: torch.device):
    """Test Gather on 2D weight along axis=0 with runtime integer indices (row selection)."""
    model: torch.nn.Module = Gather2DAxis0Model().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.tensor([2, 0, 4, 1]).to(device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


def test_gather_2d_axis1(device: torch.device):
    """Test Gather on 2D float input along axis=1 (exercises permute-gather-permute strategy)."""
    model: torch.nn.Module = Gather2DAxis1Model().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand(4, 5, device=device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


def test_gather_negative_indices(device: torch.device):
    """Test Gather with negative runtime indices (-1 for last element, etc.)."""
    model: torch.nn.Module = GatherNegativeIndicesModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.tensor([-1, -2, 0, 2]).to(device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


def test_gather_constant_fold(device: torch.device):
    """Test Gather constant folding: both data and indices known at graph-build time."""
    model: torch.nn.Module = GatherConstantFoldModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.tensor([1.0, 2.0, 3.0]).to(device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


# ========== PT2 Squeeze Node Tests ==========
# These tests verify parse_squeeze_node in ops_parse.rs


def test_squeeze_axis(device: torch.device):
    """Test squeezing a single size-1 leading dimension."""
    model: torch.nn.Module = SqueezeAxisModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand(1, 3, 4, device=device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


def test_squeeze_all_dims(device: torch.device):
    """Test squeezing all size-1 dimensions with no explicit axes."""
    model: torch.nn.Module = SqueezeAllDimsModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand(1, 3, 1, 4, device=device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


def test_squeeze_multiple_axes(device: torch.device):
    """Test squeezing multiple explicit size-1 dimensions."""
    model: torch.nn.Module = SqueezeMultipleAxesModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand(1, 3, 1, 4, device=device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


def test_squeeze_negative_axis(device: torch.device):
    """Test squeezing a trailing size-1 dimension using a negative axis."""
    model: torch.nn.Module = SqueezeNegativeAxisModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand(3, 4, 1, device=device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


def test_squeeze_in_expression(device: torch.device):
    """Test squeeze followed by an add (squeeze as part of a larger graph)."""
    model: torch.nn.Module = SqueezeInExpressionModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand(1, 5, device=device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


# torch removes only the named axes whose extent is 1. Any other named axis
# is a no-op, and so is every dim of a 0-d tensor. torch.compile translates
# the undecomposed graph first, so `x.squeeze(d)` reaches the translator as
# `aten.squeeze.dim` (decomposition would rewrite it to `squeeze.dims`).
_SQUEEZE_CASES = {
    "dim_non_unit": (lambda x: x.squeeze(1), (1, 3, 1, 4)),
    "dim_non_unit_negative": (lambda x: x.squeeze(-1), (1, 3, 1, 4)),
    "dim_non_unit_then_mul": (lambda x: x.squeeze(1) * 2.0, (1, 3, 1, 4)),
    "dim_unit": (lambda x: x.squeeze(2), (1, 3, 1, 4)),
    "dim_unit_negative": (lambda x: x.squeeze(-2), (1, 3, 1, 4)),
    "dims_mixed": (lambda x: x.squeeze((0, 1)), (1, 3, 1, 4)),
    "dims_mixed_negative": (lambda x: x.squeeze((-1, -4)), (1, 3, 1, 4)),
    "default_mixed": (lambda x: x.squeeze(), (1, 3, 1, 4)),
    "default_all_unit": (lambda x: x.squeeze(), (1, 1, 1)),
    "scalar_dim": (lambda x: x.squeeze(0), ()),
    "scalar_dim_negative": (lambda x: x.squeeze(-1), ()),
    "scalar_dim_then_add": (lambda x: x.squeeze(0) + 1.0, ()),
    "scalar_dims": (lambda x: x.squeeze((0,)), ()),
    "scalar_dims_negative": (lambda x: x.squeeze((-1,)), ()),
    "scalar_default": (lambda x: x.squeeze(), ()),
}


@pytest.mark.parametrize("case", sorted(_SQUEEZE_CASES))
def test_squeeze_matches_torch_semantics(device: torch.device, case: str):
    fn, shape = _SQUEEZE_CASES[case]

    class Squeeze(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return fn(x)

    model = Squeeze().to(device)
    compiled = torch.compile(model, backend=luminal_backend)
    numel = torch.Size(shape).numel()
    x = (torch.arange(numel, dtype=torch.float32, device=device) + 1.5).reshape(shape)
    expected = model(x)
    actual = compiled(x)
    assert actual.shape == expected.shape
    assert torch.equal(actual, expected)


@pytest.mark.parametrize(
    "dims, shape",
    [
        (1, (1, 3, 1, 4)),
        (2, (1, 3, 1, 4)),
        ((0, 1), (1, 3, 1, 4)),
        (None, (1, 3, 1, 4)),
        (0, ()),
        ((-1,), ()),
    ],
    ids=[
        "dim_non_unit",
        "dim_unit",
        "dims_mixed",
        "default",
        "scalar_dim",
        "scalar_dims",
    ],
)
def test_complex_squeeze_matches_torch_semantics(
    device: torch.device, dims: int | tuple[int, ...] | None, shape: tuple[int, ...]
):
    """Complex values lower to real components; squeeze applies the same rule."""

    class ComplexSqueeze(torch.nn.Module):
        def forward(self, real: torch.Tensor, imag: torch.Tensor) -> torch.Tensor:
            z = torch.complex(real, imag)
            z = z.squeeze() if dims is None else z.squeeze(dims)
            return torch.view_as_real(z * 2.0)

    model = ComplexSqueeze().to(device)
    compiled = torch.compile(model, backend=luminal_backend)
    numel = torch.Size(shape).numel()
    real = torch.arange(numel, dtype=torch.float32, device=device).reshape(shape)
    imag = -real - 0.5
    expected = model(real, imag)
    actual = compiled(real, imag)
    assert actual.shape == expected.shape
    assert torch.equal(actual, expected)


def test_squeeze_keeps_a_dynamic_axis(device: torch.device):
    """A dynamic extent is not provably 1, so torch's export keeps that axis.

    The translator must keep it too, without panicking, while the static
    unit axis still goes. One compiled graph serves every batch size.
    """

    class Squeezes(torch.nn.Module):
        def forward(self, x: torch.Tensor):
            return (
                x.squeeze(0) * 2.0,
                x.squeeze(2) + 1.0,
                x.squeeze() - 1.0,
                x.squeeze((0, 2)),
            )

    model = Squeezes().to(device)
    runs: list[None] = []

    def counting_backend(gm, example_inputs):
        compiled_graph = luminal_backend(gm, example_inputs)

        def run(*args):
            runs.append(None)
            return compiled_graph(*args)

        return run

    compiled = torch.compile(model, backend=counting_backend)
    torch.manual_seed(0)
    first = torch.randn(2, 3, 1, 4, device=device)
    torch._dynamo.mark_dynamic(first, 0)
    for batch in (2, 3, 5):
        x = first if batch == 2 else torch.randn(batch, 3, 1, 4, device=device)
        expected = model(x)
        actual = compiled(x)
        for e, a in zip(expected, actual, strict=True):
            assert a.shape == e.shape
            assert torch.equal(a, e)
    assert len(runs) == 3, runs


# ========== PT2 ReduceSum Node Tests ==========


def test_reduce_sum_axis0(device: torch.device):
    """Test sum reduction along axis 0."""
    model: torch.nn.Module = ReduceSumAxis0Model().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((4, 5), device=device)
    assert torch.allclose(model_compiled(x), model(x), atol=1e-5)


def test_reduce_sum_axis1(device: torch.device):
    """Test sum reduction along axis 1."""
    model: torch.nn.Module = ReduceSumAxis1Model().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((4, 5), device=device)
    assert torch.allclose(model_compiled(x), model(x), atol=1e-5)


def test_reduce_sum_keepdims(device: torch.device):
    """Test sum reduction along axis 1 with keepdim=True."""
    model: torch.nn.Module = ReduceSumKeepDimsModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((4, 5), device=device)
    assert torch.allclose(model_compiled(x), model(x), atol=1e-5)


def test_reduce_sum_all_axes(device: torch.device):
    """Test sum reduction over all axes (produces a scalar)."""
    model: torch.nn.Module = ReduceSumAllAxesModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((3, 4), device=device)
    assert torch.allclose(model_compiled(x), model(x), atol=1e-5)


def test_reduce_sum_all_axes_int64_preserves_dtype(device: torch.device):
    """Full reduction of an int64 tensor must preserve int64 (regression for LUM-486)."""
    model: torch.nn.Module = ReduceSumAllAxesModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.randint(0, 10, (3, 4), device=device, dtype=torch.int64)
    eager = model(x)
    out = model_compiled(x)
    assert out.dtype == eager.dtype == torch.int64
    assert torch.equal(out, eager)


def test_reduce_sum_3d_axis1(device: torch.device):
    """Test sum reduction along axis 1 for a 3D tensor."""
    model: torch.nn.Module = ReduceSum3DAxis1Model().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((2, 3, 4), device=device)
    assert torch.allclose(model_compiled(x), model(x), atol=1e-5)


def test_reduce_sum_multi_axis(device: torch.device):
    """Test sum reduction along multiple axes (0 and 2)."""
    model: torch.nn.Module = ReduceSumMultiAxisModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((2, 3, 4), device=device)
    assert torch.allclose(model_compiled(x), model(x), atol=1e-5)


def test_reduce_sum_multi_axis_keepdims(device: torch.device):
    """Test sum reduction along axes (0, 2) with keepdim=True."""
    model: torch.nn.Module = ReduceSumMultiAxisKeepDimsModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((2, 3, 4), device=device)
    assert torch.allclose(model_compiled(x), model(x), atol=1e-5)


def test_reduce_sum_negative_axis(device: torch.device):
    """Test sum reduction along axis -1 (last axis)."""
    model: torch.nn.Module = ReduceSumNegativeAxisModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((3, 4), device=device)
    assert torch.allclose(model_compiled(x), model(x), atol=1e-5)


def test_reduce_sum_in_expression(device: torch.device):
    """Test ReduceSum used in a larger expression (mean via sum / n)."""
    model: torch.nn.Module = ReduceSumInExpressionModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((3, 4), device=device)
    assert torch.allclose(model_compiled(x), model(x), atol=1e-5)


# ========== PT2 ReduceMax Node Tests ==========


def test_reduce_max_axis0(device: torch.device):
    """Test max reduction along axis 0."""
    model: torch.nn.Module = ReduceMaxAxis0Model().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((4, 5), device=device)
    assert torch.allclose(model_compiled(x), model(x), atol=1e-5)


def test_reduce_max_axis1(device: torch.device):
    """Test max reduction along axis 1."""
    model: torch.nn.Module = ReduceMaxAxis1Model().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((4, 5), device=device)
    assert torch.allclose(model_compiled(x), model(x), atol=1e-5)


def test_reduce_max_keepdims(device: torch.device):
    """Test max reduction along axis 1 with keepdim=True."""
    model: torch.nn.Module = ReduceMaxKeepDimsModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((4, 5), device=device)
    assert torch.allclose(model_compiled(x), model(x), atol=1e-5)


def test_reduce_max_all_axes(device: torch.device):
    """Test max reduction over all axes (produces a scalar)."""
    model: torch.nn.Module = ReduceMaxAllAxesModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((3, 4), device=device)
    assert torch.allclose(model_compiled(x), model(x), atol=1e-5)


def test_reduce_max_3d_axis1(device: torch.device):
    """Test max reduction along axis 1 for a 3D tensor."""
    model: torch.nn.Module = ReduceMax3DAxis1Model().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((2, 3, 4), device=device)
    assert torch.allclose(model_compiled(x), model(x), atol=1e-5)


def test_reduce_max_multi_axis(device: torch.device):
    """Test max reduction along multiple axes (0 and 2)."""
    model: torch.nn.Module = ReduceMaxMultiAxisModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((2, 3, 4), device=device)
    assert torch.allclose(model_compiled(x), model(x), atol=1e-5)


def test_reduce_max_multi_axis_keepdims(device: torch.device):
    """Test max reduction along axes (0, 2) with keepdim=True."""
    model: torch.nn.Module = ReduceMaxMultiAxisKeepDimsModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((2, 3, 4), device=device)
    assert torch.allclose(model_compiled(x), model(x), atol=1e-5)


def test_reduce_max_negative_axis(device: torch.device):
    """Test max reduction along axis -1 (last axis)."""
    model: torch.nn.Module = ReduceMaxNegativeAxisModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((3, 4), device=device)
    assert torch.allclose(model_compiled(x), model(x), atol=1e-5)


def test_reduce_max_in_expression(device: torch.device):
    """Test ReduceMax used in a larger expression (max * 2.0)."""
    model: torch.nn.Module = ReduceMaxInExpressionModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((3, 4), device=device)
    assert torch.allclose(model_compiled(x), model(x), atol=1e-5)


# ========== PT2 ReduceMin Node Tests ==========
# These tests verify parse_reduce_min_node in ops_parse/reduction.rs


def test_reduce_min_axis0(device: torch.device):
    """Test min reduction along axis 0."""
    model: torch.nn.Module = ReduceMinAxis0Model().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((4, 5), device=device)
    assert torch.allclose(model_compiled(x), model(x), atol=1e-5)


def test_reduce_min_axis1(device: torch.device):
    """Test min reduction along axis 1."""
    model: torch.nn.Module = ReduceMinAxis1Model().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((4, 5), device=device)
    assert torch.allclose(model_compiled(x), model(x), atol=1e-5)


def test_reduce_min_keepdims(device: torch.device):
    """Test min reduction along axis 1 with keepdim=True."""
    model: torch.nn.Module = ReduceMinKeepDimsModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((4, 5), device=device)
    assert torch.allclose(model_compiled(x), model(x), atol=1e-5)


def test_reduce_min_all_axes(device: torch.device):
    """Test min reduction over all axes (produces a scalar)."""
    model: torch.nn.Module = ReduceMinAllAxesModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((3, 4), device=device)
    assert torch.allclose(model_compiled(x), model(x), atol=1e-5)


def test_reduce_min_3d_axis1(device: torch.device):
    """Test min reduction along axis 1 for a 3D tensor."""
    model: torch.nn.Module = ReduceMin3DAxis1Model().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((2, 3, 4), device=device)
    assert torch.allclose(model_compiled(x), model(x), atol=1e-5)


def test_reduce_min_multi_axis(device: torch.device):
    """Test min reduction along multiple axes (0 and 2)."""
    model: torch.nn.Module = ReduceMinMultiAxisModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((2, 3, 4), device=device)
    assert torch.allclose(model_compiled(x), model(x), atol=1e-5)


def test_reduce_min_multi_axis_keepdims(device: torch.device):
    """Test min reduction along axes (0, 2) with keepdim=True."""
    model: torch.nn.Module = ReduceMinMultiAxisKeepDimsModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((2, 3, 4), device=device)
    assert torch.allclose(model_compiled(x), model(x), atol=1e-5)


def test_reduce_min_negative_axis(device: torch.device):
    """Test min reduction along axis -1 (last axis)."""
    model: torch.nn.Module = ReduceMinNegativeAxisModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((3, 4), device=device)
    assert torch.allclose(model_compiled(x), model(x), atol=1e-5)


def test_reduce_min_in_expression(device: torch.device):
    """Test ReduceMin used in a larger expression (min * 2.0)."""
    model: torch.nn.Module = ReduceMinInExpressionModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((3, 4), device=device)
    assert torch.allclose(model_compiled(x), model(x), atol=1e-5)


# ========== PT2 ReduceMean Node Tests ==========
# These tests verify parse_reduce_mean_node in ops_parse/reduction.rs


def test_reduce_mean_axis0(device: torch.device):
    """Test mean reduction along axis 0."""
    model: torch.nn.Module = ReduceMeanAxis0Model().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((4, 5), device=device)
    assert torch.allclose(model_compiled(x), model(x), atol=1e-5)


def test_reduce_mean_axis1(device: torch.device):
    """Test mean reduction along axis 1."""
    model: torch.nn.Module = ReduceMeanAxis1Model().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((4, 5), device=device)
    assert torch.allclose(model_compiled(x), model(x), atol=1e-5)


def test_reduce_mean_keepdims(device: torch.device):
    """Test mean reduction along axis 1 with keepdim=True."""
    model: torch.nn.Module = ReduceMeanKeepDimsModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((4, 5), device=device)
    assert torch.allclose(model_compiled(x), model(x), atol=1e-5)


def test_reduce_mean_all_axes(device: torch.device):
    """Test mean reduction over all axes (produces a scalar)."""
    model: torch.nn.Module = ReduceMeanAllAxesModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((3, 4), device=device)
    assert torch.allclose(model_compiled(x), model(x), atol=1e-5)


def test_reduce_mean_3d_axis1(device: torch.device):
    """Test mean reduction along axis 1 for a 3D tensor."""
    model: torch.nn.Module = ReduceMean3DAxis1Model().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((2, 3, 4), device=device)
    assert torch.allclose(model_compiled(x), model(x), atol=1e-5)


def test_reduce_mean_multi_axis(device: torch.device):
    """Test mean reduction along multiple axes (0 and 2)."""
    model: torch.nn.Module = ReduceMeanMultiAxisModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((2, 3, 4), device=device)
    assert torch.allclose(model_compiled(x), model(x), atol=1e-5)


def test_reduce_mean_multi_axis_keepdims(device: torch.device):
    """Test mean reduction along axes (0, 2) with keepdim=True."""
    model: torch.nn.Module = ReduceMeanMultiAxisKeepDimsModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((2, 3, 4), device=device)
    assert torch.allclose(model_compiled(x), model(x), atol=1e-5)


def test_reduce_mean_negative_axis(device: torch.device):
    """Test mean reduction along axis -1 (last axis)."""
    model: torch.nn.Module = ReduceMeanNegativeAxisModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((3, 4), device=device)
    assert torch.allclose(model_compiled(x), model(x), atol=1e-5)


def test_reduce_mean_in_expression(device: torch.device):
    """Test ReduceMean used in a larger expression (mean * 2.0)."""
    model: torch.nn.Module = ReduceMeanInExpressionModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((3, 4), device=device)
    assert torch.allclose(model_compiled(x), model(x), atol=1e-5)


# ========== PT2 Pow Node Tests ==========
# These tests verify parse_pow_node in ops_parse/binary.rs


def test_pow(device: torch.device):
    """Test basic element-wise power."""
    model: torch.nn.Module = PowTestModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((5, 5), device=device) + 0.1
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original, rtol=1e-4, atol=1e-4)


def test_pow_broadcast(device: torch.device):
    """Test power with broadcasting (1D input broadcasts against 2D weight)."""
    model: torch.nn.Module = PowTestModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand(5, device=device) + 0.1
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original, rtol=1e-4, atol=1e-4)


def test_pow_by_constant(device: torch.device):
    """Test power by an inline constant (exercises Pow + Constant nodes)."""
    model: torch.nn.Module = PowByConstantModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.tensor([2.0, 3.0, 4.0]).to(device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("exponent", [0.0, 1.0, 2.0, 3.0, 4.0, -3.0])
def test_pow_by_integral_scalar_preserves_sign(device: torch.device, exponent: float):
    """Integral scalar powers preserve negative bases and reciprocal signs."""
    model: torch.nn.Module = PowByScalarModel(exponent).to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x = torch.tensor([-3.0, -1.0, -0.5, 0.5, 1.0, 3.0], device=device)
    original = model(x)
    output = model_compiled(x)
    assert torch.allclose(output, original, rtol=1e-4, atol=1e-4)


def test_pow_by_float_scalar_promotes_integer_base(device: torch.device):
    """A float scalar exponent promotes an integer tensor to PyTorch's output dtype."""
    model: torch.nn.Module = PowByScalarModel(3.0).to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x = torch.tensor([-3, -1, 1, 3], dtype=torch.int32, device=device)
    original = model(x)
    output = model_compiled(x)
    assert output.dtype == original.dtype
    assert torch.equal(output, original)


def test_gpt2_approx_gelu_preserves_cubic_sign(device: torch.device):
    """Regression for GPT-2 logits corrupted by lowering x.pow(3) as abs(x)^3."""
    model: torch.nn.Module = Gpt2ApproxGeluModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x = torch.linspace(-5.0, 5.0, 129, device=device)
    original = model(x)
    output = model_compiled(x)
    assert torch.allclose(output, original, rtol=1e-5, atol=1e-5)


# ========== PT2 Where Node Tests ==========
# These tests verify parse_where_node in ops_parse/binary.rs


def test_where(device: torch.device):
    """Test element-wise where with condition selecting from weight buffers."""
    model: torch.nn.Module = WhereTestModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = (
        torch.rand((5, 5), device=device) - 0.5
    )  # mix of positive and negative
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


def test_where_self_select(device: torch.device):
    """Test where selecting between input and its negation (abs-like pattern)."""
    model: torch.nn.Module = WhereSelfSelectModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = (
        torch.rand((5, 5), device=device) - 0.5
    )  # mix of positive and negative
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


def test_where_with_constant(device: torch.device):
    """Test where with inline constant tensors as branches (exercises Where + Constant nodes)."""
    model: torch.nn.Module = WhereWithConstantModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.tensor([-0.5, 0.5, -1.0]).to(device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


# ========== PT2 Max Node Tests ==========
# These tests verify parse_max_node in ops_parse/binary.rs


def test_max(device: torch.device):
    """Test element-wise maximum against a stored weight tensor."""
    model: torch.nn.Module = MaxTestModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((5, 5), device=device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


def test_max_with_constant(device: torch.device):
    """Test element-wise maximum against an inline constant (exercises Max + Constant nodes)."""
    model: torch.nn.Module = MaxWithConstantModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand(5, device=device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


# ========== PT2 Min Node Tests ==========
# These tests verify parse_min_node in ops_parse/binary.rs


def test_min(device: torch.device):
    """Test element-wise minimum against a stored weight tensor."""
    model: torch.nn.Module = MinTestModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((5, 5), device=device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


def test_min_with_constant(device: torch.device):
    """Test element-wise minimum against an inline constant (exercises Min + Constant nodes)."""
    model: torch.nn.Module = MinWithConstantModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand(5, device=device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


# ========== PT2 Concat Node Tests ==========
# These tests verify parse_concat_node in ops_parse/movement.rs


def test_concat_axis0(device: torch.device):
    """Test concatenation along axis 0 (stacking rows)."""
    model: torch.nn.Module = ConcatAxis0Model().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((3, 4), device=device)
    assert torch.allclose(model_compiled(x), model(x))


def test_concat_axis1(device: torch.device):
    """Test concatenation along axis 1 (stacking columns)."""
    model: torch.nn.Module = ConcatAxis1Model().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((3, 4), device=device)
    assert torch.allclose(model_compiled(x), model(x))


def test_concat_three_tensors(device: torch.device):
    """Test concatenation of three tensors along axis 0."""
    model: torch.nn.Module = ConcatThreeTensorsModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((4, 4), device=device)
    assert torch.allclose(model_compiled(x), model(x))


def test_concat_negative_axis(device: torch.device):
    """Test concatenation with negative axis (-1 = last axis)."""
    model: torch.nn.Module = ConcatNegativeAxisModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((3, 4), device=device)
    assert torch.allclose(model_compiled(x), model(x))


def test_concat_in_expression(device: torch.device):
    """Test concat followed by an element-wise operation."""
    model: torch.nn.Module = ConcatInExpressionModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((3, 4), device=device)
    assert torch.allclose(model_compiled(x), model(x))


# ========== PT2 Softmax Node Tests ==========
# These tests verify parse_softmax_node in ops_parse/unary.rs


def test_softmax(device: torch.device):
    """Test softmax along last dimension (default axis=-1)."""
    model: torch.nn.Module = SoftmaxTestModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((4, 8), device=device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original, atol=1e-5)


def test_softmax_dim0(device: torch.device):
    """Test softmax along dim=0."""
    model: torch.nn.Module = SoftmaxDim0TestModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((4, 8), device=device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original, atol=1e-5)


# ========== PT2 LessOrEqual Node Tests ==========


def test_less_or_equal(device: torch.device):
    """Test element-wise less-than-or-equal comparison against a stored weight."""
    model: torch.nn.Module = LessOrEqualTestModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((5, 5), device=device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


def test_less_or_equal_with_constant(device: torch.device):
    """Test less-than-or-equal against an inline constant tensor."""
    model: torch.nn.Module = LessOrEqualWithConstantModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand(3, device=device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


# ========== PT2 GreaterOrEqual Node Tests ==========


def test_greater_or_equal(device: torch.device):
    """Test element-wise greater-than-or-equal comparison against a stored weight."""
    model: torch.nn.Module = GreaterOrEqualTestModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((5, 5), device=device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


def test_greater_or_equal_with_constant(device: torch.device):
    """Test greater-than-or-equal against an inline constant tensor."""
    model: torch.nn.Module = GreaterOrEqualWithConstantModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand(3, device=device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


# ========== PT2 Not Node Tests ==========


def test_not(device: torch.device):
    """Test logical NOT on a boolean tensor derived from comparison."""
    model: torch.nn.Module = NotTestModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((5, 5), device=device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


# ========== PT2 And Node Tests ==========


def test_and(device: torch.device):
    """Test logical AND between two boolean tensors."""
    model: torch.nn.Module = AndTestModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((5, 5), device=device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


# ========== PT2 Or Node Tests ==========


def test_or(device: torch.device):
    """Test logical OR between two boolean tensors."""
    model: torch.nn.Module = OrTestModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((5, 5), device=device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


def test_bitwise_or(device: torch.device):
    """Test bitwise_or on boolean tensors. PyTorch's `a | b` on Bool tensors
    emits `aten.bitwise_or.Tensor`, NOT `aten.logical_or.default` — Gemma-style
    sliding+full attention mask fusion takes this path."""
    from test_models import BitwiseOrTestModel

    model: torch.nn.Module = BitwiseOrTestModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    a = torch.tensor([True, False, True, False, True, True], device=device)
    b = torch.tensor([False, True, True, False, False, True], device=device)
    original = model(a, b)
    output = model_compiled(a, b)
    assert torch.equal(output, original)


# ========== PT2 Xor Node Tests ==========


def test_xor(device: torch.device):
    """Test logical XOR between two boolean tensors."""
    model: torch.nn.Module = XorTestModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((5, 5), device=device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


# ========== PT2 Trilu Node Tests ==========


def test_tril(device: torch.device):
    """Test lower triangular masking (tril, diagonal=0)."""
    model: torch.nn.Module = TrilTestModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((5, 5), device=device)
    assert torch.allclose(model_compiled(x), model(x))


def test_triu(device: torch.device):
    """Test upper triangular masking (triu, diagonal=0)."""
    model: torch.nn.Module = TriuTestModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((5, 5), device=device)
    assert torch.allclose(model_compiled(x), model(x))


def test_tril_diagonal(device: torch.device):
    """Test tril with a positive diagonal offset."""
    model: torch.nn.Module = TrilDiagonalTestModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((5, 5), device=device)
    assert torch.allclose(model_compiled(x), model(x))


def test_triu_diagonal(device: torch.device):
    """Test triu with a negative diagonal offset."""
    model: torch.nn.Module = TriuDiagonalTestModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((5, 5), device=device)
    assert torch.allclose(model_compiled(x), model(x))


# ========== Activation Function Tests ==========


def test_relu(device: torch.device):
    """Test relu with mixed positive/negative inputs (negatives clipped to 0)."""
    model: torch.nn.Module = ReluTestModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0], device=device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


def test_sigmoid(device: torch.device):
    """Test sigmoid on a 2D tensor (outputs in range [0, 1])."""
    model: torch.nn.Module = SigmoidTestModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((4, 8), device=device) * 4.0 - 2.0
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original, atol=1e-5)


def test_tanh(device: torch.device):
    """Test tanh on a 2D tensor (outputs in range [-1, 1])."""
    model: torch.nn.Module = TanhTestModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((4, 8), device=device) * 4.0 - 2.0
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original, atol=1e-5)


# ========== Clip Tests ==========


def test_clip(device: torch.device):
    """Test clamp with both min and max bounds."""
    model: torch.nn.Module = ClipTestModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((4, 5), device=device) * 2.0 - 1.0
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


def test_clip_min_only(device: torch.device):
    """Test clamp with only a min bound (no upper limit)."""
    model: torch.nn.Module = ClipMinOnlyTestModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((4, 5), device=device) * 2.0 - 1.0
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


# ========== Unsqueeze Tests ==========


def test_unsqueeze(device: torch.device):
    """Test unsqueeze along axis 0: (N,) -> (1, N)."""
    model: torch.nn.Module = UnsqueezeAxis0Model().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand(6, device=device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


def test_unsqueeze_middle(device: torch.device):
    """Test unsqueeze along axis 1: (B, N) -> (B, 1, N)."""
    model: torch.nn.Module = UnsqueezeMiddleModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((3, 4), device=device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


# ========== Repeat Tests (aten.repeat.default) ==========


def test_repeat_1d(device: torch.device):
    """(3,).repeat(4) -> (12,): tiling order must be abab, not aabb."""
    from test_models import RepeatModel

    model: torch.nn.Module = RepeatModel((4,)).to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand(3, device=device)
    assert torch.equal(model_compiled(x), model(x))


def test_repeat_2d_both_axes(device: torch.device):
    """(2, 3).repeat(2, 3) -> (4, 9): tiling on every axis."""
    from test_models import RepeatModel

    model: torch.nn.Module = RepeatModel((2, 3)).to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((2, 3), device=device)
    assert torch.equal(model_compiled(x), model(x))


def test_repeat_identity_axis(device: torch.device):
    """(2, 3).repeat(1, 2): the `r == 1` skip on the first axis."""
    from test_models import RepeatModel

    model: torch.nn.Module = RepeatModel((1, 2)).to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((2, 3), device=device)
    assert torch.equal(model_compiled(x), model(x))


def test_repeat_leading_dims(device: torch.device):
    """(2, 3).repeat(4, 1, 1) -> (4, 2, 3): `len(repeats) > ndim` prepends
    dims (the whisper positional-embedding batch broadcast)."""
    from test_models import RepeatModel

    model: torch.nn.Module = RepeatModel((4, 1, 1)).to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((2, 3), device=device)
    assert torch.equal(model_compiled(x), model(x))


def test_repeat_leading_and_tile(device: torch.device):
    """(3,).repeat(2, 3) -> (2, 9): prepend a dim AND tile the original."""
    from test_models import RepeatModel

    model: torch.nn.Module = RepeatModel((2, 3)).to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand(3, device=device)
    assert torch.equal(model_compiled(x), model(x))


# ========== Greater Tests ==========


def test_greater(device: torch.device):
    """Test element-wise greater-than comparison against a stored weight tensor."""
    model: torch.nn.Module = GreaterTestModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((5, 5), device=device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


def test_greater_with_constant(device: torch.device):
    """Test greater-than against a scalar constant (exercises Greater + Constant nodes)."""
    model: torch.nn.Module = GreaterWithConstantModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand(8, device=device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


# ========== MatMul Tests ==========


def test_matmul_2d(device: torch.device):
    """Test direct 2D matrix multiplication: (3,4) @ (4,5) -> (3,5)."""
    model: torch.nn.Module = MatMul2DModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((3, 4), device=device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original, atol=1e-5)


def test_matmul_batched(device: torch.device):
    """Test batched 3D matrix multiplication: (2,3,4) @ (2,4,5) -> (2,3,5)."""
    model: torch.nn.Module = MatMulBatchedModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((2, 3, 4), device=device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original, atol=1e-5)


# ========== Multi-op Chain Tests ==========


def test_layer_norm(device: torch.device):
    """Test manual layer normalization over the last dimension of a (2, 4) tensor."""
    model: torch.nn.Module = ManualLayerNormModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((2, 4), device=device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original, atol=1e-5)


def test_scaled_dot_product_attention(device: torch.device):
    """Test scaled dot-product attention pattern: softmax(Q @ K.T / sqrt(d)) @ V."""
    model: torch.nn.Module = ScaledDotProductModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    q: torch.Tensor = torch.rand((4, 8), device=device)
    original: torch.Tensor = model(q)
    output: torch.Tensor = model_compiled(q)
    assert torch.allclose(output, original, atol=1e-5)


# ========== F.scaled_dot_product_attention (SDPA aten variants) ==========
# Tests for `torch.nn.functional.scaled_dot_product_attention`, which lowers
# to one of `aten._scaled_dot_product_*_attention.default` (variant chosen by
# PyTorch's dispatcher: efficient/flash/flash_for_cpu/cudnn). Coverage here
# exercises `translate_sdpa` end-to-end.


def _sdpa_qkv(device: torch.device, b: int = 1, h: int = 2, s: int = 4, d: int = 8):
    """Build a `(B, H, S, D)` Q/K/V triple of float32 tensors on `device`."""
    torch.manual_seed(0)
    q = torch.rand((b, h, s, d), device=device)
    k = torch.rand((b, h, s, d), device=device)
    v = torch.rand((b, h, s, d), device=device)
    return q, k, v


def test_sdpa_basic(device: torch.device):
    """`F.scaled_dot_product_attention(q, k, v)` — default scale, no mask."""
    from test_models import SdpaBasicModel

    model: torch.nn.Module = SdpaBasicModel().to(device)
    compiled: Callable = torch.compile(model, backend=luminal_backend)
    q, k, v = _sdpa_qkv(device)
    expected: torch.Tensor = model(q, k, v)
    actual: torch.Tensor = compiled(q, k, v)
    assert torch.allclose(actual, expected, atol=1e-5)


def test_sdpa_causal(device: torch.device):
    """`F.scaled_dot_product_attention(q, k, v, is_causal=True)`."""
    from test_models import SdpaCausalModel

    model: torch.nn.Module = SdpaCausalModel().to(device)
    compiled: Callable = torch.compile(model, backend=luminal_backend)
    q, k, v = _sdpa_qkv(device)
    expected: torch.Tensor = model(q, k, v)
    actual: torch.Tensor = compiled(q, k, v)
    assert torch.allclose(actual, expected, atol=1e-5)


def test_sdpa_with_attn_bias(device: torch.device):
    """SDPA with an additive `attn_mask` (float bias) broadcast over heads."""
    from test_models import SdpaWithBiasModel

    model: torch.nn.Module = SdpaWithBiasModel().to(device)
    compiled: Callable = torch.compile(model, backend=luminal_backend)
    q, k, v = _sdpa_qkv(device)
    bias = torch.zeros((1, 1, q.shape[-2], k.shape[-2]), device=device)
    bias[..., 0, 1] = -1.0  # any non-trivial bias to verify it's actually applied
    expected: torch.Tensor = model(q, k, v, bias)
    actual: torch.Tensor = compiled(q, k, v, bias)
    assert torch.allclose(actual, expected, atol=1e-5)


# ---- SDPA low-precision softmax parity -------------------------------------
#
# torch's fused kernels run QK^T accumulation and softmax in fp32 even for
# bf16/f16; translate_sdpa mirrors this. Parity bound: luminal's error vs an
# fp64 reference stays within a small factor of torch's own kernel error —
# an all-bf16 chain fails by ~7-10x on wide scores (the Qwen2.5-style
# outlier-activation divergence).


def _sdpa_wide_qkv(device: torch.device, dtype: torch.dtype):
    """Q/K with a wide score distribution — the softmax-precision stress case."""
    torch.manual_seed(0)
    b, h, s, d = 1, 4, 64, 64
    q = (torch.randn(b, h, s, d) * 4.0).to(dtype).to(device)
    k = (torch.randn(b, h, s, d) * 4.0).to(dtype).to(device)
    v = torch.randn(b, h, s, d).to(dtype).to(device)
    return q, k, v


def _assert_sdpa_parity(model, inputs, factor: float = 3.0, select=None):
    """luminal error vs fp64 reference <= `factor` x torch's own kernel error.

    `select` restricts the compared region (e.g. to rows where the reference
    is well-defined). Returns the compiled output for further assertions."""
    with torch.no_grad():
        ref64 = model(
            *(t.double() if t.is_floating_point() else t for t in inputs)
        ).double()
        eager = model(*inputs)
        compiled = torch.compile(model, backend=luminal_backend)
        actual = compiled(*inputs)
    ref_c, eager_c, actual_c = ref64, eager, actual
    if select is not None:
        ref_c, eager_c, actual_c = select(ref64), select(eager), select(actual)
    err_eager = (eager_c.double() - ref_c).abs().max().item()
    err_luminal = (actual_c.double() - ref_c).abs().max().item()
    assert err_luminal <= factor * err_eager + 1e-6, (
        f"luminal SDPA error {err_luminal:.5f} vs fp64 reference exceeds "
        f"{factor}x torch's fused-kernel error {err_eager:.5f} — "
        "score chain is likely not running in fp32"
    )
    return actual


def test_sdpa_bf16_softmax_parity(device: torch.device):
    """bf16 SDPA, no mask: fp32 score-chain parity with torch's fused kernel."""
    from test_models import SdpaBasicModel

    model: torch.nn.Module = SdpaBasicModel().to(device)
    _assert_sdpa_parity(model, _sdpa_wide_qkv(device, torch.bfloat16))


def test_sdpa_f16_softmax_parity(device: torch.device):
    """f16 SDPA, no mask: fp32 score-chain parity with torch's fused kernel."""
    from test_models import SdpaBasicModel

    model: torch.nn.Module = SdpaBasicModel().to(device)
    _assert_sdpa_parity(model, _sdpa_wide_qkv(device, torch.float16))


def test_sdpa_bf16_causal_softmax_parity(device: torch.device):
    """bf16 SDPA with is_causal=True: the causal mask rides the fp32 chain."""
    from test_models import SdpaCausalModel

    model: torch.nn.Module = SdpaCausalModel().to(device)
    _assert_sdpa_parity(model, _sdpa_wide_qkv(device, torch.bfloat16))


def test_sdpa_bf16_bool_mask_softmax_parity(device: torch.device):
    """bf16 SDPA with a boolean keep-mask: mask conversion joins the fp32 chain."""
    from test_models import SdpaWithBiasModel

    model: torch.nn.Module = SdpaWithBiasModel().to(device)
    q, k, v = _sdpa_wide_qkv(device, torch.bfloat16)
    keep = ~torch.triu(
        torch.ones(q.shape[-2], k.shape[-2], dtype=torch.bool, device=q.device),
        diagonal=1,
    )
    _assert_sdpa_parity(model, (q, k, v, keep))


def test_sdpa_bf16_float_bias_softmax_parity(device: torch.device):
    """bf16 SDPA with a bf16 additive bias: bias is promoted into the fp32 chain."""
    from test_models import SdpaWithBiasModel

    model: torch.nn.Module = SdpaWithBiasModel().to(device)
    q, k, v = _sdpa_wide_qkv(device, torch.bfloat16)
    torch.manual_seed(1)
    bias = (torch.randn(1, 1, q.shape[-2], k.shape[-2]) * 2.0).to(q.dtype).to(q.device)
    _assert_sdpa_parity(model, (q, k, v, bias))


def test_sdpa_bool_mask_fully_masked_row(device: torch.device):
    """Fully-masked query rows must be exactly zero (torch CPU-kernel
    semantics); a plain -1e9 conversion averages V instead — silently wrong
    for left-padded batches."""
    from test_models import SdpaWithBiasModel

    model: torch.nn.Module = SdpaWithBiasModel().to(device)
    compiled: Callable = torch.compile(model, backend=luminal_backend)
    q, k, v = _sdpa_qkv(device)
    s_q, s_k = q.shape[-2], k.shape[-2]
    keep = torch.ones(s_q, s_k, dtype=torch.bool, device=device)
    keep[0, :] = False  # query row 0 attends to nothing
    expected: torch.Tensor = model(q, k, v, keep)
    actual: torch.Tensor = compiled(q, k, v, keep)
    assert torch.all(actual[..., 0, :] == 0.0), (
        f"fully-masked row must be zeros, got absmax "
        f"{actual[..., 0, :].abs().max().item():.4f}"
    )
    # torch is backend-inconsistent here (CPU zeros, CUDA efficient-attn
    # unspecified) — compare eager on defined rows only; zeros asserted above.
    assert torch.allclose(actual[..., 1:, :], expected[..., 1:, :], atol=1e-5)


def test_sdpa_bool_mask_fully_masked_row_bf16_4d(device: torch.device):
    """Same contract on the bf16 fp32-upcast chain with a 4D broadcast mask."""
    from test_models import SdpaWithBiasModel

    model: torch.nn.Module = SdpaWithBiasModel().to(device)
    q, k, v = _sdpa_wide_qkv(device, torch.bfloat16)
    s_q, s_k = q.shape[-2], k.shape[-2]
    keep = torch.ones(1, 1, s_q, s_k, dtype=torch.bool, device=device)
    keep[..., -1, :] = False  # last query row attends to nothing
    # Parity-bounded on defined rows only: the fp64 reference (and CUDA
    # eager) is undefined for the fully-masked row — see the 2D test note.
    actual = _assert_sdpa_parity(
        model, (q, k, v, keep), select=lambda t: t[..., :-1, :]
    )
    assert torch.all(actual[..., -1, :] == 0.0), (
        f"fully-masked row must be zeros, got absmax "
        f"{actual[..., -1, :].abs().max().item():.4f}"
    )


# Tolerances against eager on the rows that admit a key, per dtype.
_MASKED_ROW_ATOL = {
    torch.float32: 1e-5,
    torch.float64: 1e-10,
    torch.bfloat16: 1e-2,
    torch.float16: 1e-2,
}


@pytest.mark.parametrize(
    "dtype,rank",
    [
        (torch.float32, 2),
        (torch.float64, 2),
        (torch.bfloat16, 4),
        (torch.float16, 4),
    ],
    ids=["f32_2d", "f64_2d", "bf16_4d", "f16_4d"],
)
def test_sdpa_float_mask_fully_masked_row(
    dtype: torch.dtype, rank: int, device: torch.device
):
    """A float `attn_mask` whose row is all -inf admits no key, and that row
    is exactly zero (torch CPU-kernel semantics), never NaN: `exp(s - max)`
    is `exp(-inf - -inf)` there. torch.compile also hands a bool mask to
    the lowering in this form (`where(mask, 0, -inf)`)."""
    from test_models import SdpaWithBiasModel

    model: torch.nn.Module = SdpaWithBiasModel().to(device)
    q, k, v = (t.to(dtype) for t in _sdpa_qkv(device))
    s_q, s_k = q.shape[-2], k.shape[-2]
    bias = torch.zeros(s_q, s_k, dtype=dtype, device=device)
    bias[1, :] = float("-inf")  # query row 1 admits no key
    bias[2, 0] = float("-inf")  # query row 2 admits three
    if rank == 4:
        bias = bias.reshape(1, 1, s_q, s_k)
    with torch.no_grad():
        expected: torch.Tensor = model(q, k, v, bias)
        actual: torch.Tensor = torch.compile(model, backend=luminal_backend)(
            q, k, v, bias
        )
    assert actual.dtype == expected.dtype
    assert not actual.isnan().any(), "a fully-masked row leaked NaN"
    assert torch.all(actual[..., 1, :] == 0.0), (
        f"fully-masked row must be zeros, got absmax "
        f"{actual[..., 1, :].abs().max().item():.4f}"
    )
    if device.type == "cpu":
        assert torch.equal(actual[..., 1, :], expected[..., 1, :])
    defined = [0, 2, 3]
    assert torch.allclose(
        actual[..., defined, :].double(),
        expected[..., defined, :].double(),
        atol=_MASKED_ROW_ATOL[dtype],
    ), (
        f"max_diff="
        f"{(actual[..., defined, :].double() - expected[..., defined, :].double()).abs().max().item():.2e}"
    )


@pytest.mark.parametrize(
    "is_causal,mask,dtype",
    [
        (False, "float", torch.float32),
        (False, "bool", torch.float32),
        (True, "float", torch.float32),
        (False, "float", torch.float64),
        (False, "float", torch.bfloat16),
        (True, "bool", torch.float16),
    ],
    ids=[
        "float_mask",
        "bool_mask",
        "causal_float_mask",
        "f64",
        "bf16",
        "f16_causal_bool",
    ],
)
def test_sdpa_fused_cpu_masked_rows_match_eager(
    is_causal: bool, mask: str, dtype: torch.dtype, device: torch.device
):
    """`_scaled_dot_product_flash_attention_for_cpu` on query rows that admit
    no key returns output 0 and logsumexp 0, as eager does; every other row
    matches eager. With `is_causal`, a row whose mask admits only keys above
    the diagonal admits none: the causal mask excludes keys exactly as the
    mask does (a finite causal offset would average V instead)."""
    if device.type != "cpu":
        pytest.skip("_scaled_dot_product_flash_attention_for_cpu is the CPU kernel")
    from test_models import SdpaFusedCpuLogsumexpModel

    g = torch.Generator().manual_seed(0)
    q = torch.randn(2, 4, 5, 8, generator=g).to(dtype)
    k = torch.randn(2, 4, 6, 8, generator=g).to(dtype)
    v = torch.randn(2, 4, 6, 8, generator=g).to(dtype)
    empty = [3]
    if mask == "bool":
        keep = torch.rand(5, 6, generator=g) > 0.4
        keep[:, 0] = True
        keep[3, :] = False
        if is_causal:
            keep[0, 0] = False  # row 0 keeps only keys the causal mask drops
            empty = [0, 3]
        mask_input = keep
    else:
        mask_input = (torch.randn(5, 6, generator=g) * 2.0).to(dtype)
        mask_input[3, :] = float("-inf")
        mask_input[1, 2] = float("-inf")
        if is_causal:
            mask_input[0, 0] = float("-inf")
            empty = [0, 3]
    model = SdpaFusedCpuLogsumexpModel(is_causal=is_causal, mask=mask)
    with torch.no_grad():
        expected_out, expected_lse = model(q, k, v, mask_input)
        actual_out, actual_lse = torch.compile(model, backend=luminal_backend)(
            q, k, v, mask_input
        )
    assert actual_out.dtype == expected_out.dtype
    assert actual_lse.dtype == expected_lse.dtype
    assert actual_lse.shape == expected_lse.shape == (2, 4, 5)
    # The contract, as eager states it: zeros and logsumexp 0, no NaN.
    assert torch.all(expected_out[..., empty, :] == 0.0)
    assert torch.all(expected_lse[..., empty] == 0.0)
    assert not actual_out.isnan().any() and not actual_lse.isnan().any()
    assert torch.equal(actual_out[..., empty, :], expected_out[..., empty, :]), (
        f"empty-row output absmax {actual_out[..., empty, :].abs().max().item():.4f}"
    )
    assert torch.equal(actual_lse[..., empty], expected_lse[..., empty]), (
        f"empty-row logsumexp {actual_lse[..., empty].flatten()[:4].tolist()}"
    )
    defined = [row for row in range(5) if row not in empty]
    # torch's half CPU kernel uses a fast vectorised exp (~5e-5 off the exact
    # logsumexp); 1e-3 holds that, the output carries the dtype's rounding.
    lse_atol = (
        1e-3 if dtype in (torch.bfloat16, torch.float16) else _MASKED_ROW_ATOL[dtype]
    )
    assert torch.allclose(
        actual_lse[..., defined].double(),
        expected_lse[..., defined].double(),
        atol=lse_atol,
    ), (
        f"logsumexp max_diff="
        f"{(actual_lse[..., defined].double() - expected_lse[..., defined].double()).abs().max().item():.2e}"
    )
    assert torch.allclose(
        actual_out[..., defined, :].double(),
        expected_out[..., defined, :].double(),
        atol=_MASKED_ROW_ATOL[dtype],
    ), (
        f"output max_diff="
        f"{(actual_out[..., defined, :].double() - expected_out[..., defined, :].double()).abs().max().item():.2e}"
    )


def _gqa_qkv(device: torch.device, dtype: torch.dtype = torch.float32):
    """Q with 4 heads, K/V with 2 — the grouped-query head layout."""
    torch.manual_seed(0)
    b, s, d = 1, 8, 16
    q = torch.randn(b, 4, s, d, dtype=dtype, device=device)
    k = torch.randn(b, 2, s, d, dtype=dtype, device=device)
    v = torch.randn(b, 2, s, d, dtype=dtype, device=device)
    return q, k, v


def test_sdpa_gqa_fp32(device: torch.device):
    """`enable_gqa=True` with H_q=4, H_kv=2: K/V head-broadcast, exact match."""
    from test_models import SdpaGqaModel

    model: torch.nn.Module = SdpaGqaModel().to(device)
    compiled: Callable = torch.compile(model, backend=luminal_backend)
    q, k, v = _gqa_qkv(device)
    expected: torch.Tensor = model(q, k, v)
    actual: torch.Tensor = compiled(q, k, v)
    assert torch.allclose(actual, expected, atol=1e-5), (
        f"max_diff={torch.max(torch.abs(actual - expected)).item():.2e}"
    )


def test_sdpa_gqa_causal_bf16_parity(device: torch.device):
    """GQA + is_causal on the bf16 fp32-upcast chain, parity-bounded."""
    from test_models import SdpaGqaModel

    model: torch.nn.Module = SdpaGqaModel(is_causal=True).to(device)
    _assert_sdpa_parity(model, _gqa_qkv(device, torch.bfloat16))


def test_sdpa_f32_unaffected_by_upcast(device: torch.device):
    """fp32 SDPA still matches eager tightly — the upcast is low-precision-only."""
    from test_models import SdpaBasicModel

    model: torch.nn.Module = SdpaBasicModel().to(device)
    compiled: Callable = torch.compile(model, backend=luminal_backend)
    q, k, v = _sdpa_wide_qkv(device, torch.float32)
    expected: torch.Tensor = model(q, k, v)
    actual: torch.Tensor = compiled(q, k, v)
    # 1e-4, not 1e-5: wide scores expose fp32 accumulation order — measured
    # ~1.4-1.7e-5 vs eager (cpu/cuda); reduction ordering, not a bug.
    assert torch.allclose(actual, expected, atol=1e-4), (
        f"max_diff={torch.max(torch.abs(actual - expected)).item():.2e}"
    )


# ---- SDPA tuple slots ------------------------------------------------------
#
# The fused SDPA variants return tuples (output, logsumexp, RNG state, ...).
# In default grad mode AOTAutograd's forward graph returns the
# saved-for-backward slots as graph outputs, so translate_sdpa binds every
# slot the variant's schema declares.


@pytest.mark.parametrize("is_causal", [False, True])
def test_sdpa_grad_mode_compile_binds_saved_slots(
    is_causal: bool, device: torch.device
):
    """A parameterised model in default grad mode: the forward graph also
    returns SDPA's logsumexp, which must be produced for the compile to
    succeed. The forward output matches eager."""
    from test_models import SdpaProjectedModel

    torch.manual_seed(0)
    model = SdpaProjectedModel(is_causal=is_causal).to(device)
    x = torch.randn(1, 8, 16, device=device)
    assert torch.is_grad_enabled()
    expected = model(x)
    actual = torch.compile(model, backend=luminal_backend)(x)
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert torch.allclose(actual.detach(), expected.detach(), atol=1e-5), (
        f"max_diff={(actual - expected).abs().max().item():.2e}"
    )


@pytest.mark.parametrize(
    "is_causal,mask,dtype",
    [
        (False, "none", torch.float32),
        (True, "none", torch.float32),
        (False, "float", torch.float32),
        (False, "bool", torch.float32),
        (True, "float", torch.float32),
        (False, "float", torch.float64),
        (False, "none", torch.bfloat16),
    ],
    ids=[
        "plain",
        "causal",
        "float_mask",
        "bool_mask",
        "causal_float_mask",
        "f64",
        "bf16",
    ],
)
def test_sdpa_fused_cpu_logsumexp_matches_eager(
    is_causal: bool, mask: str, dtype: torch.dtype, device: torch.device
):
    """`_scaled_dot_product_flash_attention_for_cpu` returns (output,
    logsumexp); the logsumexp is the real per-row value over the scaled,
    masked scores, at torch's computation dtype (F32 for bf16)."""
    if device.type != "cpu":
        pytest.skip("_scaled_dot_product_flash_attention_for_cpu is the CPU kernel")
    from test_models import SdpaFusedCpuLogsumexpModel

    g = torch.Generator().manual_seed(0)
    q = torch.randn(2, 4, 5, 8, generator=g).to(dtype)
    k = torch.randn(2, 4, 6, 8, generator=g).to(dtype)
    v = torch.randn(2, 4, 6, 8, generator=g).to(dtype)
    if mask == "bool":
        # Every query row keeps a key; test_sdpa_fused_cpu_masked_rows_match_eager
        # covers the rows that keep none.
        keep = torch.rand(5, 6, generator=g) > 0.4
        keep[:, 0] = True
        mask_input = keep
    else:
        mask_input = (torch.randn(5, 6, generator=g) * 2.0).to(dtype)
        mask_input[1, 2] = float("-inf")
    model = SdpaFusedCpuLogsumexpModel(is_causal=is_causal, mask=mask)
    expected_out, expected_lse = model(q, k, v, mask_input)
    actual_out, actual_lse = torch.compile(model, backend=luminal_backend)(
        q, k, v, mask_input
    )
    assert actual_lse.dtype == expected_lse.dtype
    assert actual_lse.shape == expected_lse.shape == (2, 4, 5)
    assert actual_out.dtype == expected_out.dtype
    if dtype == torch.bfloat16:
        # torch's bf16 CPU kernel uses a fast vectorised exp (~5e-5 off the
        # exact logsumexp); bound luminal by the fp64 reference instead, as
        # _assert_sdpa_parity does for the output.
        ref_lse = model(q.double(), k.double(), v.double(), mask_input)[1]
        err_eager = (expected_lse.double() - ref_lse).abs().max().item()
        err_luminal = (actual_lse.double() - ref_lse).abs().max().item()
        assert err_luminal <= 3.0 * err_eager + 1e-6, (
            f"logsumexp error {err_luminal:.2e} vs fp64 exceeds 3x torch's {err_eager:.2e}"
        )
        out_atol = 1e-2
    else:
        assert torch.allclose(actual_lse, expected_lse, atol=1e-5), (
            f"logsumexp max_diff={(actual_lse - expected_lse).abs().max().item():.2e}"
        )
        out_atol = 1e-5
    assert torch.allclose(actual_out.double(), expected_out.double(), atol=out_atol), (
        f"output max_diff={(actual_out.double() - expected_out.double()).abs().max().item():.2e}"
    )


# ---- mixed-dtype operand unification ---------------------------------------


@pytest.mark.parametrize("op", ["sum", "mean", "softmax", "cumsum", "amax"])
def test_reduction_fp16_opmath_parity(op: str, device: torch.device):
    """Reduction-class ops at fp16 outlier scale must match eager (which
    accumulates in fp32 opmath). Guards against input-dtype statistic
    chains — the layer_norm/sdpa overflow class."""
    from test_models import ReductionParityModel

    torch.manual_seed(0)
    model = ReductionParityModel(op).to(device)
    compiled: Callable = torch.compile(model, backend=luminal_backend)
    if op in ("sum", "mean", "cumsum"):
        x = (torch.rand(2, 8, 2048) * 30 + 1).half().to(device)  # big positive sums
    else:
        x = (torch.randn(2, 8, 2048) * 40).half().to(device)  # ~300-magnitude tails
    expected = model(x)
    actual = compiled(x)
    assert torch.isfinite(actual).all(), f"{op}: non-finite output"
    rel = (
        (actual.double() - expected.double()).abs().max()
        / expected.double().abs().max().clamp(min=1e-9)
    ).item()
    assert rel < 0.01, f"{op}: rel_err={rel:.4f} vs eager"


def test_layer_norm_fp16_outliers(device: torch.device):
    """LN statistics must be computed in fp32 for low-precision inputs —
    fp16 stats overflow on outlier activations (x^2 > fp16 max)."""
    from test_models import LayerNormOutlierModel

    torch.manual_seed(0)
    model = LayerNormOutlierModel().to(device).half()
    compiled: Callable = torch.compile(model, backend=luminal_backend)
    x = (torch.randn(1, 8, 64) * 40.0).half().to(device)
    x[..., 0] = 350.0  # outlier channel: 350^2 overflows fp16
    expected: torch.Tensor = model(x)
    actual: torch.Tensor = compiled(x)
    assert torch.isfinite(actual).all(), "LN produced non-finite output"
    assert torch.allclose(actual.float(), expected.float(), atol=2e-2), (
        f"max_diff={torch.max(torch.abs(actual.float() - expected.float())).item():.4f}"
    )


def test_expand_rank_extending(device: torch.device):
    """1-D -> 3-D expand with -1 must resolve source dims right-aligned
    (torch prepends new dims); left-aligned indexing walks off the end."""
    from test_models import ExpandRankExtendModel

    model: torch.nn.Module = ExpandRankExtendModel().to(device)
    compiled: Callable = torch.compile(model, backend=luminal_backend)
    x = torch.randn(2, 3, 16, device=device)
    expected: torch.Tensor = model(x)
    actual: torch.Tensor = compiled(x)
    assert torch.allclose(actual, expected, atol=1e-5), (
        f"max_diff={torch.max(torch.abs(actual - expected)).item():.2e}"
    )


def test_minimum_mixed_int_widths(device: torch.device):
    """`torch.minimum(int64, int32)`: operands must be dtype-unified before
    the core compare (panics with "Dtypes must match" otherwise). The
    T5-family relative-position bucketing hits exactly this."""
    from test_models import MixedIntMinimumModel

    model: torch.nn.Module = MixedIntMinimumModel().to(device)
    compiled: Callable = torch.compile(model, backend=luminal_backend)
    x = torch.tensor([[1, 3, 7, 9]], dtype=torch.int64, device=device)
    expected: torch.Tensor = model(x)
    actual: torch.Tensor = compiled(x)
    assert torch.equal(actual, expected)


def test_compare_promotes_to_int64(device: torch.device):
    """Mixed int widths must promote UP to int64 (torch semantics) — an
    int64 operand beyond i32 range flips the comparison if truncated."""
    from test_models import WideIntCompareModel

    model: torch.nn.Module = WideIntCompareModel().to(device)
    compiled: Callable = torch.compile(model, backend=luminal_backend)
    x = torch.tensor(
        [[3_000_000_000, 2, 6_000_000_000]], dtype=torch.int64, device=device
    )
    expected: torch.Tensor = model(x)  # [1, 0, 1]
    actual: torch.Tensor = compiled(x)
    assert torch.equal(actual, expected), f"{actual=} {expected=}"


def test_mlp_block(device: torch.device):
    """Test two-layer MLP: Linear(8,16) -> ReLU -> Linear(16,4) on input (2,8)."""
    model: torch.nn.Module = MLPBlockModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((2, 8), device=device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    print(original)
    print(output)
    assert torch.allclose(output, original, atol=1e-5)


# ========== PT2 GatherElements Node Tests ==========


def test_gather_elements(device: torch.device):
    """Tests GatherElements op (torch.gather → PT2 GatherElements)."""
    model: torch.nn.Module = GatherElementsTestModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((2, 3), device=device)
    assert torch.allclose(model_compiled(x), model(x))


def test_gather_elements_large(device: torch.device):
    """Tests GatherElements on 4x8 data with 4x3 indices (different axis sizes)."""
    model: torch.nn.Module = GatherElementsLargeTestModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((4, 8), device=device)
    assert torch.allclose(model_compiled(x), model(x))


# ========== PT2 Expand Node Tests ==========


def test_expand(device: torch.device):
    """Tests Expand op (tensor.expand → PT2 Expand)."""
    model: torch.nn.Module = ExpandTestModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((1, 4), device=device)
    assert torch.allclose(model_compiled(x), model(x))


# ========== PT2 IsNaN Node Tests ==========


def test_isnan(device: torch.device):
    """Tests IsNaN op — all zeros for normal float inputs."""
    model: torch.nn.Module = IsNaNTestModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((3, 3), device=device)
    assert torch.allclose(model_compiled(x), model(x))


# ========== PT2 LayerNormalization Node Tests ==========


def test_layernorm(device: torch.device):
    """Tests LayerNormalization op (nn.LayerNorm → PT2 LayerNormalization)."""
    model: torch.nn.Module = LayerNormTestModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((2, 4), device=device)
    assert torch.allclose(model_compiled(x), model(x), atol=1e-5)


# ========== GELU Node Tests ==========


def test_gelu_exact_2d(device: torch.device):
    """nn.GELU (default exact erf) — tight parity vs eager (proves erf path)."""
    model = GeluTestModel().to(device).eval()
    compiled: Callable = torch.compile(model, backend=luminal_backend)
    x = torch.randn(8, 16, device=device)
    with torch.no_grad():
        ref, out = model(x), compiled(x)
    assert torch.allclose(out, ref, atol=1e-5), (
        f"max_diff={torch.max(torch.abs(out - ref)).item():.3e}"
    )


def test_gelu_exact_3d(device: torch.device):
    """nn.GELU (default exact erf) on 3D input."""
    model = GeluTestModel().to(device).eval()
    compiled: Callable = torch.compile(model, backend=luminal_backend)
    x = torch.randn(2, 8, 16, device=device)
    with torch.no_grad():
        ref, out = model(x), compiled(x)
    assert torch.allclose(out, ref, atol=1e-5), (
        f"max_diff={torch.max(torch.abs(out - ref)).item():.3e}"
    )


def test_gelu_tanh(device: torch.device):
    """nn.GELU(approximate='tanh') — must match eager's tanh approximation."""
    model = GeluTanhModel().to(device).eval()
    compiled: Callable = torch.compile(model, backend=luminal_backend)
    x = torch.randn(8, 16, device=device)
    with torch.no_grad():
        ref, out = model(x), compiled(x)
    assert torch.allclose(out, ref, atol=1e-5), (
        f"max_diff={torch.max(torch.abs(out - ref)).item():.3e}"
    )


def test_gelu_linear_batched(device: torch.device):
    """Linear -> GELU on (B, S, H): batched-matmul MLP path, now exact GELU."""
    model = LinearGeluBatchedModel().to(device).eval()
    compiled: Callable = torch.compile(model, backend=luminal_backend)
    x = torch.randn(2, 4, 16, device=device)
    with torch.no_grad():
        ref, out = model(x), compiled(x)
    # matmul fp noise dominates; GELU exactness proven by test_gelu_exact_*.
    assert torch.allclose(out, ref, atol=1e-3), (
        f"max_diff={torch.max(torch.abs(out - ref)).item():.3e}"
    )


# ========== GroupNorm (aten.native_group_norm) Node Tests ==========


def _check_groupnorm(model: torch.nn.Module, x: torch.Tensor, atol: float = 1e-4):
    model = model.eval()
    compiled: Callable = torch.compile(model, backend=luminal_backend)
    with torch.no_grad():
        ref = model(x)
        out = compiled(x)
    max_diff = torch.max(torch.abs(out - ref)).item()
    assert torch.allclose(out, ref, atol=atol), f"max_diff={max_diff:.3e}"


def test_groupnorm(device: torch.device):
    """Baseline GroupNorm (2 groups / 4 channels) on 4D (N, C, H, W)."""
    _check_groupnorm(
        GroupNormTestModel().to(device), torch.randn(2, 4, 8, 8, device=device)
    )


def test_groupnorm_one_group(device: torch.device):
    """GroupNorm with a single group (normalizes over all channels + spatial)."""
    _check_groupnorm(
        GroupNormGroups1Model().to(device), torch.randn(2, 8, 6, 6, device=device)
    )


def test_groupnorm_groups_eq_channels(device: torch.device):
    """GroupNorm with one group per channel (InstanceNorm-like)."""
    _check_groupnorm(
        GroupNormGroupsEqChannelsModel().to(device),
        torch.randn(2, 8, 5, 5, device=device),
    )


def test_groupnorm_no_affine(device: torch.device):
    """GroupNorm affine=False — weight/bias are None at the aten boundary."""
    _check_groupnorm(
        GroupNormNoAffineModel().to(device), torch.randn(3, 4, 7, 7, device=device)
    )


def test_groupnorm_3d(device: torch.device):
    """GroupNorm on 3D input (N, C, L) — single spatial dim."""
    _check_groupnorm(
        GroupNorm3DModel().to(device), torch.randn(2, 6, 16, device=device)
    )


def test_groupnorm_conv_silu_block(device: torch.device):
    """Conv2d -> GroupNorm -> SiLU (SD ResNet block); guards e-graph composition."""
    _check_groupnorm(
        ConvGroupNormSiLUModel().to(device),
        torch.randn(2, 4, 16, 16, device=device),
        atol=1e-3,
    )


def test_groupnorm_dynamic_shapes(device: torch.device):
    """One compiled graph reused across dynamic batch and spatial sizes."""
    model = GroupNormTestModel().to(device).eval()
    torch._dynamo.reset()
    compiled: Callable = torch.compile(model, backend=luminal_backend)
    first = torch.randn(2, 4, 8, 8, device=device)
    torch._dynamo.mark_dynamic(first, 0, min=1, max=3)  # dynamic batch
    torch._dynamo.mark_dynamic(first, 2, min=8, max=16)  # dynamic height
    for n, h in [(2, 8), (1, 8), (3, 12), (2, 16)]:
        x = first if (n, h) == (2, 8) else torch.randn(n, 4, h, 8, device=device)
        with torch.no_grad():
            ref = model(x)
            out = compiled(x)
        assert torch.allclose(out, ref, atol=1e-4), (
            f"n={n} h={h}: max_diff={torch.max(torch.abs(out - ref)).item():.3e}"
        )


# ========== PT2 Gemm Node Tests ==========


def test_gemm(device: torch.device):
    """Tests Gemm op (nn.Linear → PT2 Gemm)."""
    model: torch.nn.Module = GemmTestModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand((3, 4), device=device)
    assert torch.allclose(model_compiled(x), model(x), atol=1e-5)


# ========== PT2 Erf Node Tests ==========


def test_erf(device: torch.device):
    """Tests erf approximation accuracy (atol=1e-4, A&S 7.1.26 max error < 1.5e-7)."""
    model: torch.nn.Module = ErfTestModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.linspace(-2.0, 2.0, 16, device=device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original, atol=1e-4)


# ========== PT2 Slice Node Tests ==========


def test_slice_1d(device: torch.device):
    """Tests 1D slice x[1:3]."""
    model: torch.nn.Module = SliceTestModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand(5, device=device)
    assert torch.allclose(model_compiled(x), model(x))


def test_slice_2d(device: torch.device):
    """Tests 2D multi-axis slice x[1:3, 0:2]."""
    model: torch.nn.Module = SliceMultiAxisTestModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand(4, 4, device=device)
    assert torch.allclose(model_compiled(x), model(x))


# ========== PT2 Split Node Tests ==========


def test_split(device: torch.device):
    """Tests Split with equal-size chunks along axis 1."""
    model: torch.nn.Module = SplitTestModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand(3, 4, device=device)
    assert torch.allclose(model_compiled(x), model(x))


# ========== Argsort / MoE Routing Tests ==========


@pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64])
def test_argsort_stable_duplicates(device: torch.device, idx_dtype: torch.dtype):
    """Duplicate values should follow stable lower-index-first tie-breaking.

    Parametrized over int32/int64 to verify luminal preserves whichever
    integer dtype the eager model declares (LUM-486).
    """
    model: torch.nn.Module = ArgsortStableDuplicatesModel(idx_dtype=idx_dtype).to(
        device
    )
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x = torch.tensor(
        [[2.0, 1.0, 1.0, 3.0]],
        dtype=torch.float32,
        device=device,
    )
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert original.dtype == idx_dtype, "test setup: model should cast to idx_dtype"
    assert output.dtype == original.dtype, (
        f"luminal returned {output.dtype}, eager produced {original.dtype}"
    )
    assert torch.equal(output, original)


@pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64])
def test_tiny_moe_routing(device: torch.device, idx_dtype: torch.dtype):
    """Focused proof for built MoE routing support.

    Parametrized over int32/int64 for the integer-valued outputs to verify
    luminal preserves the dtype declared by the eager model (LUM-486).
    """
    model: torch.nn.Module = TinyMoERoutingModel(idx_dtype=idx_dtype).to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    scores = torch.tensor(
        [[0.1, 0.9, 0.4, 0.7], [0.6, -0.8, 0.95, 0.2]],
        dtype=torch.float32,
        device=device,
    )

    expected = model(scores)
    output = model_compiled(scores)

    for actual, eager in zip(output, expected):
        assert actual.dtype == eager.dtype, (
            f"luminal returned {actual.dtype}, eager produced {eager.dtype}"
        )
        if actual.dtype.is_floating_point:
            assert torch.allclose(actual, eager)
        else:
            assert torch.equal(actual, eager)


# ========== PT2 TopK Node Tests ==========


def test_topk_values(device: torch.device):
    """Tests TopK values output for 2D tensor along axis=1."""
    model: torch.nn.Module = TopKValuesTestModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand(4, 8, device=device)
    assert torch.allclose(model_compiled(x), model(x))


def test_topk_values_width_128_with_indices(device: torch.device):
    """Regression for router-sized TopK values when both tuple outputs are used."""

    class TopKValuesAndIndices(torch.nn.Module):
        def forward(self, x: torch.Tensor):
            values, indices = torch.topk(torch.softmax(x, dim=-1), 8, dim=1)
            return values, indices

    model = TopKValuesAndIndices().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.randn(4, 128, device=device)
    actual_values, actual_indices = model_compiled(x)
    expected_values, expected_indices = model(x)
    assert torch.allclose(actual_values, expected_values, atol=1e-5)
    assert torch.equal(actual_indices.to(expected_indices.dtype), expected_indices)


def test_topk_indices(device: torch.device):
    """Tests TopK indices output for 2D tensor along axis=1."""
    model: torch.nn.Module = TopKIndicesTestModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.rand(4, 8, device=device)
    assert torch.allclose(model_compiled(x), model(x))


# ========== PT2 OneHot Node Tests ==========


def test_onehot(device: torch.device):
    """Tests OneHot encoding with depth=5."""
    model: torch.nn.Module = OneHotTestModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.tensor([0, 2, 4, 1, 3], device=device)
    assert torch.allclose(model_compiled(x), model(x))


# ========== ScatterElements Tests ==========


def test_scatter_elements(device: torch.device):
    """Tests scatter along axis=1 using torch.scatter."""
    model: torch.nn.Module = ScatterElementsTestModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], device=device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


def test_scatter_elements_axis0(device: torch.device):
    """Tests scatter along axis=0 using torch.scatter."""
    model: torch.nn.Module = ScatterElementsAxis0TestModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], device=device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


# ========== ScatterND Tests ==========


def test_scatter_nd(device: torch.device):
    """Tests ScatterND via index_put: x[indices] = updates."""
    model: torch.nn.Module = ScatterNDTestModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.tensor(
        [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]], device=device
    )
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original)


def test_input_backed_index_put_mutates_caller_tensor(device: torch.device):
    """In-place mutation of a graph input is applied back to the caller's
    tensor, and the program's outputs come back in their own positions.

    `cache[:, positions] = values; return cache, None` is the sharpest case:
    the functionalized graph writes the mutated value back into the input
    and also returns it, so the returned leaf and the write-back are one
    value; and the `None` leaf has no storage at all, so it must not shift
    the position of the leaf before it.
    """

    class InputBackedIndexPut(torch.nn.Module):
        def forward(self, cache, positions, values):
            cache[:, positions] = values
            return cache, None

    compiled = torch.compile(
        InputBackedIndexPut(), backend=luminal_backend, fullgraph=True
    )
    cache = torch.zeros(2, 4, device=device)
    returned, nothing = compiled(
        cache,
        torch.tensor([1], dtype=torch.int64, device=device),
        torch.ones(2, 1, device=device),
    )

    expected = torch.zeros(2, 4, device=device)
    expected[:, 1] = 1.0
    # The caller's tensor was mutated in place, eager-style.
    assert torch.equal(cache, expected)
    # The returned cache is the caller's own tensor, and the `None` leaf
    # stays in its position.
    assert returned is cache
    assert nothing is None


# ========== Bool-mask index_put correctness tests ==========
#
# `x[bool_mask] = scalar` is semantically `where(mask, scalar, x)`, NOT a
# scatter into Int(mask) positions. Pre-fix, the translator cast the Bool
# mask to Int and routed through scatter_nd, reinterpreting True/False as
# row indices 1/0 and silently corrupting `x`. Each variant below exercises
# a different mask configuration; together they would catch any regression
# in the bool-mask blend path.


def _check_bool_mask(
    device: torch.device, model_cls, x: torch.Tensor, mask: torch.Tensor
):
    """Shared body: compile, run eager + compiled, assert exact equality."""
    from test_models import (
        BoolMaskAssign3DModel,
        BoolMaskAssignFloatModel,
        BoolMaskAssignIntModel,
    )

    _ = (BoolMaskAssign3DModel, BoolMaskAssignFloatModel, BoolMaskAssignIntModel)
    model: torch.nn.Module = model_cls().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    original: torch.Tensor = model(x, mask)
    output: torch.Tensor = model_compiled(x, mask)
    # Bit-equal (not allclose) — the lowering should produce identical
    # results to eager for bool-mask blends.
    assert torch.equal(output, original), (
        f"bool-mask index_put mismatch:\n"
        f"  mask = {mask.flatten().tolist()}\n"
        f"  eager = {original.flatten().tolist()}\n"
        f"  out   = {output.flatten().tolist()}"
    )


def test_bool_mask_index_put_all_false(device: torch.device):
    """All-False mask must be a no-op. Pre-fix this *silently* corrupted row 0
    — the regression that drove the Gemma-4 ~30-magnitude logits drift."""
    from test_models import BoolMaskAssignIntModel

    x = torch.arange(16, device=device, dtype=torch.long).reshape(4, 4)
    mask = torch.zeros(4, 4, dtype=torch.bool, device=device)
    _check_bool_mask(device, BoolMaskAssignIntModel, x, mask)


def test_bool_mask_index_put_one_true(device: torch.device):
    """Single True position — only that position should change."""
    from test_models import BoolMaskAssignIntModel

    x = torch.arange(16, device=device, dtype=torch.long).reshape(4, 4)
    mask = torch.zeros(4, 4, dtype=torch.bool, device=device)
    mask[1, 2] = True
    _check_bool_mask(device, BoolMaskAssignIntModel, x, mask)


def test_bool_mask_index_put_many_true(device: torch.device):
    """Multiple scattered True positions — each should be replaced independently."""
    from test_models import BoolMaskAssignIntModel

    x = torch.arange(16, device=device, dtype=torch.long).reshape(4, 4)
    mask = torch.tensor(
        [
            [True, False, False, True],
            [False, False, True, False],
            [True, False, False, False],
            [False, True, False, True],
        ],
        dtype=torch.bool,
        device=device,
    )
    _check_bool_mask(device, BoolMaskAssignIntModel, x, mask)


def test_bool_mask_index_put_all_true(device: torch.device):
    """All-True mask — every element should become the scalar value."""
    from test_models import BoolMaskAssignIntModel

    x = torch.arange(16, device=device, dtype=torch.long).reshape(4, 4)
    mask = torch.ones(4, 4, dtype=torch.bool, device=device)
    _check_bool_mask(device, BoolMaskAssignIntModel, x, mask)


def test_bool_mask_index_put_float(device: torch.device):
    """Float data + float scalar value. Verifies the where-blend works for
    non-integer dtypes — the blend formula `a*(1-mask) + value*mask` casts
    mask to data's dtype, so dtype-specific paths must compose correctly."""
    from test_models import BoolMaskAssignFloatModel

    x = torch.arange(20, device=device, dtype=torch.float32).reshape(4, 5)
    mask = torch.tensor(
        [
            [True, False, False, True, False],
            [False, True, False, False, True],
            [True, True, False, False, False],
            [False, False, False, True, True],
        ],
        dtype=torch.bool,
        device=device,
    )
    model = BoolMaskAssignFloatModel().to(device)
    compiled = torch.compile(model, backend=luminal_backend)
    original = model(x, mask)
    output = compiled(x, mask)
    assert torch.allclose(output, original)


def test_bool_mask_index_put_3d(device: torch.device):
    """3-D `x` with a 3-D bool mask of matching shape. Catches regressions
    where the bool-mask detection only works at one specific rank — the
    `idx_tensor.shape.dims == a.shape.dims` check has to handle arbitrary
    ranks, not just 2-D."""
    from test_models import BoolMaskAssign3DModel

    x = torch.arange(24, device=device, dtype=torch.float32).reshape(2, 3, 4)
    mask = torch.zeros(2, 3, 4, dtype=torch.bool, device=device)
    mask[0, 1, 2] = True
    mask[1, 0, 0] = True
    mask[1, 2, 3] = True
    model = BoolMaskAssign3DModel().to(device)
    compiled = torch.compile(model, backend=luminal_backend)
    original = model(x, mask)
    output = compiled(x, mask)
    assert torch.allclose(output, original)


def test_int_index_put_scalar_src(device: torch.device):
    """`x[indices] = scalar` with int indices: the scatter path receives a
    scalar src against a 1D index tensor. Pre-fix `GraphTensor::scatter`
    panicked at `flatten_strides` (rank mismatch: index_shape=[2],
    src_strides=[]). With the zero-stride padding the scalar broadcasts
    across all indexed positions correctly."""
    from test_models import IntIndexAssignScalarModel

    x = torch.arange(20, device=device, dtype=torch.float32).reshape(5, 4)
    indices = torch.tensor([0, 3], device=device, dtype=torch.long)
    model = IntIndexAssignScalarModel().to(device)
    compiled = torch.compile(model, backend=luminal_backend)
    original = model(x, indices)
    output = compiled(x, indices)
    assert torch.allclose(output, original)


def test_grouped_mm_fallback(device: torch.device):
    """Tests transformers::grouped_mm_fallback — the per-expert batched matmul
    used by HF MoE forward passes (DeepSeek-V2/V3, Qwen2/3-MoE, Mixtral, ...).

    Importing transformers.integrations.moe registers the custom_op via
    `torch.library.custom_op("transformers::grouped_mm_fallback", ...)`. After
    import, `torch.ops.transformers.grouped_mm_fallback` is callable directly.
    """
    # Side-effect import: registers the custom_op via torch.library.custom_op.
    # The name itself isn't referenced — ruff's F401 must be suppressed.
    import transformers.integrations.moe  # noqa: F401
    from test_models import GroupedMMFallbackTestModel

    model: torch.nn.Module = GroupedMMFallbackTestModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    # 2 experts, 4 tokens, K=8, N=16. Tokens [0,1] go to expert 0, [2,3] to expert 1.
    g, s, k, n = 2, 4, 8, 16
    input = torch.randn(s, k, device=device)
    weight = torch.randn(g, k, n, device=device)
    offs = torch.tensor([2, 4], device=device, dtype=torch.int32)
    original: torch.Tensor = model(input, weight, offs)
    output: torch.Tensor = model_compiled(input, weight, offs)
    assert torch.allclose(output, original, atol=1e-4)


def test_grouped_mm_fallback_routing_invariance(device: torch.device):
    """The MoE forest, not just the trees: one compile must correctly handle
    *any* routing pattern at the same shape.

    `translate_grouped_mm` is correct only if `offs` flows through as a runtime
    tensor — the gate's top-k decision varies per token batch, and the same
    compiled graph has to dispatch tokens to the right experts for whatever
    `offs` arrives at execution. If our lowering accidentally specialized on a
    particular `offs` value (baking in expert assignments), `compiled(input_b,
    weight, offs_b)` would either silently produce wrong-expert output or
    trigger a recompile.

    This test asserts three things at once:
      (a) Different `offs` (= different routing) doesn't trigger a recompile.
      (b) `offs` appears as an FX graph node, not a baked constant.
      (c) The same compiled graph produces correct output for both routings,
          and outputs *differ* between routings (else the test is moot).
    """
    import transformers.integrations.moe  # noqa: F401
    from test_models import GroupedMMFallbackTestModel

    g, s, k, n = 2, 4, 8, 16

    # Wrap luminal_backend to capture the FX graph(s) dynamo hands us.
    captured = []

    def capturing_backend(gm, example_inputs):
        captured.append(gm)
        return luminal_backend(gm, example_inputs)

    model = GroupedMMFallbackTestModel().to(device)
    compiled = torch.compile(model, backend=capturing_backend)

    # Same shapes, different data → different routing patterns.
    weight = torch.randn(g, k, n, device=device)
    input_a = torch.randn(s, k, device=device)
    input_b = torch.randn(s, k, device=device)
    # offs[i] = cumulative tokens through expert i. Different routings:
    #   offs_a: 1 token to expert 0, 3 to expert 1
    #   offs_b: 3 tokens to expert 0, 1 to expert 1
    offs_a = torch.tensor([1, 4], device=device, dtype=torch.int32)
    offs_b = torch.tensor([3, 4], device=device, dtype=torch.int32)

    with torch.no_grad():
        ref_a = model(input_a, weight, offs_a)
        out_a = compiled(input_a, weight, offs_a)
        n_compiles_after_first = len(captured)

        ref_b = model(input_b, weight, offs_b)
        out_b = compiled(input_b, weight, offs_b)

    # (a) No recompile between distinct routings.
    assert len(captured) == n_compiles_after_first, (
        f"Different routings triggered a recompile: "
        f"{n_compiles_after_first} → {len(captured)}"
    )

    # (b) offs is an FX graph node, not a baked constant.
    grouped_nodes = [
        node for node in captured[0].graph.nodes if "grouped_mm" in str(node.target)
    ]
    assert len(grouped_nodes) == 1, (
        f"Expected exactly one grouped_mm node, got {len(grouped_nodes)}"
    )
    grouped_node = grouped_nodes[0]
    # transformers::grouped_mm_fallback emits offs as a kwarg; aten._grouped_mm
    # may emit it as a positional. Accept either.
    offs_arg = grouped_node.kwargs.get("offs")
    if offs_arg is None and len(grouped_node.args) > 2:
        offs_arg = grouped_node.args[2]
    assert hasattr(offs_arg, "op"), (
        f"offs argument should be an FX graph node, got {offs_arg!r} "
        f"({type(offs_arg).__name__}) — looks baked as constant"
    )

    # (c) Both routings produce correct output, and outputs differ.
    assert torch.allclose(out_a, ref_a, atol=1e-4), (
        f"routing A: max_diff={torch.max(torch.abs(out_a - ref_a)).item():.2e}"
    )
    assert torch.allclose(out_b, ref_b, atol=1e-4), (
        f"routing B: max_diff={torch.max(torch.abs(out_b - ref_b)).item():.2e}"
    )
    assert not torch.allclose(out_a, out_b, atol=1e-3), (
        "Outputs of routing A and B should differ — otherwise routing isn't "
        "actually being exercised."
    )


# ========== Dtype Round-Trip Tests ==========


def test_dtype_float16(device: torch.device):
    """Verify float16 input produces float16 output with correct values."""
    model: torch.nn.Module = SelfAddModel()
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.tensor(
        [1.0, 2.0, 3.0, 4.0], dtype=torch.float16, device=device
    )
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert output.dtype == torch.float16, f"Expected float16 output, got {output.dtype}"
    assert torch.allclose(output.float(), original.float())


def test_dtype_float32(device: torch.device):
    """Verify float32 input produces float32 output (baseline)."""
    model: torch.nn.Module = SelfAddModel()
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.tensor(
        [1.0, 2.0, 3.0, 4.0], dtype=torch.float32, device=device
    )
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert output.dtype == torch.float32, f"Expected float32 output, got {output.dtype}"
    assert torch.allclose(output, original)


# ========== Convolution Tests ==========


def test_conv1d_no_pad(device: torch.device):
    """Conv1d without padding: output length = input - (kernel-1)."""
    model: torch.nn.Module = Conv1dNoPadModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.randn(2, 8, 32, device=device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original, atol=1e-4)


def test_conv1d_same_pad(device: torch.device):
    """Conv1d with padding=1: output length == input length."""
    model: torch.nn.Module = Conv1dSamePadModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.randn(2, 8, 32, device=device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original, atol=1e-4)


def test_conv1d_bias(device: torch.device):
    """Conv1d with bias term."""
    model: torch.nn.Module = Conv1dBiasModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.randn(2, 8, 32, device=device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original, atol=1e-4)


def test_conv1d_floor_div_positional(device: torch.device):
    """Conv1d stride output uses floor division before positional add."""
    model: torch.nn.Module = Conv1dFloorDivPositionalModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.randn(1, 8, 30, device=device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert output.shape == original.shape == (15, 16)
    assert torch.allclose(output, original, atol=1e-3, rtol=1e-3)


def test_conv2d_no_pad(device: torch.device):
    """Conv2d without padding: output spatial = input - (kernel-1)."""
    model: torch.nn.Module = Conv2dNoPadModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.randn(1, 3, 8, 8, device=device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original, atol=1e-4)


def test_conv2d_same_pad(device: torch.device):
    """Conv2d with padding=1: output spatial == input spatial."""
    model: torch.nn.Module = Conv2dSamePadModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.randn(1, 3, 8, 8, device=device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original, atol=1e-4)


def test_conv2d_bias(device: torch.device):
    """Conv2d with bias term."""
    model: torch.nn.Module = Conv2dBiasModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.randn(1, 3, 8, 8, device=device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original, atol=1e-4)


def test_conv2d_stride(device: torch.device):
    """Conv2d with stride=2: output spatial dims halved."""
    model: torch.nn.Module = Conv2dStrideModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.randn(1, 3, 8, 8, device=device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original, atol=1e-4)


def test_conv2d_dilation(device: torch.device):
    """Conv2d with dilation=2 preserves the expected spatial shape and values."""
    model: torch.nn.Module = Conv2dDilationModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.randn(2, 8, 17, 19, device=device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original, atol=1e-4)


def test_conv3d_same_pad(device: torch.device):
    """Conv3d exercises the spatial=3 unfold/permute/split path."""
    model: torch.nn.Module = Conv3dSamePadModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.randn(2, 4, 6, 7, 8, device=device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original, atol=1e-3)


def test_depthwise_conv1d(device: torch.device):
    """Depthwise Conv1d with groups=in_channels, as used in Mamba."""
    model: torch.nn.Module = DepthwiseConv1dModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.randn(2, 16, 32, device=device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original, atol=1e-4)


def test_depthwise_conv2d(device: torch.device):
    """Depthwise Conv2d with groups=in_channels."""
    model: torch.nn.Module = DepthwiseConv2dModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.randn(1, 8, 8, 8, device=device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original, atol=1e-4)


def test_depthwise_multiplier_conv2d(device: torch.device):
    """Depthwise Conv2d with multiplier > 1 should preserve both output channels per input channel."""
    model: torch.nn.Module = DepthwiseMultiplierConv2dModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.randn(2, 8, 9, 9, device=device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original, atol=1e-4)


def test_grouped_conv2d(device: torch.device):
    """Conv2d with groups=4 (grouped, not depthwise)."""
    model: torch.nn.Module = GroupedConv2dModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.randn(1, 16, 8, 8, device=device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original, atol=1e-4)


def test_grouped_conv2d_groups3_batch4(device: torch.device):
    """Grouped Conv2d with groups=3 and batch>1 exercises the pre-pad + slice path."""
    model: torch.nn.Module = GroupedConv2dGroups3Model().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.randn(4, 12, 11, 9, device=device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original, atol=1e-3)


# (input shape, weight shape, options), the weight as (C_in, C_out / groups, *kernel).
_CONV_TRANSPOSE_CASES = {
    "1d": ((2, 3, 6), (3, 2, 4), {}),
    "1d_stride_output_padding": (
        (2, 3, 6),
        (3, 2, 4),
        {"stride": 3, "padding": 2, "output_padding": 1},
    ),
    "1d_cropped": ((1, 3, 6), (3, 2, 3), {"stride": 2, "padding": 4}),
    "2d_stride": ((1, 3, 8, 8), (3, 4, 2, 2), {"stride": 2}),
    "2d_kernel_smaller_than_stride": ((1, 3, 4, 5), (3, 2, 2, 1), {"stride": 3}),
    "2d_output_padding_below_dilation": (
        (1, 3, 4, 5),
        (3, 2, 3, 2),
        {"dilation": 3, "output_padding": 2},
    ),
    "2d_cropped": ((1, 3, 6, 7), (3, 2, 2, 3), {"stride": 2, "padding": (3, 4)}),
    "2d_depthwise": ((2, 4, 5, 4), (4, 1, 4, 3), {"stride": 2, "groups": 4}),
    "2d_all_options": (
        (2, 6, 5, 6),
        (6, 2, 3, 2),
        {
            "stride": (3, 2),
            "padding": (1, 2),
            "output_padding": (2, 1),
            "dilation": (1, 2),
            "groups": 3,
        },
    ),
    "2d_unbatched": ((3, 5, 4), (3, 2, 3, 2), {"stride": 2, "padding": 1}),
    "2d_empty_batch": ((0, 3, 5, 4), (3, 2, 3, 2), {"stride": 2, "padding": 1}),
    "2d_empty_batch_and_height": (
        (0, 3, 0, 4),
        (3, 2, 3, 2),
        {"stride": 2, "output_padding": 1},
    ),
    "3d": ((1, 2, 3, 4, 2), (2, 3, 2, 3, 1), {"stride": 2}),
    "3d_all_options": (
        (2, 4, 3, 4, 2),
        (4, 3, 3, 2, 2),
        {
            "stride": (2, 1, 3),
            "padding": (1, 0, 2),
            "output_padding": (1, 0, 2),
            "dilation": (2, 1, 1),
            "groups": 2,
        },
    ),
}


def _conv_transpose(weight: torch.Tensor) -> Callable:
    functional = torch.nn.functional
    return (
        functional.conv_transpose1d,
        functional.conv_transpose2d,
        functional.conv_transpose3d,
    )[weight.dim() - 3]


@pytest.mark.parametrize("bias", (False, True), ids=("no_bias", "bias"))
@pytest.mark.parametrize("case", sorted(_CONV_TRANSPOSE_CASES))
def test_conv_transpose(device: torch.device, case: str, bias: bool):
    """Kernels and channel counts are asymmetric, so a missed kernel flip or
    channel swap changes the result."""
    x_shape, w_shape, options = _CONV_TRANSPOSE_CASES[case]
    x = torch.randn(x_shape, device=device)
    weight = torch.randn(w_shape, device=device)
    channels = w_shape[1] * options.get("groups", 1)
    args = (x, weight, torch.randn(channels, device=device) if bias else None)

    def forward(x, weight, bias):
        return _conv_transpose(weight)(x, weight, bias, **options)

    original = forward(*args)
    output = torch.compile(forward, backend=luminal_backend, fullgraph=True)(*args)
    assert output.shape == original.shape
    assert torch.allclose(output, original, atol=1e-4)


@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16))
def test_conv_transpose_half_precision(device: torch.device, dtype: torch.dtype):
    """Half inputs compute in float32 and round once, like ordinary conv."""
    args = tuple(
        torch.randn(shape, device=device, dtype=dtype)
        for shape in ((2, 4, 5, 6), (4, 3, 4, 3), (6,))
    )

    def forward(x, weight, bias):
        return torch.nn.functional.conv_transpose2d(
            x, weight, bias, stride=2, padding=1, groups=2
        )

    expected = forward(*(arg.float() for arg in args)).to(dtype)
    output = torch.compile(forward, backend=luminal_backend, fullgraph=True)(*args)
    assert output.dtype == dtype
    assert torch.allclose(output, expected, rtol=2 * torch.finfo(dtype).eps, atol=1e-5)
    eager_atol = 1e-1 if dtype == torch.bfloat16 else 2e-2
    assert torch.allclose(output, forward(*args), rtol=2e-2, atol=eager_atol)


def test_conv_transpose_int64(device: torch.device):
    """Integer results are exact and wrap past 64 bits."""
    x = torch.randint(-50, 50, (2, 3, 6), device=device)
    x[0, 0, 0] = 2**62
    weight = torch.randint(-50, 50, (3, 2, 4), device=device)

    def forward(x, weight):
        return torch.nn.functional.conv_transpose1d(x, weight, stride=2, padding=1)

    original = eager_or_skip_unsupported(forward, x, weight)
    output = torch.compile(forward, backend=luminal_backend, fullgraph=True)(x, weight)
    assert torch.equal(output, original)


def test_conv_transpose_nonfinite_weight(device: torch.device):
    """An infinite weight affects only the outputs its kernel element lands on."""
    x = torch.tensor([[[1.0, 2.0, 3.0]]], device=device)
    weight = torch.tensor([[[1.0, float("inf"), 2.0]]], device=device)

    def forward(x, weight):
        return torch.nn.functional.conv_transpose1d(x, weight, stride=2)

    output = torch.compile(forward, backend=luminal_backend, fullgraph=True)(x, weight)
    inf = float("inf")
    expected = torch.tensor([[[1.0, inf, 4.0, inf, 7.0, inf, 6.0]]], device=device)
    assert torch.equal(output, expected)


def test_conv_transpose_length_one_options(device: torch.device):
    """``torch.convolution`` applies a one-element list to every spatial axis."""
    x = torch.randn(1, 3, 4, 5, device=device)
    weight = torch.randn(3, 2, 3, 2, device=device)

    def forward(x, weight):
        return torch.convolution(x, weight, None, [2], [1], [3], True, [1], 1)

    original = forward(x, weight)
    output = torch.compile(forward, backend=luminal_backend, fullgraph=True)(x, weight)
    assert output.shape == original.shape
    assert torch.allclose(output, original, atol=1e-4)


# (weight shape, options, dynamic axes, input shapes). Three symbolic spatial
# sizes take over a minute to compile, so the 3d case keeps its spatial sizes.
_DYNAMIC_CONV_TRANSPOSE_CASES = {
    "1d": (
        (4, 3, 3),
        {"stride": 2, "padding": 1, "output_padding": 1, "groups": 2},
        (0, 2),
        ((2, 4, 5), (3, 4, 7), (4, 4, 2)),
    ),
    "2d": (
        (4, 3, 3, 4),
        {"stride": (2, 3), "padding": 1, "output_padding": 1, "groups": 2},
        (0, 2, 3),
        ((2, 4, 5, 6), (3, 4, 7, 4), (4, 4, 2, 9)),
    ),
    "3d": (
        (4, 3, 2, 3, 2),
        {"stride": (1, 2, 3), "padding": (0, 1, 1), "groups": 2},
        (0,),
        ((2, 4, 3, 4, 2), (3, 4, 3, 4, 2)),
    ),
}


@pytest.mark.parametrize("case", sorted(_DYNAMIC_CONV_TRANSPOSE_CASES))
def test_conv_transpose_dynamic_sizes(device: torch.device, case: str):
    """One compile serves every batch and spatial size."""
    w_shape, options, axes, x_shapes = _DYNAMIC_CONV_TRANSPOSE_CASES[case]
    weight = torch.randn(w_shape, device=device)

    def forward(x, weight):
        return _conv_transpose(weight)(x, weight, **options)

    counter = CompileCounter(luminal_backend)
    compiled = torch.compile(forward, backend=counter, fullgraph=True, dynamic=False)
    for x_shape in x_shapes:
        x = torch.randn(x_shape, device=device)
        for axis in axes:
            torch._dynamo.mark_dynamic(x, axis, min=2, max=16)
        original = forward(x, weight)
        output = compiled(x, weight)
        assert output.shape == original.shape
        assert torch.allclose(output, original, atol=1e-4)
    assert counter.count == 1


def test_conv_transpose_autoencoder(device: torch.device):
    """A strided convolution followed by two transposed ones."""
    model = torch.nn.Sequential(
        torch.nn.Conv2d(3, 16, 3, stride=2, padding=1),
        torch.nn.ReLU(),
        torch.nn.ConvTranspose2d(16, 8, 4, stride=2, padding=1, bias=False),
        torch.nn.BatchNorm2d(8),
        torch.nn.ReLU(),
        torch.nn.ConvTranspose2d(8, 3, 3, stride=2, padding=1, output_padding=1),
    )
    model = model.eval().to(device)
    x = torch.randn(2, 3, 16, 16, device=device)
    original = model(x)
    output = torch.compile(model, backend=luminal_backend, fullgraph=True)(x)
    assert output.shape == original.shape == (2, 3, 32, 32)
    assert torch.allclose(output, original, atol=1e-4)


def test_conv_output_padding_requires_transposed(device: torch.device):
    """``output_padding`` stays refused on an ordinary convolution."""

    def forward(x, weight):
        return torch.convolution(x, weight, None, [2], [0], [1], False, [1], 1)

    compiled = torch.compile(forward, backend=luminal_backend, fullgraph=True)
    with pytest.raises(
        torch._dynamo.exc.BackendCompilerFailed,
        match="output_padding is not supported for non-transposed convolution",
    ):
        compiled(
            torch.randn(1, 1, 5, device=device), torch.randn(1, 1, 2, device=device)
        )


def test_mamba_conv_block(device: torch.device):
    """Minimal Mamba-style block: depthwise Conv1d with causal gating (end-to-end)."""
    model: torch.nn.Module = MambaConvBlockModel().to(device)
    model_compiled: Callable = torch.compile(model, backend=luminal_backend)
    x: torch.Tensor = torch.randn(2, 64, 16, device=device)
    original: torch.Tensor = model(x)
    output: torch.Tensor = model_compiled(x)
    assert torch.allclose(output, original, atol=1e-4)

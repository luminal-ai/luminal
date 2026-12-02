"""Known failures of the PT2 parity suite on the CUDA-lite backend.

Main's CUDA boundary binds these cases; this branch's slot boundary does not
yet, and each group carries the Linear ticket that owns the gap. The conftest
applies them as pytest.mark.xfail (non-strict) ONLY when the selected
backend is cuda_lite. Entries are keyed like the reference list
(reference_xfails): <test file basename>::<test name with parameters>.
Remove a test from its group (or the whole group) when the ticket is fixed;
a passing entry shows up as XPASS.
"""

from __future__ import annotations

import backend_test_utils
import pytest
from reference_xfails import KnownFailure, _key

CUDA_KNOWN_FAILURES: tuple[KnownFailure, ...] = (
    KnownFailure(
        ticket="LUM-1865",
        url="https://linear.app/luminalai/issue/LUM-1865/cuda-backend-refuses-complex64-tensors-at-the-graph-boundary",
        reason="a complex tensor at the graph boundary has no CUDA-lite storage dtype",
        tests=(
            "test_complex.py::test_abs_and_division_avoid_naive_overflow_and_underflow",
            "test_complex.py::test_complex32_boundary_uses_f16_components",
            "test_complex.py::test_complex_acos_acosh_branch_cuts_and_special_values[dtype0-component_dtype0-0.0002-2e-05]",
            "test_complex.py::test_complex_acos_acosh_branch_cuts_and_special_values[dtype1-component_dtype1-1e-08-1e-10]",
            "test_complex.py::test_complex_arithmetic_reductions_and_matmul[dtype0-0.0002-2e-05]",
            "test_complex.py::test_complex_arithmetic_reductions_and_matmul[dtype1-1e-10-1e-12]",
            "test_complex.py::test_complex_asin_asinh_avoid_cancellation",
            "test_complex.py::test_complex_buffer_uses_component_storage_at_weight_boundary",
            "test_complex.py::test_complex_components_and_shape_operations",
            "test_complex.py::test_complex_copy_aliases_materialize_every_output",
            "test_complex.py::test_complex_empty_dimensions",
            "test_complex.py::test_complex_ieee_special_values[dtype0-component_dtype0]",
            "test_complex.py::test_complex_ieee_special_values[dtype1-component_dtype1]",
            "test_complex.py::test_complex_power_and_scale_aliases_lower_through_real_components",
            "test_complex.py::test_complex_predicate_aliases_lower_through_real_components",
            "test_complex.py::test_complex_scalar_casts_and_noncontiguous_negative_views",
            "test_complex.py::test_complex_scatter_aliases_preserve_duplicate_updates",
            "test_complex.py::test_complex_split_with_sizes_preserves_all_outputs[dtype0]",
            "test_complex.py::test_complex_split_with_sizes_preserves_all_outputs[dtype1]",
            "test_complex.py::test_complex_split_with_sizes_preserves_all_outputs[dtype2]",
            "test_complex.py::test_complex_unary_aliases_lower_through_real_components[exp2]",
            "test_complex.py::test_complex_unary_aliases_lower_through_real_components[expm1]",
            "test_complex.py::test_complex_unary_aliases_lower_through_real_components[log10]",
            "test_complex.py::test_complex_unary_aliases_lower_through_real_components[log1p]",
            "test_complex.py::test_complex_unary_aliases_lower_through_real_components[log2]",
            "test_complex.py::test_complex_unary_aliases_lower_through_real_components[log]",
            "test_complex.py::test_complex_unary_aliases_lower_through_real_components[reciprocal]",
            "test_complex.py::test_complex_unary_aliases_lower_through_real_components[rsqrt]",
            "test_complex.py::test_complex_unary_aliases_lower_through_real_components[sigmoid]",
            "test_complex.py::test_complex_unary_aliases_lower_through_real_components[sin]",
            "test_complex.py::test_complex_unary_aliases_lower_through_real_components[sinh]",
            "test_complex.py::test_complex_unary_aliases_lower_through_real_components[sqrt]",
            "test_complex.py::test_complex_unary_aliases_lower_through_real_components[tan]",
            "test_complex.py::test_complex_unary_aliases_lower_through_real_components[tanh]",
            "test_complex.py::test_mixed_real_complex_and_real_scalars",
            "test_constructors.py::test_constant_pad_nd_preserves_typed_fill_and_ieee_values",
            "test_constructors.py::test_full_like_supports_nonzero_complex_fill",
            "test_constructors.py::test_full_preserves_dtype_and_literal_value",
            "test_constructors.py::test_full_supports_symbolic_shapes",
            "test_constructors.py::test_scalar_tensor_is_typed_zero_dimensional",
            "test_fft.py::test_c2r_ignores_dc_and_nyquist_imaginary_components",
            "test_fft.py::test_complex_one_dimensional_fft_family_even_and_odd_lengths",
            "test_fft.py::test_double_precision_fft_accuracy_and_dtype",
            "test_fft.py::test_fft_accepts_symbolic_compile_time_length_expression",
            "test_fft.py::test_fft_shifts_for_integer_and_complex_values",
            "test_fft.py::test_istft_decomposition_accumulates_overlapping_inverse_fft_frames",
            "test_fft.py::test_multidimensional_complex_inverse_and_hermitian_ffts",
            "test_fft.py::test_multidimensional_fft_family_and_nonfinal_axes",
            "test_fft.py::test_real_one_dimensional_fft_family",
            "test_fft.py::test_stft_decomposition_uses_composed_r2c_lowering",
            "test_reduction.py::test_composed_complex_reductions_match_eager",
            "test_reduction.py::test_cumprod_complex_scalar_and_empty_inputs",
            "test_remaining_existing_hlir_lowerings.py::test_complex_movement_is_componentwise",
            "test_straightforward_lowerings.py::test_addmv_and_addbmm_support_complex_coefficients",
            "test_straightforward_lowerings.py::test_copy_supports_broadcast_and_real_complex_conversions",
            "test_straightforward_lowerings.py::test_index_select_and_unfold_match_scalar_semantics",
            "test_straightforward_lowerings.py::test_movement_lowerings_support_noncontiguous_real_and_complex_values",
            "test_straightforward_lowerings.py::test_optional_index_put_accumulates_real_and_complex_duplicates",
        ),
    ),
    KnownFailure(
        ticket="LUM-1336",
        url="https://linear.app/luminalai/issue/LUM-1336/cuda-lite-a-python-float-argument-that-changes-between-calls-is",
        reason="a CPU tensor in the graph (a lifted constant or a 0-d CPU scalar) is refused: the CUDA boundary binds device memory only",
        tests=(
            "test_dtype_boundary.py::test_item_returns_exact_python_scalar[bfloat16]",
            "test_dtype_boundary.py::test_item_returns_exact_python_scalar[float16]",
            "test_dtype_boundary.py::test_item_returns_exact_python_scalar[float32]",
            "test_dtype_boundary.py::test_item_returns_exact_python_scalar[float64-precision-sensitive]",
            "test_dtype_boundary.py::test_item_scalar_dataflow_preserves_python_value_categories",
            "test_hlir_ops.py::test_bool_mask_index_put_3d",
            "test_hlir_ops.py::test_bool_mask_index_put_all_false",
            "test_hlir_ops.py::test_bool_mask_index_put_all_true",
            "test_hlir_ops.py::test_bool_mask_index_put_float",
            "test_hlir_ops.py::test_bool_mask_index_put_many_true",
            "test_hlir_ops.py::test_bool_mask_index_put_one_true",
            "test_hlir_ops.py::test_int_index_put_scalar_src",
        ),
    ),
    KnownFailure(
        ticket="LUM-1864",
        url="https://linear.app/luminalai/issue/LUM-1864/cuda-backend-writes-a-returned-view-of-an-input-as-a-program-output",
        reason="a returned view at a non-zero storage offset inside an input is not bound",
        tests=(
            "test_hlir_ops.py::test_slice_1d",
            "test_hlir_ops.py::test_slice_2d",
            "test_scalars.py::test_index_all_dims_produces_scalar",
            "test_scalars.py::test_negative_index_on_1d_to_scalar",
        ),
    ),
    KnownFailure(
        ticket="LUM-1103",
        url="https://linear.app/luminalai/issue/LUM-1103/runtime-scalar-outputs-item-local-scalar-dense-unbacked-symints",
        reason="runtime scalar outputs (item / _local_scalar_dense / unbacked symints) are not returned",
        tests=(
            "test_dtype_boundary.py::test_item_returns_exact_python_scalar[bool]",
            "test_dtype_boundary.py::test_item_returns_exact_python_scalar[int32]",
            "test_dtype_boundary.py::test_item_returns_exact_python_scalar[int64]",
        ),
    ),
    KnownFailure(
        ticket="LUM-1104",
        url="https://linear.app/luminalai/issue/LUM-1104/pt2-translator-gaps-arange-non-integer-start-full-with-unresolved-sym",
        reason="PT2 translator does not port this ATen variant yet",
        tests=("test_hlir_ops.py::test_onehot",),
    ),
    KnownFailure(
        ticket="LUM-1870",
        url="https://linear.app/luminalai/issue/LUM-1870/cuda-backend-requires-a-declared-maximum-for-every-dynamic-dimension",
        reason="a dynamic dimension with no declared maximum is refused: the CUDA backend plans memory for the largest sizes it is compiled for",
        tests=(
            "test_hlir_ops.py::test_squeeze_keeps_a_dynamic_axis",
            "test_remaining_existing_hlir_lowerings.py::test_searchsorted_matches_eager_with_symbolic_lengths",
        ),
    ),
)


def apply_cuda_xfails(items: list[pytest.Item]) -> None:
    """Mark every known CUDA-lite failure as xfail (non-strict)."""
    if backend_test_utils.selected_backend() != "cuda_lite":
        return
    reasons = {
        test: failure.xfail_reason
        for failure in CUDA_KNOWN_FAILURES
        if failure.applies_here()
        for test in failure.tests
    }
    for item in items:
        reason = reasons.get(_key(item))
        if reason is not None:
            item.add_marker(pytest.mark.xfail(reason=reason, strict=False))

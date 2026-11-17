"""Known failures of the PT2 parity suites on the CPU reference backend.

Every entry below failed on main in the Test Python Native job as of
2026-10-26 (run 40050394623). They are grouped by root cause, and each
group carries the Linear ticket that owns it. The conftests of both test
trees apply these as ``pytest.mark.xfail`` ONLY when the selected backend
is ``reference``; the CUDA job is unaffected.

Entries are keyed by ``<test file basename>::<test name with parameters>``
so they match regardless of the rootdir pytest resolves. Remove a test from
its group (or the whole group) when the ticket is fixed; a passing entry
shows up as XPASS, which is harmless but should be cleaned up.
"""

from __future__ import annotations

import platform
from dataclasses import dataclass

import backend_test_utils
import pytest


@dataclass(frozen=True)
class KnownFailure:
    ticket: str
    url: str
    reason: str
    tests: tuple[str, ...]
    # ``platform.machine()`` values the failure is known on; empty means
    # every machine. A machine-specific entry runs as an ordinary test
    # elsewhere, so it keeps asserting where it is known to pass.
    machines: tuple[str, ...] = ()

    def applies_here(self) -> bool:
        return not self.machines or platform.machine() in self.machines

    @property
    def xfail_reason(self) -> str:
        return f"{self.ticket}: {self.reason}. {self.url}"


REFERENCE_KNOWN_FAILURES: tuple[KnownFailure, ...] = (
    KnownFailure(
        ticket="LUM-1100",
        url="https://linear.app/luminalai/issue/LUM-1100/complex-tensor-inputs-fail-with-input-rank-differs-from-exported-rank",
        reason=(
            "non-contiguous complex output views expose their backing span instead of logical elements"
        ),
        tests=(
            "test_complex.py::test_complex_scalar_casts_and_noncontiguous_negative_views",
        ),
    ),
    KnownFailure(
        ticket="LUM-1139",
        url="https://linear.app/luminalai/issue/LUM-1139/bilinear-bicubic-and-trilinear-interpolation-find-no-executable-plan",
        reason=(
            "interpolation that blends gathered samples finds no executable plan "
            "(the upsample lowering's coordinate-form gathers)"
        ),
        tests=(
            "test_remaining_existing_hlir_lowerings.py::test_antialiased_bilinear_resize_float_and_uint8[dtype2]",
        ),
    ),
    KnownFailure(
        ticket="LUM-1098",
        url="https://linear.app/luminalai/issue/LUM-1098/reference-scattergather-executor-rejects-valid-graphs-dtype-agreement",
        reason=(
            "reference scatter/gather executor rejects the graph (dtype-agreement false positive, injectivity, gather bounds)"
        ),
        tests=(
            "test_gather_scatter_dynamic.py::test_scatter_elements_dynamic_index_shape",
            "test_gather_scatter_dynamic.py::test_scatter_nd_dynamic_data_shape",
            "test_hlir_ops.py::test_int_index_put_scalar_src",
            "test_ops_batch4.py::test_scatter",
        ),
    ),
    KnownFailure(
        ticket="LUM-1104",
        url="https://linear.app/luminalai/issue/LUM-1104/pt2-translator-gaps-arange-non-integer-start-full-with-unresolved-sym",
        reason=("PT2 translator does not port this ATen variant yet"),
        tests=(
            "test_dtype_boundary.py::test_arange_uses_exported_shape_and_declared_dtype[fractional-to-int]",
            "test_hlir_ops.py::test_onehot",
            "test_hlir_ops.py::test_sdpa_gqa_causal_bf16_parity",
            "test_hlir_ops.py::test_sdpa_gqa_fp32",
        ),
    ),
    KnownFailure(
        ticket="LUM-1105",
        url="https://linear.app/luminalai/issue/LUM-1105/reference-backend-numeric-mismatches-vs-eager-float64-add-alpha-acos",
        reason=("reference backend output differs numerically from eager"),
        tests=("test_upsample.py::test_upsample_nearest_noninteger_scale_same_size",),
    ),
    KnownFailure(
        ticket="LUM-1106",
        url="https://linear.app/luminalai/issue/LUM-1106/ieee-signed-zero-and-nan-semantics-on-the-reference-backend-atan2",
        reason=(
            "signed-zero / NaN results differ on the Linux x86-64 CI runner "
            "(fmax(-0.0, -0.0) returns +0.0 there); every case passes on arm64 "
            "macOS in debug and release builds, and the x86 cause is not yet isolated"
        ),
        tests=(
            "test_binary.py::test_copysign_fmax_fmin_nan_and_zero_signs",
            "test_binary.py::test_fmax_fmin_skip_nan_and_order_signed_zeros[dtype0]",
            "test_binary.py::test_fmax_fmin_skip_nan_and_order_signed_zeros[dtype1]",
            "test_binary.py::test_fmax_fmin_skip_nan_and_order_signed_zeros[dtype2]",
            "test_binary.py::test_fmax_fmin_skip_nan_and_order_signed_zeros[dtype3]",
        ),
        machines=("x86_64", "AMD64"),
    ),
    KnownFailure(
        ticket="LUM-1107",
        url="https://linear.app/luminalai/issue/LUM-1107/frontend-shape-assertions-panic-through-pyo3-instead-of-returning",
        reason=(
            "frontend shape assertion panics through pyo3 instead of returning a translation error"
        ),
        tests=(
            "test_llama3.py::test_hf_llama3_1b_bf16_error_within_fp32_floor",
            "test_tiny_llm.py::test_tiny_llm_dynamic_context_reuses_one_compile",
        ),
    ),
)


def _key(item: pytest.Item) -> str:
    return f"{item.path.name}::{item.name}"


def apply_reference_xfails(items: list[pytest.Item]) -> None:
    """Mark every known reference-backend failure as xfail (non-strict)."""
    if backend_test_utils.selected_backend() != "reference":
        return
    reasons = {
        test: failure.xfail_reason
        for failure in REFERENCE_KNOWN_FAILURES
        if failure.applies_here()
        for test in failure.tests
    }
    for item in items:
        reason = reasons.get(_key(item))
        if reason is not None:
            item.add_marker(pytest.mark.xfail(reason=reason, strict=False))

//! CUDA-lite's OWN op registry (ruling 2026-08-17: every runtime owns
//! its executable ops — structs, matchers, snippets, and codegen live
//! per-op here; the shared crate supplies only the IR traits and the
//! search machinery).
//!
//! One module per op, mirroring the reference layout: adding an op =
//! writing its module and adding its two lines here (mod + matcher).
//! FUNCTIONAL forms only in CL-1 — the runtime is out-of-place by
//! design, so the mutating/alias-safe family is deliberately absent
//! from this assembly (it arrives with the in-place ties in CL-4).
//!
//! THE REGISTRY IS A VALUE, NOT A CONSTANT (ruling 2026-09-03, #420/#422
//! rejoin Phase 2: *"you should select the allowed ops when you
//! initialize the runtime ... You should not need to edit CL in order to
//! modify this. It should be configurable."*). [`cuda_registry`] and
//! [`cuda_registry_without_cublaslt`] are just the two PRESETS this
//! crate ships; what a [`crate::CudaRuntime`] assembles, saturates, searches
//! and claims with is the `Vec<RegisteredOp>` it was handed at
//! [`crate::CudaRuntime::load_with_registry`]. A caller narrows the
//! vocabulary with [`cuda_registry_filtered`] over
//! [`RegisteredOp::label`] / [`RegisteredOp::constructor`], or extends it
//! with [`RegisteredOp::new`] — from OUTSIDE this crate, with no edit
//! here.
//!
//! Executable DPS operations implement [`crate::KernelOp`] or
//! [`crate::HostOp`] and expose that trait through
//! [`crate::CudaOpInterface`]. The registry derives claims from the
//! prototype's DPS interface (or its plan-transparent effects). External
//! crates can supply implementations without adding a central codegen or
//! dispatch entry; a familiar label alone never makes an op executable.

pub mod add;
pub mod all_gather;
pub mod and;
pub mod bits_to_bools;
pub mod bools_to_bits;
pub mod cast;
pub mod ceil;
pub mod constant;
pub mod cos;
pub mod cublaslt;
pub mod div;
pub mod exp;
pub mod exp2;
pub mod floor;
pub mod gather;
pub mod hypot;
pub mod index_map_apply_materialize;
pub mod index_map_apply_view;
pub mod iota;
pub mod left_sequential_scan_max;
pub mod left_sequential_scan_prod;
pub mod left_sequential_scan_sum;
pub mod less_than;
pub mod log2;
pub mod materialize_layout_copy;
#[cfg(test)]
mod math_function_dtypes;
pub mod modulo;
pub mod mul;
pub mod not;
pub mod or;
pub mod polygamma;
pub mod recip;
pub mod reduce_max;
pub mod reduce_sum;
pub mod round;
pub mod round_decimals;
pub mod rounding_cast;
pub mod scatter;
pub mod select;
pub mod sin;
pub mod sqrt;
pub mod tanh;
pub mod tf32_round_trip;
pub mod trunc;
pub mod trunc_cast;
pub mod trunc_div;
pub mod trunc_rem;
pub mod wrapping_add;
#[cfg(test)]
mod wrapping_codegen;
pub mod wrapping_left_sequential_scan_prod;
pub mod wrapping_left_sequential_scan_sum;
pub mod wrapping_mul;
pub mod wrapping_reduce_sum;

use luminal::layout_ir::{LayoutIrOp, OpMatcher};

/// One registered op: the matcher plus a PROTOTYPE instance of the op
/// it extracts. The prototype exists so claim derivation can read the
/// op's DECLARED EFFECTS (memory-effect predicates, alias contract,
/// DPS story) without an e-graph in hand — the allow list's
/// plan-transparent class is derived from these trait answers, never
/// from a name list. Prototype metadata fields (entries, ranks, axes)
/// take their cheapest value: the effect predicates of every op here
/// are metadata-independent.
pub struct RegisteredOp {
    pub matcher: Box<dyn OpMatcher>,
    pub prototype: Box<dyn LayoutIrOp>,
}

impl RegisteredOp {
    /// Register a matcher with a prototype of the op its `extract`
    /// produces — the public constructor, so a registry row can be built
    /// from outside this crate (see the module header for what such a
    /// row can and cannot claim).
    pub fn new(matcher: Box<dyn OpMatcher>, prototype: Box<dyn LayoutIrOp>) -> Self {
        Self { matcher, prototype }
    }

    /// The constructor decoders this row's matcher contributes — the
    /// other half of `snippets()`: a row that DECLARES a constructor of
    /// a decoded sort brings the struct that reads it back.
    pub fn decoders(&self) -> Vec<luminal::egglog_utils::eclass::ConstructorDecoder> {
        self.matcher.decoders()
    }

    /// This row's egglog constructor — the name the estate mints and the
    /// name the derived allow list carries.
    pub fn constructor(&self) -> &'static str {
        self.matcher.egglog_constructor()
    }

    /// This row's op LABEL: the egglog constructor minus the
    /// `LayoutTensorOp` prefix and NOTHING else (house policy — op names
    /// are IR identity: never add `Dps`, never strip `Generic`). It is
    /// the same string the prototype's own `LayoutIrOp::label` returns,
    /// which the `labels_agree_with_the_prototypes` pin states outright.
    ///
    /// So the `Generic` suffix IS part of a label: filter on
    /// `"ReduceMaxGeneric"`, not `"ReduceMax"`. Labels identify the
    /// rewrite vocabulary; execution is selected through the op's traits.
    pub fn label(&self) -> &'static str {
        let ctor = self.constructor();
        ctor.strip_prefix("LayoutTensorOp").unwrap_or(ctor)
    }
}

/// The default executable vocabulary, including whitelist-gated cuBLASLt
/// separate-destination and in-place calls. The decomposed preset omits both.
pub fn cuda_registry() -> Vec<RegisteredOp> {
    let mut registry = cuda_registry_without_cublaslt();
    registry.push(RegisteredOp {
        matcher: Box::new(cublaslt::out_of_place::CublasLtOutOfPlaceMatcher),
        prototype: Box::new(cublaslt::out_of_place::CublasLtOutOfPlace::prototype()),
    });
    registry.push(RegisteredOp {
        matcher: Box::new(cublaslt::accumulate_in_place::CublasLtAccumulateInPlaceMatcher),
        prototype: Box::new(cublaslt::accumulate_in_place::CublasLtAccumulateInPlace::prototype()),
    });
    registry
}

/// The registry WITHOUT the cuBLASLt estate: the kernel-bearing and
/// plan-transparent rows only, so every matmul keeps its DECOMPOSED
/// spelling (the multiply/reduce chain CL's own NVRTC kernels execute).
///
/// This is for callers that want the decomposed route ON PURPOSE — the
/// marker-vs-decomposed tolerance comparisons, the kernel-count pins,
/// and anyone measuring what the library call is worth. It is NOT the
/// default: [`cuda_registry`] is.
pub fn cuda_registry_without_cublaslt() -> Vec<RegisteredOp> {
    fn reg(
        matcher: impl OpMatcher + 'static,
        prototype: impl LayoutIrOp + 'static,
    ) -> RegisteredOp {
        RegisteredOp {
            matcher: Box::new(matcher),
            prototype: Box::new(prototype),
        }
    }
    vec![
        // CUDA Lite physically stores each logical Bool in one byte. Core's
        // encoding views address Bool as one packed bit, so those aliases are
        // not zero-copy on this backend. Register only the exact materializers
        // until CUDA Lite has an owner-aware packed-bit read path.
        reg(
            bits_to_bools::BitsToBoolsMatcher,
            bits_to_bools::BitsToBools { width: 1 },
        ),
        reg(
            bools_to_bits::BoolsToBitsMatcher,
            bools_to_bits::BoolsToBits { width: 1 },
        ),
        reg(and::AndMatcher, and::And),
        reg(or::OrMatcher, or::Or),
        reg(not::NotMatcher, not::Not),
        reg(
            polygamma::PolygammaFunctionalMatcher,
            polygamma::PolygammaFunctional { order: 0 },
        ),
        reg(add::AddFunctionalMatcher, add::AddFunctional),
        reg(hypot::HypotFunctionalMatcher, hypot::HypotFunctional),
        reg(
            materialize_layout_copy::MaterializeLayoutCopyMatcher,
            materialize_layout_copy::MaterializeLayoutCopy,
        ),
        reg(sqrt::SqrtFunctionalMatcher, sqrt::SqrtFunctional),
        reg(floor::FloorFunctionalMatcher, floor::FloorFunctional),
        reg(ceil::CeilFunctionalMatcher, ceil::CeilFunctional),
        reg(trunc::TruncFunctionalMatcher, trunc::TruncFunctional),
        reg(round::RoundFunctionalMatcher, round::RoundFunctional),
        reg(
            round_decimals::RoundDecimalsFunctionalMatcher,
            round_decimals::RoundDecimalsFunctional { decimals: 0 },
        ),
        reg(trunc_cast::TruncCastMatcher, trunc_cast::TruncCast),
        reg(
            rounding_cast::RoundingCastMatcher,
            rounding_cast::RoundingCast,
        ),
        reg(exp::ExpFunctionalMatcher, exp::ExpFunctional),
        reg(mul::MulFunctionalMatcher, mul::MulFunctional),
        reg(
            wrapping_add::WrappingAddFunctionalMatcher,
            wrapping_add::WrappingAddFunctional,
        ),
        reg(
            wrapping_mul::WrappingMulFunctionalMatcher,
            wrapping_mul::WrappingMulFunctional,
        ),
        reg(div::DivFunctionalMatcher, div::DivFunctional),
        reg(
            trunc_div::TruncDivFunctionalMatcher,
            trunc_div::TruncDivFunctional,
        ),
        reg(
            trunc_rem::TruncRemFunctionalMatcher,
            trunc_rem::TruncRemFunctional,
        ),
        reg(
            reduce_sum::ReduceSumMatcher,
            reduce_sum::ReduceSum { axis: 0 },
        ),
        reg(
            wrapping_reduce_sum::WrappingReduceSumMatcher,
            wrapping_reduce_sum::WrappingReduceSum { axis: 0 },
        ),
        reg(
            reduce_max::ReduceMaxMatcher,
            reduce_max::ReduceMax { axis: 0 },
        ),
        reg(
            left_sequential_scan_sum::LeftSequentialScanSumMatcher,
            left_sequential_scan_sum::LeftSequentialScanSum { axis: 0 },
        ),
        reg(
            left_sequential_scan_prod::LeftSequentialScanProdMatcher,
            left_sequential_scan_prod::LeftSequentialScanProd { axis: 0 },
        ),
        reg(
            left_sequential_scan_max::LeftSequentialScanMaxMatcher,
            left_sequential_scan_max::LeftSequentialScanMax { axis: 0 },
        ),
        reg(
            wrapping_left_sequential_scan_sum::WrappingLeftSequentialScanSumMatcher,
            wrapping_left_sequential_scan_sum::WrappingLeftSequentialScanSum { axis: 0 },
        ),
        reg(
            wrapping_left_sequential_scan_prod::WrappingLeftSequentialScanProdMatcher,
            wrapping_left_sequential_scan_prod::WrappingLeftSequentialScanProd { axis: 0 },
        ),
        reg(iota::IotaMatcher, iota::Iota { expr: None }),
        reg(gather::GatherMatcher, gather::Gather { rank: 1 }),
        reg(
            all_gather::AllGatherMatcher,
            all_gather::AllGather {
                spec: luminal::collective::AllGatherSpec {
                    group: String::new(),
                    width: 1,
                    sequence: 0,
                },
                dtype: luminal::dtype::PlanDtype::F32,
            },
        ),
        reg(constant::ConstantMatcher, constant::Constant { value: 0.0 }),
        reg(
            scatter::ScatterFunctionalMatcher,
            scatter::ScatterFunctional { rank: 1 },
        ),
        reg(exp2::Exp2FunctionalMatcher, exp2::Exp2Functional),
        reg(log2::Log2FunctionalMatcher, log2::Log2Functional),
        reg(sin::SinFunctionalMatcher, sin::SinFunctional),
        reg(cos::CosFunctionalMatcher, cos::CosFunctional),
        reg(tanh::TanhFunctionalMatcher, tanh::TanhFunctional),
        reg(recip::RecipFunctionalMatcher, recip::RecipFunctional),
        reg(modulo::ModFunctionalMatcher, modulo::ModFunctional),
        reg(less_than::LessThanMatcher, less_than::LessThan),
        reg(select::SelectFunctionalMatcher, select::SelectFunctional),
        reg(cast::CastMatcher, cast::Cast),
        reg(
            tf32_round_trip::Tf32RoundTripMatcher,
            tf32_round_trip::Tf32RoundTrip,
        ),
        reg(
            index_map_apply_materialize::IndexMapApplyMaterializeMatcher,
            index_map_apply_materialize::IndexMapApplyMaterialize {
                entries: None,
                guard_empty: false,
            },
        ),
        // M4 Phase 5: the view op is ELECTABLE on this runtime — no
        // kernel, claimed through the plan-transparent class its
        // declared effects prove (see `crate::plan_transparent`).
        reg(
            index_map_apply_view::IndexMapApplyViewMatcher,
            index_map_apply_view::IndexMapApplyView { entries: None },
        ),
    ]
}

/// THE CONFIGURATION SEAM: the FULL registry (every row this crate
/// ships, cuBLASLt markers included) narrowed by the caller's own
/// predicate. This is how a vocabulary is chosen without editing CL:
///
/// ```no_run
/// # use luminal_cuda_lite::{cuda_registry_filtered, CudaRuntime};
/// # let cx = luminal::graph::Graph::new();
/// // Everything except the max reduction:
/// let rt = CudaRuntime::load_with_registry(
///     &cx,
///     cuda_registry_filtered(|op| op.label() != "ReduceMaxGeneric"),
/// )?;
/// # Ok::<(), anyhow::Error>(())
/// ```
///
/// It starts from the FULL registry ON PURPOSE, so one predicate can
/// opt a row IN as easily as OUT — `keep` sees every row that exists.
/// The two presets remain available whole ([`cuda_registry`],
/// [`cuda_registry_without_cublaslt`]).
///
/// cuBLASLt is one independent registry row. Its snippets own the complete
/// configuration table and the only executable call emitter.
///
/// A PREDICATE THAT MATCHES NOTHING IS SILENT — it returns the full
/// registry, and the search then simply has the op available. Assert on
/// the resulting length (or on
/// [`crate::CudaRuntime::active_allow_list`]) if the narrowing is
/// load-bearing; labels carry their `Generic` suffix (see
/// [`RegisteredOp::label`]).
pub fn cuda_registry_filtered(keep: impl Fn(&RegisteredOp) -> bool) -> Vec<RegisteredOp> {
    cuda_registry()
        .into_iter()
        .filter(|entry| keep(entry))
        .collect()
}

/// The matcher set the DEFAULT preset assembles and extracts with — the
/// registry's matcher column, cuBLASLt markers included. An instance's
/// own column is derived from the registry it was loaded with, never
/// from this.
pub fn cuda_matchers() -> Vec<Box<dyn OpMatcher>> {
    cuda_registry()
        .into_iter()
        .map(|entry| entry.matcher)
        .collect()
}

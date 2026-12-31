//! Backend-owned operations, matchers, and configurable registry.
//! Kernel execution is claimed through the DPS operation interface.

pub mod add;
pub mod all_gather;
pub mod and;
pub mod bits_to_bools;
pub mod bools_to_bits;
pub mod cast;
pub mod ceil;
pub mod constant;
pub mod cos;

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
pub mod matmul;
pub mod modulo;
pub mod mul;
pub mod mul_reduce_sum;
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
pub mod trunc;
pub mod trunc_cast;
pub mod trunc_div;
pub mod trunc_rem;
pub mod wrapping_add;
pub mod wrapping_left_sequential_scan_prod;
pub mod wrapping_left_sequential_scan_sum;
pub mod wrapping_mul;
pub mod wrapping_reduce_sum;

use luminal::layout_ir::{LayoutIrOp, OpMatcher};

pub struct RegisteredOp {
    pub matcher: Box<dyn OpMatcher>,
    pub prototype: Box<dyn LayoutIrOp>,
}

impl RegisteredOp {
    pub fn new(matcher: Box<dyn OpMatcher>, prototype: Box<dyn LayoutIrOp>) -> Self {
        Self { matcher, prototype }
    }

    pub fn decoders(&self) -> Vec<luminal::egglog_utils::eclass::ConstructorDecoder> {
        self.matcher.decoders()
    }

    pub fn constructor(&self) -> &'static str {
        self.matcher.egglog_constructor()
    }

    pub fn label(&self) -> &'static str {
        let ctor = self.constructor();
        ctor.strip_prefix("LayoutTensorOp").unwrap_or(ctor)
    }
}

pub fn metal_registry() -> Vec<RegisteredOp> {
    fn reg(
        matcher: impl OpMatcher + 'static,
        prototype: impl LayoutIrOp + 'static,
    ) -> RegisteredOp {
        RegisteredOp {
            matcher: Box::new(matcher),
            prototype: Box::new(prototype),
        }
    }
    let mut rows = vec![
        reg(add::AddFunctionalMatcher, add::AddFunctional),
        reg(
            mul_reduce_sum::MulReduceSumMatcher,
            mul_reduce_sum::MulReduceSum { axis: 0 },
        ),
        reg(
            materialize_layout_copy::MaterializeLayoutCopyMatcher,
            materialize_layout_copy::MaterializeLayoutCopy,
        ),
        reg(sqrt::SqrtFunctionalMatcher, sqrt::SqrtFunctional),
        reg(floor::FloorFunctionalMatcher, floor::FloorFunctional),
        reg(ceil::CeilFunctionalMatcher, ceil::CeilFunctional),
        reg(trunc::TruncFunctionalMatcher, trunc::TruncFunctional),
        reg(round::RoundFunctionalMatcher, round::RoundFunctional),
        reg(trunc_cast::TruncCastMatcher, trunc_cast::TruncCast),
        reg(
            rounding_cast::RoundingCastMatcher,
            rounding_cast::RoundingCast,
        ),
        reg(exp::ExpFunctionalMatcher, exp::ExpFunctional),
        reg(mul::MulFunctionalMatcher, mul::MulFunctional),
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
        reg(cast::CastMatcher, cast::Cast),
        reg(select::SelectFunctionalMatcher, select::SelectFunctional),
        reg(and::AndMatcher, and::And),
        reg(or::OrMatcher, or::Or),
        reg(not::NotMatcher, not::Not),
        reg(
            bits_to_bools::BitsToBoolsMatcher,
            bits_to_bools::BitsToBools { width: 32 },
        ),
        reg(
            bools_to_bits::BoolsToBitsMatcher,
            bools_to_bits::BoolsToBits { width: 32 },
        ),
        reg(hypot::HypotFunctionalMatcher, hypot::HypotFunctional),
        reg(
            polygamma::PolygammaFunctionalMatcher,
            polygamma::PolygammaFunctional { order: 0 },
        ),
        reg(
            round_decimals::RoundDecimalsFunctionalMatcher,
            round_decimals::RoundDecimalsFunctional { decimals: 0 },
        ),
        reg(
            wrapping_add::WrappingAddFunctionalMatcher,
            wrapping_add::WrappingAddFunctional,
        ),
        reg(
            wrapping_mul::WrappingMulFunctionalMatcher,
            wrapping_mul::WrappingMulFunctional,
        ),
        reg(
            wrapping_reduce_sum::WrappingReduceSumMatcher,
            wrapping_reduce_sum::WrappingReduceSum { axis: 0 },
        ),
        reg(
            wrapping_left_sequential_scan_sum::WrappingLeftSequentialScanSumMatcher,
            wrapping_left_sequential_scan_sum::WrappingLeftSequentialScanSum { axis: 0 },
        ),
        reg(
            wrapping_left_sequential_scan_prod::WrappingLeftSequentialScanProdMatcher,
            wrapping_left_sequential_scan_prod::WrappingLeftSequentialScanProd { axis: 0 },
        ),
        reg(
            index_map_apply_materialize::IndexMapApplyMaterializeMatcher,
            index_map_apply_materialize::IndexMapApplyMaterialize { entries: None },
        ),
        reg(
            index_map_apply_view::IndexMapApplyViewMatcher,
            index_map_apply_view::IndexMapApplyView { entries: None },
        ),
    ];
    if matmul::simdgroup_matrix_supported() {
        rows.push(reg(matmul::MatmulMatcher, matmul::Matmul::default()));
    }
    rows
}

pub fn metal_registry_filtered(keep: impl Fn(&RegisteredOp) -> bool) -> Vec<RegisteredOp> {
    metal_registry()
        .into_iter()
        .filter(|entry| keep(entry))
        .collect()
}

pub fn metal_matchers() -> Vec<Box<dyn OpMatcher>> {
    metal_registry()
        .into_iter()
        .map(|entry| entry.matcher)
        .collect()
}

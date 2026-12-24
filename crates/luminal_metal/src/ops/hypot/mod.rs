use luminal::buffer_tensor_ir::{BufferTensorIrOp, OpSlotNames};
use luminal::layout_ir::{
    AliasInfo, Bufferizable, ExtractionSite, LayoutIrOp, OpMatcher, Sharing, ToDps,
};

use crate::kernels::{CodegenCtx, KernelOp, KernelSource, binary};
use anyhow::Result;

/// MSL has no hypot. Squaring in F32 can overflow or flush to zero, so this
/// works on the encodings in integers and rounds once.
const HYPOT: &str = r#"
inline float luminal_hypot(float x, float y) {
    uint a = as_type<uint>(x) & 0x7fffffffu;
    uint b = as_type<uint>(y) & 0x7fffffffu;
    if (a == 0x7f800000u || b == 0x7f800000u) return INFINITY;
    if (a > 0x7f800000u || b > 0x7f800000u) return NAN;
    if (a < b) {
        uint swapped = a;
        a = b;
        b = swapped;
    }
    if (b == 0u) return as_type<float>(a);

    // Significands with bit 23 set, whatever the exponent.
    int ea = max(int(a >> 23), 1);
    int eb = max(int(b >> 23), 1);
    uint ma = a < 0x00800000u ? a : (a & 0x007fffffu) | 0x00800000u;
    uint mb = b < 0x00800000u ? b : (b & 0x007fffffu) | 0x00800000u;
    int shift = int(clz(ma)) - 8;
    ma <<= shift;
    ea -= shift;
    shift = int(clz(mb)) - 8;
    mb <<= shift;
    eb -= shift;

    // `inexact` records nonzero bits dropped below the sum or its root.
    int gap = 2 * (ea - eb);
    if (gap > 24) return as_type<float>(a);
    ulong square = ulong(mb) * mb;
    ulong sum = (ulong(ma) * ma) << 14;
    bool inexact = false;
    if (gap <= 14) {
        sum += square << (14 - gap);
    } else {
        sum += square >> (gap - 14);
        inexact = (square & ((1ul << (gap - 14)) - 1ul)) != 0ul;
    }

    // One Newton step on the F32 estimate, then settle on floor(sqrt(sum)).
    ulong root = ulong(sqrt(float(sum)));
    root += long(floor(float(long(sum - root * root)) / (2.0f * float(root))));
    while (root * root > sum) --root;
    while ((root + 1ul) * (root + 1ul) <= sum) ++root;
    inexact = inexact || root * root != sum;

    // Round to nearest even, at subnormal precision when the exponent is low.
    int drop = 8 - int(clz(uint(root)));
    int exponent = ea - 7 + drop;
    if (exponent < 1) {
        drop += 1 - exponent;
        exponent = 1;
    }
    uint significand = uint(root) >> drop;
    uint dropped = uint(root) & ((1u << drop) - 1u);
    uint half_way = 1u << (drop - 1);
    if (dropped > half_way || (dropped == half_way && (inexact || (significand & 1u)))) {
        ++significand;
    }
    return as_type<float>(min((uint(exponent - 1) << 23) + significand, 0x7f800000u));
}
"#;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HypotFunctional;

impl OpSlotNames for HypotFunctional {
    fn operand_name(&self, operand: usize) -> String {
        match operand {
            0 => "lhs".to_string(),
            1 => "rhs".to_string(),
            _ => format!("in{operand}"),
        }
    }
}

impl BufferTensorIrOp for HypotFunctional {
    fn label(&self) -> &str {
        "HypotFunctionalGeneric"
    }
}

impl Bufferizable for HypotFunctional {}

impl ToDps for HypotFunctional {
    fn to_dps(&self) -> Option<Box<dyn LayoutIrOp>> {
        Some(Box::new(HypotFunctionalDps))
    }
}

impl LayoutIrOp for HypotFunctional {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HypotFunctionalDps;

impl OpSlotNames for HypotFunctionalDps {
    fn operand_name(&self, operand: usize) -> String {
        match operand {
            0 => "lhs".to_string(),
            1 => "rhs".to_string(),
            2 => "dest0".to_string(),
            _ => format!("in{operand}"),
        }
    }
}

impl BufferTensorIrOp for HypotFunctionalDps {
    fn runtime_interface(&self) -> Option<&dyn std::any::Any> {
        Some(crate::MetalOpInterface::kernel::<Self>())
    }

    fn label(&self) -> &str {
        "HypotFunctionalGeneric"
    }

    fn operand_reads_memory(&self, operand: usize) -> bool {
        operand != 2 // dest0 is write-only
    }
}

impl Bufferizable for HypotFunctionalDps {
    fn alias_info(&self) -> Vec<AliasInfo> {
        vec![AliasInfo {
            operand: 2,
            result: 0,
            sharing: Sharing::Must,
        }]
    }
}

impl ToDps for HypotFunctionalDps {
    fn to_dps(&self) -> Option<Box<dyn LayoutIrOp>> {
        None
    }
}

impl LayoutIrOp for HypotFunctionalDps {}

impl KernelOp for HypotFunctionalDps {
    fn codegen(&self, ctx: &CodegenCtx) -> Result<Vec<KernelSource>> {
        let mut kernels = binary(ctx, "luminal_hypot(float(a[i]), float(b[i]))")?;
        for kernel in &mut kernels {
            kernel.source.insert_str(0, HYPOT);
        }
        Ok(kernels)
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct HypotFunctionalMatcher;

impl OpMatcher for HypotFunctionalMatcher {
    fn egglog_constructor(&self) -> &'static str {
        "LayoutTensorOpHypotFunctionalGeneric"
    }

    fn snippets(&self) -> Vec<luminal::egglog_snippet::EgglogSnippet> {
        vec![
            luminal::egglog_snippet::EgglogSnippet {
                category: luminal::egglog_snippet::SpliceCategory::LayoutOpConstructors,
                text: include_str!("match_functional_constructor.egg"),
            },
            luminal::egglog_snippet::EgglogSnippet {
                category: luminal::egglog_snippet::SpliceCategory::Match,
                text: include_str!("match_functional.egg"),
            },
        ]
    }

    fn metadata_slots(&self) -> &'static [(&'static str, usize)] {
        &[("out_layout", 2)]
    }

    fn extract(&self, _site: &ExtractionSite<'_>) -> Box<dyn LayoutIrOp> {
        Box::new(HypotFunctional)
    }
}

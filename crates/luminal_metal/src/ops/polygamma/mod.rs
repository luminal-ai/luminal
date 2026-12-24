use luminal::buffer_tensor_ir::{BufferTensorIrOp, OpSlotNames};
use luminal::layout_ir::{
    AliasInfo, Bufferizable, ExtractionSite, LayoutIrOp, OpMatcher, Sharing, ToDps,
};

use crate::kernels::{CodegenCtx, KernelOp, KernelSource, unary_float};
use anyhow::{Result, bail};

/// The reference algorithm, except that it takes the reflection term in F64.
/// `tanpi` stands in for that: the fraction of `x` is exact, so the argument
/// carries no rounding error to magnify near a pole.
const DIGAMMA: &str = r#"
inline float luminal_digamma(float x) {
    // The GPU flushes subnormals, so -1/x comes from the encoding, which
    // counts units of 2^-149.
    uint magnitude = as_type<uint>(x) & 0x7fffffffu;
    if (magnitude < 0x00800000u) {
        return -copysign(0x1p126f / float(magnitude) * 0x1p23f, x);
    }
    float cotangent = 0.0f;
    if (x < 0.0f) {
        if (x == trunc(x)) return NAN;
        cotangent = M_PI_F / tanpi(x - trunc(x));
        x = 1.0f - x;
    }
    float result = 0.0f;
    while (x < 10.0f) {
        result -= 1.0f / x;
        x += 1.0f;
    }
    if (x == 10.0f) return result + 2.2517526f - cotangent;
    float correction = 0.0f;
    if (x < 1.0e17f) {
        const float coefficients[7] = {
            8.3333336e-2f, -2.1092797e-2f, 7.575758e-3f, -4.166667e-3f,
            3.968254e-3f, -8.333334e-3f, 8.3333336e-2f
        };
        float z = 1.0f / (x * x);
        float polynomial = 0.0f;
        for (int i = 0; i < 7; ++i) polynomial = polynomial * z + coefficients[i];
        correction = z * polynomial;
    }
    return result + log(x) - 0.5f / x - correction - cotangent;
}
"#;

const TRIGAMMA: &str = r#"
inline float luminal_trigamma(float x) {
    // Here the result is 1/x and subnormal. Build its encoding, because the
    // GPU would flush the quotient.
    if (x > 0x1p126f) {
        return as_type<float>(uint(rint(0x1p23f / (x * 0x1p-126f))));
    }
    float sign = 1.0f;
    float result = 0.0f;
    if (x < 0.5f) {
        sign = -1.0f;
        float sine = sin(M_PI_F * x);
        result -= (M_PI_F * M_PI_F) / (sine * sine);
        x = 1.0f - x;
    }
    for (int i = 0; i < 6; ++i) {
        result += 1.0f / (x * x);
        x += 1.0f;
    }
    float z = 1.0f / (x * x);
    result += (1.0f + 1.0f / (2.0f * x)
        + z * (1.0f / 6.0f - z * (1.0f / 30.0f - z * (1.0f / 42.0f)))) / x;
    return sign * result;
}
"#;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PolygammaFunctional {
    pub order: i64,
}

impl OpSlotNames for PolygammaFunctional {
    fn operand_name(&self, operand: usize) -> String {
        match operand {
            0 => "input".to_string(),
            _ => format!("in{operand}"),
        }
    }
}

impl BufferTensorIrOp for PolygammaFunctional {
    fn label(&self) -> &str {
        "PolygammaFunctionalGeneric"
    }
}

impl Bufferizable for PolygammaFunctional {}

impl ToDps for PolygammaFunctional {
    fn to_dps(&self) -> Option<Box<dyn LayoutIrOp>> {
        Some(Box::new(PolygammaFunctionalDps { order: self.order }))
    }
}

impl LayoutIrOp for PolygammaFunctional {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PolygammaFunctionalDps {
    pub order: i64,
}

impl OpSlotNames for PolygammaFunctionalDps {
    fn operand_name(&self, operand: usize) -> String {
        match operand {
            0 => "input".to_string(),
            1 => "dest0".to_string(),
            _ => format!("in{operand}"),
        }
    }
}

impl BufferTensorIrOp for PolygammaFunctionalDps {
    fn runtime_interface(&self) -> Option<&dyn std::any::Any> {
        Some(crate::MetalOpInterface::kernel::<Self>())
    }

    fn label(&self) -> &str {
        "PolygammaFunctionalGeneric"
    }

    fn operand_reads_memory(&self, operand: usize) -> bool {
        operand != 1 // dest0 is write-only
    }
}

impl Bufferizable for PolygammaFunctionalDps {
    fn alias_info(&self) -> Vec<AliasInfo> {
        vec![AliasInfo {
            operand: 1,
            result: 0,
            sharing: Sharing::Must,
        }]
    }
}

impl ToDps for PolygammaFunctionalDps {
    fn to_dps(&self) -> Option<Box<dyn LayoutIrOp>> {
        None
    }
}

impl LayoutIrOp for PolygammaFunctionalDps {}

impl KernelOp for PolygammaFunctionalDps {
    fn codegen(&self, ctx: &CodegenCtx) -> Result<Vec<KernelSource>> {
        let (function, helper) = match self.order {
            0 => ("luminal_digamma", DIGAMMA),
            1 => ("luminal_trigamma", TRIGAMMA),
            order => bail!("Metal has no faithful polygamma kernel for order {order}"),
        };
        let mut kernels = unary_float(ctx, function)?;
        for kernel in &mut kernels {
            kernel.source.insert_str(0, helper);
        }
        Ok(kernels)
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct PolygammaFunctionalMatcher;

impl OpMatcher for PolygammaFunctionalMatcher {
    fn egglog_constructor(&self) -> &'static str {
        "LayoutTensorOpPolygammaFunctionalGeneric"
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
        &[("order", 1), ("out_layout", 2)]
    }

    fn extract(&self, site: &ExtractionSite<'_>) -> Box<dyn LayoutIrOp> {
        Box::new(PolygammaFunctional {
            order: site.child_i64(1),
        })
    }
}

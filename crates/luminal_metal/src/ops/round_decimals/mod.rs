use luminal::buffer_tensor_ir::{BufferTensorIrOp, OpSlotNames};
use luminal::layout_ir::{
    AliasInfo, Bufferizable, ExtractionSite, LayoutIrOp, OpMatcher, Sharing, ToDps,
};

use crate::kernels::{CodegenCtx, KernelOp, KernelSource, unary_float};
use anyhow::Result;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RoundDecimalsFunctional {
    pub decimals: i64,
}

impl OpSlotNames for RoundDecimalsFunctional {
    fn operand_name(&self, operand: usize) -> String {
        match operand {
            0 => "input".to_string(),
            _ => format!("in{operand}"),
        }
    }
}

impl BufferTensorIrOp for RoundDecimalsFunctional {
    fn label(&self) -> &str {
        "RoundDecimalsFunctionalGeneric"
    }
}

impl Bufferizable for RoundDecimalsFunctional {}

impl ToDps for RoundDecimalsFunctional {
    fn to_dps(&self) -> Option<Box<dyn LayoutIrOp>> {
        Some(Box::new(RoundDecimalsFunctionalDps {
            decimals: self.decimals,
        }))
    }
}

impl LayoutIrOp for RoundDecimalsFunctional {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RoundDecimalsFunctionalDps {
    pub decimals: i64,
}

impl OpSlotNames for RoundDecimalsFunctionalDps {
    fn operand_name(&self, operand: usize) -> String {
        match operand {
            0 => "input".to_string(),
            1 => "dest0".to_string(),
            _ => format!("in{operand}"),
        }
    }
}

impl BufferTensorIrOp for RoundDecimalsFunctionalDps {
    fn runtime_interface(&self) -> Option<&dyn std::any::Any> {
        Some(crate::MetalOpInterface::kernel::<Self>())
    }

    fn label(&self) -> &str {
        "RoundDecimalsFunctionalGeneric"
    }

    fn operand_reads_memory(&self, operand: usize) -> bool {
        operand != 1 // dest0 is write-only
    }
}

impl Bufferizable for RoundDecimalsFunctionalDps {
    fn alias_info(&self) -> Vec<AliasInfo> {
        vec![AliasInfo {
            operand: 1,
            result: 0,
            sharing: Sharing::Must,
        }]
    }
}

impl ToDps for RoundDecimalsFunctionalDps {
    fn to_dps(&self) -> Option<Box<dyn LayoutIrOp>> {
        None
    }
}

impl LayoutIrOp for RoundDecimalsFunctionalDps {}

impl KernelOp for RoundDecimalsFunctionalDps {
    fn codegen(&self, ctx: &CodegenCtx) -> Result<Vec<KernelSource>> {
        let scale = 10.0f32.powf(self.decimals.unsigned_abs() as f32).to_bits();
        let rounded = if self.decimals < 0 {
            "rint(x / scale) * scale"
        } else {
            "rint(x * scale) / scale"
        };
        let mut kernels = unary_float(ctx, "luminal_round_decimals")?;
        for kernel in &mut kernels {
            kernel.source.insert_str(
                0,
                &format!(
                    r#"
inline float luminal_round_decimals(float x) {{
    const float scale = as_type<float>({scale}u);
    return {rounded};
}}
"#
                ),
            );
        }
        Ok(kernels)
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct RoundDecimalsFunctionalMatcher;

impl OpMatcher for RoundDecimalsFunctionalMatcher {
    fn egglog_constructor(&self) -> &'static str {
        "LayoutTensorOpRoundDecimalsFunctionalGeneric"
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
        &[("decimals", 1), ("out_layout", 2)]
    }

    fn extract(&self, site: &ExtractionSite<'_>) -> Box<dyn LayoutIrOp> {
        Box::new(RoundDecimalsFunctional {
            decimals: site.child_i64(1),
        })
    }
}

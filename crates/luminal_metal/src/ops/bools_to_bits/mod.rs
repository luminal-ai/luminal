use luminal::buffer_tensor_ir::{BufferTensorIrOp, OpSlotNames};
use luminal::layout_ir::{
    AliasInfo, Bufferizable, ExtractionSite, LayoutIrOp, OpMatcher, Sharing, ToDps,
};

use crate::kernels::{
    CodegenCtx, Coords, KernelOp, KernelSource, coord_prelude, layout_read_index, numel,
    unsigned_type,
};
use anyhow::{Result, bail, ensure};
use luminal::dtype::PlanDtype;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BoolsToBits {
    pub width: i64,
}

impl OpSlotNames for BoolsToBits {
    fn operand_name(&self, operand: usize) -> String {
        match operand {
            0 => "input".to_string(),
            _ => format!("in{operand}"),
        }
    }
}

impl BufferTensorIrOp for BoolsToBits {
    fn label(&self) -> &str {
        "BoolsToBitsGeneric"
    }
}

impl Bufferizable for BoolsToBits {}

impl ToDps for BoolsToBits {
    fn to_dps(&self) -> Option<Box<dyn LayoutIrOp>> {
        Some(Box::new(BoolsToBitsDps { width: self.width }))
    }
}

impl LayoutIrOp for BoolsToBits {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BoolsToBitsDps {
    pub width: i64,
}

impl OpSlotNames for BoolsToBitsDps {
    fn operand_name(&self, operand: usize) -> String {
        match operand {
            0 => "input".to_string(),
            1 => "dest0".to_string(),
            _ => format!("in{operand}"),
        }
    }
}

impl BufferTensorIrOp for BoolsToBitsDps {
    fn runtime_interface(&self) -> Option<&dyn std::any::Any> {
        Some(crate::MetalOpInterface::kernel::<Self>())
    }

    fn label(&self) -> &str {
        "BoolsToBitsGeneric"
    }

    fn operand_reads_memory(&self, operand: usize) -> bool {
        operand != 1 // dest0 is write-only
    }
}

impl Bufferizable for BoolsToBitsDps {
    fn alias_info(&self) -> Vec<AliasInfo> {
        vec![AliasInfo {
            operand: 1,
            result: 0,
            sharing: Sharing::Must,
        }]
    }
}

impl ToDps for BoolsToBitsDps {
    fn to_dps(&self) -> Option<Box<dyn LayoutIrOp>> {
        None
    }
}

impl LayoutIrOp for BoolsToBitsDps {}

impl KernelOp for BoolsToBitsDps {
    fn codegen(&self, ctx: &CodegenCtx) -> Result<Vec<KernelSource>> {
        let width = usize::try_from(self.width)?;
        let ([input, _dest], [target]) =
            (ctx.operand_dtypes.as_slice(), ctx.dest_dtypes.as_slice())
        else {
            bail!(
                "BoolsToBits expects input + dest, got {} operands",
                ctx.operand_dtypes.len()
            );
        };
        ensure!(
            *input == PlanDtype::Bool && target.egglog_bits() == self.width,
            "BoolsToBits expects Bool input and {width}-bit output, got {input:?} and {target:?}"
        );
        let in_dims = &ctx.operand_dims[0];
        let out_dims = &ctx.dest_dims[0];
        let Some(last) = in_dims.len().checked_sub(1) else {
            bail!("BoolsToBits requires a last axis");
        };
        ensure!(
            out_dims.len() == in_dims.len() && out_dims[..last] == in_dims[..last],
            "BoolsToBits dest extents {out_dims:?} do not pack the last axis of {in_dims:?}"
        );

        let word = unsigned_type(*target)?;
        let n = numel(out_dims);
        let prelude = coord_prelude(out_dims);
        let prefix: String = (0..last)
            .map(|axis| format!("    long a_c{axis} = c{axis};\n"))
            .collect();
        let (chain, idx) = layout_read_index(
            "a",
            ctx.operand_layout(0),
            in_dims,
            Coords::Bound { prefix: "a_c" },
        )?;
        let chain = chain.replace("    ", "        ");
        let source = format!(
            r#"kernel void k(device const uchar* a, device {word}* out, device const long* params, uint gid [[thread_position_in_grid]]) {{
    const ulong n = {n};
    ulong i = gid;
    if (i >= n) return;
{prelude}{prefix}    ulong code = 0;
    for (long lane = 0; lane < {width}; ++lane) {{
        long a_c{last} = c{last} * {width} + lane;
{chain}        code |= (ulong)a[{idx}] << lane;
    }}
    out[i] = ({word})code;
}}"#
        );
        Ok(vec![KernelSource::plain(source, n)])
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct BoolsToBitsMatcher;

impl OpMatcher for BoolsToBitsMatcher {
    fn egglog_constructor(&self) -> &'static str {
        "LayoutTensorOpBoolsToBitsGeneric"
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
        &[("dtype", 1), ("width", 2), ("out_layout", 3)]
    }

    fn extract(&self, site: &ExtractionSite<'_>) -> Box<dyn LayoutIrOp> {
        Box::new(BoolsToBits {
            width: site.child_i64(2),
        })
    }
}

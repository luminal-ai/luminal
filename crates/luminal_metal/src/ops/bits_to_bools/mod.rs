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
pub struct BitsToBools {
    pub width: i64,
}

impl OpSlotNames for BitsToBools {
    fn operand_name(&self, operand: usize) -> String {
        match operand {
            0 => "input".to_string(),
            _ => format!("in{operand}"),
        }
    }
}

impl BufferTensorIrOp for BitsToBools {
    fn label(&self) -> &str {
        "BitsToBoolsGeneric"
    }
}

impl Bufferizable for BitsToBools {}

impl ToDps for BitsToBools {
    fn to_dps(&self) -> Option<Box<dyn LayoutIrOp>> {
        Some(Box::new(BitsToBoolsDps { width: self.width }))
    }
}

impl LayoutIrOp for BitsToBools {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BitsToBoolsDps {
    pub width: i64,
}

impl OpSlotNames for BitsToBoolsDps {
    fn operand_name(&self, operand: usize) -> String {
        match operand {
            0 => "input".to_string(),
            1 => "dest0".to_string(),
            _ => format!("in{operand}"),
        }
    }
}

impl BufferTensorIrOp for BitsToBoolsDps {
    fn runtime_interface(&self) -> Option<&dyn std::any::Any> {
        Some(crate::MetalOpInterface::kernel::<Self>())
    }

    fn label(&self) -> &str {
        "BitsToBoolsGeneric"
    }

    fn operand_reads_memory(&self, operand: usize) -> bool {
        operand != 1 // dest0 is write-only
    }
}

impl Bufferizable for BitsToBoolsDps {
    fn alias_info(&self) -> Vec<AliasInfo> {
        vec![AliasInfo {
            operand: 1,
            result: 0,
            sharing: Sharing::Must,
        }]
    }
}

impl ToDps for BitsToBoolsDps {
    fn to_dps(&self) -> Option<Box<dyn LayoutIrOp>> {
        None
    }
}

impl LayoutIrOp for BitsToBoolsDps {}

impl KernelOp for BitsToBoolsDps {
    fn codegen(&self, ctx: &CodegenCtx) -> Result<Vec<KernelSource>> {
        let width = usize::try_from(self.width)?;
        let [input, _dest] = ctx.operand_dtypes.as_slice() else {
            bail!(
                "BitsToBools expects input + dest, got {} operands",
                ctx.operand_dtypes.len()
            );
        };
        ensure!(
            input.egglog_bits() == self.width && ctx.dest_dtypes == [PlanDtype::Bool],
            "BitsToBools expects {width}-bit input and Bool output, got {input:?} and {:?}",
            ctx.dest_dtypes
        );
        let in_dims = &ctx.operand_dims[0];
        let out_dims = &ctx.dest_dims[0];
        ensure!(
            out_dims.len() == in_dims.len() + 1
                && out_dims[..in_dims.len()] == in_dims[..]
                && out_dims[in_dims.len()].literal() == Some(width),
            "BitsToBools dest extents {out_dims:?} do not append {width} bits to {in_dims:?}"
        );

        // Read as integers, so signed zeros and NaN payloads stay intact.
        let word = unsigned_type(*input)?;
        let n = numel(out_dims);
        let prelude = coord_prelude(out_dims);
        let (chain, idx) = layout_read_index(
            "a",
            ctx.operand_layout(0),
            in_dims,
            Coords::Bound { prefix: "c" },
        )?;
        let source = format!(
            r#"kernel void k(device const {word}* a, device uchar* out, device const long* params, uint gid [[thread_position_in_grid]]) {{
    const ulong n = {n};
    ulong i = gid;
    if (i >= n) return;
{prelude}{chain}    out[i] = (uchar)((a[{idx}] >> (i % {width})) & 1);
}}"#
        );
        Ok(vec![KernelSource::plain(source, n)])
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct BitsToBoolsMatcher;

impl OpMatcher for BitsToBoolsMatcher {
    fn egglog_constructor(&self) -> &'static str {
        "LayoutTensorOpBitsToBoolsGeneric"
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
        &[("width", 1), ("out_layout", 2)]
    }

    fn extract(&self, site: &ExtractionSite<'_>) -> Box<dyn LayoutIrOp> {
        Box::new(BitsToBools {
            width: site.child_i64(1),
        })
    }
}

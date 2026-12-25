use luminal::buffer_tensor_ir::{BufferTensorIrOp, OpSlotNames};
use luminal::index_expr::{IotaExpr, ParseMemo, parse_int_expr_memo};
use luminal::layout_ir::{
    AliasInfo, Bufferizable, ExtractionSite, LayoutIrOp, OpMatcher, Sharing, ToDps,
};
use luminal::prelude::egraph_serialize;

use crate::kernels::{
    CodegenCtx, Coords, KernelOp, KernelSource, coord_prelude, layout_read_index, lower_expr,
    metal_type, numel,
};
use anyhow::{Result, bail};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexMapApplyMaterialize {
    pub entries: Option<Vec<IotaExpr>>,
}

impl OpSlotNames for IndexMapApplyMaterialize {
    fn operand_name(&self, operand: usize) -> String {
        match operand {
            0 => "input".to_string(),
            _ => format!("in{operand}"),
        }
    }
}

impl BufferTensorIrOp for IndexMapApplyMaterialize {
    fn label(&self) -> &str {
        "IndexMapApplyMaterialize"
    }
}

impl Bufferizable for IndexMapApplyMaterialize {}

impl ToDps for IndexMapApplyMaterialize {
    fn to_dps(&self) -> Option<Box<dyn LayoutIrOp>> {
        Some(Box::new(IndexMapApplyMaterializeDps {
            entries: self.entries.clone(),
        }))
    }
}

impl LayoutIrOp for IndexMapApplyMaterialize {}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexMapApplyMaterializeDps {
    pub entries: Option<Vec<IotaExpr>>,
}

impl OpSlotNames for IndexMapApplyMaterializeDps {
    fn operand_name(&self, operand: usize) -> String {
        match operand {
            0 => "input".to_string(),
            1 => "dest0".to_string(),
            _ => format!("in{operand}"),
        }
    }
}

impl BufferTensorIrOp for IndexMapApplyMaterializeDps {
    fn runtime_interface(&self) -> Option<&dyn std::any::Any> {
        Some(crate::MetalOpInterface::kernel::<Self>())
    }

    fn label(&self) -> &str {
        "IndexMapApplyMaterialize"
    }

    fn operand_reads_memory(&self, operand: usize) -> bool {
        operand != 1 // dest0 is write-only
    }
}

impl Bufferizable for IndexMapApplyMaterializeDps {
    fn alias_info(&self) -> Vec<AliasInfo> {
        vec![AliasInfo {
            operand: 1,
            result: 0,
            sharing: Sharing::Must,
        }]
    }
}

impl ToDps for IndexMapApplyMaterializeDps {
    fn to_dps(&self) -> Option<Box<dyn LayoutIrOp>> {
        None
    }
}

impl LayoutIrOp for IndexMapApplyMaterializeDps {}

impl KernelOp for IndexMapApplyMaterializeDps {
    fn codegen(&self, ctx: &CodegenCtx) -> Result<Vec<KernelSource>> {
        let Some(entries) = &self.entries else {
            bail!("index map beyond the parsed expression subset (fail-closed, as the reference)");
        };
        let parent_dims = &ctx.operand_dims[0];
        let out_dims = &ctx.operand_dims[1];
        if entries.len() != parent_dims.len() {
            bail!(
                "index map arity {} vs parent rank {}",
                entries.len(),
                parent_dims.len()
            );
        }
        let t = metal_type(ctx.operand_dtypes[0])?;
        let to = metal_type(ctx.dest_dtypes[0])?;
        let n = numel(out_dims);
        let prelude = coord_prelude(out_dims);
        // A symbolic parent extent can be 0 at run time inside its declared
        // range; the clamped pad/concat view then computes index -1. An empty
        // parent has no element to read — the select never takes those
        // positions — so the view's value is defined as zero. Positive
        // literal extents are statically non-empty and emit no guard.
        let empty_guard = if parent_dims
            .iter()
            .any(|dim| dim.literal().is_none_or(|v| v == 0))
        {
            format!(
                "    if ({} == 0) {{ out[i] = ({to})0; return; }}\n",
                numel(parent_dims)
            )
        } else {
            String::new()
        };
        let mut body = String::from("    long idx;\n");
        for (k, entry) in entries.iter().enumerate() {
            let value = lower_expr(entry, out_dims.len())?;
            body.push_str(&format!(
                "    idx = {value};\n    long parent_c{k} = idx;\n"
            ));
        }
        let (chain, pidx) = layout_read_index(
            "parent",
            ctx.operand_layout(0),
            parent_dims,
            Coords::Bound { prefix: "parent_c" },
        )?;
        body.push_str(&chain);
        let source = format!(
            r#"kernel void k(device const {t}* parent, device {to}* out, device const long* params, uint gid [[thread_position_in_grid]]) {{
    const ulong n = {n};
    ulong i = gid;
    if (i >= n) return;
{empty_guard}{prelude}{body}    out[i] = parent[{pidx}];
}}"#
        );
        Ok(vec![KernelSource::plain(source, n)])
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct IndexMapApplyMaterializeMatcher;

impl OpMatcher for IndexMapApplyMaterializeMatcher {
    fn egglog_constructor(&self) -> &'static str {
        "LayoutTensorOpIndexMapApplyMaterialize"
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
        &[("index_map", 1), ("shape", 2), ("out_layout", 3)]
    }

    fn extract(&self, site: &ExtractionSite<'_>) -> Box<dyn LayoutIrOp> {
        Box::new(IndexMapApplyMaterialize {
            entries: parse_map_entries(site),
        })
    }
}

fn parse_map_entries(site: &ExtractionSite<'_>) -> Option<Vec<IotaExpr>> {
    let map_class = site.child_class(1);
    let out_shape = site.child_class(2);
    let mut memo = std::collections::HashMap::new();
    for map_node in site.nodes_in_class_value(&map_class, "IndexMapLit") {
        let Some(head) = site.class_of_child(map_node, 0) else {
            continue;
        };
        if let Some(entries) = parse_entry_list(site, &head, 64, &out_shape, &mut memo) {
            return Some(entries);
        }
    }
    None
}

fn parse_entry_list(
    site: &ExtractionSite<'_>,
    class: &egraph_serialize::ClassId,
    depth: usize,
    out_shape: &egraph_serialize::ClassId,
    memo: &mut std::collections::HashMap<egraph_serialize::ClassId, ParseMemo>,
) -> Option<Vec<IotaExpr>> {
    if depth == 0 {
        return None;
    }
    if site
        .nodes_in_class_value(class, "IntExprNil")
        .next()
        .is_some()
    {
        return Some(Vec::new());
    }
    for cons in site.nodes_in_class_value(class, "IntExprCons") {
        let Some(element) = site.class_of_child(cons, 0) else {
            continue;
        };
        let Some(tail) = site.class_of_child(cons, 1) else {
            continue;
        };
        let Some(expr) = parse_int_expr_memo(site, &element, 64, Some(out_shape), memo) else {
            continue;
        };
        if let Some(mut rest) = parse_entry_list(site, &tail, depth - 1, out_shape, memo) {
            rest.insert(0, expr);
            return Some(rest);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::symbolic::Expr;
    use luminal::dtype::PlanDtype;
    use luminal::layouts::{
        BitWidthTerm, DecodedLayout, IntExprTerm, RightMajorContiguousElementLayout, ShapeTerm,
    };

    fn layout(dims: &[Expr]) -> DecodedLayout {
        DecodedLayout::of(
            RightMajorContiguousElementLayout {
                shape: ShapeTerm(dims.iter().map(|d| d.0.clone()).collect()),
                width: BitWidthTerm(32),
            },
            Some(PlanDtype::F32),
        )
    }

    /// operand_info = [parent read, dest write]; one F32 result.
    fn ctx(parent: Vec<Expr>, out: Vec<Expr>) -> CodegenCtx {
        let parent_layout = layout(&parent);
        let out_layout = layout(&out);
        CodegenCtx {
            operand_dims: vec![parent, out.clone()],
            operand_dtypes: vec![PlanDtype::F32; 2],
            dest_dims: vec![out.clone()],
            dest_dtypes: vec![PlanDtype::F32],
            operand_layouts: vec![parent_layout, out_layout],
        }
    }

    fn source(parent: Vec<Expr>, out: Vec<Expr>) -> String {
        let op = IndexMapApplyMaterializeDps {
            entries: Some(vec![IotaExpr::Coord(0)]),
        };
        let launches = op
            .codegen(&ctx(parent, out))
            .expect("materialize codegen succeeds");
        assert_eq!(launches.len(), 1, "materialize is a single-launch op");
        launches.into_iter().next().unwrap().source
    }

    /// Statically non-empty parents keep the kernel they always had: no
    /// empty-parent guard is emitted.
    #[test]
    fn static_parent_emits_no_empty_guard() {
        let source = source(vec![4usize.into()], vec![4usize.into()]);
        assert!(!source.contains("== 0) {"), "unexpected guard:\n{source}");
        assert!(source.contains("out[i] = parent["), "{source}");
    }

    /// A symbolic extent can be 0 at run time inside its declared range, so
    /// the kernel guards the parent read and defines the view as zero.
    #[test]
    fn symbolic_parent_emits_empty_guard() {
        let dim = || Expr(IntExprTerm::Var("s".into()));
        let source = source(vec![dim()], vec![dim()]);
        assert!(
            source.contains("luminal_dim_73")
                && source.contains("== 0) { out[i] = (float)0; return; }"),
            "missing empty-parent guard:\n{source}"
        );
    }
}

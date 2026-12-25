//! Materialize a view: apply an index map to the input and write the
//! gathered elements densely — CUDA-lite's OWN op (ruling 2026-08-17:
//! every runtime owns its executable ops; the shared crate supplies
//! only the IR traits). Same egglog constructor and label as the
//! reference runtime's materialize — assemblies are per-runtime,
//! labels are IR identity — but the structs, matcher, snippets,
//! codegen, and the map-entry parser all live here.

use luminal::buffer_tensor_ir::{BufferTensorIrOp, OpSlotNames};
use luminal::index_expr::{IotaExpr, ParseMemo, parse_int_expr_memo};
use luminal::layout_ir::{
    AliasInfo, Bufferizable, ExtractionSite, LayoutIrOp, OpMatcher, Sharing, ToDps,
};
use luminal::prelude::egraph_serialize;

use crate::kernels::{
    CodegenCtx, Coords, KernelOp, KernelSource, coord_prelude, cuda_type, layout_read_index,
    lower_expr, numel,
};
use anyhow::{Result, bail};

/// `IndexMapApplyMaterialize(input) -> out` — pure dataflow form.
/// Note the label: the egglog name has no `Generic` suffix, so neither
/// does the op.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexMapApplyMaterialize {
    /// The index map, numerically — one full expression tree per PARENT
    /// axis (outermost inward), evaluated at the OUT coordinates.
    /// `None` = entries beyond the parsed expression subset: extraction
    /// stays infallible, and codegen refuses loudly instead.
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

/// Destination-passing form:
/// `IndexMapApplyMaterialize(input: read, dest0: write ↔ out0)`.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct IndexMapApplyMaterializeDps {
    /// See [`IndexMapApplyMaterialize::entries`].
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
        Some(crate::CudaOpInterface::kernel_wire::<Self>())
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

/// The CUDA lowering, colocated with its op. A layout whose read does
/// not simplify to the identity, on
/// operand 0, is a view folded onto the materialize's input — the op's
/// own map application produces the input VALUE's coordinates, and the
/// slot's carried layout then reads ON TOP of them (via
/// [`crate::kernels::layout_read_index`]) down to the residence
/// actually read. The WRITE side (dest0) is no longer fenced here — see
/// the write-fence record in
/// [`crate::kernels::CodegenCtx::from_descriptors`].
impl KernelOp for IndexMapApplyMaterializeDps {
    fn codegen(&self, ctx: &CodegenCtx) -> Result<Vec<KernelSource>> {
        // The dest operand slot is not fenced — see the write-fence record in
        // `kernels::CodegenCtx::from_descriptors`.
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
        let t = cuda_type(ctx.operand_dtypes[0])?;
        let to = cuda_type(ctx.dest_dtypes[0])?;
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
        // ONE body: the op's map lands on the input VALUE's coordinates
        // (`parent_c*`), then the slot's carried layout carries them to the
        // residence. Those coordinates are MAP OUTPUTS, not `i` decomposed,
        // so the parent read is `Coords::Bound` and never simplifies to `i`
        // — for a dense parent it is the row-major sum over `parent_c*`, the
        // same address the hand-written `pflat` accumulator used to compute.
        //
        // Each mapped coordinate was once checked against the parent extent
        // here; no longer — see the NO RUNTIME BOUNDS TRAPS note in
        // `crate::kernels`.
        let mut body = String::from("    long long idx;\n");
        for (k, entry) in entries.iter().enumerate() {
            let value = lower_expr(entry, out_dims.len())?;
            body.push_str(&format!(
                "    idx = {value};\n    long long parent_c{k} = idx;\n"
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
            r#"extern "C" __global__ void k(const {t}* parent, {to}* out, const long long* params) {{
    const unsigned long long n = {n};
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
{empty_guard}{prelude}{body}    out[i] = parent[{pidx}];
}}"#
        );
        Ok(vec![KernelSource::plain(source, n)])
    }
}

/// Matches `LayoutTensorOpIndexMapApplyMaterialize` and produces this
/// runtime's [`IndexMapApplyMaterialize`]. Metadata children:
/// `index_map` at child 1, `shape` at child 2, `out_layout` at child 3.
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

/// Walk the matched term's index-map metadata (child 1) into numeric
/// entries: `IndexMapLit` → cons spine BY E-CLASS. EXISTENTIAL AT
/// EVERY LEVEL (the R8/backtracking doctrine): a saturated map class
/// holds several `IndexMapLit` spellings and a list class several cons
/// spellings, so the parser tries every spelling and takes the first
/// that parses all the way down — all spellings of a class denote the
/// same map, so any parseable one is correct. `None` = no spelling
/// parses — codegen's loud refusal carries the burden, extraction
/// never fails.
fn parse_map_entries(site: &ExtractionSite<'_>) -> Option<Vec<IotaExpr>> {
    let map_class = site.child_class(1);
    // Owner-shape guard: map entries are functions of the op's OUT
    // coordinates (shape metadata at child 2) — see parse_int_expr.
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
            operand_layouts: vec![parent_layout, out_layout.clone()],
            dest_layouts: vec![out_layout],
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

//! `ReferenceRuntime`: the CPU reference executor for logical-SSA
//! bufferized plans (ruling 2026-07-28: lives in luminal; once the path is
//! COMPLETE it replaces `ReferenceRuntime` — not before).
//!
//! Executes a [`BufferIrGraph`] directly: every buffer is a [`TypedBuffer`]
//! sized by ASSIGNMENT LOOKUP (corrected contract, 2026-08-31) — the plan
//! says which tensor a buffer backs, the carried [`DecodedLayout`] is that
//! tensor's elected layout, and allocation is span-of-layout elements in
//! the layout's own dtype. No sizing walk, no voting: every consumer
//! takes the BufferId blindly. Compute nodes dispatch through THIS
//! runtime's kernel registry ([`kernels`]) by concrete op type — ops
//! carry no execution of their own (ruling 2026-08-06), and an op
//! without a kernel here refuses by name. Caller data binds by the
//! numeric `BufferLit` id, the same key `hlir_to_logical` derives from
//! HLIR node indices, so differential tests against `ReferenceRuntime`
//! bind identically on both sides.

use anyhow::{Context, Result, anyhow, ensure};
use luminal::prelude::CompactSnapshotExt;
use petgraph::algo::toposort;
use rustc_hash::FxHashMap;
use std::borrow::Cow;

use crate::typed_buffer::{ReferenceKernelCtx, TypedBuffer};
use luminal::bufferize::{BufferId, BufferIrGraph, BufferNode, OutputBinding};

use luminal::layouts::DecodedLayout;

/// Default live tensor payload and scratch budget (8 GiB), excluding compiler state.
pub const DEFAULT_MEMORY_BUDGET_BYTES: usize = 8 * 1024 * 1024 * 1024;

/// Default per-intermediate allocation ceiling (2 GiB), excluding boundary buffers.
///
/// F32 matrix products use the fused `MatrixMultiplyGeneric` op, which never
/// materializes the `[M, K, N]` product. Other matmuls still lower to a `Mul`
/// with that intermediate, `M * K * N * element_size` bytes, followed by a
/// `ReduceSum`. Above this ceiling, search prunes such a plan and fails with
/// "no candidate genome produced an executable plan after memory pruning".
pub const DEFAULT_MAX_INTERMEDIATE_BYTES: usize = 2 * 1024 * 1024 * 1024;

/// Conservative tensor-payload scratch bound for the unchanged reference
/// kernels. All currently registered kernels either clone operands, allocate
/// index/coordinate columns, or use only rank-sized metadata. This is allocation
/// accounting, never op selection or graph rewriting.
fn kernel_scratch_bytes(label: &str, ctx: &ReferenceKernelCtx) -> Result<usize> {
    let sum = |values: Vec<usize>| {
        values.into_iter().try_fold(0usize, |a, b| {
            a.checked_add(b)
                .ok_or_else(|| anyhow!("kernel scratch size overflow"))
        })
    };
    let mut bytes = sum(ctx.operands.iter().map(TypedBuffer::byte_len).collect())?;
    let n = ctx.operands.first().map_or(0, TypedBuffer::len);
    let out = ctx.dests.first().map_or(0, TypedBuffer::len);
    let extra = match label {
        "IndexMapApplyMaterialize" => out.checked_mul(std::mem::size_of::<usize>()),
        "GatherGeneric" => {
            let columns = sum(ctx.operands.iter().skip(1).map(TypedBuffer::len).collect())?;
            columns.checked_mul(8).and_then(|v| {
                out.checked_mul(std::mem::size_of::<usize>())
                    .and_then(|w| v.checked_add(w))
            })
        }
        "ScatterFunctionalGeneric" => {
            let columns = sum(ctx.operands.iter().skip(2).map(TypedBuffer::len).collect())?;
            let src = ctx.operands.get(1).map_or(0, TypedBuffer::len);
            columns
                .checked_mul(8)
                .and_then(|v| {
                    src.checked_mul(std::mem::size_of::<usize>())
                        .and_then(|w| v.checked_add(w))
                })
                .and_then(|v| v.checked_add(out))
        }
        "CastGeneric" => n.checked_mul(8),
        "AllGather" => Some(ctx.dests.iter().map(TypedBuffer::byte_len).sum()),
        "BitsToBoolsGeneric" | "BoolsToBitsGeneric" | "AndGeneric" | "OrGeneric" | "NotGeneric"
        | "BitsToBoolsView" | "BoolsToBitsView" => Some(0),

        "AddFunctionalGeneric"
        | "HypotFunctionalGeneric"
        | "CeilFunctionalGeneric"
        | "ConstantGeneric"
        | "CosFunctionalGeneric"
        | "DivFunctionalGeneric"
        | "Exp2FunctionalGeneric"
        | "ExpFunctionalGeneric"
        | "FloorFunctionalGeneric"
        | "IotaGeneric"
        | "LessThanGeneric"
        | "Log2FunctionalGeneric"
        | "MatrixMultiplyGeneric"
        | "ModFunctionalGeneric"
        | "MulFunctionalGeneric"
        | "PolygammaFunctionalGeneric"
        | "RecipFunctionalGeneric"
        | "ReduceMaxGeneric"
        | "ReduceSumGeneric"
        | "RoundDecimalsFunctionalGeneric"
        | "RoundFunctionalGeneric"
        | "LeftSequentialScanMax"
        | "LeftSequentialScanProd"
        | "LeftSequentialScanSum"
        | "SelectFunctionalGeneric"
        | "SinFunctionalGeneric"
        | "TanhFunctionalGeneric"
        | "SqrtFunctionalGeneric"
        | "TruncCastGeneric"
        | "RoundingCastGeneric"
        | "TruncDivFunctionalGeneric"
        | "TruncFunctionalGeneric"
        | "TruncRemFunctionalGeneric"
        | "WrappingAddFunctionalGeneric"
        | "WrappingMulFunctionalGeneric"
        | "WrappingReduceSumGeneric"
        | "WrappingLeftSequentialScanSum"
        | "WrappingLeftSequentialScanProd"
        | "BufferAlloc"
        | "BufferFree" => Some(0),
        _ => anyhow::bail!("reference kernel {label} has no scratch allocation bound"),
    }
    .ok_or_else(|| anyhow!("kernel scratch size overflow"))?;
    bytes = bytes
        .checked_add(extra)
        .ok_or_else(|| anyhow!("kernel scratch size overflow"))?;
    Ok(bytes)
}

fn is_storage_marker(op: &dyn luminal::buffer_tensor_ir::BufferTensorIrOp) -> bool {
    op.as_any().is::<luminal::buffer_tensor_ir::BufferAlloc>()
        || op.as_any().is::<luminal::buffer_tensor_ir::BufferFree>()
}

fn reserve_live(live: &mut usize, bytes: usize, budget: usize, peak: &mut usize) -> Result<()> {
    let needed = live
        .checked_add(bytes)
        .ok_or_else(|| anyhow!("live allocation size overflow"))?;
    ensure!(
        needed <= budget,
        "reference live memory budget exceeded: {live} live + {bytes} requested = {needed} bytes, budget={budget}"
    );
    *live = needed;
    *peak = (*peak).max(needed);
    Ok(())
}

fn depth_first_order(
    plan: &BufferIrGraph<DecodedLayout>,
) -> Result<Vec<petgraph::graph::NodeIndex>> {
    toposort(&plan.dag, None).map_err(|_| anyhow!("bufferized plan has a cycle"))?;
    let roots = plan
        .dag
        .node_indices()
        .filter(|i| matches!(plan.dag[*i], BufferNode::BufferOutput { .. }))
        .chain(plan.dag.node_indices());
    let mut done = rustc_hash::FxHashSet::default();
    let mut order = Vec::new();
    for root in roots {
        let mut stack = vec![(root, false)];
        while let Some((node, exiting)) = stack.pop() {
            if done.contains(&node) {
                continue;
            }
            if exiting {
                done.insert(node);
                order.push(node);
            } else {
                stack.push((node, true));
                let mut deps: Vec<_> = plan
                    .dag
                    .neighbors_directed(node, petgraph::Direction::Incoming)
                    .collect();
                deps.sort_by_key(|n| n.index());
                stack.extend(deps.into_iter().rev().map(|n| (n, false)));
            }
        }
    }
    Ok(order)
}

/// The reference backend's implementation inventory, DERIVED from the
/// kernel registry: a matcher's op is claimed iff a kernel bearing its
/// label exists in [`kernels`] (ruling 2026-08-06 — the runtime can
/// neither over-claim, turning kernel gaps into search refusals, nor
/// silently under-claim). Encoding views are explicitly registered metadata
/// operations and fold away during bufferization. Mutating kernels remain
/// outside this runtime's claim set.
pub fn reference_allow_list() -> Vec<&'static str> {
    let implemented: rustc_hash::FxHashSet<&'static str> = crate::kernels::reference_kernels()
        .iter()
        .map(|kernel| kernel.label)
        .collect();
    crate::ops::built_in_matchers()
        .iter()
        .map(|matcher| matcher.egglog_constructor())
        .filter(|constructor| {
            let label = constructor
                .strip_prefix("LayoutTensorOp")
                .unwrap_or(constructor);
            implemented.contains(label)
        })
        .collect()
}

/// What `load` captured from a recorded Graph: the bound program (model
/// text, this runtime's boundary, the post-schedule checks) plus whatever
/// the binding calls accumulate before `search` assembles and saturates.
#[derive(Clone)]
struct NativeSpec {
    bound: crate::bindings::BoundProgram,
    binding_seeds: String,
    ops: Option<Vec<&'static str>>,
}

#[derive(Default)]
pub struct ReferenceRuntime {
    memory_budget_bytes: Option<usize>,
    peak_live_bytes: usize,
    plan: Option<BufferIrGraph<DecodedLayout>>,
    /// Caller-staged data by numeric `BufferLit` id, consumed at `execute`.
    staged: FxHashMap<i64, TypedBuffer>,
    /// Post-execute storage, kept for `get_f32` / `get_bool`.
    storage: FxHashMap<BufferId, TypedBuffer>,
    /// Dense convenience readback for escaped views; output_slot still exposes
    /// the shared backing storage and exact bit layout without a conversion.
    readback: FxHashMap<i64, TypedBuffer>,
    output_boundary_ids: Vec<i64>,
    /// `BufferLit` id → plan buffer, built at `load_plan`.
    lit_index: FxHashMap<i64, BufferId>,
    /// Role-split tensor→buffer maps (the retired-HLIR-keyspace design,
    /// 2026-08-05): `set_data` consults inputs ONLY, `get_*` consults
    /// outputs ONLY. When one tensor is both (an input passed straight
    /// to output), writes stage the input buffer and reads see the
    /// output buffer — two buffers, no ambiguity, no fallback.
    input_buffers: FxHashMap<petgraph::graph::NodeIndex, i64>,
    /// Every buffer a value is bound to as an output. A value bound on
    /// two buffers is read back by buffer, not by tensor.
    output_buffers: FxHashMap<petgraph::graph::NodeIndex, Vec<i64>>,
    /// M3 Step 2 native-ladder state (`load` → bind → `with_ops` → `search`).
    native: Option<NativeSpec>,
    /// The immutable domain of the selected program.
    bounds: luminal::shape::SymbolBounds,
    /// Concrete values for the next invocation.
    dims: luminal::shape::DynMap,
}

impl ReferenceRuntime {
    /// A fresh execution binding for the selected program. No search or data
    /// storage is copied; callers stage their own inputs and dimension values.
    pub fn fork(&self) -> Result<Self> {
        let plan = self
            .plan
            .as_ref()
            .ok_or_else(|| anyhow!("search before fork"))?;
        let mut runtime = Self {
            memory_budget_bytes: self.memory_budget_bytes,
            input_buffers: self.input_buffers.clone(),
            output_buffers: self.output_buffers.clone(),
            output_boundary_ids: self.output_boundary_ids.clone(),
            dims: self.dims.clone(),
            ..Default::default()
        };
        runtime.load_plan(plan.clone(), self.bounds.clone());
        Ok(runtime)
    }

    /// Bound live tensor payloads: staged inputs, live buffers, destinations,
    /// and tensor-sized kernel scratch. Does not include compiler/Python memory.
    pub fn set_memory_budget_bytes(&mut self, bytes: usize) {
        self.memory_budget_bytes = Some(bytes);
    }

    pub fn peak_live_bytes(&self) -> usize {
        self.peak_live_bytes
    }

    /// Register the tensor→buffer role maps from the boundary bindings.
    pub fn stage_bindings(
        &mut self,
        inputs: &[crate::bindings::Bound],
        outputs: &[crate::bindings::Bound],
    ) {
        self.input_buffers = inputs.iter().map(|b| (b.value, b.buffer)).collect();
        self.output_buffers.clear();
        self.output_boundary_ids = outputs.iter().map(|b| b.buffer).collect();
        for bound in outputs {
            self.output_buffers
                .entry(bound.value)
                .or_default()
                .push(bound.buffer);
        }
    }

    /// Load a plan for execution.
    ///
    /// CORRECTION 7, and OPTION B's answer to it. A plan built by this
    /// runtime's own `search` needs nothing else: the runtime owns the
    /// recorder, the e-graph and the elections, so it knew every boundary
    /// binding and every layout before it called `bufferize`. An
    /// EXTERNALLY LOADED or HAND-BUILT plan has no such runtime behind it,
    /// and the corrected contract requires that the boundary/layout
    /// knowledge be supplied explicitly, with a loud bail when absent and
    /// never a guess.
    ///
    /// Under Option B that argument is already in the plan, so this
    /// signature stays one-argument: `Buffer::layout` carries every
    /// backed tensor's elected layout (span + dtype ⇒ allocation) and
    /// `OutputBinding::layout` carries every delivery's. The "loud bail
    /// when absent" lives at USE: `execute` refuses a buffer whose layout
    /// has no literal span or no dtype fact, naming the buffer and the
    /// tensor it backs. Nothing is defaulted.
    ///
    /// Boundary bindings likewise ride the plan: `Buffer::lit` is the
    /// numeric `BufferLit` key caller data binds by, indexed here.
    pub fn load_plan(
        &mut self,
        plan: BufferIrGraph<DecodedLayout>,
        bounds: luminal::shape::SymbolBounds,
    ) {
        self.bounds = bounds;
        self.lit_index = plan
            .buffers
            .values()
            .filter_map(|buffer| buffer.lit.map(|lit| (lit, buffer.id.clone())))
            .collect();
        self.plan = Some(plan);
        self.storage.clear();
        self.readback.clear();
    }

    /// LOAD a recorded graph under the default binding: every input on
    /// its own read-only buffer, every leaf on its own read-write buffer.
    pub fn load(graph: &luminal::graph::Graph) -> Result<Self> {
        Self::load_with(
            graph,
            crate::bindings::ReferenceBindings::leaves(&graph.logical),
        )
    }

    /// LOAD a recorded graph under the caller's binding — which values
    /// enter and leave through which buffers. The tensor→buffer maps are
    /// live from here, so `set_data` needs no search first.
    pub fn load_with(
        graph: &luminal::graph::Graph,
        bindings: crate::bindings::ReferenceBindings,
    ) -> Result<Self> {
        let bound = bindings
            .bind(&graph.logical)
            .map_err(|reason| anyhow!("load refused: {reason}"))?;
        let mut runtime = Self::default();
        runtime.stage_bindings(&bound.inputs, &bound.outputs);
        runtime.native = Some(NativeSpec {
            bound,
            binding_seeds: String::new(),
            ops: None,
        });
        Ok(runtime)
    }

    /// Set a dimension for the next invocation. This does not change bounds.
    pub fn set_dim(&mut self, dim: impl Into<luminal::shape::Symbol>, value: usize) {
        self.dims.insert(dim.into(), value);
    }

    pub fn bounds(&self) -> &luminal::shape::SymbolBounds {
        &self.bounds
    }

    /// The selected plan: what `search` chose, or what was loaded, including
    /// collective operation metadata. For inspection and rendering.
    pub fn plan(&self) -> Option<&BufferIrGraph<DecodedLayout>> {
        self.plan.as_ref()
    }

    /// Serialize one selected program in declaration-order boundary slots.
    pub fn serialize_compiled(
        &self,
        inputs: &[petgraph::graph::NodeIndex],
        outputs: &[i64],
    ) -> Result<Vec<u8>> {
        crate::compiled_artifact::serialize(&crate::compiled_artifact::CompiledProgram {
            bounds: self.bounds.clone(),
            input_buffers: inputs
                .iter()
                .map(|id| {
                    self.input_buffers
                        .get(id)
                        .copied()
                        .ok_or_else(|| anyhow!("input {id:?} has no boundary binding"))
                })
                .collect::<Result<_>>()?,
            output_buffers: outputs.to_vec(),
            plan: self
                .plan
                .as_ref()
                .ok_or_else(|| anyhow!("no selected plan"))?
                .clone(),
        })
    }

    /// Load one compiled program without saturation or profiling.
    pub fn deserialize_compiled(
        &mut self,
        bytes: &[u8],
        inputs: &[petgraph::graph::NodeIndex],
        outputs: &[petgraph::graph::NodeIndex],
        memory_budget_bytes: usize,
    ) -> Result<Vec<i64>> {
        let program = crate::compiled_artifact::deserialize(bytes)?;
        ensure!(
            program.input_buffers.len() == inputs.len()
                && program.output_buffers.len() == outputs.len(),
            "reference artifact boundary arity differs from local translation"
        );
        let input_bindings: Vec<_> = inputs
            .iter()
            .zip(&program.input_buffers)
            .map(|(&value, &buffer)| crate::bindings::Bound { value, buffer })
            .collect();
        let output_bindings: Vec<_> = outputs
            .iter()
            .zip(&program.output_buffers)
            .map(|(&value, &buffer)| crate::bindings::Bound { value, buffer })
            .collect();
        self.stage_bindings(&input_bindings, &output_bindings);
        self.set_memory_budget_bytes(memory_budget_bytes);
        self.native = None;
        self.load_plan(program.plan, program.bounds);
        Ok(program.output_buffers)
    }

    /// BINDING: declare an Int input tensor's VALUE range (typed-buffers
    /// landing D). Ints are non-wrapping, so plain Int arithmetic only
    /// implements under value-bounds proofs — for arithmetic over
    /// caller data the proof starts here, with the caller declaring
    /// what the data can hold (token ids in [0, vocab), etc.). Bounds
    /// facts, never pins: the lattice tightens monotonically.
    pub fn bind_value_range(
        &mut self,
        tensor: petgraph::graph::NodeIndex,
        lower: i64,
        upper: i64,
    ) -> Result<()> {
        let spec = self
            .native
            .as_mut()
            .ok_or_else(|| anyhow!("bind before load"))?;
        anyhow::ensure!(lower <= upper, "empty value range [{lower}, {upper}]");
        let name = spec
            .bound
            .inputs
            .iter()
            .find(|bound| bound.value == tensor)
            .and_then(|bound| spec.bound.let_names.get(&bound.value).cloned())
            .ok_or_else(|| anyhow!("tensor {tensor:?} is not a bound input"))?;
        spec.binding_seeds.push_str(&format!(
            "(set (value-lower-bound-constant-of {name}) (bigint {lower}))
             (set (value-upper-bound-constant-of {name}) (bigint {upper}))
"
        ));
        Ok(())
    }

    /// The ALLOWABLE-OPS inventory for this runtime (per-runtime API,
    /// deliberately unstandardized — ruling 2026-07-30).
    pub fn with_ops(&mut self, ops: Vec<&'static str>) -> Result<()> {
        let spec = self
            .native
            .as_mut()
            .ok_or_else(|| anyhow!("with_ops before load"))?;
        spec.ops = Some(ops);
        Ok(())
    }

    /// Compile without executing the program. Use this for collective graphs:
    /// rank-local autotuning cannot safely run distributed operations.
    pub fn compile(
        &mut self,
        bounds: &luminal::shape::SymbolBounds,
        dims: &luminal::shape::DynMap,
    ) -> Result<()> {
        bounds.validate_values(dims)?;
        let spec = self
            .native
            .as_ref()
            .ok_or_else(|| anyhow!("load before compile"))?
            .clone();
        bounds.validate_symbols(&luminal::shape::program_dimensions(&format!(
            "{}{}",
            spec.bound.prefix, spec.bound.post_checks
        ))?)?;
        let seeds = format!("{}{}", spec.binding_seeds, bounds.egglog_seeds());
        let text = format!(
            "{}\n{}",
            crate::assembled_program(),
            spec.bound.text_with_seeds(&seeds)
        );
        let mut egraph = luminal::egglog_snippet::new_egraph();
        egraph.parse_and_run_program(None, &text)?;
        crate::decoder_registry().check(&egraph)?;
        let snapshot = egraph.serialize_compact_filtered(|_| true);
        let allow = spec
            .ops
            .unwrap_or_else(crate::runtime::reference_allow_list);
        let plan = luminal::collective::compile_first(
            &snapshot,
            crate::decoder_registry(),
            &crate::ops::built_in_matchers(),
            &allow,
        )?;
        self.load_plan(plan, bounds.clone());
        self.dims = dims.clone();
        Ok(())
    }

    /// SEARCH: one saturation to fixpoint discovers the implementations;
    /// selection then prices every candidate by EXECUTING its bufferized
    /// plan on this runtime with the given data; the winner loads.
    pub fn search(
        &mut self,
        bounds: &luminal::shape::SymbolBounds,
        profile_dims: &luminal::shape::DynMap,
        input_data: &FxHashMap<petgraph::graph::NodeIndex, TypedBuffer>,
        options: &crate::search::CompileOptions,
    ) -> Result<crate::search::SearchOutcome> {
        let spec = self
            .native
            .as_ref()
            .ok_or_else(|| anyhow!("search before load"))?
            .clone();
        bounds.validate_symbols(&luminal::shape::program_dimensions(&format!(
            "{}{}",
            spec.bound.prefix, spec.bound.post_checks
        ))?)?;
        bounds.validate_values(profile_dims)?;
        let seeds = format!("{}{}", spec.binding_seeds, bounds.egglog_seeds());
        let program = crate::search::SearchProgram {
            text: spec.bound.text_with_seeds(&seeds),
            inputs: spec.bound.inputs.clone(),
            outputs: spec.bound.outputs.clone(),
        };
        let full = format!("{}\n\n{}", crate::assembled_program(), program.text);
        let mut egraph = luminal::egglog_snippet::new_egraph();
        let saturation_start = std::time::Instant::now();
        if let Err(err) = egraph.parse_and_run_program(None, &full) {
            // NAME THE DOOR (ruling 2026-08-13): a failed authoring
            // contract must never surface as a bare saturation error.
            // Re-saturate WITHOUT the checks, then run each labeled
            // check alone to isolate the culprits — the label carries
            // what failed and how to unblock it. (Failure path only;
            // the green path pays nothing.)
            let unchecked = format!(
                "{}\n\n{}",
                crate::assembled_program(),
                spec.bound.text_unchecked_with_seeds(&seeds)
            );
            let mut probe = luminal::egglog_snippet::new_egraph();
            if probe.parse_and_run_program(None, &unchecked).is_ok() {
                let mut failed: Vec<&str> = Vec::new();
                for (label, text) in &spec.bound.labeled_checks {
                    if probe.parse_and_run_program(None, text).is_err() {
                        failed.push(label);
                    }
                }
                if !failed.is_empty() {
                    return Err(anyhow!(
                        "shape contracts failed:\n  - {}",
                        failed.join("\n  - ")
                    ));
                }
            }
            return Err(anyhow!("native saturation failed: {err}"));
        }
        crate::search::check_interrupt()?;
        // THE ASSEMBLY TRIPWIRE: every constructor of a decoded sort in
        // this program has exactly one decoder, checked against the LIVE
        // schema before anything reads a serialized class.
        crate::decoder_registry().check(&egraph)?;
        let saturation_nanos = saturation_start.elapsed().as_nanos();
        let serialize_start = std::time::Instant::now();
        let mut serialized = egraph.serialize_compact_filtered(|_| true);
        let serialize_nanos = serialize_start.elapsed().as_nanos();
        ensure!(
            !serialized
                .nodes
                .values()
                .any(|n| n.op == "LogicalAllGather"),
            "AllGather graphs require compile(), not rank-local autotuning"
        );
        let mut outcome = crate::search::search_implementations_with_ops(
            &mut serialized,
            &program,
            input_data,
            profile_dims,
            bounds,
            options,
            spec.ops,
        )?;
        outcome.timings.saturation_nanos = saturation_nanos;
        outcome.timings.serialize_nanos = serialize_nanos;
        if options.keep_egraph {
            outcome.egraph = Some(serialized);
        }
        self.stage_bindings(&program.inputs, &program.outputs);
        self.load_plan(outcome.best_plan.clone(), bounds.clone());
        self.dims = profile_dims.clone();
        self.set_memory_budget_bytes(options.memory_budget_bytes);
        Ok(outcome)
    }

    /// Stage caller data for an INPUT tensor — TYPED (2026-08-11): the
    /// payload's variant must match the buffer's dtype at execute;
    /// there is no conversion at this boundary, ever. `Vec<f32>`,
    /// `Vec<i32>`, and `Vec<i64>` convert via `From`; boolean data must
    /// come through the validated [`TypedBuffer::bool8`] constructor.
    /// Loud if the tensor is not a bound input of the loaded program.
    pub fn set_data(&mut self, tensor: petgraph::graph::NodeIndex, data: impl Into<TypedBuffer>) {
        let buffer = *self
            .input_buffers
            .get(&tensor)
            .unwrap_or_else(|| panic!("tensor {tensor:?} is not a bound input"));
        self.staged.insert(buffer, data.into());
    }

    /// Buffer-id staging for search internals (the slots carry the ids).
    pub fn set_data_buffer(&mut self, buffer: i64, data: impl Into<TypedBuffer>) {
        self.staged.insert(buffer, data.into());
    }

    pub fn execute(&mut self) -> Result<()> {
        self.bounds.validate_values(&self.dims)?;
        let plan = self
            .plan
            .as_ref()
            .ok_or_else(|| anyhow!("no plan loaded"))?;

        // ESCAPE GUARD (ruling 2026-08-27): an output slot's backing
        // storage must SURVIVE the call — FreedBy::Caller, whatever the
        // owner. FreedBy::Program backing an output means the caller
        // would receive bytes the program destroys: minted non-escaping
        // storage (Owner::System) and DONATED boundary storage
        // (Owner::Caller — validate()'s donated arm forbids exactly this
        // plan shape) alike. The pre-lowering certificate rejects such
        // plans, but hand-built / load_plan plans never pass through it —
        // so the executor re-checks, loudly.
        for node in plan.dag.node_weights() {
            if let BufferNode::BufferOutput { slots } = node {
                for slot in slots {
                    let Some(buffer) = plan.buffers.get(&slot.buffer) else {
                        anyhow::bail!(
                            "output slot {} names unknown buffer {:?}",
                            slot.index,
                            slot.buffer
                        );
                    };
                    ensure!(
                        buffer.freed_by == luminal::layout_ir::FreedBy::Caller,
                        "output slot {} is backed by NON-ESCAPING buffer {} \
                         (FreedBy::Program, {:?}-owned) — escaped output storage \
                         must be FreedBy::Caller; refusing to hand the caller bytes \
                         the program destroys",
                        slot.index,
                        buffer.label,
                        buffer.owner,
                    );
                }
            }
        }

        // Evaluate all geometry and dtype contracts without allocating tensor
        // payloads. A depth-first walk of prerequisites retains every DAG edge,
        // including WAR anti-dependencies and effects.
        let order = depth_first_order(plan)?;
        let mut geometry = FxHashMap::default();
        for (id, buffer) in &plan.buffers {
            let numel = buffer.layout.span_with(&self.dims)?;
            let dtype = buffer
                .layout
                .dtype
                .ok_or_else(|| anyhow!("buffer {} has no dtype", buffer.label))?;
            let empty = TypedBuffer::zeroed(dtype, 0)?;
            let bytes = numel
                .checked_mul(empty.element_bytes())
                .ok_or_else(|| anyhow!("buffer {} size overflow", buffer.label))?;
            geometry.insert(id.clone(), (numel, dtype, bytes, empty.type_name()));
        }
        let mut outputs = rustc_hash::FxHashSet::default();
        let mut last_use = FxHashMap::default();
        let mut storage: FxHashMap<BufferId, Cow<'_, TypedBuffer>> = FxHashMap::default();
        for (step, index) in order.iter().enumerate() {
            match &plan.dag[*index] {
                BufferNode::BufferInput { slots } => {
                    for slot in slots {
                        let buffer = &plan.buffers[&slot.buffer];
                        let data = buffer
                            .lit
                            .and_then(|lit| self.staged.get(&lit))
                            .ok_or_else(|| {
                                anyhow!("input buffer {} was never set_data", buffer.label)
                            })?;
                        let (numel, _, _, name) = geometry[&slot.buffer];
                        ensure!(
                            data.len() == numel,
                            "staged data for {} has {} elements, buffer holds {numel}",
                            buffer.label,
                            data.len()
                        );
                        ensure!(
                            data.type_name() == name,
                            "buffer {} expects {name}; staged {} data is the wrong type (staging never converts)",
                            buffer.label,
                            data.type_name()
                        );
                        storage.insert(slot.buffer.clone(), Cow::Borrowed(data));
                        last_use.insert(slot.buffer.clone(), step);
                    }
                }
                BufferNode::BufferOutput { slots } => {
                    outputs.extend(slots.iter().map(|slot| slot.buffer.clone()));
                    for slot in slots {
                        last_use.insert(slot.buffer.clone(), step);
                    }
                }
                BufferNode::Compute {
                    op, reads, writes, ..
                } => {
                    if is_storage_marker(op.as_ref()) || crate::ops::is_bit_view(op.as_ref()) {
                        continue;
                    }
                    for id in reads
                        .iter()
                        .enumerate()
                        .filter(|(k, _)| op.operand_reads_memory(*k))
                        .map(|(_, id)| id)
                        .chain(writes)
                    {
                        last_use.insert(id.clone(), step);
                    }
                }
                BufferNode::BufferCopy { src, dst, .. }
                | BufferNode::BufferCopyValue { src, dst, .. } => {
                    last_use.insert(src.clone(), step);
                    last_use.insert(dst.clone(), step);
                }
            }
        }
        let mut releases: Vec<Vec<BufferId>> = vec![Vec::new(); order.len()];
        for (id, step) in last_use {
            if !outputs.contains(&id) {
                releases[step].push(id);
            }
        }
        let budget = self
            .memory_budget_bytes
            .unwrap_or(DEFAULT_MEMORY_BUDGET_BYTES);
        let staged_bytes = self.staged.values().try_fold(0usize, |n, data| {
            n.checked_add(data.byte_len())
                .ok_or_else(|| anyhow!("staged byte count overflow"))
        })?;
        ensure!(
            staged_bytes <= budget,
            "reference live memory budget exceeded: staged inputs require {staged_bytes} bytes, budget={budget}"
        );
        // Old outputs are invalidated on execution; keeping them would double
        // storage across calls. Inputs remain borrowed from self.staged.
        self.storage.clear();
        self.readback.clear();
        let mut live = staged_bytes;
        self.peak_live_bytes = live;
        for (step, index) in order.into_iter().enumerate() {
            crate::search::check_interrupt()?;
            match &plan.dag[index] {
                BufferNode::BufferInput { .. } | BufferNode::BufferOutput { .. } => {}
                BufferNode::BufferCopy { src, dst, .. }
                | BufferNode::BufferCopyValue { src, dst, .. } => {
                    let value_layout = plan.dag[index].copy_value_layout();
                    let source = storage
                        .get(src)
                        .ok_or_else(|| anyhow!("copy reads missing buffer"))?;
                    let (n, dtype, bytes, name) = geometry[dst];
                    ensure!(source.type_name() == name, "copy dtype mismatch");
                    let copy = if let Some(layout) = value_layout {
                        ensure!(layout.dtype == Some(dtype), "value copy dtype mismatch");
                        let count = layout.span_with(&self.dims)?;
                        let mut target = if let Some(target) = storage.get(dst) {
                            target.as_ref().clone()
                        } else {
                            TypedBuffer::zeroed(dtype, n)?
                        };
                        target.copy_prefix_from(source, count)?;
                        target
                    } else {
                        ensure!(source.len() == n, "copy length mismatch");
                        source.as_ref().clone()
                    };
                    reserve_live(&mut live, bytes, budget, &mut self.peak_live_bytes)?;
                    if let Some(Cow::Owned(old)) = storage.insert(dst.clone(), Cow::Owned(copy)) {
                        live -= old.byte_len();
                    }
                }
                BufferNode::Compute { op, .. }
                    if is_storage_marker(op.as_ref()) || crate::ops::is_bit_view(op.as_ref()) =>
                {
                    // Allocation/free nodes retain their ordering edges. Physical
                    // storage is allocated at the writer and freed at last use.
                }
                BufferNode::Compute {
                    op,
                    reads,
                    writes,
                    operand_info,
                    result_info,
                    ..
                } => {
                    for (i, slot) in result_info.iter().enumerate() {
                        if op.result_writes_memory(i) {
                            ensure!(
                                slot.layout
                                    .has::<luminal::layouts::RightMajorContiguousElementLayout>(),
                                "{} cannot write a noncanonical reference layout",
                                op.label()
                            );
                        }
                    }
                    let mut operands: Vec<TypedBuffer> = Vec::with_capacity(reads.len());
                    let mut restore = Vec::with_capacity(reads.len());
                    let mut taken: FxHashMap<BufferId, usize> = FxHashMap::default();
                    let mut operand_dims = Vec::with_capacity(reads.len());
                    for (k, id) in reads.iter().enumerate() {
                        let slot = operand_info.get(k).ok_or_else(|| {
                            anyhow!("{} operand {k} lacks its slot descriptor", op.label())
                        })?;
                        if op.operand_reads_memory(k) {
                            if slot.layout != plan.buffers[id].layout
                                || !slot
                                    .layout
                                    .has::<luminal::layouts::RightMajorContiguousElementLayout>()
                            {
                                let source = if let Some(first) = taken.get(id) {
                                    &operands[*first]
                                } else {
                                    storage
                                        .get(id)
                                        .ok_or_else(|| {
                                            anyhow!("bit view backing storage is missing")
                                        })?
                                        .as_ref()
                                };
                                let dtype = slot
                                    .layout
                                    .dtype
                                    .ok_or_else(|| anyhow!("bit view has no dtype"))?;
                                let count = slot
                                    .layout
                                    .extents_with(&self.dims)?
                                    .into_iter()
                                    .try_fold(1usize, |a, b| {
                                        a.checked_mul(b)
                                            .ok_or_else(|| anyhow!("bit view volume overflow"))
                                    })?;
                                let bytes = count
                                    .checked_mul(usize::try_from(dtype.egglog_bits())?.div_ceil(8))
                                    .ok_or_else(|| anyhow!("bit view allocation overflow"))?;
                                reserve_live(&mut live, bytes, budget, &mut self.peak_live_bytes)?;
                                let owner = geometry[id].1;
                                operands.push(crate::bit_encoding::read_view(
                                    source,
                                    owner,
                                    &slot.layout,
                                    &self.dims,
                                )?);
                                restore.push(None);
                            } else if let Some(&first) = taken.get(id) {
                                reserve_live(
                                    &mut live,
                                    operands[first].byte_len(),
                                    budget,
                                    &mut self.peak_live_bytes,
                                )?;
                                operands.push(operands[first].clone());
                                restore.push(None);
                            } else {
                                let data = storage.remove(id).ok_or_else(|| {
                                    anyhow!("{} reads missing buffer {id:?}", op.label())
                                })?;
                                let borrowed = match &data {
                                    Cow::Borrowed(data) => {
                                        reserve_live(
                                            &mut live,
                                            data.byte_len(),
                                            budget,
                                            &mut self.peak_live_bytes,
                                        )?;
                                        Some(*data)
                                    }
                                    Cow::Owned(_) => None,
                                };
                                taken.insert(id.clone(), operands.len());
                                operands.push(data.into_owned());
                                restore.push(Some((id.clone(), borrowed)));
                            }
                        } else {
                            operands.push(TypedBuffer::F32(Vec::new()));
                            restore.push(None);
                        }
                        operand_dims.push(slot.layout.extents_with(&self.dims)?);
                    }
                    let mut dests = Vec::with_capacity(writes.len());
                    for id in writes {
                        let (n, dtype, bytes, _) = geometry[id];
                        reserve_live(&mut live, bytes, budget, &mut self.peak_live_bytes)?;
                        dests.push(TypedBuffer::zeroed(dtype, n)?);
                    }
                    let mut ctx = ReferenceKernelCtx {
                        operands,
                        operand_dims,
                        dests,
                        dims: self.dims.clone(),
                    };
                    // Kernels keep their existing owned-buffer ABI and bodies.
                    // Reserve a conservative bound for their tensor-sized
                    // scratch before entering them; metadata is not payload.
                    let scratch = kernel_scratch_bytes(op.label(), &ctx)?;
                    reserve_live(&mut live, scratch, budget, &mut self.peak_live_bytes)?;
                    let kernel = crate::kernels::kernel_for(op.as_ref())
                        .ok_or_else(|| anyhow!("no reference kernel for {}", op.label()))?;
                    (kernel.execute)(op.as_ref(), &mut ctx)
                        .with_context(|| format!("executing {}", op.label()))?;
                    live -= scratch;
                    let ReferenceKernelCtx {
                        operands,
                        dests: results,
                        ..
                    } = ctx;
                    for (data, slot) in operands.into_iter().zip(restore) {
                        match slot {
                            Some((id, None)) => {
                                storage.insert(id, Cow::Owned(data));
                            }
                            Some((id, Some(original))) => {
                                live -= data.byte_len();
                                storage.insert(id, Cow::Borrowed(original));
                            }
                            None => {
                                live -= data.byte_len();
                            }
                        }
                    }
                    for (id, data) in writes.iter().zip(results) {
                        if let Some(Cow::Owned(old)) = storage.insert(id.clone(), Cow::Owned(data))
                        {
                            live -= old.byte_len();
                        }
                    }
                }
            }
            for id in &releases[step] {
                if let Some(Cow::Owned(data)) = storage.remove(id) {
                    live -= data.byte_len();
                }
            }
        }
        let mut result = FxHashMap::default();
        for id in outputs {
            let data = storage
                .remove(&id)
                .ok_or_else(|| anyhow!("output buffer {id:?} was not produced"))?;
            // A passthrough output borrowed from staging needs an owned copy.
            if let Cow::Borrowed(data) = &data {
                reserve_live(
                    &mut live,
                    data.byte_len(),
                    budget,
                    &mut self.peak_live_bytes,
                )?;
            }
            result.insert(id, data.into_owned());
        }
        // Legacy get_* promises dense typed values. An escaped view's buffer
        // may have another dtype, so honor its output descriptor explicitly.
        // The backing buffer remains available unchanged through output_slot.
        for node in plan.dag.node_weights() {
            if let BufferNode::BufferOutput { slots } = node {
                for slot in slots {
                    if let Some(&boundary) = self.output_boundary_ids.get(slot.index) {
                        let owner = &plan.buffers[&slot.buffer];
                        if owner.lit != Some(boundary) || slot.layout != owner.layout {
                            let dtype = slot
                                .layout
                                .dtype
                                .ok_or_else(|| anyhow!("output view has no dtype"))?;
                            let count = slot
                                .layout
                                .extents_with(&self.dims)?
                                .into_iter()
                                .try_fold(1usize, |a, b| {
                                    a.checked_mul(b)
                                        .ok_or_else(|| anyhow!("output view volume overflow"))
                                })?;
                            let bytes = count
                                .checked_mul(usize::try_from(dtype.egglog_bits())?.div_ceil(8))
                                .ok_or_else(|| anyhow!("output readback size overflow"))?;
                            reserve_live(&mut live, bytes, budget, &mut self.peak_live_bytes)?;
                            self.readback.insert(
                                boundary,
                                crate::bit_encoding::read_view(
                                    &result[&slot.buffer],
                                    geometry[&slot.buffer].1,
                                    &slot.layout,
                                    &self.dims,
                                )?,
                            );
                        }
                    }
                }
            }
        }
        self.storage = result;
        Ok(())
    }

    /// The f32 contents of an OUTPUT tensor's buffer. Loud if the tensor
    /// is not a bound output, and loud on a boolean buffer — use
    /// [`Self::get_bool8`] for those. Returns a borrow: reads never
    /// mutate or consume runtime state.
    pub fn get_f32(&self, tensor: petgraph::graph::NodeIndex) -> Result<&Vec<f32>> {
        self.get_typed(self.output_buffer(tensor)?)?.as_f32()
    }

    /// The Bool8 codes of an OUTPUT tensor's buffer (each element exactly
    /// 0 or 1 — the two legal codes).
    pub fn get_bool8(&self, tensor: petgraph::graph::NodeIndex) -> Result<&Vec<u8>> {
        self.get_typed(self.output_buffer(tensor)?)?.as_bool8()
    }

    /// The f64 twin of [`Self::get_f32`] — native double-precision
    /// output readback (ruling 2026-09-02: F64 executes, so it also
    /// reads back as f64 and never through an f32 narrowing).
    pub fn get_f64(&self, tensor: petgraph::graph::NodeIndex) -> Result<&Vec<f64>> {
        self.get_typed(self.output_buffer(tensor)?)?.as_f64()
    }

    /// The i32 twin of [`Self::get_f32`] — native Int output readback
    /// (typed buffers 2026-08-11; Int results no longer need an
    /// observe-only cast to F32).
    pub fn get_i32(&self, tensor: petgraph::graph::NodeIndex) -> Result<&Vec<i32>> {
        self.get_typed(self.output_buffer(tensor)?)?.as_i32()
    }

    pub fn get_tf32(&self, tensor: petgraph::graph::NodeIndex) -> Result<&Vec<crate::tf32::Tf32>> {
        self.get_typed(self.output_buffer(tensor)?)?.as_tf32()
    }

    /// The i64 twin of [`Self::get_f32`].
    pub fn get_i64(&self, tensor: petgraph::graph::NodeIndex) -> Result<&Vec<i64>> {
        self.get_typed(self.output_buffer(tensor)?)?.as_i64()
    }

    /// Read UInt64 without a signed or floating-point conversion.
    pub fn get_u64(&self, tensor: petgraph::graph::NodeIndex) -> Result<&Vec<u64>> {
        self.get_typed(self.output_buffer(tensor)?)?.as_u64()
    }

    /// The narrow-integer readers (ruling 2026-09-02, main #399's
    /// `get_output_i8` / `get_output_u8` / `get_output_i16`). STRICTLY
    /// NON-WIDENING, which is main's whole point and this branch's
    /// typed-readback contract both: an I8 output reads back as `i8`,
    /// and asking for it as `i32` refuses by name rather than quietly
    /// promoting.
    pub fn get_i8(&self, tensor: petgraph::graph::NodeIndex) -> Result<&Vec<i8>> {
        self.get_typed(self.output_buffer(tensor)?)?.as_i8()
    }

    /// The u8 twin of [`Self::get_i8`]. Distinct from
    /// [`Self::get_bool8`]: same storage width, different dtype, and a
    /// U8 buffer has no two-legal-codes invariant.
    pub fn get_u8(&self, tensor: petgraph::graph::NodeIndex) -> Result<&Vec<u8>> {
        self.get_typed(self.output_buffer(tensor)?)?.as_u8()
    }

    /// The i16 twin of [`Self::get_i8`].
    pub fn get_i16(&self, tensor: petgraph::graph::NodeIndex) -> Result<&Vec<i16>> {
        self.get_typed(self.output_buffer(tensor)?)?.as_i16()
    }

    /// The narrow-float readers: CODES, never widened values. An F16
    /// output reads back as `half::f16`; the caller widens if it wants
    /// to (exactly, see `crate::narrow_float`).
    pub fn get_f16(&self, tensor: petgraph::graph::NodeIndex) -> Result<&Vec<half::f16>> {
        self.get_typed(self.output_buffer(tensor)?)?.as_f16()
    }

    /// The bf16 twin of [`Self::get_f16`].
    pub fn get_bf16(&self, tensor: petgraph::graph::NodeIndex) -> Result<&Vec<half::bf16>> {
        self.get_typed(self.output_buffer(tensor)?)?.as_bf16()
    }

    /// The e4m3fn twin of [`Self::get_f16`].
    pub fn get_f8e4m3(&self, tensor: petgraph::graph::NodeIndex) -> Result<&Vec<float8::F8E4M3>> {
        self.get_typed(self.output_buffer(tensor)?)?.as_f8e4m3()
    }

    /// The e5m2 twin of [`Self::get_f16`].
    pub fn get_f8e5m2(&self, tensor: petgraph::graph::NodeIndex) -> Result<&Vec<float8::F8E5M2>> {
        self.get_typed(self.output_buffer(tensor)?)?.as_f8e5m2()
    }

    /// The e4m3fnuz twin of [`Self::get_f16`].
    pub fn get_f8e4m3fnuz(
        &self,
        tensor: petgraph::graph::NodeIndex,
    ) -> Result<&Vec<crate::narrow_float::F8E4M3FNUZ>> {
        self.get_typed(self.output_buffer(tensor)?)?.as_f8e4m3fnuz()
    }

    /// The e5m2fnuz twin of [`Self::get_f16`].
    pub fn get_f8e5m2fnuz(
        &self,
        tensor: petgraph::graph::NodeIndex,
    ) -> Result<&Vec<crate::narrow_float::F8E5M2FNUZ>> {
        self.get_typed(self.output_buffer(tensor)?)?.as_f8e5m2fnuz()
    }

    fn output_buffer(&self, tensor: petgraph::graph::NodeIndex) -> Result<i64> {
        match self.output_buffers.get(&tensor).map(Vec::as_slice) {
            Some([buffer]) => Ok(*buffer),
            Some(buffers) => Err(anyhow!(
                "tensor {tensor:?} is bound as an output on {} buffers ({buffers:?}); read it by buffer",
                buffers.len()
            )),
            None => Err(anyhow!(
                "tensor {tensor:?} is not a bound output of this program"
            )),
        }
    }

    /// The typed contents of an output BUFFER — for values bound on more
    /// than one buffer, or for callers that think in buffers.
    pub fn get_buffer(&self, buffer: i64) -> Result<&TypedBuffer> {
        self.get_typed(buffer)
    }

    /// The escape-and-disclose fetch (ruling 2026-08-27), universal over
    /// elections: output slot `index`'s BACKING buffer contents plus its
    /// [`OutputBinding`] — the elected layout the caller interprets those
    /// bytes under. A dense election returns the slot's boundary buffer
    /// and that tensor's own layout; a VIEW election returns the escaped
    /// backing buffer (possibly parent-sized) and the view's COMPOSED
    /// layout — zero-copy by construction, completely legal, never a
    /// refusal (correction 5).
    ///
    /// The layout is TOTAL on the binding, so there is nothing to test
    /// for presence. Element readback through the returned (buffer,
    /// layout) pair is a TEST concern and lives in the testing crate
    /// (`test_runtime::test_equality`); core's ex-`walk_layout_index`
    /// died with the hop machinery. Encoding conversions may elect views.
    /// The get_* convenience readers supply dense logical values separately;
    /// this method always exposes the elected backing storage and layout.
    pub fn output_slot(
        &self,
        index: usize,
    ) -> Result<(
        &TypedBuffer,
        &OutputBinding<luminal::layouts::DecodedLayout>,
    )> {
        let binding = self.output_layout(index)?;
        let data = self
            .storage
            .get(&binding.buffer)
            .ok_or_else(|| anyhow!("output slot {index} has no contents (execute first)"))?;
        Ok((data, binding))
    }

    /// Output slot `index`'s binding — buffer identity plus the elected
    /// layout (see [`Self::output_slot`]).
    pub fn output_layout(
        &self,
        index: usize,
    ) -> Result<&OutputBinding<luminal::layouts::DecodedLayout>> {
        let plan = self
            .plan
            .as_ref()
            .ok_or_else(|| anyhow!("no plan loaded"))?;
        for node in plan.dag.node_weights() {
            if let BufferNode::BufferOutput { slots } = node
                && let Some(slot) = slots.iter().find(|slot| slot.index == index)
            {
                return Ok(slot);
            }
        }
        Err(anyhow!("no output slot {index} in the loaded plan"))
    }

    fn get_typed(&self, id: i64) -> Result<&TypedBuffer> {
        if let Some(data) = self.readback.get(&id) {
            return Ok(data);
        }
        let buffer = self
            .lit_index
            .get(&id)
            .ok_or_else(|| anyhow!("no boundary buffer with BufferLit {id}"))?;
        self.storage
            .get(buffer)
            .ok_or_else(|| anyhow!("buffer for BufferLit {id} has no contents (execute first)"))
    }
}

#[cfg(test)]
mod tests {
    use crate::ReferenceRuntime;
    use crate::harness::run_reference;
    use crate::typed_buffer::TypedBuffer;
    use luminal::dtype::DType;
    use luminal::graph::Graph;
    use luminal::prelude::CompactSnapshotExt;
    use luminal::shape::IntExpr;
    use luminal::shape::SliceRange;
    use rustc_hash::FxHashMap;

    /// `constant_f64` crosses the pipeline as an exact double: the value
    /// read back must be bit-identical to the f64 literal, and distinct
    /// from the f32-rounded constant the old single-constant path would
    /// have produced. (CUDA Lite and Metal have no double device type
    /// yet, so the reference is the semantic authority here.)
    #[test]
    fn f64_constant_keeps_double_precision() {
        let exact = 0.1f64 + 0.2f64;
        let mut cx = Graph::new();
        let constant = cx.constant_f64(exact);
        let out = constant;

        let mut runtime = ReferenceRuntime::load(&cx).expect("load");
        runtime
            .search(
                &Default::default(),
                &Default::default(),
                &FxHashMap::default(),
                &crate::harness_search_options(),
            )
            .expect("search a constant-only graph");
        runtime.execute().expect("execute");

        let value = runtime.get_f64(out.id).expect("F64 readback");
        assert_eq!(value.len(), 1);
        assert_eq!(value[0].to_bits(), exact.to_bits());
        assert_ne!(
            value[0],
            f64::from(0.1f32) + f64::from(0.2f32),
            "the F64 constant must not round through F32"
        );
    }

    /// The allow list is DERIVED from the kernel registry — which is
    /// itself derived from the op rows (runtime split, PR #425), so
    /// "registered" and "executable" cannot drift apart by construction.
    /// This pins the RESOLVED claim set, so a registry edit that silently
    /// grows or shrinks the runtime's claims is still loud: the two
    /// derivations agreeing does not tell you they agree on the right
    /// list. (Div/Exp are claimed because their kernels exist — the
    /// 2026-08-06 relocation closed the over-claim the old hardcoded
    /// filter hid.)
    #[test]
    fn allow_list_matches_the_kernel_registry() {
        let mut allow = crate::reference_allow_list();
        allow.sort_unstable();
        let mut expected = vec![
            "LayoutTensorOpAllGather",
            "LayoutTensorOpAndGeneric",
            "LayoutTensorOpBitsToBoolsGeneric",
            "LayoutTensorOpBitsToBoolsView",
            "LayoutTensorOpBoolsToBitsGeneric",
            "LayoutTensorOpBoolsToBitsView",
            "LayoutTensorOpNotGeneric",
            "LayoutTensorOpOrGeneric",
            "LayoutTensorOpAddFunctionalGeneric",
            "LayoutTensorOpHypotFunctionalGeneric",
            "LayoutTensorOpCastGeneric",
            "LayoutTensorOpCeilFunctionalGeneric",
            "LayoutTensorOpConstantGeneric",
            "LayoutTensorOpCosFunctionalGeneric",
            // No CopyGeneric: `materialize_layout_copy` left this runtime
            // with the split (PR #425). Its kernel only ever copied under
            // IDENTICAL geometry — it asserted that rather than assuming
            // it — so a runtime moving toward canonical-layout-only has no
            // layout copy left to make. The op lives on the TestRuntime,
            // which reasons about plans instead of executing them.
            "LayoutTensorOpDivFunctionalGeneric",
            "LayoutTensorOpExp2FunctionalGeneric",
            "LayoutTensorOpExpFunctionalGeneric",
            "LayoutTensorOpFloorFunctionalGeneric",
            "LayoutTensorOpGatherGeneric",
            "LayoutTensorOpIndexMapApplyMaterialize",
            "LayoutTensorOpIotaGeneric",
            "LayoutTensorOpLeftSequentialScanMax",
            "LayoutTensorOpLeftSequentialScanProd",
            "LayoutTensorOpLeftSequentialScanSum",
            "LayoutTensorOpLessThanGeneric",
            "LayoutTensorOpLog2FunctionalGeneric",
            "LayoutTensorOpMatrixMultiplyGeneric",
            "LayoutTensorOpModFunctionalGeneric",
            "LayoutTensorOpMulFunctionalGeneric",
            "LayoutTensorOpPolygammaFunctionalGeneric",
            "LayoutTensorOpRecipFunctionalGeneric",
            "LayoutTensorOpReduceMaxGeneric",
            "LayoutTensorOpReduceSumGeneric",
            "LayoutTensorOpRoundDecimalsFunctionalGeneric",
            "LayoutTensorOpRoundFunctionalGeneric",
            "LayoutTensorOpScatterFunctionalGeneric",
            "LayoutTensorOpSelectFunctionalGeneric",
            "LayoutTensorOpSinFunctionalGeneric",
            "LayoutTensorOpTanhFunctionalGeneric",
            "LayoutTensorOpSqrtFunctionalGeneric",
            "LayoutTensorOpTruncCastGeneric",
            "LayoutTensorOpRoundingCastGeneric",
            "LayoutTensorOpTruncDivFunctionalGeneric",
            "LayoutTensorOpTruncFunctionalGeneric",
            "LayoutTensorOpTruncRemFunctionalGeneric",
            "LayoutTensorOpWrappingAddFunctionalGeneric",
            "LayoutTensorOpWrappingMulFunctionalGeneric",
            "LayoutTensorOpWrappingReduceSumGeneric",
            "LayoutTensorOpWrappingLeftSequentialScanSum",
            "LayoutTensorOpWrappingLeftSequentialScanProd",
        ];
        expected.sort_unstable();
        assert_eq!(allow, expected, "derived allow list drifted");
        // Registry coherence: no two rows claim one concrete type. Only
        // the explicitly registered encoding views claim metadata handling.
        let table = crate::kernels::reference_kernels();
        let mut seen = std::collections::HashSet::new();
        for kernel in table {
            assert!(
                seen.insert(kernel.op_type),
                "duplicate registry row for {}",
                kernel.label
            );
            assert!(
                !kernel.label.contains("Mutating")
                    && (!kernel.label.contains("View")
                        || matches!(kernel.label, "BitsToBoolsView" | "BoolsToBitsView")),
                "operation {} is outside the reference runtime's execution contracts",
                kernel.label
            );
        }
    }

    #[test]
    fn intermediate_limit_prunes_before_search() {
        let mut graph = Graph::new();
        let x = graph.tensor(vec![4], DType::F32);
        let out = x.sin().cos();
        let data = FxHashMap::from_iter([(x.id, vec![0.0f32; 4].into())]);
        let mut options = crate::search::harness_search_options();
        options.max_intermediate_bytes = 15;
        let mut rejected = ReferenceRuntime::load(&graph).unwrap();
        let error = rejected
            .search(&Default::default(), &Default::default(), &data, &options)
            .unwrap_err()
            .to_string();
        assert!(error.contains("max_intermediate_bytes=15"), "{error}");

        options.max_intermediate_bytes = 16;
        options.memory_budget_bytes = 31;
        let mut rejected = ReferenceRuntime::load(&graph).unwrap();
        assert!(
            rejected
                .search(&Default::default(), &Default::default(), &data, &options)
                .unwrap_err()
                .to_string()
                .contains("live memory budget exceeded")
        );
        options.memory_budget_bytes = super::DEFAULT_MEMORY_BUDGET_BYTES;

        let mut runtime = ReferenceRuntime::load(&graph).unwrap();
        runtime
            .search(&Default::default(), &Default::default(), &data, &options)
            .unwrap();
        runtime.set_data(x.id, vec![0.0f32; 4]);
        runtime.execute().unwrap();
        assert_eq!(runtime.get_f32(out.id).unwrap(), &vec![1.0; 4]);
    }

    #[test]
    fn intermediate_pruning_uses_domain_capacity() {
        use luminal::shape::{DynMap, SymbolBounds};
        let mut graph = Graph::new();
        let x = graph.tensor(vec!['a'], DType::F32);
        let out = x.sin().cos();
        let bounds = SymbolBounds::from_ranges([('a'.into(), (1, 8))]).unwrap();
        let dims: DynMap = [('a'.into(), 2)].into_iter().collect();
        let data = [(x.id, vec![0.0f32; 2].into())].into_iter().collect();
        let mut options = crate::search::harness_search_options();
        options.max_intermediate_bytes = 16;
        let mut runtime = ReferenceRuntime::load(&graph).unwrap();
        let error = runtime
            .search(&bounds, &dims, &data, &options)
            .unwrap_err()
            .to_string();
        assert!(error.contains("max_intermediate_bytes=16"), "{error}");
        options.max_intermediate_bytes = 32;
        // Failed search must leave the graph available for retry.
        runtime.search(&bounds, &dims, &data, &options).unwrap();
        runtime.set_dim('a', 4);
        runtime.set_data(x.id, vec![0.0f32; 4]);
        runtime.execute().unwrap();
        assert_eq!(runtime.get_f32(out.id).unwrap(), &vec![1.0; 4]);
        runtime.set_memory_budget_bytes(runtime.peak_live_bytes());
        runtime.set_dim('a', 5);
        runtime.set_data(x.id, vec![0.0f32; 5]);
        assert!(
            runtime
                .execute()
                .unwrap_err()
                .to_string()
                .contains("live memory budget exceeded")
        );
    }

    #[test]
    fn intermediate_pruning_preserves_boundary_buffers() {
        let mut graph = Graph::new();
        let x = graph.tensor(vec![4], DType::F32);
        let out = x.sin();
        let data = FxHashMap::from_iter([(x.id, vec![0.0f32; 4].into())]);
        let mut options = crate::search::harness_search_options();
        options.max_intermediate_bytes = 0;
        let mut runtime = ReferenceRuntime::load(&graph).unwrap();
        runtime
            .search(&Default::default(), &Default::default(), &data, &options)
            .unwrap();
        runtime.set_data(x.id, vec![0.0f32; 4]);
        runtime.execute().unwrap();
        assert_eq!(runtime.get_f32(out.id).unwrap(), &vec![0.0; 4]);
    }

    #[test]
    fn live_budget_releases_a_long_chain_and_repeated_outputs() {
        let mut graph = Graph::new();
        let x = graph.tensor(vec![4], DType::F32);
        let mut out = x;
        for _ in 0..20 {
            out = out.sin();
        }
        let data = FxHashMap::from_iter([(x.id, vec![0.3f32; 4].into())]);
        let mut rt = ReferenceRuntime::load(&graph).unwrap();
        rt.search(
            &Default::default(),
            &Default::default(),
            &data,
            &crate::search::harness_search_options(),
        )
        .unwrap();
        let all_bytes: usize = rt
            .plan
            .as_ref()
            .unwrap()
            .buffers
            .values()
            .map(|b| b.layout.span_with(&rt.dims).unwrap() * 4)
            .sum();
        assert!(all_bytes > 128);
        rt.set_memory_budget_bytes(128);
        let mut expected = 0.3f32;
        for _ in 0..20 {
            expected = expected.sin();
        }
        for _ in 0..3 {
            rt.set_data(x.id, vec![0.3f32; 4]);
            rt.execute().unwrap();
            assert_eq!(rt.get_f32(out.id).unwrap(), &vec![expected; 4]);
            assert!(rt.peak_live_bytes() <= 128);
            assert_eq!(rt.storage.len(), 1, "only output survives execution");
        }
        rt.set_memory_budget_bytes(31);
        assert!(
            rt.execute()
                .unwrap_err()
                .to_string()
                .contains("live memory budget exceeded")
        );
    }

    #[test]
    fn depth_first_schedule_preserves_all_edges_and_shared_values() {
        use petgraph::visit::EdgeRef;
        let mut graph = Graph::new();
        let x = graph.tensor(vec![4], DType::F32);
        let shared = x.sin();
        let out = shared.cos() + shared.sin();
        let data = FxHashMap::from_iter([(x.id, vec![0.3f32; 4].into())]);
        let mut rt = ReferenceRuntime::load(&graph).unwrap();
        rt.search(
            &Default::default(),
            &Default::default(),
            &data,
            &crate::search::harness_search_options(),
        )
        .unwrap();
        let plan = rt.plan.as_ref().unwrap();
        let order = super::depth_first_order(plan).unwrap();
        let positions: FxHashMap<_, _> = order.iter().enumerate().map(|(i, n)| (*n, i)).collect();
        for edge in plan.dag.edge_references() {
            assert!(positions[&edge.source()] < positions[&edge.target()]);
        }
        rt.set_data(x.id, vec![0.3f32; 4]);
        rt.execute().unwrap();
        let v = 0.3f32.sin();
        assert_eq!(rt.get_f32(out.id).unwrap(), &vec![v.cos() + v.sin(); 4]);
    }

    #[test]
    fn every_registered_kernel_has_a_scratch_bound() {
        let ctx = crate::typed_buffer::ReferenceKernelCtx {
            operands: Vec::new(),
            operand_dims: Vec::new(),
            dests: Vec::new(),
            dims: Default::default(),
        };
        for kernel in crate::kernels::reference_kernels() {
            super::kernel_scratch_bytes(kernel.label, &ctx).unwrap();
        }
    }

    fn assert_close(ours: &[f32], theirs: &[f32]) {
        assert_eq!(ours.len(), theirs.len(), "length mismatch");
        for (index, (a, b)) in ours.iter().zip(theirs).enumerate() {
            assert!(
                (a - b).abs() <= 1e-5 * b.abs().max(1.0),
                "element {index}: ours {a} vs theirs {b}"
            );
        }
    }

    /// THE DIFFERENTIAL: their `simple`-test graph (a = b*c + g and
    /// d = sin(b*c / e)) through BOTH pipelines — their egglog search +
    /// ReferenceRuntime vs our translation + saturation + extraction +
    /// bufferization + ReferenceRuntime — must agree numerically.
    #[test]
    fn differential_simple_elementwise_against_reference_runtime() {
        let build = || {
            let mut cx = Graph::new();
            let b = cx.tensor(vec![3], DType::F32);
            let c = cx.tensor(vec![3], DType::F32);
            let g = cx.tensor(vec![3], DType::F32);
            let e = cx.tensor(vec![3], DType::F32);
            let a = b * c + g;
            let d = (b * c / e).sin();
            (cx, b, c, g, e, a, d)
        };
        let b_data = vec![1.0, 2.0, 3.0];
        let c_data = vec![4.0, 5.0, 6.0];
        let g_data = vec![0.5, -1.5, 2.5];
        let e_data = vec![2.0, 4.0, 8.0];

        // GOLDEN (pinned from their ReferenceRuntime before its deletion).
        let expected_a = vec![4.5, 8.5, 20.5];
        let expected_d = vec![0.9092974, 0.5984721, 0.7780732];
        let (cx2, b2, c2, g2, e2, a2, d2) = build();
        let ours = run_reference(
            &cx2,
            &[
                (b2.id, b_data.into()),
                (c2.id, c_data.into()),
                (g2.id, g_data.into()),
                (e2.id, e_data.into()),
            ],
        );
        assert_close(ours.get_f32(a2.id).unwrap(), &expected_a);
        assert_close(ours.get_f32(d2.id).unwrap(), &expected_d);
    }

    /// Slice-2 differential: a permuted operand (transpose view) through
    /// both pipelines.
    #[test]
    fn differential_permuted_mul_against_reference_runtime() {
        let build = || {
            let mut cx = Graph::new();
            let x = cx.tensor(vec![2, 3], DType::F32);
            let y = cx.tensor(vec![3, 2], DType::F32);
            let out = x.permute(vec![1, 0]) * y;
            (cx, x, y, out)
        };
        let x_data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let y_data = vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0];

        // GOLDEN (pinned from their ReferenceRuntime before its deletion — Step 4b ruling).
        let expected = vec![10.0, 80.0, 60.0, 200.0, 150.0, 360.0];
        let (cx2, x2, y2, out2) = build();
        let ours = run_reference(&cx2, &[(x2.id, x_data.into()), (y2.id, y_data.into())]);
        assert_close(ours.get_f32(out2.id).unwrap(), &expected);
    }

    /// Slice-2 differential: subtraction routes through their Neg (a
    /// broadcast constant) — rank-0 LogicalConstant + lifted broadcast view.
    #[test]
    fn differential_subtraction_against_reference_runtime() {
        let build = || {
            let mut cx = Graph::new();
            let x = cx.tensor(vec![4], DType::F32);
            let y = cx.tensor(vec![4], DType::F32);
            let out = x - y;
            (cx, x, y, out)
        };
        let x_data = vec![10.0, 20.0, 30.0, 40.0];
        let y_data = vec![1.0, 2.0, 3.0, 4.0];

        // GOLDEN (pinned from their ReferenceRuntime before its deletion — Step 4b ruling).
        let expected = vec![9.0, 18.0, 27.0, 36.0];
        let (cx2, x2, y2, out2) = build();
        let ours = run_reference(&cx2, &[(x2.id, x_data.into()), (y2.id, y_data.into())]);
        assert_close(ours.get_f32(out2.id).unwrap(), &expected);
    }

    /// THE MATMUL DIFFERENTIAL: their fully-decomposed frontend matmul
    /// (movement views + Mul + SumReduce) through our whole pipeline —
    /// slice-2 lifting translating their expand/permute stride patterns.
    #[test]
    fn differential_matmul_against_reference_runtime() {
        let build = || {
            let mut cx = Graph::new();
            let a = cx.tensor(vec![2, 3], DType::F32);
            let b = cx.tensor(vec![3, 4], DType::F32);
            let c = a.matmul(b);
            (cx, a, b, c)
        };
        let a_data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let b_data: Vec<f32> = (1..=12).map(|v| v as f32).collect();

        // GOLDEN (pinned from their ReferenceRuntime before its deletion — Step 4b ruling).
        let expected = vec![38.0, 44.0, 50.0, 56.0, 83.0, 98.0, 113.0, 128.0];
        let (cx2, a2, b2, c2) = build();
        let ours = run_reference(&cx2, &[(a2.id, a_data.into()), (b2.id, b_data.into())]);
        assert_close(ours.get_f32(c2.id).unwrap(), &expected);
    }

    /// DYNAMIC DIMS over the bounds interface: the model declares
    /// `(IntVar "a")`, the binding seeds tight bounds from set_dim, the
    /// [n,n] collapse delivers the literal to the geometry walk — and the
    /// SAME symbolic graph shape re-renders per pin (independent bounded compilation).
    #[test]
    fn differential_dynamic_dim_against_reference_runtime() {
        for pin in [3usize, 5usize] {
            let build = |dim: usize| {
                let mut cx = Graph::new();
                cx.set_dim('a', dim);
                let x = cx.tensor(vec![IntExpr::from('a'), 2.into()], DType::F32);
                let y = cx.tensor(vec![IntExpr::from('a'), 2.into()], DType::F32);
                let out = x * y;
                (cx, x, y, out)
            };
            let data_x: Vec<f32> = (0..pin * 2).map(|v| v as f32 + 1.0).collect();
            let data_y: Vec<f32> = (0..pin * 2).map(|v| (v as f32) * 0.5 - 1.0).collect();

            // GOLDEN per pin (pinned from their ReferenceRuntime — Step 4b).
            let expected = match pin {
                3 => vec![-1.0, -1.0, 0.0, 2.0, 5.0, 9.0],
                5 => vec![-1.0, -1.0, 0.0, 2.0, 5.0, 9.0, 14.0, 20.0, 27.0, 35.0],
                _ => unreachable!(),
            };
            let (cx2, x2, y2, out2) = build(pin);
            let bound = crate::bindings::ReferenceBindings::leaves(&cx2.logical)
                .bind(&cx2.logical)
                .expect("native program");
            assert!(
                bound.text().contains("(IntVar \"a\")"),
                "the model must stay symbolic:\n{}",
                bound.text()
            );
            // The pin arrives as BINDING seeds, not model content: run_reference
            // injects (bigint {pin}) bounds from the graph's dyn_map — the
            // execution below at both pins is the proof.
            let ours = run_reference(&cx2, &[(x2.id, data_x.into()), (y2.id, data_y.into())]);
            assert_close(ours.get_f32(out2.id).unwrap(), &expected);
        }
    }

    /// A dimension is addressed by whatever its frontend called it. The
    /// name is quoted into egglog and read back out of the serialized
    /// e-graph, so a spelling that is not an identifier, and one that
    /// needs escaping, must both render, saturate and execute.
    #[test]
    fn dynamic_dim_names_are_arbitrary_strings() {
        for name in ["_batch", "a.b", "q\"uote\\back"] {
            let dim = luminal::shape::Symbol::new(name);
            let mut cx = Graph::new();
            cx.set_dim(dim, 3);
            let shape = vec![
                luminal::shape::IntExpr::from(dim),
                luminal::shape::IntExpr::from(2usize),
            ];
            let x = cx.tensor(shape.clone(), DType::F32);
            let y = cx.tensor(shape, DType::F32);
            let out = x * y;
            let bound = crate::bindings::ReferenceBindings::leaves(&cx.logical)
                .bind(&cx.logical)
                .expect("native program");
            let literal = format!("(IntVar {})", dim.egglog_literal());
            assert!(
                bound.text().contains(&literal),
                "the model spells the dimension as {literal}:\n{}",
                bound.text()
            );
            let data_x: Vec<f32> = (0..6).map(|v| v as f32 + 1.0).collect();
            let data_y: Vec<f32> = (0..6).map(|v| (v as f32) * 0.5 - 1.0).collect();
            let ours = run_reference(&cx, &[(x.id, data_x.into()), (y.id, data_y.into())]);
            assert_close(
                ours.get_f32(out.id).unwrap(),
                &[-1.0, -1.0, 0.0, 2.0, 5.0, 9.0],
            );
        }
    }

    /// SLICE differential: their nonzero-start slice lowers to
    /// iota(z + start) + flat gather — the general-iota expression walker,
    /// the coordinate-form gather bridge (rank-1 data), and both kernels,
    /// against their runtime.
    #[test]
    fn differential_slice_against_reference_runtime() {
        let build = || {
            let mut cx = Graph::new();
            let x = cx.tensor(vec![8], DType::F32);
            let out = x.slice(vec![(2..6).bounds()]) + x.slice(vec![(1..5).bounds()]);
            (cx, x, out)
        };
        let x_data: Vec<f32> = (0..8).map(|v| (v * v) as f32).collect();

        // GOLDEN (pinned from their ReferenceRuntime before its deletion — Step 4b ruling).
        let expected = vec![5.0, 13.0, 25.0, 41.0];
        let (cx2, x2, out2) = build();
        let bound = crate::bindings::ReferenceBindings::leaves(&cx2.logical)
            .bind(&cx2.logical)
            .expect("native program");
        assert!(
            bound.text().contains("LogicalIndexMapApply"),
            "the slice must arrive as a view:\n{}",
            bound.text()
        );
        let ours = run_reference(&cx2, &[(x2.id, x_data.into())]);
        assert_close(ours.get_f32(out2.id).unwrap(), &expected);
    }

    /// THE SEAM PAYOFF: a 2-D nonzero-start slice arrives structure-intact
    /// (SliceView) and translates as the view it is — while THEIR side of
    /// this same test runs the SliceView's legacy iota+gather lowering, so
    /// this differential proves BOTH halves of the seam at once.
    #[test]
    fn differential_two_dim_slice_against_reference_runtime() {
        let build = || {
            let mut cx = Graph::new();
            let x = cx.tensor(vec![4, 5], DType::F32);
            let out = x.slice(vec![(1..3).bounds(), (2..5).bounds()]);
            (cx, x, out)
        };
        let x_data: Vec<f32> = (0..20).map(|v| v as f32 * 1.5).collect();

        // GOLDEN (pinned from their ReferenceRuntime before its deletion — Step 4b ruling).
        let expected = vec![10.5, 12.0, 13.5, 18.0, 19.5, 21.0];
        let (cx2, x2, out2) = build();
        let bound = crate::bindings::ReferenceBindings::leaves(&cx2.logical)
            .bind(&cx2.logical)
            .expect("native program");
        assert!(
            bound.text().contains("LogicalIndexMapApply"),
            "the slice must arrive as a view:\n{}",
            bound.text()
        );
        let ours = run_reference(&cx2, &[(x2.id, x_data.into())]);
        assert_close(ours.get_f32(out2.id).unwrap(), &expected);
    }

    /// UNFOLD differential through the seam: sliding windows (with a
    /// dilated variant) arrive structure-intact as UnfoldView and translate
    /// as two-coordinate affine view entries; their side runs the legacy
    /// flat iota+gather lowering.
    #[test]
    fn differential_unfold_against_reference_runtime() {
        let build = || {
            let mut cx = Graph::new();
            let x = cx.tensor(vec![8], DType::F32);
            let plain = x.unfold(vec![3], vec![2], vec![1]); // windows at 0,2,4
            let y = cx.tensor(vec![10], DType::F32);
            let dilated = y.unfold(vec![3], vec![2], vec![2]); // effective window 5
            (cx, x, y, plain, dilated)
        };
        let x_data: Vec<f32> = (0..8).map(|v| (v * v) as f32).collect();
        let y_data: Vec<f32> = (0..10).map(|v| v as f32 * 3.0 - 5.0).collect();

        // GOLDEN (pinned from their ReferenceRuntime before its deletion — Step 4b ruling).
        let expected_plain = vec![0.0, 1.0, 4.0, 4.0, 9.0, 16.0, 16.0, 25.0, 36.0];
        let expected_dilated = vec![-5.0, 1.0, 7.0, 1.0, 7.0, 13.0, 7.0, 13.0, 19.0];
        let (cx2, x2, y2, plain2, dilated2) = build();
        let bound = crate::bindings::ReferenceBindings::leaves(&cx2.logical)
            .bind(&cx2.logical)
            .expect("native program");
        assert!(
            bound.text().contains("LogicalIndexMapApply"),
            "unfold must arrive as a view:\n{}",
            bound.text()
        );
        let ours = run_reference(&cx2, &[(x2.id, x_data.into()), (y2.id, y_data.into())]);
        assert_close(ours.get_f32(plain2.id).unwrap(), &expected_plain);
        assert_close(ours.get_f32(dilated2.id).unwrap(), &expected_dilated);
    }

    /// PAD differential, 1-D, THROUGH THE BOOL BRIDGE with zero frontend
    /// changes: their clamp iota (Min/Max terms) + mask iota (Gte/Lt as
    /// indicator values) + cast + blend translate directly — comparisons
    /// become IntCastFromBool(BoolExpressionLessThanInt ...) indicators, decided
    /// masks collapse via bounds, undecided ones evaluate in the kernels.
    /// Zero fill and nonzero fill both compared against their runtime.
    #[test]
    fn differential_pad_against_reference_runtime() {
        for fill in [0.0f32, 2.5f32] {
            let build = |fill: f32| {
                let mut cx = Graph::new();
                let x = cx.tensor(vec![4], DType::F32);
                let out = x.pad(vec![(1, 2)], fill);
                (cx, x, out)
            };
            let x_data = vec![10.0, 20.0, 30.0, 40.0];

            // GOLDEN per fill (pinned from their ReferenceRuntime — Step 4b).
            let expected = if fill == 0.0 {
                vec![0.0, 10.0, 20.0, 30.0, 40.0, 0.0, 0.0]
            } else {
                vec![2.5, 10.0, 20.0, 30.0, 40.0, 2.5, 2.5]
            };
            let (cx2, x2, out2) = build(fill);
            let bound = crate::bindings::ReferenceBindings::leaves(&cx2.logical)
                .bind(&cx2.logical)
                .expect("native program");
            assert!(
                bound.text().contains("IntCastFromBool"),
                "the mask must ride the bool bridge:\n{}",
                bound.text()
            );
            let ours = run_reference(&cx2, &[(x2.id, x_data.into())]);
            assert_close(ours.get_f32(out2.id).unwrap(), &expected);
        }
    }

    /// RANK-2 PAD differential through the seam nodes: asymmetric padding
    /// on both axes (one axis before-only, one both sides), both fills —
    /// the case the flat lowering made untranslatable. Their side runs the
    /// legacy lowerings out of the seam nodes' to_egglog.
    #[test]
    fn differential_rank2_pad_against_reference_runtime() {
        for fill in [0.0f32, -1.5f32] {
            let build = |fill: f32| {
                let mut cx = Graph::new();
                let x = cx.tensor(vec![3, 4], DType::F32);
                let out = x.pad(vec![(1, 0), (2, 1)], fill);
                (cx, x, out)
            };
            let x_data: Vec<f32> = (0..12).map(|v| v as f32 + 1.0).collect();

            // GOLDEN per fill (pinned from their ReferenceRuntime — Step 4b).
            let expected = if fill == 0.0 {
                vec![
                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 0.0, 0.0, 0.0,
                    5.0, 6.0, 7.0, 8.0, 0.0, 0.0, 0.0, 9.0, 10.0, 11.0, 12.0, 0.0,
                ]
            } else {
                vec![
                    -1.5, -1.5, -1.5, -1.5, -1.5, -1.5, -1.5, -1.5, -1.5, 1.0, 2.0, 3.0, 4.0, -1.5,
                    -1.5, -1.5, 5.0, 6.0, 7.0, 8.0, -1.5, -1.5, -1.5, 9.0, 10.0, 11.0, 12.0, -1.5,
                ]
            };
            let (cx2, x2, out2) = build(fill);
            let bound = crate::bindings::ReferenceBindings::leaves(&cx2.logical)
                .bind(&cx2.logical)
                .expect("native program");
            assert!(
                bound.text().contains("IntMax") && bound.text().contains("IntCastFromBool"),
                "clamp view + indicator mask expected:\n{}",
                bound.text()
            );
            let ours = run_reference(&cx2, &[(x2.id, x_data.into())]);
            assert_close(ours.get_f32(out2.id).unwrap(), &expected);
        }
    }

    /// COORDINATE-FORM GATHER differential (ruling 2026-07-31): the
    /// primary gather — one Int coordinate tensor per data axis — records
    /// LogicalGather directly (rank-N native, no flatten trick); their
    /// runtime executes the transitional flat-index HLIR lowering as the
    /// oracle.
    #[test]
    fn differential_native_coordinate_gather() {
        let build = || {
            let mut cx = Graph::new();
            let data = cx.tensor(vec![3, 4], DType::F32);
            let row = cx.tensor(vec![2, 3], luminal::dtype::DType::Int);
            let col = cx.tensor(vec![2, 3], luminal::dtype::DType::Int);
            let out = data.gather(&[row, col]);
            (cx, data, row, col, out)
        };
        let data_vals: Vec<f32> = (0..12).map(|v| v as f32 * 1.5 + 1.0).collect();
        let row_ints = [0i32, 2, 1, 2, 0, 1];
        let col_ints = [3i32, 0, 2, 3, 1, 0];
        let row_vals: Vec<i32> = row_ints.to_vec();
        let col_vals: Vec<i32> = col_ints.to_vec();

        // GOLDEN (pinned from their ReferenceRuntime before its deletion — Step 4b ruling).
        let expected = vec![5.5, 13.0, 10.0, 17.5, 2.5, 7.0];
        let (cx2, data2, row2, col2, out2) = build();
        let bound = crate::bindings::ReferenceBindings::leaves(&cx2.logical)
            .bind(&cx2.logical)
            .expect("native program");
        assert!(
            bound.text().contains("(LogicalGather v"),
            "coordinate-form gather expected in the model:\n{}",
            bound.text()
        );
        let ours = run_reference(
            &cx2,
            &[
                (data2.id, data_vals.into()),
                (row2.id, row_vals.into()),
                (col2.id, col_vals.into()),
            ],
        );
        assert_close(ours.get_f32(out2.id).unwrap(), &expected);
    }

    /// COORDINATE-FORM SCATTER differential: dest updated at (row, col)
    /// coordinate positions with src — value semantics, against their
    /// flat-Scatter lowering.
    #[test]
    fn differential_native_coordinate_scatter() {
        let build = || {
            let mut cx = Graph::new();
            let dest = cx.tensor(vec![3, 4], DType::F32);
            let row = cx.tensor(vec![4], luminal::dtype::DType::Int);
            let col = cx.tensor(vec![4], luminal::dtype::DType::Int);
            let src = cx.tensor(vec![4], DType::F32);
            let out = dest.scatter(&[row, col], src);
            (cx, dest, row, col, src, out)
        };
        let dest_vals: Vec<f32> = (0..12).map(|v| v as f32).collect();
        let row_ints = [0i32, 1, 2, 1];
        let col_ints = [1i32, 3, 0, 0];
        let row_vals: Vec<i32> = row_ints.to_vec();
        let col_vals: Vec<i32> = col_ints.to_vec();
        let src_vals = vec![100.0, 200.0, 300.0, 400.0];

        // GOLDEN (pinned from their ReferenceRuntime before its deletion — Step 4b ruling).
        let expected = vec![
            0.0, 100.0, 2.0, 3.0, 400.0, 5.0, 6.0, 200.0, 300.0, 9.0, 10.0, 11.0,
        ];
        let (cx2, dest2, row2, col2, src2, out2) = build();
        let bound = crate::bindings::ReferenceBindings::leaves(&cx2.logical)
            .bind(&cx2.logical)
            .expect("native program");
        assert!(
            bound.text().contains("(LogicalScatter v"),
            "coordinate-form scatter expected in the model:\n{}",
            bound.text()
        );
        let ours = run_reference(
            &cx2,
            &[
                (dest2.id, dest_vals.into()),
                (row2.id, row_vals.into()),
                (col2.id, col_vals.into()),
                (src2.id, src_vals.into()),
            ],
        );
        assert_close(ours.get_f32(out2.id).unwrap(), &expected);
    }

    /// FLAT gather1d sugar (B-tail 2026-08-06): out[c] = data.flat[idx[c]]
    /// — delegates to flatten + coordinate gather, records natively.
    #[test]
    fn differential_flat_gather1d_sugar() {
        let mut cx = Graph::new();
        let data = cx.tensor(vec![3, 4], DType::F32);
        let idx = cx.tensor(vec![2, 3], luminal::dtype::DType::Int);
        let out = data.gather1d(idx);
        assert_eq!(out.dims(), idx.dims(), "out shape = index shape");

        let data_vals: Vec<f32> = (0..12).map(|v| v as f32 * 1.5 + 1.0).collect();
        let idx_ints = [0i32, 5, 11, 7, 3, 2];
        let idx_vals: Vec<i32> = idx_ints.to_vec();
        // Hand golden: data.flat[i] = i*1.5 + 1.
        let expected = vec![1.0, 8.5, 17.5, 11.5, 5.5, 4.0];

        let bound = crate::bindings::ReferenceBindings::leaves(&cx.logical)
            .bind(&cx.logical)
            .expect("native program");
        assert!(
            bound.text().contains("(LogicalGather v"),
            "flat sugar lowers to coordinate gather:\n{}",
            bound.text()
        );
        let ours = run_reference(
            &cx,
            &[(data.id, data_vals.into()), (idx.id, idx_vals.into())],
        );
        assert_close(ours.get_f32(out.id).unwrap(), &expected);
    }

    /// FLAT scatter1d sugar (B-tail 2026-08-06): copy dest, write src at
    /// flat positions, rebuild dest's shape with recorded splits.
    #[test]
    fn differential_flat_scatter1d_sugar() {
        let mut cx = Graph::new();
        let dest = cx.tensor(vec![2, 6], DType::F32);
        let idx = cx.tensor(vec![4], luminal::dtype::DType::Int);
        let src = cx.tensor(vec![4], DType::F32);
        let out = src.scatter1d(idx, dest);
        assert_eq!(out.dims(), dest.dims(), "out shape = dest shape");

        let dest_vals: Vec<f32> = (0..12).map(|v| v as f32).collect();
        let idx_vals = vec![3i32, 0, 11, 6];
        let src_vals = vec![100.0f32, 200.0, 300.0, 400.0];
        let expected = vec![
            200.0, 1.0, 2.0, 100.0, 4.0, 5.0, 400.0, 7.0, 8.0, 9.0, 10.0, 300.0,
        ];

        let bound = crate::bindings::ReferenceBindings::leaves(&cx.logical)
            .bind(&cx.logical)
            .expect("native program");
        assert!(
            bound.text().contains("(LogicalScatter v"),
            "flat sugar lowers to coordinate scatter:\n{}",
            bound.text()
        );
        let ours = run_reference(
            &cx,
            &[
                (dest.id, dest_vals.into()),
                (idx.id, idx_vals.into()),
                (src.id, src_vals.into()),
            ],
        );
        assert_close(ours.get_f32(out.id).unwrap(), &expected);
    }

    /// NATIVE RANK-N IOTA (Design A, 2026-08-06): a multi-dim iota
    /// records as ONE LogicalIota over its true shape — a per-coordinate
    /// function, no flat-then-reshape view detour in the model.
    #[test]
    fn differential_rank2_iota_records_natively() {
        let mut cx = Graph::new();
        // out[r, c] = (r·3 + c)·2 over (2, 3) — read back NATIVE i32
        // (the observe-only cast to F32 died with typed buffers).
        let out = cx.iota(vec![2, 3], |c| (c[0] * 3 + c[1]) * 2);

        let bound = crate::bindings::ReferenceBindings::leaves(&cx.logical)
            .bind(&cx.logical)
            .expect("native program");
        assert!(
            bound.text().contains("(LogicalIota"),
            "iota expected in the model:\n{}",
            bound.text()
        );
        assert!(
            !bound.text().contains("LogicalIndexMapApply"),
            "no view detour for a bare multi-dim iota:\n{}",
            bound.text()
        );
        let expected = vec![0i32, 2, 4, 6, 8, 10];
        let ours = run_reference(&cx, &[]);
        assert_eq!(ours.get_i32(out.id).unwrap(), &expected);
    }

    /// DYNAMIC-EXTENT ARANGE: a symbolic iota total previously collapsed
    /// silently to shape/coordinate literals of 0 (the
    /// `to_usize().unwrap_or(0)` hole); the shape now renders as IntVar
    /// and the dyn pin delivers the extent at binding time.
    #[test]
    fn differential_dynamic_arange() {
        let mut cx = Graph::new();
        cx.set_dim('a', 5);
        let out = cx.arange(luminal::shape::IntExpr::from('a'));

        let expected = vec![0i32, 1, 2, 3, 4];
        let ours = run_reference(&cx, &[]);
        assert_eq!(ours.get_i32(out.id).unwrap(), &expected);
    }

    /// A symbolic var inside the iota EXPRESSION (not just the shape)
    /// records as IntVar and resolves at binding time (the R3 fix,
    /// 2026-08-06 — previously any dyn var in an iota expression
    /// poisoned; this is the paged-attention `z + prev_seq` shape).
    #[test]
    fn differential_dynamic_offset_iota() {
        let mut cx = Graph::new();
        cx.set_dim('a', 10);
        let out = cx.iota(vec![3], |c| c[0] + 'a');

        let expected = vec![10i32, 11, 12];
        let ours = run_reference(&cx, &[]);
        assert_eq!(ours.get_i32(out.id).unwrap(), &expected);
    }

    /// ONNX GatherElements over axis 1 (rides the flat sugar + the
    /// iota/normalization index arithmetic), including a negative index.
    #[test]
    fn differential_gather_elements_axis1() {
        let mut cx = Graph::new();
        let data = cx.tensor(vec![2, 3], DType::F32);
        let idx = cx.tensor(vec![2, 2], luminal::dtype::DType::Int);
        let out = data.gather_elements(idx, 1);

        let data_vals: Vec<f32> = (0..6).map(|v| v as f32 * 10.0).collect();
        // out[i, j] = data[i, idx[i, j]]; -1 normalizes to axis extent - 1 = 2.
        let idx_vals = vec![2i32, 0, -1, 1];
        let expected = vec![20.0, 0.0, 50.0, 40.0];

        crate::bindings::ReferenceBindings::leaves(&cx.logical)
            .bind(&cx.logical)
            .expect("native program");
        // Landing D: plain Int assembly is proof-gated — the caller
        // ATTESTS the index range (gather semantics require it in
        // [-d, d) anyway; the attestation states the contract).
        let ours = crate::harness::run_reference_with_ranges(
            &cx,
            &[(data.id, data_vals.into()), (idx.id, idx_vals.into())],
            &[(idx.id, -3, 2)],
        );
        assert_close(ours.get_f32(out.id).unwrap(), &expected);
    }

    /// ONNX ScatterElements over axis 0: updates land at per-element row
    /// targets; everywhere else the data copies through.
    #[test]
    fn differential_scatter_elements_axis0() {
        let mut cx = Graph::new();
        let data = cx.tensor(vec![3, 2], DType::F32);
        let idx = cx.tensor(vec![1, 2], luminal::dtype::DType::Int);
        let upd = cx.tensor(vec![1, 2], DType::F32);
        let out = data.scatter_elements(idx, upd, 0);
        assert_eq!(out.dims(), data.dims());

        let data_vals: Vec<f32> = (0..6).map(|v| v as f32).collect();
        // out[idx[0, j], j] = upd[0, j]: column 0 → row 2, column 1 → row 0.
        let idx_vals = vec![2i32, 0];
        let upd_vals = vec![100.0f32, 200.0];
        let expected = vec![0.0, 200.0, 2.0, 3.0, 100.0, 5.0];

        crate::bindings::ReferenceBindings::leaves(&cx.logical)
            .bind(&cx.logical)
            .expect("native program");
        let ours = crate::harness::run_reference_with_ranges(
            &cx,
            &[
                (data.id, data_vals.into()),
                (idx.id, idx_vals.into()),
                (upd.id, upd_vals.into()),
            ],
            &[(idx.id, -3, 2)],
        );
        assert_close(ours.get_f32(out.id).unwrap(), &expected);
    }

    /// ONNX ScatterND, K=1 row scatter: indices (2,1) select rows of a
    /// (3,2) data tensor, updates (2,2) replace them wholesale.
    #[test]
    fn differential_scatter_nd_row_case() {
        let mut cx = Graph::new();
        let data = cx.tensor(vec![3, 2], DType::F32);
        let idx = cx.tensor(vec![2, 1], luminal::dtype::DType::Int);
        let upd = cx.tensor(vec![2, 2], DType::F32);
        let out = data.scatter_nd(idx, upd);
        assert_eq!(out.dims(), data.dims());

        let data_vals: Vec<f32> = (0..6).map(|v| v as f32).collect();
        let idx_vals = vec![2i32, 0];
        let upd_vals = vec![100.0f32, 101.0, 200.0, 201.0];
        let expected = vec![200.0, 201.0, 2.0, 3.0, 100.0, 101.0];

        crate::bindings::ReferenceBindings::leaves(&cx.logical)
            .bind(&cx.logical)
            .expect("native program");
        let ours = crate::harness::run_reference_with_ranges(
            &cx,
            &[
                (data.id, data_vals.into()),
                (idx.id, idx_vals.into()),
                (upd.id, upd_vals.into()),
            ],
            &[(idx.id, 0, 2)],
        );
        assert_close(ours.get_f32(out.id).unwrap(), &expected);
    }

    /// CONFLICTING SCATTER WRITES are a deterministic runtime panic in the
    /// checked functional reference kernel (ruling 2026-08-06): duplicate
    /// flat targets refuse loudly instead of silently picking a winner.
    #[test]
    fn scatter_conflicting_writes_panic() {
        let mut cx = Graph::new();
        let dest = cx.tensor(vec![6], DType::F32);
        let idx = cx.tensor(vec![3], luminal::dtype::DType::Int);
        let src = cx.tensor(vec![3], DType::F32);
        let out = src.scatter1d(idx, dest);

        let bound = crate::bindings::ReferenceBindings::leaves(&cx.logical)
            .bind(&cx.logical)
            .expect("recorder clean");
        let text = format!("{}\n\n{}", crate::assembled_program(), bound.text());
        let mut egraph = luminal::egglog_snippet::new_egraph();
        egraph
            .parse_and_run_program(None, &text)
            .expect("program runs");
        let serialized = egraph.serialize_compact_filtered(|_| true);
        let allow = crate::reference_allow_list();
        let extracted = crate::extractor::extract_layout_ir_with_ops_and_matchers(
            &serialized,
            Some(&allow),
            &crate::ops::built_in_matchers(),
        )
        .expect("extracts")
        .expect("plan");
        let dps = luminal::dps::dps_rewrite(&extracted);
        let view =
            luminal::egglog_utils::eclass::EGraphView::new(&serialized, crate::decoder_registry());
        let layouts = luminal::layouts::decode_layout_table(
            &view,
            &dps,
            "test",
            &mut luminal::layouts::LayoutDecodeCache::new(),
        )
        .expect("layouts decode");
        let plan = luminal::bufferize::bufferize(&dps, &layouts).expect("bufferizes");
        let mut rt = crate::ReferenceRuntime::default();
        rt.stage_bindings(&bound.inputs, &bound.outputs);
        rt.load_plan(plan, Default::default());
        rt.set_data(dest.id, (0..6).map(|v| v as f32).collect::<Vec<f32>>());
        rt.set_data(idx.id, vec![1i32, 4, 1]); // 1 appears twice — conflict
        rt.set_data(src.id, vec![10.0, 20.0, 30.0]);
        let err = rt.execute().expect_err("duplicate targets must refuse");
        assert!(
            format!("{err:#}").contains("conflicting scatter writes"),
            "attributable conflict message, got: {err:#}"
        );

        let _ = out;
    }

    /// The REFUSAL MECHANISM: a construct the recorder cannot lower
    /// refuses at the construction site, loudly, carrying its
    /// attributable reason — never mistranslates, and never leaves a
    /// half-recorded graph behind to be discovered later. (NO public
    /// frontend construct refuses here — the recorder covers the whole
    /// live surface — so this pokes the mechanism directly; internal
    /// guards like the multi-dim iota tripwire go through the same
    /// door.)
    #[test]
    #[should_panic(expected = "synthetic guard tripped at t0 (mechanism test)")]
    fn recorder_refusals_are_loud() {
        let mut cx = Graph::new();
        let x = cx.tensor(vec![2, 3], DType::F32);
        let _out = x;
        cx.logical
            .refuse("synthetic guard tripped at t0 (mechanism test)");
    }

    /// M3 STEP 1: THE FIRST NATIVE DIFFERENTIAL — the recorder's model +
    /// the reference binding generator, with NO translator anywhere,
    /// against their full search + runtime.
    #[test]
    fn differential_native_recorder_simple_elementwise() {
        let build = || {
            let mut cx = Graph::new();
            let b = cx.tensor(vec![3], DType::F32);
            let c = cx.tensor(vec![3], DType::F32);
            let g = cx.tensor(vec![3], DType::F32);
            let e = cx.tensor(vec![3], DType::F32);
            let a = b * c + g;
            let d = (b * c / e).sin();
            (cx, b, c, g, e, a, d)
        };
        let b_data = vec![1.0, 2.0, 3.0];
        let c_data = vec![4.0, 5.0, 6.0];
        let g_data = vec![0.5, -1.5, 2.5];
        let e_data = vec![2.0, 4.0, 8.0];

        // GOLDEN (pinned from their ReferenceRuntime before its deletion — Step 4b ruling).
        let expected_a = vec![4.5, 8.5, 20.5];
        // GOLDEN (pinned from their ReferenceRuntime before its deletion — Step 4b ruling).
        let expected_d = vec![0.9092974, 0.5984721, 0.7780732];
        let (cx2, b2, c2, g2, e2, a2, d2) = build();
        crate::bindings::ReferenceBindings::leaves(&cx2.logical)
            .bind(&cx2.logical)
            .expect("native program");
        let ours = run_reference(
            &cx2,
            &[
                (b2.id, b_data.into()),
                (c2.id, c_data.into()),
                (g2.id, g_data.into()),
                (e2.id, e_data.into()),
            ],
        );
        assert_close(ours.get_f32(a2.id).unwrap(), &expected_a);
        assert_close(ours.get_f32(d2.id).unwrap(), &expected_d);
    }

    /// TYPED-BUFFERS differential: lt produces a genuinely BOOLEAN
    /// intermediate (byte-backed u8 in reference storage; the logical dtype
    /// stays 1-bit), cast bridges it back to f32 as exact 0/1 indicators,
    /// and blend arithmetic runs downstream — element-for-element against
    /// their full search + ReferenceRuntime.
    #[test]
    fn differential_less_than_cast_against_reference_runtime() {
        use luminal::dtype::DType;
        let build = || {
            let mut cx = Graph::new();
            let x = cx.tensor(vec![2, 3], DType::F32);
            let y = cx.tensor(vec![2, 3], DType::F32);
            let out = x.lt(y).cast(DType::F32) * 3.0 + 1.0;
            (cx, x, y, out)
        };
        let x_data = vec![1.0, 5.0, 2.0, 8.0, -1.0, 0.0];
        let y_data = vec![2.0, 4.0, 2.0, 9.0, -2.0, 0.5];

        // GOLDEN (pinned from their ReferenceRuntime before its deletion — Step 4b ruling).
        let expected = vec![4.0, 1.0, 1.0, 4.0, 1.0, 4.0];
        let (cx2, x2, y2, out2) = build();
        let bound = crate::bindings::ReferenceBindings::leaves(&cx2.logical)
            .bind(&cx2.logical)
            .expect("native program");
        assert!(
            bound.text().contains("LogicalLessThan") && bound.text().contains("LogicalCast"),
            "comparison + cast expected in the model:\n{}",
            bound.text()
        );
        let ours = run_reference(&cx2, &[(x2.id, x_data.into()), (y2.id, y_data.into())]);
        assert_close(ours.get_f32(out2.id).unwrap(), &expected);
    }

    /// BOOL8 BOUNDARY differential (ruling 2026-07-30): a bare lt output
    /// crosses the boundary as Bool8 — the translator inserts the
    /// LogicalCast to Bool8, the boundary layout speaks (bits-of (Bool8)),
    /// and get_bool8 yields exactly the two legal codes — against their
    /// runtime's native Vec<bool> for the same graph.
    #[test]
    fn differential_bool8_boundary_against_reference_runtime() {
        let build = || {
            let mut cx = Graph::new();
            let x = cx.tensor(vec![2, 3], DType::F32);
            let y = cx.tensor(vec![2, 3], DType::F32);
            let out = x.lt(y);
            (cx, x, y, out)
        };
        let x_data = vec![1.0, 5.0, 2.0, 8.0, -1.0, 0.0];
        let y_data = vec![2.0, 4.0, 2.0, 9.0, -2.0, 0.5];

        // GOLDEN (pinned; x.lt(y) elementwise on the fixed data).
        let expected: Vec<bool> = vec![true, false, false, true, false, true];
        let (cx2, x2, y2, out2) = build();
        let bound = crate::bindings::ReferenceBindings::leaves(&cx2.logical)
            .bind(&cx2.logical)
            .expect("native program");
        assert!(
            bound.text().contains("(LogicalCast v") && bound.text().contains("(Bool8)"),
            "boundary Bool8 cast expected in the binding:\n{}",
            bound.text()
        );
        assert!(
            bound.text().contains("(bits-of (Bool8))"),
            "Bool8 boundary layout width expected:\n{}",
            bound.text()
        );
        let ours = run_reference(&cx2, &[(x2.id, x_data.into()), (y2.id, y_data.into())]);
        let codes = ours.get_bool8(out2.id).expect("bool8 boundary");
        assert_eq!(codes.len(), expected.len());
        for (index, (code, truth)) in codes.iter().zip(&expected).enumerate() {
            assert!(*code <= 1, "ill-formed Bool8 code {code} at {index}");
            assert_eq!(
                *code == 1,
                *truth,
                "element {index}: our code {code} vs their {truth}"
            );
        }
    }

    /// RESHAPE differentials: split (mixed-radix group entries), merge
    /// (div/rem digit entries), and flatten (a multi-axis merge run) — all
    /// read structurally off the tracker strides, no seam nodes needed.
    #[test]
    fn differential_reshapes_against_reference_runtime() {
        let build = || {
            let mut cx = Graph::new();
            let a = cx.tensor(vec![12], DType::F32);
            let b = cx.tensor(vec![3, 4], DType::F32);
            let split_out = a.split_dims(0, 4) * b; // [12] -> [3,4]
            let c = cx.tensor(vec![3, 4], DType::F32);
            let d = cx.tensor(vec![12], DType::F32);
            let merge_out = c.merge_dims(0, 1) * d; // [3,4] -> [12]
            let e = cx.tensor(vec![2, 3, 2], DType::F32);
            let f = cx.tensor(vec![12], DType::F32);
            let flatten_out = e.flatten() * f; // [2,3,2] -> [12]
            (cx, a, b, c, d, e, f, split_out, merge_out, flatten_out)
        };
        let v12a: Vec<f32> = (0..12).map(|v| v as f32 + 1.0).collect();
        let v12b: Vec<f32> = (0..12).map(|v| v as f32 * 0.5 - 2.0).collect();
        let v12c: Vec<f32> = (0..12).map(|v| (v * v) as f32).collect();
        let v12d: Vec<f32> = (0..12).map(|v| v as f32 - 6.0).collect();
        let v12e: Vec<f32> = (0..12).map(|v| v as f32 * 1.5).collect();
        let v12f: Vec<f32> = (0..12).map(|v| 12.0 - v as f32).collect();

        // GOLDEN (pinned from their ReferenceRuntime before its deletion — Step 4b ruling).
        let expected_flatten = vec![
            0.0, 16.5, 30.0, 40.5, 48.0, 52.5, 54.0, 52.5, 48.0, 40.5, 30.0, 16.5,
        ];
        // GOLDEN (pinned from their ReferenceRuntime before its deletion — Step 4b ruling).
        let expected_merge = vec![
            -0.0, -5.0, -16.0, -27.0, -32.0, -25.0, 0.0, 49.0, 128.0, 243.0, 400.0, 605.0,
        ];
        // GOLDEN (pinned from their ReferenceRuntime before its deletion — Step 4b ruling).
        let expected_split = vec![
            -2.0, -3.0, -3.0, -2.0, 0.0, 3.0, 7.0, 12.0, 18.0, 25.0, 33.0, 42.0,
        ];
        let (cx2, a2, b2, c2, d2, e2, f2, split2, merge2, flatten2) = build();
        let ours = run_reference(
            &cx2,
            &[
                (a2.id, v12a.into()),
                (b2.id, v12b.into()),
                (c2.id, v12c.into()),
                (d2.id, v12d.into()),
                (e2.id, v12e.into()),
                (f2.id, v12f.into()),
            ],
        );
        assert_close(ours.get_f32(split2.id).unwrap(), &expected_split);
        assert_close(ours.get_f32(merge2.id).unwrap(), &expected_merge);
        assert_close(ours.get_f32(flatten2.id).unwrap(), &expected_flatten);
    }

    /// REPEAT differential: tiling strides (z % d) lift into IntTruncRem
    /// map entries.
    #[test]
    fn differential_repeat_against_reference_runtime() {
        let build = || {
            let mut cx = Graph::new();
            let x = cx.tensor(vec![3], DType::F32);
            let y = cx.tensor(vec![12], DType::F32);
            let out = x.repeat(vec![4]) * y;
            (cx, x, y, out)
        };
        let x_data = vec![1.0, 2.0, 3.0];
        let y_data: Vec<f32> = (0..12).map(|v| v as f32 + 0.5).collect();

        // GOLDEN (pinned from their ReferenceRuntime before its deletion — Step 4b ruling).
        let expected = vec![
            0.5, 3.0, 7.5, 3.5, 9.0, 16.5, 6.5, 15.0, 25.5, 9.5, 21.0, 34.5,
        ];
        let (cx2, x2, y2, out2) = build();
        let ours = run_reference(&cx2, &[(x2.id, x_data.into()), (y2.id, y_data.into())]);
        assert_close(ours.get_f32(out2.id).unwrap(), &expected);
    }

    /// Reduction differential: sum over the front axis of a [2, 3] tensor,
    /// crossing the axis-convention flip and the reduce kernel.
    #[test]
    fn differential_sum_reduce_against_reference_runtime() {
        let build = || {
            let mut cx = Graph::new();
            let x = cx.tensor(vec![2, 3], DType::F32);
            let s = x.sum(vec![0]);
            (cx, x, s)
        };
        let x_data = vec![1.0, 2.0, 3.0, 10.0, 20.0, 30.0];

        // GOLDEN (pinned from their ReferenceRuntime before its deletion — Step 4b ruling).
        let expected = vec![11.0, 22.0, 33.0];
        let (cx2, x2, s2) = build();
        let ours = run_reference(&cx2, &[(x2.id, x_data.into())]);
        assert_close(ours.get_f32(s2.id).unwrap(), &expected);
    }

    /// NARROW INTEGERS WRAP AT THEIR OWN WIDTH (carve-out 2026-09-02,
    /// main #399's `reference_narrow_integer_add_wraps_in_declared_dtype`
    /// re-expressed end to end). Main asserted this against a bare
    /// `ReferenceData` op; here the same values go through the real
    /// recorder / search / execute ladder and read back through the
    /// STRICTLY NON-WIDENING getters, which is the other half of main's
    /// claim: an I8 result is `i8`, not an i32 that happens to be small.
    ///
    /// This is the CARVE-OUT under review: I32 and I64 keep the
    /// non-wrapping ruling of 2026-08-11 and would refuse these same
    /// operands loudly.
    #[test]
    fn narrow_int_add_wraps_at_its_own_width() {
        let mut cx = luminal::graph::Graph::new();
        let a = cx.tensor(vec![2], DType::I8);
        let b = cx.tensor(vec![2], DType::I8);
        let out = a + b;
        let rt = crate::harness::run_reference(
            &cx,
            &[
                (a.id, TypedBuffer::I8(vec![127, -128])),
                (b.id, TypedBuffer::I8(vec![1, -1])),
            ],
        );
        assert_eq!(rt.get_i8(out.id).unwrap(), &vec![-128i8, 127]);

        let mut cx = luminal::graph::Graph::new();
        let a = cx.tensor(vec![2], DType::U8);
        let b = cx.tensor(vec![2], DType::U8);
        let out = a + b;
        let rt = crate::harness::run_reference(
            &cx,
            &[
                (a.id, TypedBuffer::U8(vec![255, 0])),
                (b.id, TypedBuffer::U8(vec![1, 255])),
            ],
        );
        assert_eq!(rt.get_u8(out.id).unwrap(), &vec![0u8, 255]);

        let mut cx = luminal::graph::Graph::new();
        let a = cx.tensor(vec![2], DType::I16);
        let b = cx.tensor(vec![2], DType::I16);
        let out = a + b;
        let rt = crate::harness::run_reference(
            &cx,
            &[
                (a.id, TypedBuffer::I16(vec![32_767, -32_768])),
                (b.id, TypedBuffer::I16(vec![1, -1])),
            ],
        );
        assert_eq!(rt.get_i16(out.id).unwrap(), &vec![-32_768i16, 32_767]);
    }

    /// NARROW-INT CASTS TRUNCATE — main #399's
    /// `reference_narrow_integer_casts_preserve_native_widths`, same
    /// source values and the same expected results, through this
    /// branch's cast kernel. The wide targets are NOT part of the
    /// carve-out: `I64 -> I32` still refuses out of range, which the
    /// last act pins.
    #[test]
    fn narrow_int_casts_truncate_and_wide_casts_stay_checked() {
        let source = vec![-32_769i32, -129, -128, -1, 0, 127, 128, 255, 256];

        let mut cx = luminal::graph::Graph::new();
        let x = cx.tensor(vec![9], DType::Int);
        let out = x.cast(DType::I8);
        let rt = crate::harness::run_reference(&cx, &[(x.id, source.clone().into())]);
        assert_eq!(
            rt.get_i8(out.id).unwrap(),
            &vec![-1i8, 127, -128, -1, 0, 127, -128, -1, 0]
        );

        let mut cx = luminal::graph::Graph::new();
        let x = cx.tensor(vec![9], DType::Int);
        let out = x.cast(DType::U8);
        let rt = crate::harness::run_reference(&cx, &[(x.id, source.clone().into())]);
        assert_eq!(
            rt.get_u8(out.id).unwrap(),
            &vec![255u8, 127, 128, 255, 0, 127, 128, 255, 0]
        );

        let mut cx = luminal::graph::Graph::new();
        let x = cx.tensor(vec![9], DType::Int);
        let out = x.cast(DType::I16);
        let rt = crate::harness::run_reference(&cx, &[(x.id, source.clone().into())]);
        assert_eq!(
            rt.get_i16(out.id).unwrap(),
            &vec![32_767i16, -129, -128, -1, 0, 127, 128, 255, 256]
        );

        // The wide half of the policy, unchanged by the carve-out.
        let mut cx = luminal::graph::Graph::new();
        let x = cx.tensor(vec![1], DType::I64);
        let _out = x.cast(DType::Int);
        let mut rt = ReferenceRuntime::load(&cx).expect("native load");
        let mut data = FxHashMap::default();
        data.insert(x.id, TypedBuffer::I64(vec![i64::from(i32::MAX) + 1]));
        let err = rt
            .search(
                &Default::default(),
                &Default::default(),
                &data,
                &crate::search::harness_search_options(),
            )
            .unwrap_err();
        let message = format!("{err:#}");
        assert!(
            message.contains("cast i64 -> i32 out of range at value 2147483648"),
            "i64 -> i32 must stay CHECKED (ruling 2026-08-11), got: {message}"
        );
    }

    /// INTEGER `abs()` EXECUTES (main #399's dtype-aware `abs`,
    /// re-expressed). Before this, `abs()` on any integer went through
    /// `relu` -> `maximum_f32` -> `constant_f32(0.0).cast(Int)`, and
    /// that F32 -> Int cast is REFUSED at authoring, so integer `abs`
    /// panicked before it recorded anything. Now it is
    /// `x * (1 - 2*(x < 0))` built from INT constants.
    ///
    /// At the signed minimum the result is the signed minimum: |i16::MIN|
    /// is not representable in i16, and under the narrow-int carve-out
    /// the multiplication wraps, which is exactly what torch reports.
    #[test]
    fn integer_abs_executes_and_wraps_at_the_signed_minimum() {
        let mut cx = luminal::graph::Graph::new();
        let x = cx.tensor(vec![4], DType::I16);
        let out = x.abs();
        let rt = crate::harness::run_reference(
            &cx,
            &[(x.id, TypedBuffer::I16(vec![-3, 0, 5, i16::MIN]))],
        );
        assert_eq!(rt.get_i16(out.id).unwrap(), &vec![3i16, 0, 5, i16::MIN]);

        // Int stays proof-gated (2026-08-11), so the caller attests the
        // range; inside it the answer is exact.
        let mut cx = luminal::graph::Graph::new();
        let x = cx.tensor(vec![4], DType::Int);
        let out = x.abs();
        let rt = crate::harness::run_reference_with_ranges(
            &cx,
            &[(x.id, vec![-3i32, 0, 5, -7].into())],
            &[(x.id, -10, 10)],
        );
        assert_eq!(rt.get_i32(out.id).unwrap(), &vec![3i32, 0, 5, 7]);
    }

    /// A FLOAT -> NARROW-INT CAST IS STILL REFUSED. Main #399's
    /// `to_i8_vec` family truncates from any source, floats included;
    /// this branch does not carry that half. The carve-out is about
    /// integer WIDTH, not about making a lossy float read implicit
    /// (cast policy 2026-08-11), and the refusal is at AUTHORING so the
    /// model's author sees it rather than the search.
    #[test]
    fn float_to_narrow_int_cast_is_refused_at_authoring() {
        let refusal = std::panic::catch_unwind(|| {
            let mut cx = luminal::graph::Graph::new();
            let x = cx.tensor(vec![4], DType::F32);
            let _ = x.cast(DType::I8);
        })
        .unwrap_err();
        let message = refusal
            .downcast_ref::<String>()
            .cloned()
            .unwrap_or_default();
        assert!(
            message.contains("F32") && message.contains("I8") && message.contains("refused"),
            "expected the float -> int cast refusal, got: {message:?}"
        );
    }

    /// F64 IS A REAL EXECUTABLE DTYPE (ruling 2026-09-02, main #398's
    /// `f64_fn` unary kernels re-expressed). Main's
    /// `reference_unary_ops_execute_f64_natively` rewritten against
    /// this branch's runtime: an F64 input through `sqrt` on the real
    /// search-and-execute ladder, read back as `f64`, BIT-EXACT
    /// against `f64::sqrt`.
    ///
    /// The assertion is exact equality, not a tolerance, and `1e300`
    /// is the load-bearing value: it has no f32 representation at all,
    /// so any bridge through F32 anywhere in staging, execution or
    /// readback turns it into an infinity and this test fails. `0.1`
    /// covers the quieter direction — its f32 round trip differs from
    /// its f64 value in the 9th significant digit.
    #[test]
    fn f64_unary_round_trips_exactly() {
        let mut cx = luminal::graph::Graph::new();
        let x = cx.tensor(vec![4], DType::F64);
        let out = x.sqrt();

        let values = vec![2.0f64, 3.0, 0.1, 1e300];
        let rt = crate::harness::run_reference(&cx, &[(x.id, TypedBuffer::F64(values.clone()))]);

        let expected: Vec<f64> = values.iter().map(|v| v.sqrt()).collect();
        assert_eq!(
            rt.get_f64(out.id).unwrap(),
            &expected,
            "F64 sqrt must be bit-exact double precision, never an f32 bridge"
        );
        assert!(
            expected[3].is_finite(),
            "sqrt(1e300) is finite in f64 and infinite in f32 — the whole point"
        );
        // And the readback is TYPED: asking for f32 refuses by name
        // rather than narrowing.
        let err = rt.get_f32(out.id).unwrap_err();
        assert!(
            err.to_string()
                .contains("expected an f32 buffer, found f64"),
            "typed readback must refuse, got: {err}"
        );
    }

    /// NARROW-FLOAT STORAGE (LUM-1099). An F16 input through the opmath
    /// shape the translator emits — widen to F32, compute, round back —
    /// reads back as f16 codes, BIT-EXACT against `half`'s own rounding
    /// of the f32 result. Every value is chosen so the f32 result is not
    /// an f16 value: the final cast must round (to nearest even), and the
    /// readback must be the code, never a widened float.
    #[test]
    fn f16_round_trips_through_opmath_exactly() {
        use half::f16;
        let mut cx = luminal::graph::Graph::new();
        let x = cx.tensor(vec![4], DType::F16);
        let out = x.cast(DType::F32).sqrt().cast(DType::F16);

        let inputs: Vec<f16> = [2.0f32, 3.0, 0.1, 60000.0]
            .iter()
            .map(|v| f16::from_f32(*v))
            .collect();
        let rt = crate::harness::run_reference(&cx, &[(x.id, TypedBuffer::F16(inputs.clone()))]);

        let expected: Vec<f16> = inputs
            .iter()
            .map(|v| f16::from_f32(v.to_f32().sqrt()))
            .collect();
        assert_eq!(rt.get_f16(out.id).unwrap(), &expected);
        // Typed readback refuses to widen.
        let err = rt.get_f32(out.id).unwrap_err();
        assert!(
            err.to_string()
                .contains("expected an f32 buffer, found f16"),
            "{err}"
        );
    }

    /// The bf16 twin, with values whose f32 square roots sit between two
    /// bf16 codes (7 mantissa bits), so rounding is exercised.
    #[test]
    fn bf16_round_trips_through_opmath_exactly() {
        use half::bf16;
        let mut cx = luminal::graph::Graph::new();
        let x = cx.tensor(vec![3], DType::Bf16);
        let out = x.cast(DType::F32).sqrt().cast(DType::Bf16);

        let inputs: Vec<bf16> = [2.0f32, 1e30, 7.0]
            .iter()
            .map(|v| bf16::from_f32(*v))
            .collect();
        let rt = crate::harness::run_reference(&cx, &[(x.id, TypedBuffer::Bf16(inputs.clone()))]);

        let expected: Vec<bf16> = inputs
            .iter()
            .map(|v| bf16::from_f32(v.to_f32().sqrt()))
            .collect();
        assert_eq!(rt.get_bf16(out.id).unwrap(), &expected);
    }

    /// Staging never converts: f32 data into an F16 input buffer is a
    /// loud variant refusal at execute, exactly as for Bool8.
    #[test]
    fn f16_input_refuses_f32_staging() {
        use half::f16;
        let mut cx = luminal::graph::Graph::new();
        let x = cx.tensor(vec![2], DType::F16);
        let _out = x.cast(DType::F32).sqrt();
        let mut rt = ReferenceRuntime::load(&cx).expect("native load");
        let mut data = FxHashMap::default();
        data.insert(
            x.id,
            TypedBuffer::F16(vec![f16::from_f32(1.0), f16::from_f32(2.0)]),
        );
        rt.search(
            &Default::default(),
            &Default::default(),
            &data,
            &crate::search::harness_search_options(),
        )
        .expect("search finds a plan");
        rt.set_data(x.id, vec![1.0f32, 2.0]);
        let err = rt.execute().unwrap_err();
        assert!(err.to_string().contains("staging never converts"), "{err}");
    }
    /// TYPED-BUFFERS LANDING B PINS (2026-08-11).
    /// Bool8 INPUT staging end to end: a Bool input tensor takes caller
    /// codes through the validated constructor, the indicator cast
    /// turns them into exact 0/1 weights, and (a) ill-formed codes are
    /// refused at the door, (b) an f32 payload staged into the boolean
    /// buffer is a loud variant refusal at execute — staging never
    /// converts.
    #[test]
    fn differential_bool8_input_staging() {
        let mut cx = luminal::graph::Graph::new();
        let mask = cx.tensor(vec![4], DType::Bool);
        let x = cx.tensor(vec![4], DType::F32);
        let out = mask.cast(DType::F32) * x;

        let x_vals = vec![2.0f32, 3.0, 5.0, 7.0];
        let codes = TypedBuffer::bool8(vec![1u8, 0, 1, 0]).expect("legal codes");
        let rt =
            crate::harness::run_reference(&cx, &[(mask.id, codes), (x.id, x_vals.clone().into())]);
        assert_close(rt.get_f32(out.id).unwrap(), &[2.0, 0.0, 5.0, 0.0]);

        // (a) the two-legal-codes door
        let err = TypedBuffer::bool8(vec![0u8, 2]).unwrap_err();
        assert!(err.to_string().contains("ill-formed code 2"), "{err}");

        // (b) staging never converts: f32 into the boolean buffer refuses
        let mut cx2 = luminal::graph::Graph::new();
        let mask2 = cx2.tensor(vec![4], DType::Bool);
        let x2 = cx2.tensor(vec![4], DType::F32);
        let out2 = mask2.cast(DType::F32) * x2;
        let _ = out2;
        let mut rt2 = ReferenceRuntime::load(&cx2).expect("native load");
        let mut data = FxHashMap::default();
        data.insert(mask2.id, TypedBuffer::bool8(vec![1u8, 0, 1, 0]).unwrap());
        data.insert(x2.id, x_vals.clone().into());
        rt2.search(
            &Default::default(),
            &Default::default(),
            &data,
            &crate::search::harness_search_options(),
        )
        .expect("search finds a plan");
        rt2.set_data(mask2.id, vec![1.0f32, 0.0, 1.0, 0.0]);
        rt2.set_data(x2.id, x_vals);
        let err = rt2.execute().unwrap_err();
        assert!(
            err.to_string().contains("staging never converts"),
            "expected the variant refusal, got: {err}"
        );
    }

    /// Native Int output readback through get_i32, with the landing-D
    /// contract in play: the mul over caller data implements because
    /// the caller DECLARED the data's range.
    #[test]
    fn differential_int_output_reads_native() {
        let mut cx = luminal::graph::Graph::new();
        let idx = cx.tensor(vec![5], DType::Int);
        let out = idx * 3usize;
        let mut rt = ReferenceRuntime::load(&cx).expect("native load");
        rt.bind_value_range(idx.id, 0, 4).expect("range binds");
        let mut data = FxHashMap::default();
        data.insert(idx.id, vec![0i32, 1, 2, 3, 4].into());
        rt.search(
            &Default::default(),
            &Default::default(),
            &data,
            &crate::search::harness_search_options(),
        )
        .expect("proven mul implements");
        rt.set_data(idx.id, vec![0i32, 1, 2, 3, 4]);
        rt.execute().expect("executes");
        assert_eq!(rt.get_i32(out.id).unwrap(), &vec![0i32, 3, 6, 9, 12]);
    }

    /// LANDING D, the whole non-wrapping story: (1) a plain Int add
    /// over UNATTESTED caller data is UNPROVABLE — no implementation
    /// mints and the search refuses loudly (there is no Strict escape
    /// hatch, by ruling: reject, never check-and-hope); (2)
    /// `bind_value_range` supplies the caller's attestation and the
    /// SAME graph proves, executes, and reads back exactly — while the
    /// kernel keeps its checked arithmetic as the proof's tripwire.
    #[test]
    fn int_add_proof_gating() {
        // Act 1: unproven plain add refuses at search.
        let mut cx = luminal::graph::Graph::new();
        let a = cx.tensor(vec![1], DType::Int);
        let b = cx.tensor(vec![1], DType::Int);
        let _out = a + b;
        let mut rt = ReferenceRuntime::load(&cx).expect("native load");
        let mut data = FxHashMap::default();
        data.insert(a.id, vec![1i32].into());
        data.insert(b.id, vec![2i32].into());
        let err = rt
            .search(
                &Default::default(),
                &Default::default(),
                &data,
                &crate::search::harness_search_options(),
            )
            .unwrap_err();
        let message = format!("{err:#}");
        assert!(
            message.contains("no candidate genome"),
            "expected the unproven refusal, got: {message}"
        );
        assert!(
            message.contains("UNPROVEN") && message.contains("bind_value_range"),
            "the refusal must name the missing proof and the attestation \
             door, got: {message}"
        );

        // Act 2: the same graph under declared value ranges proves and runs.
        let mut cx = luminal::graph::Graph::new();
        let a = cx.tensor(vec![1], DType::Int);
        let b = cx.tensor(vec![1], DType::Int);
        let out = a + b;
        let mut rt = ReferenceRuntime::load(&cx).expect("native load");
        rt.bind_value_range(a.id, 0, 1000).expect("range binds");
        rt.bind_value_range(b.id, 0, 1000).expect("range binds");
        rt.search(
            &Default::default(),
            &Default::default(),
            &data,
            &crate::search::harness_search_options(),
        )
        .expect("proven add implements");
        rt.set_data(a.id, vec![700i32]);
        rt.set_data(b.id, vec![300i32]);
        rt.execute().expect("proven add executes");
        assert_eq!(rt.get_i32(out.id).unwrap(), &vec![1000i32]);
    }

    /// STORAGE BOUNDS: a value read from storage lies in its dtype's range,
    /// so an unattested Int / Int64 input is bounded by its dtype and an
    /// add of zero proves in width. Two full-range inputs still do not
    /// (`int_add_proof_gating`): only stored values are seeded, never
    /// arithmetic results.
    #[test]
    fn int_inputs_carry_their_dtype_range() {
        for dtype in [DType::Int, DType::I64] {
            let mut cx = luminal::graph::Graph::new();
            let a = cx.tensor(vec![3], dtype);
            let zero = cx.constant_i32(0).cast(dtype).expand_rhs(a.dims());
            let out = a + zero;
            let mut rt = ReferenceRuntime::load(&cx).expect("native load");
            let mut data = FxHashMap::default();
            let staged: TypedBuffer = match dtype {
                DType::Int => vec![i32::MIN, -7, i32::MAX].into(),
                _ => vec![i64::MIN, -7, i64::MAX].into(),
            };
            data.insert(a.id, staged.clone());
            rt.search(
                &Default::default(),
                &Default::default(),
                &data,
                &crate::search::harness_search_options(),
            )
            .unwrap_or_else(|err| {
                panic!("{dtype:?} input + 0 proves from storage bounds: {err:#}")
            });
            rt.set_data(a.id, staged);
            rt.execute().expect("bounded add executes");
            match dtype {
                DType::Int => {
                    assert_eq!(rt.get_i32(out.id).unwrap(), &vec![i32::MIN, -7, i32::MAX])
                }
                _ => assert_eq!(rt.get_i64(out.id).unwrap(), &vec![i64::MIN, -7, i64::MAX]),
            }
        }
    }

    /// A widening cast from narrow-integer storage carries the SOURCE
    /// dtype's range (narrow ints wrap, so every stored value is in range):
    /// negating a widened U8 is provably in Int64 width.
    #[test]
    fn widened_narrow_int_carries_its_source_range() {
        let mut cx = luminal::graph::Graph::new();
        let a = cx.tensor(vec![3], DType::U8);
        let out = -a.cast(DType::I64);
        let mut rt = ReferenceRuntime::load(&cx).expect("native load");
        let mut data = FxHashMap::default();
        data.insert(a.id, TypedBuffer::U8(vec![0, 7, 255]));
        rt.search(
            &Default::default(),
            &Default::default(),
            &data,
            &crate::search::harness_search_options(),
        )
        .unwrap_or_else(|err| panic!("negating a widened U8 proves: {err:#}"));
        rt.set_data(a.id, TypedBuffer::U8(vec![0, 7, 255]));
        rt.execute().expect("bounded negation executes");
        assert_eq!(rt.get_i64(out.id).unwrap(), &vec![0, -7, -255]);
    }

    /// A truncating cast is checked, so its result lies in the target
    /// dtype's range and can feed proof-gated arithmetic.
    #[test]
    fn truncating_cast_lies_in_its_target_range() {
        let mut cx = luminal::graph::Graph::new();
        let a = cx.tensor(vec![3], DType::F32);
        let truncated = a.trunc_cast(DType::Int);
        let zero = cx.constant_i32(0).expand_rhs(truncated.dims());
        let out = truncated + zero;
        let mut rt = ReferenceRuntime::load(&cx).expect("native load");
        let mut data = FxHashMap::default();
        data.insert(a.id, vec![-2.5f32, 0.75, 41.9].into());
        rt.search(
            &Default::default(),
            &Default::default(),
            &data,
            &crate::search::harness_search_options(),
        )
        .unwrap_or_else(|err| panic!("trunc_cast + 0 proves: {err:#}"));
        rt.set_data(a.id, vec![-2.5f32, 0.75, 41.9]);
        rt.execute().expect("bounded add executes");
        assert_eq!(rt.get_i32(out.id).unwrap(), &vec![-2, 0, 41]);
    }

    /// Search, stage `data`, execute: the shared driver of the wrapping tests.
    fn run_unattested(
        cx: &luminal::graph::Graph,
        data: FxHashMap<petgraph::graph::NodeIndex, TypedBuffer>,
    ) -> ReferenceRuntime {
        let mut rt = ReferenceRuntime::load(cx).expect("native load");
        rt.search(
            &Default::default(),
            &Default::default(),
            &data,
            &crate::search::harness_search_options(),
        )
        .unwrap_or_else(|err| panic!("wrapping arithmetic needs no proof: {err:#}"));
        for (id, value) in data {
            rt.set_data(id, value);
        }
        rt.execute().expect("wrapping arithmetic executes");
        rt
    }

    /// WRAPPING ARITHMETIC (PyTorch's integer semantics): total, so it plans
    /// over unattested caller data, and an overflow wraps modulo 2^w.
    #[test]
    fn wrapping_add_and_mul_wrap_on_overflow() {
        let mut cx = luminal::graph::Graph::new();
        let a = cx.tensor(vec![3], DType::Int);
        let b = cx.tensor(vec![3], DType::Int);
        let sum = a.wrapping_add(b);
        let product = a.wrapping_mul(b);
        let data = FxHashMap::from_iter([
            (a.id, vec![i32::MAX, -5, i32::MIN].into()),
            (b.id, vec![1i32, 7, -1].into()),
        ]);
        let rt = run_unattested(&cx, data);
        assert_eq!(rt.get_i32(sum.id).unwrap(), &vec![i32::MIN, 2, i32::MAX]);
        assert_eq!(
            rt.get_i32(product.id).unwrap(),
            &vec![i32::MAX, -35, i32::MIN]
        );

        let mut cx = luminal::graph::Graph::new();
        let a = cx.tensor(vec![2], DType::I64);
        let b = cx.tensor(vec![2], DType::I64);
        let sum = a.wrapping_add(b);
        let product = a.wrapping_mul(b);
        let data = FxHashMap::from_iter([
            (a.id, vec![i64::MAX, 3].into()),
            (b.id, vec![2i64, -4].into()),
        ]);
        let rt = run_unattested(&cx, data);
        assert_eq!(rt.get_i64(sum.id).unwrap(), &vec![i64::MIN + 1, -1]);
        assert_eq!(rt.get_i64(product.id).unwrap(), &vec![-2i64, -12]);
    }

    /// A wrapping sum along an axis wraps modulo 2^w, and an empty axis sums
    /// to zero.
    #[test]
    fn wrapping_sum_wraps_on_overflow() {
        let mut cx = luminal::graph::Graph::new();
        let a = cx.tensor(vec![2, 2], DType::I64);
        let rows = a.wrapping_sum(vec![1]);
        let all = a.wrapping_sum(vec![0, 1]);
        let data = FxHashMap::from_iter([(a.id, vec![i64::MAX, 1, -3, 5].into())]);
        let rt = run_unattested(&cx, data);
        assert_eq!(rt.get_i64(rows.id).unwrap(), &vec![i64::MIN, 2]);
        assert_eq!(rt.get_i64(all.id).unwrap(), &vec![i64::MIN + 2]);
    }

    /// The explicit rounding conversion rounds to nearest, ties to even,
    /// where the exact cast would refuse (past 2^24 for F32, 2^53 for F64).
    #[test]
    fn rounding_cast_rounds_to_nearest_even() {
        let mut cx = luminal::graph::Graph::new();
        let a = cx.tensor(vec![5], DType::Int);
        let b = cx.tensor(vec![4], DType::I64);
        let a32 = a.rounding_cast(DType::F32);
        let b64 = b.rounding_cast(DType::F64);
        let b32 = b.rounding_cast(DType::F32);
        let data = FxHashMap::from_iter([
            (
                a.id,
                vec![(1 << 24) + 1, (1 << 24) + 3, -(1 << 24) - 1, 7, i32::MAX].into(),
            ),
            (
                b.id,
                vec![(1i64 << 53) + 1, (1 << 53) + 3, i64::MIN, (1 << 62) + 1].into(),
            ),
        ]);
        let rt = run_unattested(&cx, data);
        assert_eq!(
            rt.get_f32(a32.id).unwrap(),
            &vec![16777216.0, 16777220.0, -16777216.0, 7.0, 2147483648.0]
        );
        assert_eq!(
            rt.get_f64(b64.id).unwrap(),
            &vec![
                9007199254740992.0,
                9007199254740996.0,
                -9223372036854775808.0,
                4611686018427387904.0
            ]
        );
        assert_eq!(rt.get_f32(b32.id).unwrap()[0], 9007199254740992.0);
    }

    /// Wrapping prefix scans and the wrapping product (PyTorch's integer
    /// `cumsum`, `cumprod` and `prod`) wrap modulo 2^w where the exact
    /// scans' checked accumulators would refuse.
    #[test]
    fn wrapping_scans_and_prod_wrap_on_overflow() {
        let mut cx = luminal::graph::Graph::new();
        let a = cx.tensor(vec![2, 2], DType::Int);
        let cumsum = a.wrapping_cumsum(vec![1]);
        let cumprod = a.wrapping_cumprod(vec![0]);
        let prod = a.wrapping_prod(vec![0, 1]);
        let data = FxHashMap::from_iter([(a.id, vec![i32::MAX, 1, 2, -3].into())]);
        let rt = run_unattested(&cx, data);
        assert_eq!(
            rt.get_i32(cumsum.id).unwrap(),
            &vec![i32::MAX, i32::MIN, 2, -1]
        );
        assert_eq!(rt.get_i32(cumprod.id).unwrap(), &vec![i32::MAX, 1, -2, -3]);
        assert_eq!(rt.get_i32(prod.id).unwrap(), &vec![6]);

        let mut cx = luminal::graph::Graph::new();
        let a = cx.tensor(vec![3], DType::I64);
        let cumsum = a.wrapping_cumsum(vec![0]);
        let cumprod = a.wrapping_cumprod(vec![0]);
        let data = FxHashMap::from_iter([(a.id, vec![i64::MIN, -1, 2].into())]);
        let rt = run_unattested(&cx, data);
        assert_eq!(
            rt.get_i64(cumsum.id).unwrap(),
            &vec![i64::MIN, i64::MAX, i64::MIN + 1]
        );
        assert_eq!(
            rt.get_i64(cumprod.id).unwrap(),
            &vec![i64::MIN, i64::MIN, 0]
        );
    }

    /// Where attested bounds prove the exact result in width, the wrapping
    /// op is unioned with its exact twin (both spellings are selectable and
    /// agree); UInt64 arithmetic already wraps, so its bridge always holds.
    #[test]
    fn wrapping_ops_bridge_to_their_exact_twins() {
        let mut cx = luminal::graph::Graph::new();
        let a = cx.tensor(vec![2], DType::Int);
        let b = cx.tensor(vec![2], DType::Int);
        let out = a.wrapping_add(b).wrapping_mul(a);
        let mut rt = ReferenceRuntime::load(&cx).expect("native load");
        rt.bind_value_range(a.id, -100, 100).expect("range binds");
        rt.bind_value_range(b.id, -100, 100).expect("range binds");
        let data =
            FxHashMap::from_iter([(a.id, vec![7i32, -9].into()), (b.id, vec![3i32, 4].into())]);
        rt.search(
            &Default::default(),
            &Default::default(),
            &data,
            &crate::search::harness_search_options(),
        )
        .expect("proven wrapping arithmetic implements");
        for (id, value) in data {
            rt.set_data(id, value);
        }
        rt.execute().expect("proven wrapping arithmetic executes");
        assert_eq!(rt.get_i32(out.id).unwrap(), &vec![70, 45]);

        let mut cx = luminal::graph::Graph::new();
        let a = cx.tensor(vec![2], DType::U64);
        let sum = a.wrapping_add(a);
        let data = FxHashMap::from_iter([(a.id, TypedBuffer::U64(vec![u64::MAX, 3]))]);
        let rt = run_unattested(&cx, data);
        assert_eq!(rt.get_u64(sum.id).unwrap(), &vec![u64::MAX - 1, 6]);
    }

    /// Int sum scans need NO attestation: the kernel checks every integer
    /// addition, so nothing is proof-gated.
    #[test]
    fn int_sum_scan_runs_unattested() {
        let mut cx = luminal::graph::Graph::new();
        let x = cx.tensor(vec![4], DType::Int);
        let out = x.cumsum(vec![0]);
        let mut rt = ReferenceRuntime::load(&cx).expect("native load");
        let mut data = FxHashMap::default();
        data.insert(x.id, vec![-2i32, 3, -4, 5].into());
        rt.search(
            &Default::default(),
            &Default::default(),
            &data,
            &crate::search::harness_search_options(),
        )
        .expect("unattested int sum scan implements");
        rt.set_data(x.id, vec![-2i32, 3, -4, 5]);
        rt.execute().expect("unattested int sum scan executes");
        assert_eq!(rt.get_i32(out.id).unwrap(), &vec![-2i32, 1, -3, 2]);
    }

    /// A prefix sum that leaves i32 range refuses loudly instead of
    /// wrapping. The search profiles by executing, so either step may raise it.
    #[test]
    fn int_sum_scan_overflow_fails_loudly() {
        let mut cx = luminal::graph::Graph::new();
        let x = cx.tensor(vec![4], DType::Int);
        let _out = x.cumsum(vec![0]);
        let mut rt = ReferenceRuntime::load(&cx).expect("native load");
        let values = vec![i32::MAX, 1, 0, 0];
        let mut data = FxHashMap::default();
        data.insert(x.id, values.clone().into());
        let result = rt
            .search(
                &Default::default(),
                &Default::default(),
                &data,
                &crate::search::harness_search_options(),
            )
            .and_then(|_| {
                rt.set_data(x.id, values.clone());
                rt.execute()
            });
        let err = result.expect_err("an overflowing prefix sum must refuse");
        let message = format!("{err:#}");
        assert!(
            message.contains("overflow"),
            "expected an overflow refusal, got: {message}"
        );
    }

    /// Int prod needs NO attestation: the kernel checks every integer
    /// multiplication, so nothing is proof-gated.
    #[test]
    fn int_prod_runs_unattested() {
        let mut cx = luminal::graph::Graph::new();
        let x = cx.tensor(vec![4], DType::Int);
        let out = x.cumprod(vec![0]);
        let mut rt = ReferenceRuntime::load(&cx).expect("native load");
        let mut data = FxHashMap::default();
        data.insert(x.id, vec![-2i32, 3, -4, 5].into());
        rt.search(
            &Default::default(),
            &Default::default(),
            &data,
            &crate::search::harness_search_options(),
        )
        .expect("unattested int prod implements");
        rt.set_data(x.id, vec![-2i32, 3, -4, 5]);
        rt.execute().expect("unattested int prod executes");
        assert_eq!(rt.get_i32(out.id).unwrap(), &vec![-2i32, -6, 24, 120]);
    }

    /// Int running maximum needs NO attestation: a maximum never leaves the
    /// operand range, so nothing is proof-gated.
    #[test]
    fn int_max_scan_runs_unattested() {
        let mut cx = luminal::graph::Graph::new();
        let x = cx.tensor(vec![4], DType::Int);
        let out = x.cummax(vec![0]);
        let mut rt = ReferenceRuntime::load(&cx).expect("native load");
        let mut data = FxHashMap::default();
        data.insert(x.id, vec![3i32, -7, 5, 4].into());
        rt.search(
            &Default::default(),
            &Default::default(),
            &data,
            &crate::search::harness_search_options(),
        )
        .expect("unattested int max scan implements");
        rt.set_data(x.id, vec![3i32, -7, 5, 4]);
        rt.execute().expect("unattested int max scan executes");
        assert_eq!(rt.get_i32(out.id).unwrap(), &vec![3i32, 3, 5, 5]);
    }

    /// A prefix product that leaves i32 range refuses loudly instead of
    /// wrapping. The search profiles by executing, so either step may raise it.
    #[test]
    fn int_prod_overflow_fails_loudly() {
        let mut cx = luminal::graph::Graph::new();
        let x = cx.tensor(vec![4], DType::Int);
        let _out = x.cumprod(vec![0]);
        let mut rt = ReferenceRuntime::load(&cx).expect("native load");
        let mut data = FxHashMap::default();
        data.insert(x.id, vec![65536i32, 65536, 1, 1].into());
        let err = match rt.search(
            &Default::default(),
            &Default::default(),
            &data,
            &crate::search::harness_search_options(),
        ) {
            Err(err) => err,
            Ok(_) => {
                rt.set_data(x.id, vec![65536i32, 65536, 1, 1]);
                rt.execute().expect_err("overflowing int prod refuses")
            }
        };
        let message = format!("{err:#}");
        assert!(
            message.contains("overflow"),
            "expected a loud overflow error, got: {message}"
        );
    }

    /// TruncDiv is proof-gated on the divisor excluding zero: with an
    /// attested positive divisor range it implements and truncates
    /// toward zero; without the attestation the divisor might be zero
    /// and the search refuses to find a plan at all.
    #[test]
    fn trunc_div_gating() {
        let mut cx = luminal::graph::Graph::new();
        let a = cx.tensor(vec![4], DType::Int);
        let b = cx.tensor(vec![4], DType::Int);
        let out = a.trunc_div(b);
        let mut rt = ReferenceRuntime::load(&cx).expect("native load");
        rt.bind_value_range(a.id, -100, 100).expect("range binds");
        rt.bind_value_range(b.id, 2, 4).expect("range binds");
        let mut data = FxHashMap::default();
        data.insert(a.id, vec![7i32, -7, 100, -1].into());
        data.insert(b.id, vec![2i32, 2, 3, 4].into());
        rt.search(
            &Default::default(),
            &Default::default(),
            &data,
            &crate::search::harness_search_options(),
        )
        .expect("proven trunc-div implements");
        rt.set_data(a.id, vec![7i32, -7, 100, -1]);
        rt.set_data(b.id, vec![2i32, 2, 3, 4]);
        rt.execute().expect("proven trunc-div executes");
        assert_eq!(rt.get_i32(out.id).unwrap(), &vec![3i32, -3, 33, 0]);

        // Without the divisor attestation the same graph REFUSES: the
        // bounds admit zero, so no implementation exists to find.
        let mut cx = luminal::graph::Graph::new();
        let a = cx.tensor(vec![1], DType::Int);
        let b = cx.tensor(vec![1], DType::Int);
        let _out = a.trunc_div(b);
        let mut rt = ReferenceRuntime::load(&cx).expect("native load");
        let mut data = FxHashMap::default();
        data.insert(a.id, vec![7i32].into());
        data.insert(b.id, vec![2i32].into());
        let err = rt
            .search(
                &Default::default(),
                &Default::default(),
                &data,
                &crate::search::harness_search_options(),
            )
            .unwrap_err();
        assert!(
            format!("{err:#}").contains("no candidate genome"),
            "expected the unattested refusal, got: {err:#}"
        );
    }
    #[test]
    fn bounded_program_runs_multiple_dimensions_and_preserves_other_ranges() {
        use luminal::shape::{DynMap, SymbolBounds};
        let mut graph = Graph::new();
        let x = graph.tensor(vec!['a', 'b'], DType::F32);
        let out = x * x + x;
        let bounds =
            SymbolBounds::from_ranges([('a'.into(), (2, 9)), ('b'.into(), (2, 5))]).unwrap();
        let dims: DynMap = [('a'.into(), 3), ('b'.into(), 2)].into_iter().collect();
        let mut runtime = ReferenceRuntime::load(&graph).unwrap();
        let data = [(x.id, vec![1.0f32; 6].into())].into_iter().collect();
        runtime
            .search(&bounds, &dims, &data, &crate::harness_search_options())
            .unwrap();
        for (a, b) in [(2, 2), (4, 3), (9, 5)] {
            runtime.set_dim('a', a);
            runtime.set_dim('b', b);
            let values: Vec<_> = (0..a * b).map(|v| v as f32 / 10.0).collect();
            let expected: Vec<_> = values.iter().map(|v| v * v + v).collect();
            runtime.set_data(x.id, values);
            runtime.execute().unwrap();
            for (actual, expected) in runtime.get_f32(out.id).unwrap().iter().zip(expected) {
                assert!((actual - expected).abs() < 1e-4);
            }
        }
        runtime.set_dim('a', 10);
        assert!(
            runtime
                .execute()
                .unwrap_err()
                .to_string()
                .contains("outside")
        );
    }

    #[test]
    fn symbolic_iota_reuses_one_program_across_dims() {
        use luminal::shape::{DynMap, IntExpr, SymbolBounds};
        let mut graph = Graph::new();
        let out = graph.arange(IntExpr::from('a'));
        let bounds = SymbolBounds::from_ranges([('a'.into(), (2, 9))]).unwrap();
        let dims: DynMap = [('a'.into(), 3)].into_iter().collect();
        let mut runtime = ReferenceRuntime::load(&graph).unwrap();
        let result = runtime
            .search(
                &bounds,
                &dims,
                &Default::default(),
                &crate::harness_search_options(),
            )
            .unwrap();
        assert!(
            result
                .best_plan
                .buffers
                .values()
                .any(|b| b.layout.literal_span_elements().is_none())
        );
        for a in [2, 3, 4, 7, 9] {
            runtime.set_dim('a', a);
            runtime.execute().unwrap();
            assert_eq!(
                runtime.get_i32(out.id).unwrap(),
                &(0..a as i32).collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn exact_dimensions_remain_guarded_after_specialization() {
        use luminal::shape::{DynMap, SymbolBounds};
        let mut graph = Graph::new();
        let x = graph.tensor(vec!['n'], DType::F32);
        let _out = x + x;
        let dims: DynMap = [('n'.into(), 1)].into_iter().collect();
        let bounds = SymbolBounds::exact(&dims).unwrap();
        let data = [(x.id, vec![2.0f32].into())].into_iter().collect();
        let mut runtime = ReferenceRuntime::load(&graph).unwrap();
        runtime
            .search(&bounds, &dims, &data, &crate::harness_search_options())
            .unwrap();
        runtime.set_dim('n', 2);
        assert!(
            runtime
                .execute()
                .unwrap_err()
                .to_string()
                .contains("outside [1, 1]")
        );
    }
}

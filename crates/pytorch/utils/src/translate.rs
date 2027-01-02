//! ATen (PT2 `model.json`) -> recorder-frontend translator.
//!
//! SSA values stay SSA; the model says nothing about boundary storage.
//! Which values leave, and through whose storage, is a table here, read
//! from the export's output specs: a functionalized mutation (PT2
//! `user_input_mutation`) records the mutated graph input's name as the
//! output's `mutation_target`, and the backend binds that output on that
//! input's buffer. One row per output spec, keyed by
//! the export's node: two nodes with equal values (a clone and what it
//! copies) are two rows, and the same node as writeback and user output
//! is one row, returned. The program must be functionalised before it
//! reaches here — an in-place op is refused, since which storage it
//! writes is not something a name can tell.
//!
//! Coverage is honest: an unknown ATen target bails with its name. This is
//! the M4 translator re-attachment, rebuilt against the native recorder.

use std::collections::HashMap;
use std::mem::{Discriminant, discriminant};

use anyhow::{Context, Result, anyhow, bail, ensure};
use luminal::prelude::*;
use rustc_hash::FxHashMap;

#[cfg(test)]
mod add_sub_tests;
#[cfg(test)]
mod all_gather_tests;
mod array_extra;
mod attention;
mod cat;
#[cfg(test)]
mod clamp_tests;
mod collectives;
mod complex;
mod conv;
#[cfg(test)]
mod conv_tests;
mod dim_arith;
mod elementwise_more;
mod expr;
mod frexp;
#[cfg(test)]
mod gcd_tests;
#[cfg(test)]
mod gelu_tests;
mod grouped_mm;
mod index;
#[cfg(test)]
mod index_tests;
#[cfg(test)]
mod integer_carrier_tests;
mod linalg;
#[cfg(test)]
mod matmul_tests;
mod movement_more;
#[cfg(test)]
mod one_hot_tests;
mod opinfo_more;
#[cfg(test)]
mod opinfo_more_tests;
#[cfg(test)]
mod opmath_tests;
mod ops;
mod pooling;
#[cfg(test)]
mod power_tests;
#[cfg(test)]
mod reduction_dtype_tests;
mod reductions_more;
#[cfg(test)]
mod remainder_tests;
#[cfg(test)]
mod repeat_tests;
#[cfg(test)]
mod scan_tests;
mod shifts;
#[cfg(test)]
mod slot_tests;
mod special;
#[cfg(test)]
mod special_tests;
mod stats_more;
mod strided;
#[cfg(test)]
mod strided_tests;
mod sympy;
#[cfg(test)]
pub(crate) mod test_support;
mod unary;
mod upsample;
mod util;

use ops::ReductionOp;
use reductions_more::AddMmVariant;
use stats_more::DistVariant;

use crate::boundary::{BoundaryPlan, RuntimeCheck, SlotKind};
use crate::declared_dtype::DeclaredDtype;
use crate::dim_range::{self, DimRange};
use crate::dtype::TorchDType;
use crate::pt2_parser::{InputKind, ParsedPT2};
use crate::pt2_schema::{Argument, DimSize, Node, NodeInput, RangeConstraint, TensorMeta};

/// One bound graph input, in export order.
pub struct TranslatedInput {
    pub graph_name: String,
    /// The constant's own name for a held tensor constant; `None` for a
    /// user input.
    pub parameter_name: Option<String>,
    pub kind: InputKind,
    pub tensor: NodeIndex,
    pub dtype: DType,
    /// Symbolic dims: literal extents and recorder dim symbols. Resolve with
    /// [`Translation::dims`] to recover the concrete shape.
    pub shape: Vec<IntExpr>,
}

/// One graph output, in export order.
pub struct TranslatedOutput {
    pub graph_name: String,
    pub tensor: NodeIndex,
    pub dtype: DType,
    /// Symbolic dims (see [`TranslatedInput::shape`]).
    pub shape: Vec<IntExpr>,
    /// For a mutation output: the graph name of the user input it writes
    /// into. These are writebacks, not returned tensors.
    pub mutation_target: Option<String>,
    /// Whether this output is part of the caller's returned pytree. A
    /// mutation-only sink is `false`; a mutated input that the model also
    /// returns is one output with `returned = true` and a target.
    pub returned: bool,
}

/// A translated program: the recorder graph plus its boundary tables.
pub struct Translation {
    pub graph: Graph,
    /// The process groups the program's collectives run on, by name: the
    /// runtime binds each to a transport while the program runs.
    pub collective_groups: Vec<String>,
    /// The tensors the program reads, each with storage: the arguments it
    /// reads and every tensor constant it holds.
    pub inputs: Vec<TranslatedInput>,
    /// The tensors the program writes. See [`OutputRow`](crate::boundary::OutputRow).
    pub outputs: Vec<TranslatedOutput>,
    /// The program's boundary, slot by slot: one argument per placeholder
    /// and one leaf per output, in torch's order. See the boundary module.
    pub boundary: BoundaryPlan,
    /// Recorder dim symbol -> the concrete hint torch exported with it.
    pub dims: HashMap<Symbol, usize>,
    /// PT2 symbol name -> recorder dim symbol, for runtime `set_dim` by name.
    pub symbols: HashMap<String, Symbol>,
    /// The dtype torch declared for every tensor value the translator
    /// bound. See the declared_dtype module.
    pub declared_dtypes: Vec<DeclaredDtype>,
    /// The range torch exported for each dynamic dimension the program
    /// names. See the dim_range module.
    pub dim_ranges: std::collections::BTreeMap<Symbol, DimRange>,
    /// The one device every tensor lives on; `None` when the export states
    /// no device. See the torch_device module.
    pub device: Option<crate::torch_device::TorchDevice>,
}

impl Translation {
    /// The symbol one integer argument defines at a call, with the value
    /// the call gives it; `None` for an argument that defines no symbol.
    ///
    /// A symbol's value is unsigned in the runtimes today, so a negative
    /// argument is refused by name rather than wrapped.
    pub fn int_binding(&self, graph_name: &str, value: i64) -> Result<Option<(Symbol, usize)>> {
        let slot = self
            .boundary
            .argument(graph_name)
            .map(|(_, slot)| slot)
            .filter(|slot| slot.kind == SlotKind::Int)
            .ok_or_else(|| anyhow!("{graph_name:?} is not an integer argument of this program"))?;
        let Some(name) = &slot.binds else {
            return Ok(None);
        };
        let symbol = *self.symbols.get(name).ok_or_else(|| {
            anyhow!("integer argument {graph_name:?} defines unknown symbol {name}")
        })?;
        let value = usize::try_from(value).map_err(|_| {
            anyhow!(
                "integer argument {graph_name:?} is {value}: it defines the symbol {name}, and \
                 a symbol's value is unsigned in this runtime (LUM-1337)"
            )
        })?;
        Ok(Some((symbol, value)))
    }
}

/// Observable IEEE-edge behavior of one PyTorch CPU GELU kernel.
#[derive(Clone, Copy, Debug, Default)]
pub struct CpuGeluBehavior {
    pub positive_infinity_is_nan: bool,
    pub preserves_negative_underflow_zero: bool,
}

/// PyTorch's selected CPU GELU behavior for every translated floating dtype.
/// This is probed from the originating process because an ATen dispatch stub
/// may fall back independently of the process-wide CPU capability label.
#[derive(Clone, Copy, Debug, Default)]
pub struct CpuGeluSemantics {
    pub f16: CpuGeluBehavior,
    pub bf16: CpuGeluBehavior,
    pub f32: CpuGeluBehavior,
    pub f64: CpuGeluBehavior,
}

impl CpuGeluSemantics {
    pub(crate) fn for_dtype(self, dtype: DType) -> Option<CpuGeluBehavior> {
        match dtype {
            DType::F16 => Some(self.f16),
            DType::Bf16 => Some(self.bf16),
            DType::F32 => Some(self.f32),
            DType::F64 => Some(self.f64),
            _ => None,
        }
    }
}

/// The dtypes a torch op performs its math in: tensor operands meet at
/// `common` (torch's TensorIterator common dtype, which for arithmetic is
/// the declared result dtype) and the math runs at `compute`.
#[derive(Clone, Copy)]
struct OpMath {
    common: DType,
    compute: DType,
}

/// Torch's opmath: half-precision math is performed in F32.
pub(crate) fn opmath_compute(common: DType) -> DType {
    match common {
        DType::F16 | DType::Bf16 => DType::F32,
        dtype => dtype,
    }
}

struct Translator<'a> {
    cx: Graph,
    /// The single device stated by the exported program. Some ATen
    /// operations have observable device-specific IEEE edge behavior.
    device: Option<crate::torch_device::TorchDevice>,
    /// Exact GELU edge semantics observed from the originating PyTorch CPU
    /// process. Host ISA bits and the process capability label are not enough
    /// to identify an individual ATen dispatch stub's fallback.
    cpu_gelu_semantics: Option<CpuGeluSemantics>,
    values: HashMap<String, GraphTensor>,
    /// Input values by graph name.
    input_values: HashMap<String, GraphTensor>,
    /// PT2 symbol name -> recorder dim symbol (dynamic dims).
    symbols: HashMap<String, Symbol>,
    /// PT2 symbol name -> torch's exported range constraint.
    ranges: HashMap<String, RangeConstraint>,
    /// Recorder symbols with the same exported ranges, used when shape
    /// equivalence depends on the valid dynamic-shape domain.
    symbol_ranges: FxHashMap<Symbol, sympy::ExprBounds>,
    /// Complex-is-a-virtual-type table: value name -> the two real
    /// components that carry it. HLIR never sees a complex dtype.
    complex_tensors: HashMap<String, complex::ComplexTensor>,
    parsed: &'a ParsedPT2,
    /// Recorder dim symbol -> concrete hint, seeded into the runtime.
    dims: HashMap<Symbol, usize>,
    /// The dtype pattern of the op being translated, when torch performs
    /// that op in opmath; `None` for the ops that round nothing.
    opmath: Option<OpMath>,
    storage_values: HashMap<String, strided::Backing>,
    storage_geometries: HashMap<String, (Vec<IntExpr>, IntExpr)>,
    /// One widening per (value, common dtype), so several nodes widening
    /// the same value share one cast.
    widened: HashMap<(NodeIndex, Discriminant<DType>), GraphTensor>,
    /// The runtime checks torch asserts in the graph, as read so far.
    checks: Vec<RuntimeCheck>,
    /// The process groups the program's collectives name.
    collective_groups: std::collections::BTreeSet<String>,
    /// How many AllGathers of each group the program has recorded so far:
    /// the next one's sequence.
    collective_sequence: HashMap<String, usize>,
}

/// Read one dimension expression a caller stated in sympy's `srepr`
/// form — `Integer(4)`, `Symbol('s77')`, `Mul(Integer(4), Symbol('s77'))`
/// — against this translation's PT2 symbols.
///
/// A boundary states its element strides in the same vocabulary the
/// exported program states its shapes in, so a caller whose storage is
/// shaped by a dynamic dimension names that dimension rather than the
/// number one example call happened to have.
/// Read a sympy `srepr` expression over the caller's own symbols: each name
/// the expression may use, and the symbol it stands for. `None` when the
/// expression names another symbol or uses a sympy form the parser does not
/// read.
pub fn parse_expr(symbols: &HashMap<String, Symbol>, expr: &str) -> Option<IntExpr> {
    sympy::parse_sympy_expr(expr, symbols)
}

pub fn parse_dim_expr(translation: &Translation, expr: &str) -> Result<IntExpr> {
    sympy::parse_sympy_expr(expr, &translation.symbols).ok_or_else(|| {
        anyhow!(
            "{expr:?} is not a dimension expression this program states: it names a \
             symbol the exported program does not declare, or a sympy form the \
             parser does not read"
        )
    })
}

/// Translate a parsed PT2 program into the recorder frontend.
pub fn translate(parsed: &ParsedPT2) -> Result<Translation> {
    translate_with_cpu_gelu_semantics(parsed, None)
}

/// Translate with the CPU GELU edge semantics observed from the originating
/// PyTorch process. They are part of the authored CPU operation's observable
/// behavior and cannot be reconstructed reliably from host feature flags.
pub fn translate_with_cpu_gelu_semantics(
    parsed: &ParsedPT2,
    cpu_gelu_semantics: Option<CpuGeluSemantics>,
) -> Result<Translation> {
    errors_not_panics(|| translate_graph(parsed, cpu_gelu_semantics))
}

/// Run `translate`, refusing as an error a translation that trips an
/// assertion, in core or here, rather than panicking: the caller gets a
/// refusal that says what failed, and its process lives. The assertion is
/// a bug all the same.
fn errors_not_panics<T>(translate: impl FnOnce() -> Result<T>) -> Result<T> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(translate)) {
        Ok(result) => result,
        Err(payload) => {
            let message = payload
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| payload.downcast_ref::<&str>().map(|text| text.to_string()))
                .unwrap_or_else(|| "a panic with no message".to_string());
            Err(anyhow::anyhow!(
                "translation failed on an internal assertion, a bug in Luminal's translator \
                 or core: {message}"
            ))
        }
    }
}

#[cfg(test)]
mod errors_not_panics_tests {
    #[test]
    fn a_panic_is_an_error_that_says_what_failed() {
        let refused = super::errors_not_panics(|| -> anyhow::Result<()> {
            panic!("expand: axis 0 is s46, only size-1 axes broadcast")
        })
        .expect_err("a panic is refused");
        let message = format!("{refused:#}");
        assert!(message.contains("internal assertion"), "{message}");
        assert!(message.contains("only size-1 axes broadcast"), "{message}");
    }
}

fn translate_graph(
    parsed: &ParsedPT2,
    cpu_gelu_semantics: Option<CpuGeluSemantics>,
) -> Result<Translation> {
    let mut tensors: Vec<(&String, &TensorMeta)> = parsed
        .program
        .graph_module
        .graph
        .tensor_values
        .iter()
        .collect();
    tensors.sort_by(|a, b| a.0.cmp(b.0));
    let boundary = crate::boundary::plan(parsed)?;
    // An argument no node reads is never touched: nothing states or checks
    // its layout or its device.
    let unread = boundary.unread_tensors();
    for (name, meta) in tensors {
        if unread.contains(name.as_str()) {
            continue;
        }
        crate::torch_layout::check_strided(name, meta.layout)?;
    }
    let device = crate::torch_device::program_device(parsed, &unread)?;
    let sym_dim_map = parsed.build_sym_dim_map();
    let symbol_ranges = sympy::sym_char_ranges(&sym_dim_map);
    let mut t = Translator {
        cx: Graph::new(),
        device: device.clone(),
        cpu_gelu_semantics,
        values: HashMap::new(),
        input_values: HashMap::new(),
        symbols: sym_dim_map.sym_to_symbol.clone(),
        ranges: sym_dim_map.ranges,
        symbol_ranges,
        complex_tensors: HashMap::new(),
        parsed,
        dims: HashMap::new(),
        opmath: None,
        storage_values: HashMap::new(),
        storage_geometries: HashMap::new(),
        widened: HashMap::new(),
        checks: Vec::new(),
        collective_groups: Default::default(),
        collective_sequence: HashMap::new(),
    };

    // What torch guarantees of each dimension on every call: its range.
    // These are facts the graph's dimensions are compared under; a symbol's
    // value is unsigned in the runtimes (LUM-1337), so an unstated minimum
    // is zero.
    let ranges: Vec<_> = t.symbol_ranges.iter().map(|(s, b)| (*s, *b)).collect();
    for (symbol, bounds) in ranges {
        if bounds.min.is_some() || bounds.max.is_some() {
            t.cx.logical.bound_dimension(
                symbol,
                bounds.min.unwrap_or(0),
                bounds.max.unwrap_or(i64::MAX),
            );
        }
    }

    let kinds: HashMap<String, InputKind> = parsed
        .classify_inputs()
        .into_iter()
        .map(|kind| {
            let name = match &kind {
                InputKind::Buffer { graph_name, .. } | InputKind::UserInput { graph_name } => {
                    graph_name.clone()
                }
            };
            (name, kind)
        })
        .collect();
    // 1. Inputs, in export order. Only a tensor has storage. A symbolic
    //    scalar argument is the expression torch recorded for it, which
    //    every node that reads it resolves by name; a constant argument is
    //    nothing the program names; and a tensor argument no node reads is
    //    never touched.
    let mut inputs = Vec::new();
    for tref in &parsed.program.graph_module.graph.inputs {
        if tref.as_tensor.is_none() {
            // An integer argument that IS a symbol defines it at each call.
            // A backed symbol carries the value it was traced at, which is
            // the profiling value search starts from.
            if let Some(scalar) = &tref.as_sym_int
                && let Some(value) = parsed
                    .program
                    .graph_module
                    .graph
                    .sym_int_values
                    .get(&scalar.as_name)
                && let Some(symbol) = crate::pt2_parser::bare_symbol_of_value(value)
                    .and_then(|name| t.symbols.get(&name).copied())
                && let Some(hint) = value
                    .get("as_expr")
                    .and_then(|expr| expr.get("hint"))
                    .and_then(|hint| hint.get("as_int"))
                    .and_then(|hint| hint.as_i64())
                    .and_then(|hint| usize::try_from(hint).ok())
            {
                t.dims.insert(symbol, hint);
                t.cx.set_dim(symbol, hint);
            }
            continue;
        }
        let name = tref
            .value_name()
            .ok_or_else(|| anyhow!("graph input has no tensor/scalar name: {tref:?}"))?
            .to_string();
        if unread.contains(name.as_str()) {
            continue;
        }
        let meta = t
            .tensor_meta(&name)
            .with_context(|| format!("input {name} has no tensor metadata"))?
            .clone();
        let torch_dtype = TorchDType::from_code(meta.dtype)
            .map_err(|code| anyhow!("unknown PT2 dtype code {code} for input {name}"))?;
        let mut shape = t.boundary_shape(&meta, &name)?;
        let kind = kinds.get(&name).cloned().unwrap_or(InputKind::UserInput {
            graph_name: name.clone(),
        });
        let parameter_name = match &kind {
            InputKind::Buffer { original_name, .. } => Some(original_name.clone()),
            InputKind::UserInput { .. } => None,
        };
        // Complex storage is interleaved real/imaginary pairs: carry one
        // real-valued input with a trailing extent-2 axis and split it into
        // the two frontend-only components.
        let (dtype, tensor) = if let Some(component_dtype) = torch_dtype.complex_component_dtype() {
            shape.push(2usize.into());
            let backing = t.cx.named_tensor(&name, shape.as_slice(), component_dtype);
            let value = complex::ComplexTensor::from_interleaved(&mut t.cx, backing, torch_dtype)?;
            t.complex_tensors.insert(name.clone(), value);
            t.values.insert(name.clone(), backing);
            t.input_values.insert(name.clone(), backing);
            (component_dtype, backing)
        } else {
            let dtype = dtype_of(meta.dtype)?;
            let tensor = t.cx.named_tensor(&name, shape.as_slice(), dtype);
            t.values.insert(name.clone(), tensor);
            t.input_values.insert(name.clone(), tensor);
            (dtype, tensor)
        };
        inputs.push(TranslatedInput {
            graph_name: name,
            parameter_name,
            kind,
            tensor: tensor.id,
            dtype,
            shape,
        });
    }

    // 2. Nodes, in topological order.
    for node in &parsed.program.graph_module.graph.nodes {
        let recorded = t.cx.logical.petgraph().node_count();
        t.dispatch(node)
            .with_context(|| format!("translating `{}`", node.target))?;
        t.refuse_narrow_float_arithmetic(node, recorded)?;
    }

    // 3. Outputs: one row per tensor the boundary plan says the program
    //    writes, keyed by the export's own node name. A mutation row writes
    //    back into its target input's storage. Two leaves naming different
    //    nodes are two rows even when they translate to one value (a
    //    returned clone of a written-back value): the boundary gives each
    //    its own buffer, and the plan writes one and copies.
    let mut outputs: Vec<TranslatedOutput> = Vec::with_capacity(boundary.rows.len());
    for row in &boundary.rows {
        let name = &row.graph_name;
        let meta = t
            .tensor_meta(name)
            .with_context(|| format!("output {name} has no tensor metadata"))?
            .clone();
        let torch_dtype = TorchDType::from_code(meta.dtype)
            .map_err(|code| anyhow!("unknown PT2 dtype code {code} for output {name}"))?;
        let dtype = match torch_dtype.complex_component_dtype() {
            Some(component_dtype) => component_dtype,
            None => dtype_of(meta.dtype)?,
        };
        let shape = t.boundary_shape(&meta, name)?;
        // A complex output is repacked into interleaved `[..., 2]` storage
        // for the boundary; its logical shape stays the unpacked one.
        let value = if let Some(value) = t.complex_tensors.get(name).copied() {
            value.pack(&mut t.cx)
        } else {
            *t.values
                .get(name)
                .ok_or_else(|| anyhow!("output {name} was never produced"))?
        };
        // A mutation writes an INPUT's storage: the target must be a graph
        // input for the backend to have a buffer to bind this output on.
        if let Some(target_name) = &row.mutation_target {
            let Some(target) = t.input_values.get(target_name) else {
                bail!("mutation output {name} targets unknown input {target_name:?}");
            };
            if target.dtype != value.dtype {
                bail!(
                    "mutation output {name} changes {target_name:?} from {:?} to {:?}",
                    target.dtype,
                    value.dtype
                );
            }
        }
        outputs.push(TranslatedOutput {
            graph_name: name.clone(),
            tensor: value.id,
            dtype,
            shape,
            mutation_target: row.mutation_target.clone(),
            returned: row.returned,
        });
    }

    // 4. The dtype torch declared for each bound value. A name torch
    //    declares with a dtype our IR has no type for (the complex family,
    //    carried as two real components) declares nothing.
    let mut producers: HashMap<&str, &str> = HashMap::new();
    for node in &parsed.program.graph_module.graph.nodes {
        for output in &node.outputs {
            if let Some(name) = output.value_name() {
                producers.insert(name, node.target.as_str());
            }
        }
    }
    let mut declared_dtypes: Vec<DeclaredDtype> = Vec::new();
    for (name, value) in &t.values {
        let Ok(meta) = t.tensor_meta(name) else {
            continue;
        };
        let Ok(dtype) = dtype_of(meta.dtype) else {
            continue;
        };
        declared_dtypes.push(DeclaredDtype {
            tensor: value.id,
            graph_name: name.clone(),
            producer: producers
                .get(name.as_str())
                .map(|target| (*target).to_string()),
            dtype,
        });
    }
    declared_dtypes.sort_by(|a, b| {
        a.tensor
            .index()
            .cmp(&b.tensor.index())
            .then_with(|| a.graph_name.cmp(&b.graph_name))
    });

    let dim_ranges = dim_range::dim_ranges(&t.ranges, &t.symbols);

    let mut boundary = boundary;
    boundary.checks = std::mem::take(&mut t.checks);

    Ok(Translation {
        collective_groups: t.collective_groups.into_iter().collect(),
        graph: t.cx,
        inputs,
        outputs,
        boundary,
        dims: t.dims,
        symbols: t.symbols,
        declared_dtypes,
        dim_ranges,
        device,
    })
}

fn dtype_of(code: u32) -> Result<DType> {
    let torch =
        TorchDType::from_code(code).map_err(|code| anyhow!("unknown PT2 dtype code {code}"))?;
    DType::try_from(torch).map_err(|t| anyhow!("unsupported dtype {t:?}"))
}

impl Translator<'_> {
    fn tensor_meta(&self, name: &str) -> Result<&TensorMeta> {
        self.parsed
            .program
            .graph_module
            .graph
            .tensor_values
            .get(name)
            .ok_or_else(|| anyhow!("no tensor_values entry for {name}"))
    }

    /// Resolve a tensor's dims to recorder expressions: literals stay literal
    /// and symbols (including compound sympy extents) stay symbolic. Every
    /// symbol's exported hint is recorded in `self.dims`, so a caller can pin
    /// the graph (static execution) or drive it dynamically from the bound
    /// values.
    fn boundary_shape(&mut self, meta: &TensorMeta, name: &str) -> Result<Vec<IntExpr>> {
        let mut shape = Vec::with_capacity(meta.sizes.len());
        for size in &meta.sizes {
            let expr = self
                .dim_size_to_expr(size)
                .with_context(|| format!("{name}: cannot resolve a dimension expression"))?;
            if let DimSize::Expr(value) = size
                && let Some(hint) = value.as_expr.hint.as_ref().and_then(|h| h.as_int())
                // A compound extent's hint is the WHOLE expression's hint, so
                // only a bare symbol may seed that symbol's value.
                && value.as_expr.expr_str.trim_start().starts_with("Symbol(")
            {
                let hint = usize::try_from(hint).context("negative dim hint")?;
                for symbol in expr.to_symbols() {
                    self.dims.insert(symbol, hint);
                    self.cx.set_dim(symbol, hint);
                }
            }
            shape.push(expr);
        }
        Ok(shape)
    }

    /// Resolve a node operand: a tensor reference, a scalar literal, or a
    /// symbolic reference (unsupported today).
    fn operand(&mut self, input: &NodeInput) -> Result<GraphTensor> {
        if let Some(name) = input.arg.as_tensor_name() {
            let value = self
                .values
                .get(name)
                .copied()
                .ok_or_else(|| anyhow!("operand {name:?} was never produced"))?;
            return Ok(self.widen(value));
        }
        bail!(
            "operand {:?} is not a tensor (arg: {:?})",
            input.name,
            input.arg
        )
    }

    fn optional_tensor_operand(&mut self, input: &NodeInput) -> Result<Option<GraphTensor>> {
        if input.arg.as_tensor_name().is_some() {
            return Ok(Some(self.operand(input)?));
        }
        Ok(None)
    }

    /// A tensor operand as recorded, outside the op's dtype pattern: a
    /// predicate or index the op reads for its meaning, not its arithmetic.
    fn raw_operand(&mut self, input: &NodeInput) -> Result<GraphTensor> {
        let name = input.arg.as_tensor_name().ok_or_else(|| {
            anyhow!(
                "operand {:?} is not a tensor (arg: {:?})",
                input.name,
                input.arg
            )
        })?;
        self.values
            .get(name)
            .copied()
            .ok_or_else(|| anyhow!("operand {name:?} was never produced"))
    }

    fn optional_raw_operand(&mut self, input: &NodeInput) -> Result<Option<GraphTensor>> {
        if input.arg.as_tensor_name().is_some() {
            return Ok(Some(self.raw_operand(input)?));
        }
        Ok(None)
    }

    /// A parameter torch reads at the compute dtype without rounding it to
    /// the operands' common dtype first (a norm's affine weights and running
    /// statistics are not operands of its element iterator).
    fn optional_operand_at_compute(&mut self, input: &NodeInput) -> Result<Option<GraphTensor>> {
        let Some(value) = self.optional_raw_operand(input)? else {
            return Ok(None);
        };
        Ok(Some(match self.opmath {
            Some(opmath) => convert(value, opmath.compute),
            None => value,
        }))
    }

    /// An ATen `Scalar` as a rank-0 tensor of `dtype`: a Python literal, or
    /// a symbolic value. A Python float is read at the dtype the op
    /// computes in (F64 keeps the double).
    ///
    /// A symbolic integer (`x.shape[0]`, `x.shape[0] + 1`) IS its dimension
    /// expression, and a symbolic bool (`x.shape[0] > 3`) is that
    /// comparison read as 1 or 0, the number torch uses for it. Either is
    /// materialised as an `Int` iota of the expression, the frontend's own
    /// `tensor * IntExpr` spelling, and converted to `dtype` like an integer
    /// literal. The iota is 32-bit, so a value beyond `i32` refuses at the
    /// iota rather than wrapping. A `SymFloat` has no integer expression
    /// and stays refused.
    fn scalar(&mut self, input: &NodeInput, dtype: DType) -> Result<GraphTensor> {
        if let Some(name) = input.arg.as_value_name()
            && let Some(value) = self.values.get(name).copied()
        {
            return Ok(convert(value, dtype));
        }
        if let Some(v) = input.arg.as_float() {
            return Ok(self.typed_scalar(v, dtype));
        }
        if let Some(v) = input.arg.as_int() {
            if dtype == DType::F64 {
                return Ok(self.cx.constant_f64(v as f64));
            }
            if matches!(dtype, DType::I64 | DType::U64) || i32::try_from(v).is_err() {
                return Ok(self.cx.constant_i64(v).cast(dtype));
            }
            return Ok(self.cx.constant_i32(v).cast(dtype));
        }
        if let Some(v) = input.arg.as_bool() {
            return Ok(self.typed_scalar(if v { 1.0 } else { 0.0 }, dtype));
        }
        if matches!(
            input.arg,
            Argument::SymInt(_) | Argument::Expr(_) | Argument::SymBool(_)
        ) {
            let expr = self.resolve_symbolic_scalar(&input.arg).ok_or_else(|| {
                anyhow!(
                    "operand {:?}: cannot resolve its symbolic value{}",
                    input.name,
                    self.describe_symbolic_arg(&input.arg)
                )
            })?;
            return Ok(convert(self.cx.constant_i32(expr), dtype));
        }
        bail!(
            "operand {:?} is not a scalar (arg: {:?})",
            input.name,
            input.arg
        )
    }

    /// The value category of Python scalar dataflow. `item()` turns every
    /// floating tensor value into a Python `float` (double) and every integer
    /// value into a Python `int`; subsequent `_operator.*` nodes therefore do
    /// not compute at the tensor's storage dtype.
    fn python_scalar_input_dtype(&self, node: &Node) -> DType {
        if node.inputs.iter().any(|input| {
            input.arg.as_float().is_some()
                || input
                    .arg
                    .as_value_name()
                    .and_then(|name| self.values.get(name))
                    .is_some_and(|value| is_float(value.dtype))
        }) {
            DType::F64
        } else if node.inputs.iter().any(|input| {
            input.arg.as_int().is_some()
                || input
                    .arg
                    .as_value_name()
                    .and_then(|name| self.values.get(name))
                    .is_some_and(|value| value.dtype != DType::Bool)
        }) {
            DType::I64
        } else {
            DType::Bool
        }
    }

    fn python_scalar_output_dtype(&self, node: &Node) -> Result<DType> {
        let output = node
            .outputs
            .first()
            .with_context(|| format!("{} has no scalar output", node.target))?;
        if output.as_sym_float.is_some() {
            Ok(DType::F64)
        } else if output.as_sym_int.is_some() {
            Ok(DType::I64)
        } else if output.as_sym_bool.is_some() {
            Ok(DType::Bool)
        } else {
            bail!("{} does not declare a scalar output", node.target)
        }
    }

    fn python_scalar_binary(
        &mut self,
        node: &Node,
        op: impl FnOnce(GraphTensor, GraphTensor) -> GraphTensor,
    ) -> Result<GraphTensor> {
        let dtype = self.python_scalar_output_dtype(node)?;
        let lhs = self.scalar(&node.inputs[0], dtype)?;
        let rhs = self.scalar(&node.inputs[1], dtype)?;
        Ok(op(lhs, rhs))
    }

    fn python_scalar_comparison(
        &mut self,
        node: &Node,
        op: impl FnOnce(GraphTensor, GraphTensor) -> GraphTensor,
    ) -> Result<GraphTensor> {
        let dtype = self.python_scalar_input_dtype(node);
        let lhs = self.scalar(&node.inputs[0], dtype)?;
        let rhs = self.scalar(&node.inputs[1], dtype)?;
        Ok(op(lhs, rhs))
    }

    /// An arithmetic op's ATen `Scalar` as a rank-0 tensor of `dtype`: a
    /// Python literal (`scalar`), or a symbolic integer, which export
    /// records as a `SymInt` (`x.shape[0]`, `x.shape[0] + 1`). A symbolic
    /// scalar IS its dimension expression: it is materialised as an `Int`
    /// iota of that expression, the frontend's own `tensor * IntExpr`
    /// spelling, and converted to `dtype` like an integer literal. The iota
    /// is 32-bit, so a dimension beyond `i32` refuses at the iota rather
    /// than wrapping. A `SymFloat` or `SymBool` has no dimension expression
    /// and stays refused.
    fn scalar_operand(&mut self, input: &NodeInput, dtype: DType) -> Result<GraphTensor> {
        if input
            .arg
            .as_value_name()
            .is_some_and(|name| self.values.contains_key(name))
        {
            return self.scalar(input, dtype);
        }
        if !matches!(input.arg, Argument::SymInt(_) | Argument::Expr(_)) {
            return self.scalar(input, dtype);
        }
        let expr = self.resolve_arg_as_expression(&input.arg).ok_or_else(|| {
            anyhow!(
                "operand {:?}: cannot resolve its symbolic integer (arg: {:?})",
                input.name,
                input.arg
            )
        })?;
        Ok(convert(self.cx.constant_i32(expr), dtype))
    }

    /// The two operands of an elementwise arithmetic op, broadcast to a
    /// common shape. Export records a Python number in EITHER slot (`1 - x`
    /// decomposes to `sub.Tensor(1.0, x)`; the `.Scalar` overloads put it
    /// second; `rsub` swaps its operands), so operands are resolved by
    /// kind, never by position. At least one is a tensor, and a scalar is
    /// materialised at that tensor's dtype. For an opmath op that is the
    /// compute dtype (`operand` has widened the tensor), so the scalar
    /// never decides the result dtype: the export's declared result, which
    /// opmath's `common` is, already applies torch's promotion rule for a
    /// Python scalar (it counts only by category), and the scalar is read
    /// at the dtype the math runs in (an F64 op keeps the double).
    fn arithmetic_operands(
        &mut self,
        lhs: &NodeInput,
        rhs: &NodeInput,
    ) -> Result<(GraphTensor, GraphTensor)> {
        let lhs_tensor = self.optional_tensor_operand(lhs)?;
        let rhs_tensor = self.optional_tensor_operand(rhs)?;
        let dtype = match (lhs_tensor, rhs_tensor) {
            (Some(tensor), _) | (None, Some(tensor)) => tensor.dtype,
            (None, None) => bail!(
                "neither operand {:?} nor {:?} is a tensor (args: {:?}, {:?})",
                lhs.name,
                rhs.name,
                lhs.arg,
                rhs.arg
            ),
        };
        let a = match lhs_tensor {
            Some(tensor) => tensor,
            None => self.scalar(lhs, dtype)?,
        };
        let b = match rhs_tensor {
            Some(tensor) => tensor,
            None => self.scalar(rhs, dtype)?,
        };
        Ok(self.broadcast_pair(a, b))
    }

    /// Right-aligned PyTorch broadcasting over the complete exported shape
    /// domain. Shape expressions produced by decomposition can be equivalent
    /// only under an input's range constraint (for example, a slice length
    /// containing ``min(s, 1)`` when export states ``s >= 1``), so structural
    /// equality alone is insufficient.
    fn broadcast_pair(&self, a: GraphTensor, b: GraphTensor) -> (GraphTensor, GraphTensor) {
        let ad = a.dims();
        let bd = b.dims();
        let rank = ad.len().max(bd.len());
        let mut out = Vec::with_capacity(rank);
        for i in 0..rank {
            let ax = ad.len().checked_sub(rank - i).and_then(|j| ad.get(j));
            let bx = bd.len().checked_sub(rank - i).and_then(|j| bd.get(j));
            let dim = match (ax, bx) {
                (Some(x), Some(y)) => {
                    if let Some(equal) = sympy::canonical_equal_expr(*x, *y, &self.symbol_ranges) {
                        equal
                    } else if x.egglog_equal_under(*y, self.cx.logical.facts()) {
                        // Equal under what torch guarantees on every call
                        // (its asserted conditions): the shorter spelling.
                        if x.to_string().len() <= y.to_string().len() {
                            *x
                        } else {
                            *y
                        }
                    } else {
                        let x = sympy::simplify_expr_with_ranges(*x, &self.symbol_ranges);
                        let y = sympy::simplify_expr_with_ranges(*y, &self.symbol_ranges);
                        if x.to_usize() == Some(1) {
                            y
                        } else if y.to_usize() == Some(1) {
                            x
                        } else {
                            panic!("broadcast: incompatible dims {x:?} and {y:?}");
                        }
                    }
                }
                (Some(x), None) => *x,
                (None, Some(y)) => *y,
                (None, None) => unreachable!(),
            };
            out.push(dim);
        }
        (
            self.broadcast_to_proven(a, &out),
            self.broadcast_to_proven(b, &out),
        )
    }

    /// Broadcast to `target`, permitting an axis to be respelled when its
    /// equality has been proved over the exported shape domain. Core's public
    /// `expand` deliberately accepts only structural equality or a singleton;
    /// the PT2 translator has the additional range proof and records the same
    /// coordinate identity map with the canonical extent spelling.
    fn broadcast_to_proven(&self, mut tensor: GraphTensor, target: &[IntExpr]) -> GraphTensor {
        while tensor.rank() < target.len() {
            tensor = tensor.unsqueeze(0);
        }
        let current = tensor.dims();
        if current == target {
            return tensor;
        }
        let rank = target.len();
        let entries = current
            .iter()
            .zip(target)
            .enumerate()
            .map(|(axis, (source, destination))| {
                if source == destination
                    || sympy::same_expr_with_ranges(*source, *destination, &self.symbol_ranges)
                    || source.egglog_equal_under(*destination, tensor.graph().logical.facts())
                {
                    luminal::graph::MapEntry::Coord {
                        from_end: rank - 1 - axis,
                        extent: *destination,
                    }
                } else if source.to_usize() == Some(1) {
                    luminal::graph::MapEntry::Lit(0.into())
                } else {
                    panic!("broadcast: incompatible dims {source:?} and {destination:?}");
                }
            })
            .collect::<Vec<_>>();
        let id = tensor.graph().logical.view_op(
            &(tensor.id, current),
            &entries,
            target.to_vec(),
            tensor.dtype,
        );
        GraphTensor::from_id(id, target, tensor.graph_ref, tensor.dtype)
    }

    /// A tensor operand of an opmath op: rounded to the op's common dtype
    /// first (torch's TensorIterator casts the operands to it), then
    /// widened to the dtype the math is performed in.
    fn widen(&mut self, value: GraphTensor) -> GraphTensor {
        let Some(opmath) = self.opmath else {
            return value;
        };
        if value.dtype == opmath.common && value.dtype == opmath.compute {
            return value;
        }
        let key = (value.id, discriminant(&opmath.common));
        if let Some(widened) = self.widened.get(&key) {
            return *widened;
        }
        let mut common = convert(value, opmath.common);
        if opmath.common == DType::Bool && opmath.compute == DType::F32 && is_float(value.dtype) {
            // Boolean sum/prod also treat NaN as true. Core's to-Bool
            // projection uses ordered nonzero comparisons, so supply the
            // ATen unordered case here. Every non-NaN is below +inf or
            // above -inf (including either infinity itself).
            let infinity = self.constant_like(value, f64::INFINITY);
            let ordered = self.bool_or(value.lt(infinity), (-infinity).lt(value));
            let nan = self.bool_not(ordered);
            common = self.bool_or(common, nan);
        }
        let widened = convert(common, opmath.compute);
        self.widened.insert(key, widened);
        widened
    }

    /// The dtype pattern this node's op performs: torch's common dtype is
    /// the declared result dtype, except for a comparison, whose Bool
    /// result says nothing about where the operands met.
    fn opmath_for(&self, node: &Node, target: &str) -> Result<OpMath> {
        let declared = self.first_output_dtype(node)?;
        // Sum/prod cast to the resolved result dtype BEFORE reducing,
        // including bool/integer -> int64 when dtype is omitted. An
        // explicit Bool result is not a comparison: project each operand
        // to Bool first, then fold its 0/1 indicator and project the result.
        // F32 can fold those indicators without changing their truth value.
        if matches!(
            target,
            "sum.default" | "sum.dim_IntList" | "prod.default" | "prod.dim_int" | "nansum.default"
        ) {
            return Ok(OpMath {
                common: declared,
                compute: if declared == DType::Bool {
                    DType::F32
                } else {
                    opmath_compute(declared)
                },
            });
        }
        let common = match declared {
            DType::Bool => {
                let promoted = self.promoted_operand_dtype(node).unwrap_or(declared);
                let float_literal = node
                    .inputs
                    .iter()
                    .any(|input| input.arg.as_float().is_some());
                // A Python float against integer operands compares at
                // torch's default float dtype.
                if float_literal && !is_float(promoted) {
                    DType::F32
                } else {
                    promoted
                }
            }
            dtype => dtype,
        };
        Ok(OpMath {
            common,
            compute: opmath_compute(common),
        })
    }

    /// The widening an exact op's operands take: narrow storage computes
    /// in F32. The common dtype is the operands' own, not the result's (an
    /// argsort's int64 indices say nothing about where its values meet);
    /// an op over wider dtypes takes no pattern at all.
    fn storage_widening_for(&self, node: &Node) -> Option<OpMath> {
        let common = self.promoted_operand_dtype(node)?;
        common.is_narrow_float().then_some(OpMath {
            common,
            compute: DType::F32,
        })
    }

    /// The dtype the export declares for the node's first tensor output
    /// (tuple outputs included).
    fn first_output_dtype(&self, node: &Node) -> Result<DType> {
        let name = Self::tensor_output_names(node)
            .into_iter()
            .find(|name| !name.is_empty())
            .ok_or_else(|| anyhow!("`{}` has no named tensor output", node.target))?;
        let meta = self
            .tensor_meta(&name)
            .with_context(|| format!("missing tensor meta for output {name}"))?;
        dtype_of(meta.dtype)
    }

    /// The torch lattice over the node's tensor operands. A rank-0 operand
    /// takes part only when its category (bool < int < float) is higher
    /// than every dimensioned operand's.
    fn promoted_operand_dtype(&self, node: &Node) -> Option<DType> {
        let mut dimensioned: Option<DType> = None;
        let mut zero_dim: Option<DType> = None;
        for input in &node.inputs {
            let Some(name) = input.arg.as_tensor_name() else {
                continue;
            };
            let Some(value) = self.values.get(name) else {
                continue;
            };
            let slot = if value.rank() == 0 {
                &mut zero_dim
            } else {
                &mut dimensioned
            };
            *slot = Some(match *slot {
                Some(dtype) => util::promote(dtype, value.dtype),
                None => value.dtype,
            });
        }
        match (dimensioned, zero_dim) {
            (Some(wide), Some(scalar)) if dtype_category(scalar) > dtype_category(wide) => {
                Some(util::promote(wide, scalar))
            }
            (Some(wide), _) => Some(wide),
            (None, scalar) => scalar,
        }
    }

    /// The dtype an arm computes in: the op's opmath dtype when it has
    /// one, else the dtype the export declares for the result.
    fn compute_dtype(&self, node: &Node) -> Result<DType> {
        match self.opmath {
            Some(opmath) => Ok(opmath.compute),
            None => self.output_meta_dtype(node),
        }
    }

    /// Bind one output value under its export name. An opmath result is
    /// rounded here — once, at the store, to the dtype the export declares
    /// for THIS output (`native_layer_norm`'s mean/rstd stay F32).
    fn bind_value(&mut self, name: String, value: GraphTensor) {
        let value = match self.opmath {
            Some(_) => {
                let declared = self
                    .tensor_meta(&name)
                    .ok()
                    .map(|meta| meta.dtype)
                    .and_then(|code| dtype_of(code).ok());
                match declared {
                    Some(dtype) => convert(value, dtype),
                    None => value,
                }
            }
            None => value,
        };
        self.values.insert(name, value);
    }

    /// Bind a node's outputs to fresh SSA values. Single-output only today.
    fn bind_outputs(&mut self, node: &Node, mut values: Vec<GraphTensor>) -> Result<()> {
        if node.outputs.len() != values.len() {
            bail!(
                "`{}` produced {} values but {} outputs were bound",
                node.target,
                values.len(),
                node.outputs.len()
            );
        }
        for (tref, value) in node.outputs.iter().zip(values.drain(..)) {
            let name = tref
                .value_name()
                .ok_or_else(|| anyhow!("`{}` wrote an unnameable output", node.target))?
                .to_string();
            self.bind_value(name, value);
        }
        Ok(())
    }

    /// Torch performs half-precision math in F32 (opmath), and narrow
    /// floats are storage in the graphs this translator emits: every
    /// arithmetic op over F16, BF16 or an fp8 format is preceded by an
    /// explicit widening cast and followed by an explicit rounding cast.
    /// This checks that contract for the ops `node` recorded (every value
    /// id at or above `recorded`), so a lowering that computes in a narrow
    /// format is refused here, naming its ATen op, rather than by a
    /// backend kernel or not at all.
    fn refuse_narrow_float_arithmetic(&self, node: &Node, recorded: usize) -> Result<()> {
        let logical = &self.cx.logical;
        let fresh = logical
            .petgraph()
            .node_indices()
            .filter(|id| id.index() >= recorded);
        if let Some((id, dtype)) = logical.narrow_float_arithmetic(fresh).first() {
            bail!(
                "`{}` lowered to {} over {dtype:?}: narrow floats are storage only \
                 (torch computes them in F32), so the lowering must widen its operands \
                 and round its result with explicit casts",
                node.target,
                logical.value_op(*id).constructor()
            );
        }
        Ok(())
    }

    /// Read `_assert_scalar(condition, message)` as a runtime check.
    ///
    /// The condition is a symbolic bool, read as 1 or 0 over the program's
    /// symbols. One the dimension ranges already decide is true at every
    /// call the program admits and is not kept. One this translator cannot
    /// read (a float comparison, or a value known only from tensor data)
    /// is not checked: nothing is refused for it, as before.
    fn record_assertion(&mut self, node: &Node) {
        let Some(condition) = node.inputs.first() else {
            return;
        };
        let condition = match &condition.arg {
            Argument::Bool(value) => Some(IntExpr::from(i64::from(value.as_bool))),
            arg => self.resolve_symbolic_scalar(arg),
        };
        let Some(condition) = condition else {
            return;
        };
        if condition.as_num() == Some(1) {
            return;
        }
        let message = node
            .inputs
            .get(1)
            .and_then(|input| match &input.arg {
                Argument::Other(value) => value.get("as_string")?.as_str(),
                _ => None,
            })
            .unwrap_or("Runtime assertion failed")
            .to_string();
        // torch asserts the condition on every call the program serves.
        self.require_on_every_call(condition, message);
    }

    /// Hold `condition`, a 1-or-0 expression over the program's symbols,
    /// on every call: a runtime check refuses a call where it is 0, so it
    /// is also a fact the graph's dimensions are compared under.
    pub(super) fn require_on_every_call(&mut self, condition: IntExpr, message: String) {
        self.cx.logical.assume(condition);
        self.checks.push(RuntimeCheck { condition, message });
    }

    fn dispatch(&mut self, node: &Node) -> Result<()> {
        let target = node
            .target
            .strip_prefix("torch.ops.aten.")
            .or_else(|| node.target.strip_prefix("torch.ops."))
            .unwrap_or(&node.target);

        // A functionalised program has no in-place ops. One here means the
        // export was not functionalised, and which storage it writes is not
        // something a name can tell (a view of an input is not an input):
        // refused, never guessed. Dunder ops (`__and__`) end in `__`, not
        // in the mutation marker.
        let base = target.split('.').next().unwrap_or(target);
        if base.ends_with('_') && !base.ends_with("__") {
            bail!(
                "in-place ATen op `{}` in a non-functionalised program: export it with \
                 run_decompositions so the mutation is an output spec",
                node.target
            );
        }

        // A scalar assertion carries no dataflow. It states a condition
        // every call must meet, which becomes a runtime check of the plan.
        if target == "_assert_scalar.default" {
            self.record_assertion(node);
            return Ok(());
        }

        // A metadata assertion carries no dataflow and binds no output.
        // `sym_size` produces a scalar SymInt, not a tensor: its value is
        // carried in `sym_int_values` and resolved where a shape argument
        // needs it (`get_int_exprs_arg`), so it binds nothing here.
        if matches!(target, "_assert_tensor_metadata.default" | "sym_size.int") {
            return Ok(());
        }

        // Arithmetic on symbolic scalars has no tensor dataflow: every
        // operand and every result is a symbolic integer, float or bool, or
        // a literal. Its result is the expression torch recorded for it,
        // resolved by name where a tensor op reads it (a shape argument,
        // `scalar`), or returned as an output leaf. A result this
        // translator cannot read is refused there, by name, and only if
        // something reads it. An op that takes a tensor and yields a scalar
        // (`item`) is tensor dataflow and is dispatched below.
        if !node.outputs.is_empty()
            && node.outputs.iter().all(|out| {
                out.as_sym_int.is_some() || out.as_sym_float.is_some() || out.as_sym_bool.is_some()
            })
            && !node.inputs.iter().any(|input| {
                matches!(
                    input.arg,
                    Argument::Tensor(_) | Argument::Tensors(_) | Argument::OptionalTensors(_)
                )
            })
        {
            return Ok(());
        }

        // Complex is a frontend virtual type. Route every node that consumes
        // or produces one through algebraic real-component lowerings before
        // the ordinary GraphTensor-only dispatch below.
        let first_output = Self::tensor_output_names(node)
            .into_iter()
            .next()
            .unwrap_or_default();
        if self.node_uses_complex(node, &first_output) {
            return self.translate_complex_node(node, &first_output);
        }

        // The op's dtype pattern is set for the whole arm and cleared on
        // every exit, so its operands widen and its outputs round once. An
        // exact op that still computes (`neg` is a multiply) widens the
        // same way: narrow floats are storage, and widening, computing and
        // rounding back reproduces its exact result bit for bit.
        if opmath_target(target) {
            self.opmath = Some(self.opmath_for(node, target)?);
        } else if exact_arithmetic_target(target) {
            self.opmath = self.storage_widening_for(node);
        }
        let result = self.dispatch_target(node, target);
        if result.is_ok() && self.opmath.is_some() {
            self.round_widened_outputs(node);
        }
        self.opmath = None;
        result
    }

    /// Every output of a widened node that the export declares as a narrow
    /// float is rounded to that dtype, however its lowering bound it (most
    /// bind through `bind_value`, which already rounds; this holds the
    /// contract for the ones that store directly).
    fn round_widened_outputs(&mut self, node: &Node) {
        for name in Self::tensor_output_names(node) {
            let Some(value) = self.values.get(&name).copied() else {
                continue;
            };
            let Some(declared) = self
                .tensor_meta(&name)
                .ok()
                .and_then(|meta| dtype_of(meta.dtype).ok())
            else {
                continue;
            };
            if declared.is_narrow_float() && value.dtype != declared {
                self.values.insert(name, convert(value, declared));
            }
        }
    }

    fn dispatch_target(&mut self, node: &Node, target: &str) -> Result<()> {
        let n = &node.inputs;

        let value = match target {
            "luminal_collective.all_gather.default" => {
                let input = self.operand(&n[0])?;
                let crate::pt2_schema::Argument::Other(ref encoded) = n[1].arg else {
                    bail!("AllGather group must be a string")
                };
                let group = encoded
                    .get("as_string")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow!("AllGather group must be a string"))?;
                let width = usize::try_from(self.get_int_arg(node, 2)?)?;
                let sequence = usize::try_from(self.get_int_arg(node, 3)?)?;
                ensure!(
                    !group.is_empty() && width > 0,
                    "AllGather needs a named, nonempty group"
                );
                input.all_gather(group, width, sequence)
            }
            collective if collective.starts_with("_c10d_functional.") => {
                self.translate_collective(node, collective)?
            }
            "_operator.add" => self.python_scalar_binary(node, |a, b| a + b)?,
            "_operator.sub" => self.python_scalar_binary(node, |a, b| a - b)?,
            "_operator.mul" => self.python_scalar_binary(node, |a, b| a * b)?,
            "_operator.truediv" => self.python_scalar_binary(node, |a, b| a / b)?,
            "_operator.eq" => self.python_scalar_comparison(node, |a, b| a.eq(b))?,
            "_operator.ne" => self.python_scalar_comparison(node, |a, b| a.ne(b))?,
            "_operator.lt" => self.python_scalar_comparison(node, |a, b| a.lt(b))?,
            "_operator.le" => self.python_scalar_comparison(node, |a, b| a.le(b))?,
            "_operator.gt" => self.python_scalar_comparison(node, |a, b| a.gt(b))?,
            "_operator.ge" => self.python_scalar_comparison(node, |a, b| a.ge(b))?,
            "_operator.neg" => {
                let dtype = self.python_scalar_output_dtype(node)?;
                -self.scalar(&n[0], dtype)?
            }
            "torch.sym_int" => {
                let input_dtype = self.python_scalar_input_dtype(node);
                convert(self.scalar(&n[0], input_dtype)?, DType::I64)
            }
            "torch.sym_float" => self.scalar(&n[0], DType::F64)?,
            "torch.sym_not" => self.scalar(&n[0], DType::Bool)?.logical_not(),
            target @ ("math.trunc" | "math.floor" | "math.ceil") => {
                let input_dtype = self.python_scalar_input_dtype(node);
                let input = self.scalar(&n[0], input_dtype)?;
                let rounded = if is_float(input_dtype) {
                    match target {
                        "math.floor" => input.floor(),
                        "math.ceil" => input.ceil(),
                        _ => input.trunc(),
                    }
                } else {
                    input
                };
                convert(rounded, DType::I64)
            }
            "torch.sym_ite" => {
                // Export uses a SymBool reference for predicates produced by
                // scalar-valued nodes such as `item`; it is backed by the
                // rank-zero value recorded for that scalar, not a TensorArg.
                let condition = self.scalar(&n[0], DType::Bool)?;
                let dtype = n[1..]
                    .iter()
                    .filter_map(|input| input.arg.as_value_name())
                    .find_map(|name| self.values.get(name).map(|value| value.dtype))
                    .unwrap_or_else(|| {
                        if n[1..].iter().any(|input| input.arg.as_float().is_some()) {
                            DType::F64
                        } else if n[1..].iter().any(|input| input.arg.as_int().is_some()) {
                            DType::I64
                        } else {
                            DType::Bool
                        }
                    });
                let lhs = self.scalar(&n[1], dtype)?;
                let rhs = self.scalar(&n[2], dtype)?;
                self.select(condition, lhs, rhs)
            }
            "mvlgamma.default" => self.translate_mvlgamma(node)?,
            "lu_unpack.default" => {
                self.translate_lu_unpack(node)?;
                return Ok(());
            }
            "nextafter.default" => self.translate_nextafter(node)?,
            "rms_norm.default" => self.translate_rms_norm(node)?,
            math @ ("logit.default"
            | "logaddexp.default"
            | "logaddexp2.default"
            | "xlogy.Tensor"
            | "special_xlog1py.default"
            | "sinc.default"
            | "softplus.default"
            | "mish.default"
            | "celu.default"
            | "clamp_min.Tensor"
            | "clamp_max.Tensor") => self.translate_small_math(node, math)?,
            loss @ ("smooth_l1_loss.default"
            | "soft_margin_loss.default"
            | "binary_cross_entropy_with_logits.default") => {
                self.translate_simple_loss(node, loss)?
            }
            "glu.default" => self.translate_glu(node)?,
            "nansum.default" => self.translate_nansum(node)?,
            "ones.default" => {
                let shape = self.get_int_exprs_arg(node, 0)?;
                let dtype = self.output_meta_dtype(node)?;
                self.full_tensor(shape, dtype, 1.0)
            }
            "dot.default" | "vdot.default" => {
                let a = self.operand(&n[0])?;
                let b = self.operand(&n[1])?;
                anyhow::ensure!(
                    a.rank() == 1
                        && b.rank() == 1
                        && util::same_dim(&self.cx, a.dims()[0], b.dims()[0]),
                    "dot requires equal length vectors"
                );
                let products = self.torch_mul(a, b);
                self.torch_sum(products, vec![0])
            }
            "split.Tensor" => {
                self.translate_split(node)?;
                return Ok(());
            }
            "kthvalue.default" => {
                self.translate_kthvalue(node)?;
                return Ok(());
            }
            "mode.default" => {
                self.translate_mode(node)?;
                return Ok(());
            }
            "triangular_solve.default" => {
                self.translate_legacy_triangular_solve(node)?;
                return Ok(());
            }
            "rrelu_with_noise_functional.default" => {
                self.translate_rrelu_inference(node)?;
                return Ok(());
            }

            "linalg_solve_triangular.default" => self.translate_triangular_solve(node)?,
            "cholesky_solve.default" => self.translate_cholesky_solve(node)?,
            "cholesky_inverse.default" => self.translate_cholesky_inverse(node)?,
            "frexp.Tensor" | "prims.frexp.default" => {
                self.translate_frexp(node)?;
                return Ok(());
            }
            "as_strided.default" | "as_strided_copy.default" => self.translate_as_strided(node)?,
            "as_strided_scatter.default" => self.translate_as_strided_scatter(node)?,
            // ---- linear ----
            "linear.default" => {
                let x = self.operand(&n[0])?;
                let w = self.operand(&n[1])?;
                let mut out = self.torch_matmul(x, w.t());
                if let Some(bias) = n
                    .get(2)
                    .map(|b| self.optional_tensor_operand(b))
                    .transpose()?
                    .flatten()
                {
                    let dims = out.dims();
                    out = self.torch_add(out, broadcast_to(bias, &dims));
                }
                out
            }
            // ---- matmul family ----
            "mm.default" | "bmm.default" | "matmul.default" => {
                let a = self.operand(&n[0])?;
                let b = self.operand(&n[1])?;
                self.torch_matmul(a, b)
            }
            // ---- grouped GEMM (batch 6) ----
            "_grouped_mm.default" | "transformers.grouped_mm_fallback.default" => {
                self.translate_grouped_mm(node)?
            }
            // ---- elementwise unary ----
            "relu.default" => {
                let value = self.operand(&n[0])?;
                let zero = self.constant_like(value, 0.0);
                value.maximum(zero)
            }
            "sigmoid.default" => self.operand(&n[0])?.sigmoid(),
            "tanh.default" => self.operand(&n[0])?.tanh(),
            "log.default" => self.operand(&n[0])?.log(),
            "sqrt.default" => self.operand(&n[0])?.sqrt(),
            "abs.default" => {
                // A float's magnitude clears its sign bit (`abs(-0.0)` is
                // `+0.0`); core `abs` selects on the ordered `x < 0`, which
                // cannot see a zero's sign, and keeps integer wrapping.
                let x = self.operand(&n[0])?;
                if is_float(x.dtype) {
                    self.ieee_abs(x)
                } else {
                    self.torch_int_abs(x)
                }
            }
            "neg.default" => {
                let x = self.operand(&n[0])?;
                self.torch_neg(x)
            }
            "silu.default" => self.operand(&n[0])?.silu(),
            "gelu.default" => self.translate_gelu(node)?,
            "reciprocal.default" => self.operand(&n[0])?.reciprocal(),
            "square.default" => {
                let x = self.operand(&n[0])?;
                if Self::torch_wraps(x.dtype) {
                    self.torch_mul(x, x)
                } else {
                    x.square()
                }
            }
            // ---- rounding (dtype-preserving; no casts) ----
            "floor.default" => self.operand(&n[0])?.floor(),
            "ceil.default" => self.operand(&n[0])?.ceil(),
            "trunc.default" => self.operand(&n[0])?.trunc(),
            "round.default" => self.operand(&n[0])?.round(),
            "round.decimals" => {
                let decimals = n.get(1).and_then(|i| i.arg.as_int()).unwrap_or(0);
                let value = self.operand(&n[0])?;
                anyhow::ensure!(
                    is_float(value.dtype),
                    "round(decimals={decimals}) requires a floating input"
                );
                if decimals == 0 {
                    value.round()
                } else {
                    // Keep this as one logical operator. ATen's CPU and CUDA
                    // kernels intentionally differ in how the decimal scale
                    // is typed, so decomposing it would erase authored
                    // placement semantics at narrow dtypes and IEEE edges.
                    value.round_decimals(decimals)
                }
            }
            // ---- elementwise binary ----
            "add.Tensor" | "add.Scalar" => self.add_sub(&n[0], &n[1], alpha_input(n), false)?,
            "sub.Tensor" | "sub.Scalar" => self.add_sub(&n[0], &n[1], alpha_input(n), true)?,
            // `rsub(self, other, alpha)` is `other - alpha * self`.
            "rsub.Tensor" | "rsub.Scalar" => self.add_sub(&n[1], &n[0], alpha_input(n), true)?,
            "mul.Tensor" | "mul.Scalar" => {
                let (a, b) = self.arithmetic_operands(&n[0], &n[1])?;
                self.torch_mul(a, b)
            }
            // `true_divide` is torch's other name for `div` with no rounding
            // mode. torch's scalar-tensorify pass emits it after AOTAutograd
            // has applied the decomposition table (`x * (n / 2.0)`), so no
            // decomposition renames it.
            "div.Tensor" | "div.Scalar" | "true_divide.Tensor" | "true_divide.Scalar" => {
                self.binary(n, |a, b| a / b)?
            }
            "maximum.default" => self.binary(n, |a, b| a.maximum(b))?,
            "minimum.default" => self.binary(n, |a, b| a.minimum(b))?,
            // ---- movement ----
            "t.default" => self.operand(&n[0])?.t(),
            "transpose.int" => {
                let x = self.operand(&n[0])?;
                let rank = x.rank();
                let d0 = util::normalize_dim(self.int_arg(&n[1])?, rank);
                let d1 = util::normalize_dim(self.int_arg(&n[2])?, rank);
                x.transpose(d0, d1)
            }
            "permute.default" => {
                let x = self.operand(&n[0])?;
                let axes = self.ints_arg(&n[1])?;
                x.permute(normalize_axes(&axes, x.rank())?)
            }
            "unsqueeze.default" => {
                let x = self.operand(&n[0])?;
                let dim = self.int_arg(&n[1])?;
                let dim = if dim < 0 {
                    dim + x.rank() as i64 + 1
                } else {
                    dim
                } as usize;
                x.unsqueeze(dim)
            }
            // ---- reductions ----
            "sum.default" | "sum.dim_IntList" => {
                self.translate_reduction(node, ReductionOp::Sum)?
            }
            "mean.default" | "mean.dim" => self.translate_reduction(node, ReductionOp::Mean)?,
            "max.default" | "amax.default" => self.translate_reduction(node, ReductionOp::Max)?,
            "min.default" | "amin.default" => self.translate_reduction(node, ReductionOp::Min)?,
            "prod.default" | "prod.dim_int" => self.translate_reduction(node, ReductionOp::Prod)?,
            "argmax.default" => self.translate_argextremum(node, true)?,
            "argmin.default" => self.translate_argextremum(node, false)?,
            "var.default" | "var.dim" | "var.correction" => self.translate_var(node, false)?,
            "std.default" | "std.dim" | "std.correction" => self.translate_var(node, true)?,
            "cumsum.default" => self.translate_cumulative(node, false)?,
            "cumprod.default" => self.translate_cumulative(node, true)?,
            "max.dim" => {
                self.translate_dim_extremum(node, true)?;
                return Ok(());
            }
            "min.dim" => {
                self.translate_dim_extremum(node, false)?;
                return Ok(());
            }
            // ---- comparisons and logic ----
            "eq.Tensor" => self.comparison(node, |a, b| a.eq(b))?,
            "ne.Tensor" => self.comparison(node, |a, b| a.ne(b))?,
            "lt.Tensor" => self.comparison(node, |a, b| a.lt(b))?,
            "le.Tensor" => self.comparison(node, |a, b| a.le(b))?,
            "gt.Tensor" => self.comparison(node, |a, b| a.gt(b))?,
            "ge.Tensor" => self.comparison(node, |a, b| a.ge(b))?,
            "eq.Scalar" => self.comparison(node, |a, b| a.eq(b))?,
            "ne.Scalar" => self.comparison(node, |a, b| a.ne(b))?,
            "lt.Scalar" => self.comparison(node, |a, b| a.lt(b))?,
            "le.Scalar" => self.comparison(node, |a, b| a.le(b))?,
            "gt.Scalar" => self.comparison(node, |a, b| a.gt(b))?,
            "ge.Scalar" => self.comparison(node, |a, b| a.ge(b))?,
            "logical_and.default" => self.logical_binary(node, false, false)?,
            "logical_or.default" => self.logical_binary(node, true, false)?,
            "logical_xor.default" => self.logical_binary(node, false, true)?,
            "logical_not.default" => {
                let x = self.operand(&n[0])?;
                self.truth(x).logical_not()
            }
            // ---- power / modulo ----
            "pow.Tensor_Scalar" => self.pow_tensor_scalar(node)?,
            "pow.Tensor_Tensor" => self.pow_tensor_tensor(node)?,
            "pow.Scalar" => self.pow_scalar_base(node)?,
            "fmod.Tensor" | "fmod.Scalar" => self.fmod_remainder(node, true)?,
            "remainder.Tensor" | "remainder.Scalar" => self.fmod_remainder(node, false)?,
            // ---- batch 7: elementwise specials, squeeze, triangle ----
            "atan2.default" => self.translate_atan2(node)?,
            "copysign.Tensor" => self.translate_copysign(node, false)?,
            "copysign.Scalar" => self.translate_copysign(node, true)?,
            "fmax.default" => self.translate_fmax_fmin(node, true)?,
            "fmin.default" => self.translate_fmax_fmin(node, false)?,
            "hypot.default" => self.translate_hypot(node)?,
            "gcd.default" => self.translate_gcd(node)?,
            "exp2.default" => self.translate_exp2(node)?,
            "log2.default" => self.translate_log2(node)?,
            "isnan.default" => self.translate_isnan(node)?,
            "leaky_relu.default" => self.translate_leaky_relu(node)?,
            "bitwise_and.Tensor" | "bitwise_and.Scalar" | "__and__.Tensor" => {
                self.translate_bitwise(node, false, false)?
            }
            "bitwise_or.Tensor" | "bitwise_or.Scalar" | "__or__.Tensor" => {
                self.translate_bitwise(node, true, false)?
            }
            "bitwise_xor.Tensor" | "bitwise_xor.Scalar" | "__xor__.Tensor" => {
                self.translate_bitwise(node, false, true)?
            }
            "prims.shift_left.default"
            | "bitwise_left_shift.Tensor"
            | "bitwise_left_shift.Tensor_Scalar"
            | "bitwise_left_shift.Scalar_Tensor"
            | "__lshift__.Tensor"
            | "__lshift__.Scalar" => self.translate_shift(node, false)?,
            "prims.shift_right_arithmetic.default"
            | "bitwise_right_shift.Tensor"
            | "bitwise_right_shift.Tensor_Scalar"
            | "bitwise_right_shift.Scalar_Tensor"
            | "__rshift__.Tensor"
            | "__rshift__.Scalar" => self.translate_shift(node, true)?,
            squeeze @ ("squeeze.default" | "squeeze.dim" | "squeeze.dims") => {
                self.translate_squeeze(node, squeeze)?
            }
            "tril.default" => self.translate_triangular(node, false)?,
            "triu.default" => self.translate_triangular(node, true)?,
            // ---- batch 8: reductions, linalg, copies, constructors ----
            "any.default" | "any.dim" | "any.dims" => self.translate_any(node)?,
            "var_mean.default" | "var_mean.dim" | "var_mean.correction" => {
                self.translate_var_mean(node)?;
                return Ok(());
            }
            "addmm.default" => self.translate_addmm(node, AddMmVariant::AddMm)?,
            "addbmm.default" => self.translate_addmm(node, AddMmVariant::AddBmm)?,
            "addmv.default" => self.translate_addmm(node, AddMmVariant::AddMv)?,
            "copy.default" => self.translate_copy(node)?,
            "view_copy.default" => self.translate_view_copy(node)?,
            "permute_copy.default" => self.translate_permute_copy(node)?,
            "empty.memory_format"
            | "empty_permuted.default"
            | "empty_strided.default"
            | "new_empty_strided.default" => self.translate_empty(node)?,
            // ---- batch 9: sampling, search, indices, scatter, renorm ----
            "grid_sampler_2d.default" => self.translate_grid_sampler(node, 2)?,
            "grid_sampler_3d.default" => self.translate_grid_sampler(node, 3)?,
            "searchsorted.Tensor" => self.translate_searchsorted(node, false)?,
            "searchsorted.Scalar" => self.translate_searchsorted(node, true)?,
            "bucketize.Tensor" => self.translate_bucketize(node)?,
            "tril_indices.default" => self.translate_triangular_indices(node, false)?,
            "triu_indices.default" => self.translate_triangular_indices(node, true)?,
            "slice_scatter.default" => self.translate_slice_scatter(node)?,
            "select_scatter.default" => self.translate_select_scatter(node)?,
            "embedding_renorm.default" => self.translate_embedding_renorm(node)?,
            "higher_order.wrap_with_set_grad_enabled" => {
                self.translate_wrap_set_grad(node)?;
                return Ok(());
            }
            // ---- batch 10: distances, norms, histograms, segment reduce ----
            "dist.default" => self.translate_dist(node, DistVariant::Dist)?,
            "cdist.default" | "_cdist_forward.default" => {
                self.translate_dist(node, DistVariant::Cdist)?
            }
            "pdist.default" | "_pdist_forward.default" => {
                self.translate_dist(node, DistVariant::Pdist)?
            }
            "_trilinear.default" => self.translate_trilinear(node)?,
            "linalg_vector_norm.default" => self.translate_linalg_vector_norm(node)?,
            "histc.default" => self.translate_histc(node)?,
            "histogram.bin_ct" => {
                self.translate_histogram(node, false)?;
                return Ok(());
            }
            "histogram.bins_tensor" => {
                self.translate_histogram(node, true)?;
                return Ok(());
            }
            "_histogramdd_bin_edges.default"
            | "_histogramdd_from_bin_cts.default"
            | "_histogramdd_from_bin_tensors.default" => {
                self.translate_histogramdd(node)?;
                return Ok(());
            }
            "segment_reduce.default" => self.translate_segment_reduce(node)?,
            "fractional_max_pool2d.default" => {
                self.translate_fractional_max_pool(node, 2)?;
                return Ok(());
            }
            "fractional_max_pool3d.default" => {
                self.translate_fractional_max_pool(node, 3)?;
                return Ok(());
            }
            "max_pool2d_with_indices_backward.default" => self.translate_max_pool_backward(node)?,
            // ---- movement batch ----
            "view.default" | "reshape.default" | "_unsafe_view.default" => {
                self.translate_view(node)?
            }
            "flatten.using_ints" | "flatten.default" => self.translate_flatten(node)?,
            "slice.Tensor" => self.translate_slice(node)?,
            "select.int" => self.translate_select(node)?,
            "expand.default" => self.translate_expand(node)?,
            "repeat.default" => self.translate_repeat(node)?,
            // Value identity: a clone, alias or detach has its operand's
            // contents. Which storage each returned one gets is the
            // boundary's statement, read from the export (a clone's own
            // buffer; an alias's or detach's the storage it shares).
            "clone.default" | "alias.default" | "detach.default" => {
                let x = self.operand(&n[0])?;
                util::materialize_tensor(x)
            }
            "stack.default" => self.translate_stack(node)?,
            // ---- creation / selection ----
            "full.default" => self.translate_full(node, false)?,
            "full_like.default" => self.translate_full(node, true)?,
            "zeros_like.default" => self.translate_like_fill(node, 0.0)?,
            "ones_like.default" => self.translate_like_fill(node, 1.0)?,
            "arange.start_step" => self.translate_arange(node, 2)?,
            "arange.start" => self.translate_arange(node, 1)?,
            "arange.default" => self.translate_arange(node, 0)?,
            "scalar_tensor.default" => self.translate_scalar_tensor(node)?,
            "one_hot.default" => self.translate_one_hot(node)?,
            "where.self" => self.translate_where(node, false)?,
            "where.ScalarOther" => self.translate_where(node, true)?,
            "masked_fill.Scalar" => self.translate_masked_fill_scalar(node)?,
            "clamp.default" => self.translate_clamp(node)?,
            "clamp.Tensor" => self.translate_clamp_tensor(node)?,
            "softmax.int" | "_softmax.default" => self.translate_softmax(node, false)?,
            "log_softmax.int" | "_log_softmax.default" => self.translate_softmax(node, true)?,
            // ---- attention (batch 6) ----
            "scaled_dot_product_attention.default"
            | "luminal.sdpa_tensor_scale.default"
            | "_scaled_dot_product_efficient_attention.default"
            | "_scaled_dot_product_flash_attention.default"
            | "_scaled_dot_product_flash_attention_for_cpu.default"
            | "_scaled_dot_product_fused_attention_overrideable.default"
            | "_scaled_dot_product_cudnn_attention.default" => {
                self.translate_sdpa(node)?;
                return Ok(());
            }
            "embedding.default" => self.translate_embedding(node)?,
            "item.default" | "_local_scalar_dense.default" => {
                self.translate_item(node)?;
                return Ok(());
            }
            "native_layer_norm.default" | "layer_norm.default" => {
                self.translate_layer_norm(node)?;
                return Ok(());
            }
            // ---- unary / special functions (batch 3) ----
            "exp.default" => self.translate_exp(node)?,
            "expm1.default" => self.translate_expm1(node)?,
            "log1p.default" => self.translate_log1p(node)?,
            "log10.default" => self.translate_log10(node)?,
            "rsqrt.default" => self.translate_rsqrt(node)?,
            "sinh.default" => self.translate_sinh(node)?,
            "cosh.default" => self.translate_cosh(node)?,
            "tan.default" => self.translate_tan(node)?,
            "sin.default" => self.translate_sin(node)?,
            "cos.default" => self.translate_cos(node)?,
            "asin.default" => self.translate_asin(node)?,
            "acos.default" => self.translate_acos(node)?,
            "atan.default" => self.translate_atan(node)?,
            "asinh.default" => self.translate_asinh(node)?,
            "acosh.default" => self.translate_acosh(node)?,
            "atanh.default" => self.translate_atanh(node)?,
            "hardtanh.default" => self.translate_hardtanh(node)?,
            "elu.default" => self.translate_elu(node)?,
            "erf.default" => self.translate_erf(node)?,
            "erfc.default" => self.translate_erfc(node)?,
            "sign.default" => self.translate_sign(node)?,
            "signbit.default" => self.translate_signbit(node)?,
            "isinf.default" => self.translate_isinf(node)?,
            "isfinite.default" => self.translate_isfinite(node)?,
            "bitwise_not.default" => self.translate_bitwise_not(node)?,
            "ldexp.Tensor" => self.translate_ldexp(node)?,
            "floor_divide.default" => self.translate_floor_divide(node)?,
            "div.Tensor_mode" => self.translate_div_tensor_mode(node)?,
            // ---- pooling / conv / norms (batch 4) ----
            "avg_pool2d.default" => self.translate_avg_pool(node, 2)?,
            "avg_pool3d.default" => self.translate_avg_pool(node, 3)?,
            "_adaptive_avg_pool2d.default" => self.translate_adaptive_avg_pool(node, 2)?,
            "_adaptive_avg_pool3d.default" => self.translate_adaptive_avg_pool(node, 3)?,
            "max_pool1d_with_indices.default" => {
                self.translate_max_pool(node, 1)?;
                return Ok(());
            }
            "max_pool2d_with_indices.default" => {
                self.translate_max_pool(node, 2)?;
                return Ok(());
            }
            "max_pool3d_with_indices.default" => {
                self.translate_max_pool(node, 3)?;
                return Ok(());
            }
            "adaptive_max_pool2d.default" => {
                self.translate_adaptive_max_pool(node, 2)?;
                return Ok(());
            }
            "adaptive_max_pool3d.default" => {
                self.translate_adaptive_max_pool(node, 3)?;
                return Ok(());
            }
            "convolution.default" => self.translate_conv(node)?,
            "conv2d.default" => self.translate_conv(node)?,
            // ---- upsample / resize (batch 6) ----
            resize @ ("upsample_nearest1d.default"
            | "upsample_nearest1d.vec"
            | "upsample_nearest2d.default"
            | "upsample_nearest2d.vec"
            | "upsample_nearest3d.default"
            | "upsample_nearest3d.vec"
            | "_upsample_nearest_exact1d.default"
            | "_upsample_nearest_exact1d.vec"
            | "_upsample_nearest_exact2d.default"
            | "_upsample_nearest_exact2d.vec"
            | "_upsample_nearest_exact3d.default"
            | "_upsample_nearest_exact3d.vec"
            | "upsample_linear1d.default"
            | "upsample_linear1d.vec"
            | "upsample_bilinear2d.default"
            | "upsample_trilinear3d.default"
            | "upsample_trilinear3d.vec"
            | "upsample_bicubic2d.default"
            | "upsample_bicubic2d.vec") => self.translate_resize(node, resize)?,
            "upsample_bilinear2d.vec" => self.translate_upsample_bilinear2d(node)?,
            "_upsample_bilinear2d_aa.default" | "_upsample_bilinear2d_aa.vec" => {
                self.translate_upsample_bilinear2d_aa(node)?
            }
            "max_pool2d.default" => {
                self.translate_max_pool(node, 2)?;
                return Ok(());
            }
            "pad.default" => self.translate_constant_pad_nd(node)?,
            "_native_batch_norm_legit.no_stats"
            | "_native_batch_norm_legit_no_training.default"
            | "_native_batch_norm_legit_functional.default"
            | "_batch_norm_with_update_functional.default"
            | "batch_norm.default" => {
                self.translate_batch_norm_functional(node)?;
                return Ok(());
            }
            "_fused_rms_norm.default" => {
                self.translate_fused_rms_norm(node)?;
                return Ok(());
            }
            "native_group_norm.default" | "group_norm.default" => {
                self.translate_group_norm(node)?;
                return Ok(());
            }
            // ---- cast ----
            "to.dtype"
            | "to.dtype_layout"
            | "_to_copy.default"
            | "prims.convert_element_type.default" => {
                let x = self.operand(&n[0])?;
                let dtype = self.scalar_type_arg(&n[1])?;
                convert(x, dtype)
            }
            // ---- cat ----
            "cat.default" => {
                let tensors = n[0]
                    .arg
                    .as_tensors()
                    .ok_or_else(|| anyhow!("cat: first operand is not a tensor list"))?;
                // Export omits the schema default dim=0.
                let raw_axis = n
                    .get(1)
                    .map(|arg| self.int_arg(arg))
                    .transpose()?
                    .unwrap_or(0);
                let mut values = Vec::with_capacity(tensors.len());
                for t in tensors {
                    values.push(
                        *self
                            .values
                            .get(&t.name)
                            .ok_or_else(|| anyhow!("cat: unknown tensor {}", t.name))?,
                    );
                }
                let result = cat::concatenate(values, raw_axis, self.first_output_dtype(node)?)?;
                cat::exported_shape(result, &self.output_meta_shape(node)?)?
            }
            // ---- index / scatter (batch 5) ----
            "index.Tensor" => self.translate_index_tensor(node)?,
            "index_select.default" => self.translate_index_select(node)?,
            "gather.default" => self.translate_gather(node)?,
            "scatter.src" => self.translate_scatter(node, 0)?,
            "scatter.value" => self.translate_scatter(node, 1)?,
            "scatter.reduce" => self.translate_scatter(node, 2)?,
            "scatter.value_reduce" => self.translate_scatter(node, 3)?,
            "scatter_add.default" => self.translate_scatter(node, 4)?,
            "scatter_reduce.two" => self.translate_scatter(node, 5)?,
            "index_put.default" => self.translate_index_put(node)?,
            "index_reduce.default" => self.translate_index_reduce(node)?,
            "index_add.default" => self.translate_index_add(node)?,
            "masked_scatter.default" => self.translate_masked_scatter(node)?,
            "put.default" => self.translate_put(node)?,
            "nonzero_static.default" => self.translate_nonzero_static(node)?,
            "_embedding_bag_forward_only.default" => {
                self.translate_embedding_bag(node)?;
                return Ok(());
            }
            // ---- movement / selection odds and ends (batch 5) ----
            "flip.default" => self.translate_flip(node)?,
            "diagonal.default" => self.translate_diagonal(node)?,
            "diagonal_scatter.default" => self.translate_diagonal_scatter(node)?,
            // `F.unfold` exports as `im2col.default`; both share one lowering.
            "unfold.default" | "im2col.default" => self.translate_unfold(node)?,
            "narrow_copy.default" => self.translate_narrow_copy(node)?,
            "unbind.int" | "unbind_copy.int" => {
                self.translate_unbind_copy(node)?;
                return Ok(());
            }
            "split_with_sizes.default" => {
                self.translate_split_with_sizes(node)?;
                return Ok(());
            }
            "repeat_interleave.Tensor"
            | "repeat_interleave.self_int"
            | "repeat_interleave.self_Tensor" => self.translate_repeat_interleave(node)?,
            "constant_pad_nd.default" => self.translate_constant_pad_nd(node)?,
            "topk.default" => {
                self.translate_topk(node)?;
                return Ok(());
            }
            "sort.default" => {
                self.translate_sort(node, false)?;
                return Ok(());
            }
            "sort.stable" => {
                self.translate_sort(node, true)?;
                return Ok(());
            }
            "argsort.default" => self.translate_argsort(node)?,
            "cummax.default" => {
                self.translate_cumextremum(node, true)?;
                return Ok(());
            }
            "cummin.default" => {
                self.translate_cumextremum(node, false)?;
                return Ok(());
            }
            "median.default" | "median.dim" => {
                self.translate_median(node, false)?;
                return Ok(());
            }
            "nanmedian.default" | "nanmedian.dim" => {
                self.translate_median(node, true)?;
                return Ok(());
            }
            // ---- special functions (batch 5) ----
            bessel @ ("i0.default"
            | "special_i0e.default"
            | "special_i1.default"
            | "special_i1e.default"
            | "special_modified_bessel_i0.default"
            | "special_modified_bessel_i1.default") => {
                let order = usize::from(bessel.contains("i1"));
                self.translate_modified_bessel(
                    node,
                    order,
                    bessel.contains("i0e") || bessel.contains("i1e"),
                )?
            }
            "special_spherical_bessel_j0.default" => self.translate_spherical_bessel_j0(node)?,
            bessel @ ("special_bessel_j0.default"
            | "special_bessel_j1.default"
            | "special_bessel_y0.default"
            | "special_bessel_y1.default") => {
                let order = usize::from(bessel.contains("j1") || bessel.contains("y1"));
                self.translate_cylindrical_bessel(node, order, bessel.contains("_y"))?
            }
            bessel @ ("special_modified_bessel_k0.default"
            | "special_modified_bessel_k1.default"
            | "special_scaled_modified_bessel_k0.default"
            | "special_scaled_modified_bessel_k1.default") => {
                let order = usize::from(bessel.contains("k1"));
                self.translate_modified_bessel_k(node, order, bessel.contains("scaled"))?
            }
            "special_airy_ai.default" => self.translate_airy_ai(node)?,
            "special_ndtri.default" => self.translate_ndtri(node)?,
            "erfinv.default" => self.translate_erfinv(node)?,
            // Public aliases of the private ATen spellings.
            "adaptive_avg_pool2d.default" => self.translate_adaptive_avg_pool(node, 2)?,
            "adaptive_avg_pool3d.default" => self.translate_adaptive_avg_pool(node, 3)?,
            "narrow.default" => self.translate_narrow_copy(node)?,
            "special_i0.default" => self.translate_modified_bessel(node, 0, false)?,
            cheb @ ("special_chebyshev_polynomial_t.default"
            | "special_chebyshev_polynomial_u.default"
            | "special_chebyshev_polynomial_v.default"
            | "special_chebyshev_polynomial_w.default"
            | "special_shifted_chebyshev_polynomial_t.default"
            | "special_shifted_chebyshev_polynomial_u.default"
            | "special_shifted_chebyshev_polynomial_v.default"
            | "special_shifted_chebyshev_polynomial_w.default"
            | "special_chebyshev_polynomial_t.n_scalar"
            | "special_chebyshev_polynomial_u.n_scalar"
            | "special_chebyshev_polynomial_v.n_scalar"
            | "special_chebyshev_polynomial_w.n_scalar"
            | "special_shifted_chebyshev_polynomial_t.n_scalar"
            | "special_shifted_chebyshev_polynomial_u.n_scalar"
            | "special_shifted_chebyshev_polynomial_v.n_scalar"
            | "special_shifted_chebyshev_polynomial_w.n_scalar") => {
                let kind = if cheb.contains("_t.") {
                    0
                } else if cheb.contains("_u.") {
                    1
                } else if cheb.contains("_v.") {
                    2
                } else {
                    3
                };
                self.translate_chebyshev_polynomial(node, kind, cheb.contains("shifted"))?
            }
            "lgamma.default" => self.translate_lgamma(node)?,
            "digamma.default" => self.translate_digamma(node)?,
            "polygamma.default" => self.translate_polygamma(node)?,
            "special_erfcx.default" => self.translate_erfcx(node)?,
            "logcumsumexp.default" => self.translate_logcumsumexp(node)?,
            "angle.default" => self.translate_angle(node)?,
            _ => bail!("unsupported ATen op `{}`", node.target),
        };

        self.bind_outputs(node, vec![value])
    }

    /// `torch.add(self, other, alpha)` / `torch.sub(...)`: `self ± alpha *
    /// other`, with `alpha` multiplied in the op's compute dtype (opmath
    /// for F16/BF16, like torch). An omitted or unit alpha records a
    /// plain add/sub — no multiply. Eager's CPU kernel fuses the multiply
    /// and add for floats (`vec::fmadd`); this records two roundings, so a
    /// non-unit, non-power-of-two alpha can differ from eager in the last
    /// ulp.
    ///
    /// `lhs` is the operand `alpha * rhs` is added to or subtracted from:
    /// `self` for add/sub, `other` for `rsub` (`other - alpha * self`).
    /// Either may be a Python or symbolic scalar (`arithmetic_operands`),
    /// and so may `alpha`.
    ///
    /// Bool: torch defines `bool + bool` as logical OR and scales `other`
    /// by `alpha` in Boolean space, so a zero alpha drops it and any other
    /// leaves its truth value; there is no Boolean add in the IR. Torch
    /// refuses `bool - bool`, so a Bool subtraction never reaches here.
    fn add_sub(
        &mut self,
        lhs: &NodeInput,
        rhs: &NodeInput,
        alpha: Option<&NodeInput>,
        subtract: bool,
    ) -> Result<GraphTensor> {
        let (a, b) = self.arithmetic_operands(lhs, rhs)?;
        if a.dtype == DType::Bool {
            anyhow::ensure!(!subtract, "torch refuses subtraction of Bool tensors");
            // Whether a symbolic alpha drops `other` is its runtime value,
            // which this lowering would have to select on; refused instead.
            if let Some(alpha) = alpha
                && matches!(alpha.arg, Argument::SymInt(_) | Argument::Expr(_))
            {
                bail!(
                    "a symbolic alpha on a Bool add is not supported (arg: {:?})",
                    alpha.arg
                );
            }
            let alpha_is_zero = alpha.is_some_and(|alpha| {
                alpha.arg.as_bool() == Some(false)
                    || alpha.arg.as_int() == Some(0)
                    || alpha.arg.as_float() == Some(0.0)
            });
            return Ok(if alpha_is_zero { a } else { a.logical_or(b) });
        }
        let unit_alpha = alpha.is_none_or(|alpha| {
            alpha.arg.as_bool() == Some(true)
                || alpha.arg.as_int() == Some(1)
                || alpha.arg.as_float() == Some(1.0)
        });
        let b = match alpha {
            Some(alpha) if !unit_alpha => {
                let alpha = self.scalar_operand(alpha, b.dtype)?.expand_rhs(b.dims());
                self.torch_mul(b, alpha)
            }
            _ => b,
        };
        Ok(if subtract {
            self.torch_sub(a, b)
        } else {
            self.torch_add(a, b)
        })
    }

    /// An elementwise binary op whose operands may be a tensor and a
    /// Python or symbolic scalar on either side (`arithmetic_operands`).
    fn binary(
        &mut self,
        n: &[NodeInput],
        op: impl FnOnce(GraphTensor, GraphTensor) -> GraphTensor,
    ) -> Result<GraphTensor> {
        let (a, b) = self.arithmetic_operands(&n[0], &n[1])?;
        Ok(op(a, b))
    }

    fn int_arg(&mut self, input: &NodeInput) -> Result<i64> {
        input.arg.as_int().ok_or_else(|| {
            anyhow!(
                "operand {:?} is not an int (arg: {:?})",
                input.name,
                input.arg
            )
        })
    }

    fn ints_arg(&mut self, input: &NodeInput) -> Result<Vec<i64>> {
        input
            .arg
            .as_ints()
            .map(|v| v.to_vec())
            .ok_or_else(|| anyhow!("operand {:?} is not an int list", input.name))
    }

    #[allow(dead_code)] // retained for the remaining category ports
    fn optional_ints_arg(&mut self, input: Option<&NodeInput>) -> Result<Vec<usize>> {
        let Some(input) = input else {
            return Ok(vec![]);
        };
        if let Some(v) = input.arg.as_ints() {
            return Ok(v.iter().map(|&i| i.max(0) as usize).collect());
        }
        Ok(vec![])
    }

    fn scalar_type_arg(&mut self, input: &NodeInput) -> Result<DType> {
        let code = input
            .arg
            .as_scalar_type()
            .ok_or_else(|| anyhow!("operand {:?} is not a scalar type", input.name))?;
        dtype_of(code)
    }
}

/// The `alpha` argument of add/sub/rsub, which export records by name.
fn alpha_input(n: &[NodeInput]) -> Option<&NodeInput> {
    n.iter().find(|input| input.name == "alpha")
}

/// Right-aligned PyTorch broadcasting: prepend size-1 dims, then expand.
fn broadcast_to(t: GraphTensor, target: &[IntExpr]) -> GraphTensor {
    let mut view = t.view();
    while view.rank() < target.len() {
        view = view.unsqueeze(0);
    }
    view.expand(target.to_vec()).finish()
}

/// Convert a value to `dtype`: `cast` is lossless-only, so a float -> int
/// conversion is an explicit truncating read. Narrow integer storage uses
/// an Int32 truncation followed by an integer-width conversion, preserving
/// both the rounding operation and the requested result dtype. A narrow
/// float is storage, so it widens to F32 (exactly: every narrow format is
/// a subset of F32) before the truncation reads it.
fn convert(value: GraphTensor, dtype: DType) -> GraphTensor {
    if value.dtype == dtype {
        return value;
    }
    if is_float(value.dtype) && is_narrowing_int(dtype) {
        let value = if value.dtype.is_narrow_float() {
            value.cast(DType::F32)
        } else {
            value
        };
        return if is_int(dtype) {
            value.trunc_cast(dtype)
        } else {
            value.trunc_cast(DType::Int).cast(dtype)
        };
    }
    value.cast(dtype)
}

/// The ops torch computes at their own dtype because their result is
/// exact in it (a negation, a magnitude, a rounding to an integer, a
/// selection or ordering of values), whose lowerings nevertheless record
/// arithmetic: core spells `neg` as a multiply, `min` through negation and
/// `stable_argsort` with a materialising multiply. Narrow floats are
/// storage in the translated graph, so these widen to F32; the exact
/// result is representable in the narrow format, so rounding it back
/// changes no bit. Every operand of these ops is a value (no integer
/// index operand rides the widening).
fn exact_arithmetic_target(target: &str) -> bool {
    matches!(
        target,
        "abs.default"
            | "neg.default"
            | "floor.default"
            | "ceil.default"
            | "trunc.default"
            | "round.default"
            // `min` is `-max(-x)`
            | "min.default"
            | "min.dim"
            | "amin.default"
            | "argmin.default"
            // ordering by `stable_argsort`
            | "sort.default"
            | "sort.stable"
            | "argsort.default"
            | "topk.default"
            | "median.default"
            | "median.dim"
            | "nanmedian.default"
            | "nanmedian.dim"
            | "max_pool1d_with_indices.default"
            | "max_pool2d_with_indices.default"
            | "max_pool3d_with_indices.default"
            | "adaptive_max_pool2d.default"
            | "adaptive_max_pool3d.default"
    )
}

/// Whether torch performs this op in opmath — half-precision math in F32,
/// rounded once at the store. Targets outside this set do not receive this
/// generic widening; their lowerings own any ATen-specific conversions
/// (movement, indexing, selection, casts, max/min-family reductions,
/// nearest-neighbour resampling, scans at their resolved result dtype, and
/// `_grouped_mm`, whose `offs` operand is an int index).
fn opmath_target(target: &str) -> bool {
    // Every `special_*` lowering is a float math function.
    if target.starts_with("special_") {
        return true;
    }
    matches!(
        target,
        // arithmetic
        "add.Tensor"
            | "add.Scalar"
            | "sub.Tensor"
            | "sub.Scalar"
            | "rsub.Tensor"
            | "rsub.Scalar"
            | "mul.Tensor"
            | "mul.Scalar"
            | "div.Tensor"
            | "div.Scalar"
            | "true_divide.Tensor"
            | "true_divide.Scalar"
            | "div.Tensor_mode"
            | "floor_divide.default"
            | "maximum.default"
            | "minimum.default"
            | "fmax.default"
            | "fmin.default"
            | "pow.Tensor_Scalar"
            | "pow.Tensor_Tensor"
            | "pow.Scalar"
            | "fmod.Tensor"
            | "fmod.Scalar"
            | "remainder.Tensor"
            | "remainder.Scalar"
            | "atan2.default"
            | "hypot.default"
            | "copysign.Tensor"
            | "copysign.Scalar"
            | "ldexp.Tensor"
            | "square.default"
            | "reciprocal.default"
            | "logit.default" | "logaddexp.default" | "logaddexp2.default"
            | "xlogy.Tensor" | "special_xlog1py.default" | "sinc.default"
            | "softplus.default" | "mish.default" | "celu.default" | "glu.default"
            | "rms_norm.default" | "smooth_l1_loss.default" | "soft_margin_loss.default"
            | "mvlgamma.default"
            | "binary_cross_entropy_with_logits.default" | "dot.default" | "vdot.default"
            | "rrelu_with_noise_functional.default" | "clamp_min.Tensor" | "clamp_max.Tensor"
            | "upsample_linear1d.default" | "upsample_linear1d.vec"
            | "upsample_bilinear2d.default" | "upsample_trilinear3d.default" | "upsample_trilinear3d.vec"
            | "upsample_bicubic2d.default" | "upsample_bicubic2d.vec"
            // unary math
            | "sigmoid.default"
            | "tanh.default"
            | "log.default"
            | "log2.default"
            | "log10.default"
            | "log1p.default"
            | "sqrt.default"
            | "rsqrt.default"
            | "exp.default"
            | "exp2.default"
            | "expm1.default"
            | "sin.default"
            | "cos.default"
            | "tan.default"
            | "asin.default"
            | "acos.default"
            | "atan.default"
            | "sinh.default"
            | "cosh.default"
            | "asinh.default"
            | "acosh.default"
            | "atanh.default"
            | "erf.default"
            | "erfc.default"
            | "erfinv.default"
            | "lgamma.default"
            | "digamma.default"
            | "polygamma.default"
            | "i0.default"
            | "silu.default"
            | "gelu.default"
            | "elu.default"
            | "leaky_relu.default"
            | "angle.default"
            // reductions
            | "sum.default"
            | "sum.dim_IntList"
            | "nansum.default"
            | "mean.default"
            | "mean.dim"
            | "prod.default"
            | "prod.dim_int"
            | "var.default"
            | "var.dim"
            | "var.correction"
            | "std.default"
            | "std.dim"
            | "std.correction"
            | "var_mean.default"
            | "var_mean.dim"
            | "var_mean.correction"
            | "linalg_vector_norm.default"
            | "logcumsumexp.default"
            // cumsum/cumprod stay outside generic opmath. Their translator
            // casts to the resolved result dtype, scans in that dtype's
            // opmath (F32 for half: ATen's acc_type) and rounds once.
            | "dist.default"
            | "cdist.default"
            | "_cdist_forward.default"
            | "pdist.default"
            | "_pdist_forward.default"
            // softmax and the normalizations
            | "softmax.int"
            | "_softmax.default"
            | "log_softmax.int"
            | "_log_softmax.default"
            | "layer_norm.default"
            | "native_layer_norm.default"
            | "_fused_rms_norm.default"
            | "group_norm.default"
            | "native_group_norm.default"
            | "batch_norm.default"
            | "_native_batch_norm_legit.no_stats"
            | "_native_batch_norm_legit_no_training.default"
            | "_native_batch_norm_legit_functional.default"
            | "_batch_norm_with_update_functional.default"
            // matmul and convolution
            | "mm.default"
            | "bmm.default"
            | "matmul.default"
            | "linear.default"
            | "addmm.default"
            | "addbmm.default"
            | "addmv.default"
            | "_trilinear.default"
            | "conv2d.default"
            | "convolution.default"
            // averaging resamplers
            | "avg_pool2d.default"
            | "avg_pool3d.default"
            | "adaptive_avg_pool2d.default"
            | "adaptive_avg_pool3d.default"
            | "_adaptive_avg_pool2d.default"
            | "_adaptive_avg_pool3d.default"
            | "upsample_bilinear2d.vec"
            | "_upsample_bilinear2d_aa.default"
            | "_upsample_bilinear2d_aa.vec"
            | "grid_sampler_2d.default"
            | "grid_sampler_3d.default"
            // attention
            | "scaled_dot_product_attention.default"
            | "luminal.sdpa_tensor_scale.default"
            | "_scaled_dot_product_efficient_attention.default"
            | "_scaled_dot_product_flash_attention.default"
            | "_scaled_dot_product_flash_attention_for_cpu.default"
            | "_scaled_dot_product_fused_attention_overrideable.default"
            | "_scaled_dot_product_cudnn_attention.default"
            // comparisons: torch compares at the promoted operand dtype
            | "eq.Tensor"
            | "ne.Tensor"
            | "lt.Tensor"
            | "le.Tensor"
            | "gt.Tensor"
            | "ge.Tensor"
            | "eq.Scalar"
            | "ne.Scalar"
            | "lt.Scalar"
            | "le.Scalar"
            | "gt.Scalar"
            | "ge.Scalar"
    )
}

/// torch's promotion categories: bool < integer < floating.
fn dtype_category(dtype: DType) -> u8 {
    match dtype {
        DType::Bool => 0,
        dtype if is_float(dtype) => 2,
        _ => 1,
    }
}

/// Float storage dtypes (the sources of a truncating cast).
fn is_float(dtype: DType) -> bool {
    matches!(
        dtype,
        DType::F32 | DType::F64 | DType::F16 | DType::Bf16 | DType::TF32
    )
}

/// Integer storage dtypes the truncating cast may target.
fn is_int(dtype: DType) -> bool {
    matches!(dtype, DType::Int | DType::I64 | DType::U64)
}

/// Integer dtypes a float may not be `cast` into (the frontend refuses a
/// lossy read as a cast).
fn is_narrowing_int(dtype: DType) -> bool {
    matches!(
        dtype,
        DType::Int | DType::I64 | DType::U64 | DType::I8 | DType::U8 | DType::I16
    )
}

fn normalize_axes(axes: &[i64], rank: usize) -> Result<Vec<usize>> {
    axes.iter()
        .map(|&a| {
            let a = if a < 0 { a + rank as i64 } else { a };
            usize::try_from(a)
                .ok()
                .filter(|a| *a < rank)
                .ok_or_else(|| anyhow!("axis {a} out of range for rank {rank}"))
        })
        .collect()
}

#[cfg(test)]
mod dim_expr_tests {
    use super::*;

    /// A translation that declares only dimension symbols: a dim
    /// expression is read against those and nothing else.
    fn translation(symbols: &[&str]) -> Translation {
        Translation {
            graph: Graph::new(),
            collective_groups: Vec::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            boundary: Default::default(),
            dims: HashMap::new(),
            symbols: symbols
                .iter()
                .map(|name| ((*name).to_string(), Symbol::new(*name)))
                .collect(),
            declared_dtypes: Vec::new(),
            dim_ranges: Default::default(),
            device: None,
        }
    }

    #[test]
    fn a_literal_extent_reads_as_its_number() {
        let t = translation(&[]);
        assert_eq!(
            parse_dim_expr(&t, "Integer(4)").unwrap(),
            IntExpr::from(4i64)
        );
    }

    /// A boundary stride stated as the program's own dimension: asked of
    /// what it COMPUTES at a dim value, never of how it is spelled.
    #[test]
    fn a_symbolic_extent_reads_as_the_programs_dim() {
        let t = translation(&["s77"]);
        let symbol = Symbol::new("s77");
        let stride = parse_dim_expr(
            &t,
            "Mul(Integer(2), Symbol('s77', positive=True, integer=True))",
        )
        .unwrap();
        assert!(stride.to_symbols().contains(&symbol));
        let dims: DynMap = [(symbol, 5usize)].into_iter().collect();
        assert_eq!(stride.exec(&dims), Some(10));
    }

    #[test]
    fn an_undeclared_symbol_is_refused_by_name() {
        let t = translation(&[]);
        let err = parse_dim_expr(&t, "Symbol('s77')").expect_err("s77 is not declared");
        assert!(format!("{err:#}").contains("Symbol('s77')"), "{err:#}");
    }

    #[test]
    fn an_unreadable_form_is_refused_by_name() {
        let t = translation(&[]);
        let err = parse_dim_expr(&t, "Piecewise(Integer(1))").expect_err("not a dim form");
        assert!(
            format!("{err:#}").contains("Piecewise(Integer(1))"),
            "{err:#}"
        );
    }
}

#[cfg(test)]
mod boolean_tests;

#[cfg(test)]
mod dispatch_tests;

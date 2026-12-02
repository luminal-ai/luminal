//! PT2 serialized model JSON schema types (torch 2.10+ format).
//!
//! The program a frontend hands over in process is the `model.json`
//! document of a PT2 archive, without the archive. We only model the subset
//! needed for graph translation.

use serde::Deserialize;
use std::collections::HashMap;

#[derive(Debug, Deserialize)]
pub struct ExportedProgram {
    pub graph_module: GraphModule,
    #[serde(default)]
    pub range_constraints: HashMap<String, RangeConstraint>,
    /// The process groups the program's collectives name (their
    /// `group_name`), as the compiling process resolved each.
    #[serde(default)]
    pub collective_groups: HashMap<String, CollectiveGroup>,
}

/// One process group a collective runs on: its size, and this rank's index
/// in it.
#[derive(Debug, Clone, Deserialize)]
pub struct CollectiveGroup {
    pub rank: usize,
    pub size: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RangeConstraint {
    /// Lower bound on a symbolic dimension. PT2 emits `null` when the
    /// constraint is unbounded (no min set), so this must accept None.
    #[serde(default)]
    pub min_val: Option<i64>,
    /// Upper bound on a symbolic dimension. Also nullable in PT2.
    #[serde(default)]
    pub max_val: Option<i64>,
}

#[derive(Debug, Deserialize)]
pub struct GraphModule {
    pub graph: Graph,
    pub signature: Signature,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Graph {
    pub inputs: Vec<TensorRef>,
    pub outputs: Vec<TensorRef>,
    pub nodes: Vec<Node>,
    pub tensor_values: HashMap<String, TensorMeta>,
    #[serde(default)]
    pub sym_int_values: HashMap<String, serde_json::Value>,
    /// Symbolic bool values by name: comparisons of symbolic integers
    /// (`x.shape[0] > 3`), each carrying its sympy expression.
    #[serde(default)]
    pub sym_bool_values: HashMap<String, serde_json::Value>,
    /// Symbolic float values by name (`x.shape[0] / 2.0`), each carrying
    /// its sympy expression.
    #[serde(default)]
    pub sym_float_values: HashMap<String, serde_json::Value>,
}

/// A reference to a tensor by name (used in graph inputs/outputs).
/// Single-output nodes use `as_tensor`, multi-output nodes (split, topk) use `as_tensors`.
#[derive(Debug, Clone, Deserialize)]
pub struct TensorRef {
    pub as_tensor: Option<TensorName>,
    #[serde(default)]
    pub as_tensors: Option<Vec<TensorName>>,
    #[serde(default)]
    pub as_sym_int: Option<ScalarName>,
    #[serde(default)]
    pub as_sym_float: Option<ScalarName>,
    #[serde(default)]
    pub as_sym_bool: Option<ScalarName>,
    /// A script object passed through the graph (a DTensor program's
    /// process group): named, never read.
    #[serde(default)]
    pub as_custom_obj: Option<TensorName>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TensorName {
    pub name: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ScalarName {
    pub as_name: String,
}

impl TensorRef {
    /// Name of either a tensor value or a PT2 scalar value. Luminal represents
    /// both as GraphTensors; scalar references have an empty shape.
    pub fn value_name(&self) -> Option<&str> {
        self.as_tensor
            .as_ref()
            .map(|value| value.name.as_str())
            .or_else(|| self.as_sym_int.as_ref().map(|value| value.as_name.as_str()))
            .or_else(|| {
                self.as_sym_float
                    .as_ref()
                    .map(|value| value.as_name.as_str())
            })
            .or_else(|| {
                self.as_sym_bool
                    .as_ref()
                    .map(|value| value.as_name.as_str())
            })
            .or_else(|| self.as_custom_obj.as_ref().map(|value| value.name.as_str()))
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct Node {
    pub target: String,
    pub inputs: Vec<NodeInput>,
    pub outputs: Vec<TensorRef>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct NodeInput {
    pub name: String,
    pub arg: Argument,
    /// 1 = positional, 2 = keyword (not formally documented, but observed)
    #[serde(default)]
    #[allow(dead_code)]
    pub kind: u32,
}

/// A node argument — one of several typed variants.
/// ORDER MATTERS for #[serde(untagged)]: more specific variants must come first.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum Argument {
    Tensor(TensorArg),
    Int(IntArg),
    Float(FloatArg),
    Complex(ComplexArg),
    Bool(BoolArg),
    Ints(IntsArg),
    SymInts(SymIntsArg),
    SymInt(SymIntArg),
    SymFloat(SymFloatArg),
    SymBool(SymBoolArg),
    Expr(ExprArg),
    #[allow(dead_code)]
    ScalarType(ScalarTypeArg),
    Tensors(TensorsArg),
    OptionalTensors(OptionalTensorsArg),
    Graph(GraphArg),
    /// Fallback for anything we don't handle (Floats, Str, Layout,
    /// OptionalTensor, None, Device, etc.)
    #[allow(dead_code)]
    Other(serde_json::Value),
}

#[derive(Debug, Clone, Deserialize)]
pub struct TensorArg {
    pub as_tensor: TensorName,
}

#[derive(Debug, Clone, Deserialize)]
pub struct IntArg {
    pub as_int: i64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct FloatArg {
    pub as_float: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ComplexArg {
    pub as_complex: ComplexValue,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ComplexValue {
    pub real: f64,
    pub imag: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct BoolArg {
    pub as_bool: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct IntsArg {
    pub as_ints: Vec<i64>,
}

/// An entry in an optional_tensors list — either a tensor ref or None.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum OptionalTensorEntry {
    Tensor(TensorArg),
    #[allow(dead_code)] // NoneArg needed as serde discriminant for untagged enum
    None(NoneArg),
}

#[derive(Debug, Clone, Deserialize)]
pub struct OptionalTensorsArg {
    pub as_optional_tensors: Vec<OptionalTensorEntry>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SymIntsArg {
    pub as_sym_ints: Vec<SymIntEntry>,
}

/// An entry in a sym_ints list — either a concrete int or a symbolic name reference.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum SymIntEntry {
    Int(IntArg),
    Name(SymIntValue),
}

#[derive(Debug, Clone, Deserialize)]
pub struct SymIntArg {
    pub as_sym_int: SymIntValue,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SymIntValue {
    pub as_name: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SymFloatArg {
    pub as_sym_float: ScalarName,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SymBoolArg {
    pub as_sym_bool: ScalarName,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ExprArg {
    pub as_expr: ExprValue,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ExprValue {
    pub expr_str: String,
    pub hint: Option<Box<Argument>>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NoneArg {
    #[allow(dead_code)] // Serde discriminating key for OptionalTensorEntry untagged enum
    pub as_none: serde_json::Value,
}

#[derive(Debug, Clone, Deserialize)]
#[allow(dead_code)]
pub struct ScalarTypeArg {
    pub as_scalar_type: u32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TensorsArg {
    pub as_tensors: Vec<TensorName>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct GraphArg {
    pub as_graph: SubGraph,
}

/// A subgraph embedded in a higher-order op (e.g. wrap_with_set_grad_enabled).
#[derive(Debug, Clone, Deserialize)]
pub struct SubGraph {
    pub graph: Graph,
}

/// Every string under a `name` or `as_name` key: the value names an
/// argument spelling this schema does not model refers to.
fn names_in_json<'a>(value: &'a serde_json::Value, visit: &mut dyn FnMut(&'a str)) {
    match value {
        serde_json::Value::Object(object) => {
            for (key, value) in object {
                match value {
                    serde_json::Value::String(name) if key == "name" || key == "as_name" => {
                        visit(name)
                    }
                    other => names_in_json(other, visit),
                }
            }
        }
        serde_json::Value::Array(values) => {
            for value in values {
                names_in_json(value, visit);
            }
        }
        _ => {}
    }
}

impl Argument {
    /// Call `visit` with the name of every value this argument refers to:
    /// a tensor, a symbolic scalar, each entry of a list, and whatever a
    /// spelling this schema does not model names.
    pub fn for_each_value_name<'a>(&'a self, visit: &mut dyn FnMut(&'a str)) {
        match self {
            Argument::Tensor(arg) => visit(&arg.as_tensor.name),
            Argument::Tensors(arg) => {
                for tensor in &arg.as_tensors {
                    visit(&tensor.name);
                }
            }
            Argument::OptionalTensors(arg) => {
                for entry in &arg.as_optional_tensors {
                    if let OptionalTensorEntry::Tensor(tensor) = entry {
                        visit(&tensor.as_tensor.name);
                    }
                }
            }
            Argument::SymInt(arg) => visit(&arg.as_sym_int.as_name),
            Argument::SymFloat(arg) => visit(&arg.as_sym_float.as_name),
            Argument::SymBool(arg) => visit(&arg.as_sym_bool.as_name),
            Argument::SymInts(arg) => {
                for entry in &arg.as_sym_ints {
                    if let SymIntEntry::Name(name) = entry {
                        visit(&name.as_name);
                    }
                }
            }
            Argument::Graph(arg) => {
                for node in &arg.as_graph.graph.nodes {
                    for input in &node.inputs {
                        input.arg.for_each_value_name(visit);
                    }
                }
            }
            Argument::Other(value) => names_in_json(value, visit),
            Argument::Int(_)
            | Argument::Float(_)
            | Argument::Complex(_)
            | Argument::Bool(_)
            | Argument::Ints(_)
            | Argument::Expr(_)
            | Argument::ScalarType(_) => {}
        }
    }

    pub fn as_tensor_name(&self) -> Option<&str> {
        match self {
            Argument::Tensor(t) => Some(&t.as_tensor.name),
            _ => None,
        }
    }

    /// Resolve a PT2 tensor or scalar dataflow reference. Scalar references
    /// are backed by typed zero-dimensional GraphTensors in the translator.
    pub fn as_value_name(&self) -> Option<&str> {
        self.as_tensor_name().or(match self {
            Argument::SymInt(value) => Some(value.as_sym_int.as_name.as_str()),
            Argument::SymFloat(value) => Some(value.as_sym_float.as_name.as_str()),
            Argument::SymBool(value) => Some(value.as_sym_bool.as_name.as_str()),
            _ => None,
        })
    }

    pub fn as_int(&self) -> Option<i64> {
        match self {
            Argument::Int(i) => Some(i.as_int),
            _ => None,
        }
    }

    pub fn as_float(&self) -> Option<f64> {
        match self {
            Argument::Float(f) => Some(f.as_float),
            // PT2 JSON cannot encode IEEE non-finite values as JSON numbers,
            // so torch serializes them as strings inside the usual as_float
            // wrapper (notably linalg_vector_norm's +/-Infinity orders).
            Argument::Other(value) => value
                .get("as_float")
                .and_then(serde_json::Value::as_str)
                .and_then(|value| match value {
                    "Infinity" | "+Infinity" => Some(f64::INFINITY),
                    "-Infinity" => Some(f64::NEG_INFINITY),
                    "NaN" => Some(f64::NAN),
                    _ => value.parse().ok(),
                }),
            _ => None,
        }
    }

    pub fn as_complex(&self) -> Option<(f64, f64)> {
        match self {
            Argument::Complex(value) => Some((value.as_complex.real, value.as_complex.imag)),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Argument::Bool(b) => Some(b.as_bool),
            _ => None,
        }
    }

    pub fn as_ints(&self) -> Option<&[i64]> {
        match self {
            Argument::Ints(i) => Some(&i.as_ints),
            _ => None,
        }
    }

    #[allow(dead_code)]
    pub fn as_scalar_type(&self) -> Option<u32> {
        match self {
            Argument::ScalarType(s) => Some(s.as_scalar_type),
            _ => None,
        }
    }

    pub fn as_tensors(&self) -> Option<&[TensorName]> {
        match self {
            Argument::Tensors(t) => Some(&t.as_tensors),
            _ => None,
        }
    }

    pub fn as_graph(&self) -> Option<&SubGraph> {
        match self {
            Argument::Graph(g) => Some(&g.as_graph),
            _ => None,
        }
    }

    pub fn as_sym_int_name(&self) -> Option<&str> {
        match self {
            Argument::SymInt(s) => Some(&s.as_sym_int.as_name),
            _ => None,
        }
    }

    pub fn as_sym_ints(&self) -> Option<&[SymIntEntry]> {
        match self {
            Argument::SymInts(s) => Some(&s.as_sym_ints),
            _ => None,
        }
    }

    pub fn as_optional_tensors(&self) -> Option<&[OptionalTensorEntry]> {
        match self {
            Argument::OptionalTensors(t) => Some(&t.as_optional_tensors),
            _ => None,
        }
    }
}

/// Tensor metadata (shape, dtype, layout).
#[derive(Debug, Clone, Deserialize)]
pub struct TensorMeta {
    pub dtype: u32,
    pub sizes: Vec<DimSize>,
    /// Physical geometry is required by storage-addressed ATen operations.
    /// Older hand-built fixtures omit it and denote contiguous, zero-offset values.
    #[serde(default)]
    pub strides: Option<Vec<DimSize>>,
    #[serde(default)]
    pub storage_offset: Option<DimSize>,
    /// Torch's storage-kind code; see [`crate::torch_layout::TorchLayout`].
    #[serde(default)]
    pub layout: Option<u32>,
    /// The device the tensor lives on; see [`crate::torch_device::TorchDevice`].
    #[serde(default)]
    pub device: Option<Device>,
}

/// A torch device as exported: `{"type": "cuda", "index": 0}`.
#[derive(Debug, Clone, Deserialize, PartialEq, Eq)]
pub struct Device {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub index: Option<i64>,
}

/// A dimension size — either a concrete integer or a symbolic expression.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum DimSize {
    Int(DimInt),
    Expr(DimExpr),
}

#[derive(Debug, Clone, Deserialize)]
pub struct DimInt {
    pub as_int: i64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct DimExpr {
    pub as_expr: ExprValue,
}

impl DimSize {
    pub fn symbol_name(&self) -> Option<&str> {
        match self {
            DimSize::Expr(e) => Some(&e.as_expr.expr_str),
            DimSize::Int(_) => None,
        }
    }

    pub fn hint(&self) -> Option<i64> {
        match self {
            DimSize::Expr(e) => e.as_expr.hint.as_ref().and_then(|h| h.as_int()),
            DimSize::Int(i) => Some(i.as_int),
        }
    }
}

/// What each graph input and each graph output is, positionally parallel
/// to `graph.inputs` and `graph.outputs`.
#[derive(Debug, Deserialize)]
pub struct Signature {
    pub input_specs: Vec<InputSpec>,
    /// Output specs — distinguish real user outputs from the extra outputs
    /// functionalization appends for in-place input mutations (e.g. HF
    /// StaticCache k/v updates, cumulative_length counters).
    #[serde(default)]
    pub output_specs: Vec<OutputSpec>,
}

/// An output spec, keyed by its kind:
/// `{"user_output": {"arg": {...}}}` or
/// `{"user_input_mutation": {"arg": {...}, "user_input_name": "cache"}}`.
///
/// These are the only kinds a program handed over in process has. Any other
/// kind is refused by name when the program is read, never read as a user
/// output: a mutation of some other kind would otherwise be returned to the
/// caller instead of written back.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutputSpec {
    UserOutput(UserOutput),
    UserInputMutation(UserInputMutation),
}

/// A leaf the caller receives. `arg` is the leaf as torch spelled it: a
/// tensor, a symbolic scalar, or a literal (`as_none`, `as_int`, ...).
#[derive(Debug, Deserialize)]
pub struct UserOutput {
    pub arg: serde_json::Value,
}

#[derive(Debug, Deserialize)]
pub struct UserInputMutation {
    pub user_input_name: String,
}

/// An input spec, keyed by its kind:
/// `{"user_input": {"arg": {...}}}` or
/// `{"tensor_constant": {"arg": {"name": ...}, "tensor_constant_name": ...}}`.
///
/// These are the only kinds a program handed over in process has:
/// AOTAutograd lifts a module's parameters and buffers into user inputs, so
/// a lifted tensor constant is the only input the program holds. Any other
/// kind is refused by name when the program is read, never read as a user
/// input.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InputSpec {
    /// Boxed: an `Argument` is several times the size of the other variant.
    UserInput(Box<UserInputDetail>),
    TensorConstant(TensorConstantDetail),
}

#[derive(Debug, Deserialize)]
pub struct ParameterArg {
    pub name: String,
}

#[derive(Debug, Deserialize)]
pub struct TensorConstantDetail {
    pub arg: ParameterArg,
    pub tensor_constant_name: String,
}

#[derive(Debug, Deserialize)]
pub struct UserInputDetail {
    pub arg: Argument,
}

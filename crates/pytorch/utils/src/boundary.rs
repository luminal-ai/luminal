//! The boundary of a program, slot by slot.
//!
//! torch's contract with a backend is one FX graph: the compiled callable
//! takes one value per placeholder, in order, and returns one value per
//! leaf of the graph's output, in order. A slot is one of those positions.
//! Its kind is the type of the value torch passes or expects there: a
//! tensor, an `int`, a `float`, a `bool`, or any other object.
//!
//! The plan is read off the serialized program alone, before translation
//! and without it, so a frontend can ask for it first and state only what
//! the plan says the program touches.
//!
//! Arguments follow torch's own rule for placeholders. A tensor is storage
//! the program binds. A symbolic scalar is the expression torch recorded
//! for it: every node that reads it reads that expression, and the call's
//! value is read in one case only, an integer argument that IS a symbol,
//! which defines that symbol for the call. An argument no node reads keeps
//! its slot and is never touched.

use std::collections::{HashMap, HashSet};

use anyhow::{Result, anyhow, ensure};
use luminal::prelude::{DynMap, IntExpr, Symbol};
use luminal_torch_code::{Boundary, Check, Dimension, Leaf, SlotAction, Stated};

use crate::pt2_parser::{InputKind, ParsedPT2, bare_symbol_of_expr};
use crate::pt2_schema::{Argument, InputSpec, OutputSpec};

/// What the value in a slot is. Defined with the slot readers, which every
/// backend's runtime shares; the boundary plan states one per argument.
pub use luminal_torch_slots::SlotKind;

/// One argument of the program: one placeholder, in call order. A tensor
/// constant the program holds is not an argument and has no slot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InputSlot {
    /// The placeholder's name; empty for a constant argument, which has
    /// none.
    pub graph_name: String,
    pub kind: SlotKind,
    /// Whether a node takes the argument as an operand, or the program
    /// writes back into it. A tensor that is read is storage the program
    /// binds.
    pub read: bool,
    /// For an integer argument that IS a symbol the program uses: the PT2
    /// name of that symbol, which the call's value defines. A compound
    /// argument (`2*s0`) is a statement about symbols other arguments
    /// define, and its call-time value is not read.
    pub binds: Option<String>,
    /// For a tensor argument, one entry per axis: the PT2 name of the
    /// symbol the axis's extent IS, when it is one symbol alone. A literal
    /// or compound extent (`2*s0`) states no symbol. Empty for any other
    /// argument.
    pub axes: Vec<Option<String>>,
}

/// Where the value of an output leaf comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputSource {
    /// The program computes it: its row in [`BoundaryPlan::rows`].
    Program { row: usize },
    /// The leaf is an argument, so the caller's own object is returned:
    /// its slot in [`BoundaryPlan::inputs`].
    Input { slot: usize },
    /// A symbolic scalar computed from sizes, evaluated per call from the
    /// expression torch recorded for it.
    Expression,
    /// The value is written in the program: `None`, or a constant.
    Literal,
}

/// One leaf of the program's output, in order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OutputSlot {
    /// The leaf's value name; empty for a literal.
    pub graph_name: String,
    pub kind: SlotKind,
    pub source: OutputSource,
}

/// One tensor the program writes: a returned value, or a writeback into
/// an input's storage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OutputRow {
    pub graph_name: String,
    /// The graph output position that states this value.
    pub position: usize,
    /// For a mutation: the graph name of the input it writes into.
    pub mutation_target: Option<String>,
    /// Whether an output leaf returns this value. A mutation-only sink is
    /// `false`; a mutated input the program also returns is one row with
    /// `returned` set and a target.
    pub returned: bool,
}

/// A condition torch asserts at run time: a symbolic bool that must hold
/// at every call, with the message torch raises when it does not.
///
/// torch states one as a comparison of symbolic integers and an
/// `_assert_scalar` node over it. A declared range arrives this way too,
/// and Dynamo guards those before the program is called, but a check the
/// user wrote (`torch._check(n != 5)`) is asserted nowhere else.
#[derive(Debug, Clone)]
pub struct RuntimeCheck {
    /// The condition read as 1 or 0 over the program's symbols.
    pub condition: IntExpr,
    pub message: String,
}

/// A program's boundary: its arguments, its output leaves, the tensors it
/// writes, and the conditions a call must meet.
#[derive(Debug, Clone, Default)]
pub struct BoundaryPlan {
    pub inputs: Vec<InputSlot>,
    pub outputs: Vec<OutputSlot>,
    pub rows: Vec<OutputRow>,
    /// The runtime checks the translator could read. They are separate
    /// from binding: a call binds the same way whether or not they run.
    pub checks: Vec<RuntimeCheck>,
}

impl BoundaryPlan {
    /// The arguments as plain rows: `(kind, graph name, read, symbol)`.
    pub fn input_rows(&self) -> Vec<(String, String, bool, Option<String>)> {
        self.inputs
            .iter()
            .map(|slot| {
                (
                    slot.kind.name().to_string(),
                    slot.graph_name.clone(),
                    slot.read,
                    slot.binds.clone(),
                )
            })
            .collect()
    }

    /// The output leaves as plain rows: `(kind, source, index)`. `source`
    /// is `"program"` (index: the row), `"input"` (index: the argument
    /// slot), `"expression"` or `"literal"`.
    pub fn output_rows(&self) -> Vec<(String, String, Option<usize>)> {
        self.outputs
            .iter()
            .map(|slot| {
                let (source, index) = match slot.source {
                    OutputSource::Program { row } => ("program", Some(row)),
                    OutputSource::Input { slot } => ("input", Some(slot)),
                    OutputSource::Expression => ("expression", None),
                    OutputSource::Literal => ("literal", None),
                };
                (slot.kind.name().to_string(), source.to_string(), index)
            })
            .collect()
    }

    /// The written tensors as plain rows: `(graph name, mutation target,
    /// returned)`.
    pub fn written_rows(&self) -> Vec<(String, Option<String>, bool)> {
        self.rows
            .iter()
            .map(|row| {
                (
                    row.graph_name.clone(),
                    row.mutation_target.clone(),
                    row.returned,
                )
            })
            .collect()
    }

    /// The tensor arguments no node reads, by graph name. Nothing states
    /// or checks their device, layout or storage.
    pub fn unread_tensors(&self) -> HashSet<&str> {
        self.inputs
            .iter()
            .filter(|slot| slot.kind == SlotKind::Tensor && !slot.read)
            .map(|slot| slot.graph_name.as_str())
            .collect()
    }

    /// The first runtime check a call's symbol values break. A check
    /// over a symbol the call did not bind is not evaluated.
    pub fn failed_check(&self, dims: &DynMap) -> Option<&RuntimeCheck> {
        self.checks
            .iter()
            .find(|check| check.condition.exec(dims) == Some(0))
    }

    /// The argument slot a name occupies.
    pub fn argument(&self, graph_name: &str) -> Option<(usize, &InputSlot)> {
        self.inputs
            .iter()
            .enumerate()
            .find(|(_, slot)| !slot.graph_name.is_empty() && slot.graph_name == graph_name)
    }
}

/// The kind of a constant in a signature argument, when it is one.
fn constant_kind(arg: &Argument) -> Option<SlotKind> {
    match arg {
        Argument::Int(_) => Some(SlotKind::Int),
        Argument::Float(_) => Some(SlotKind::Float),
        Argument::Bool(_) => Some(SlotKind::Bool),
        Argument::Other(value) => constant_kind_of_json(value),
        _ => None,
    }
}

fn constant_kind_of_json(value: &serde_json::Value) -> Option<SlotKind> {
    let object = value.as_object()?;
    [
        ("as_none", SlotKind::Object),
        ("as_int", SlotKind::Int),
        ("as_float", SlotKind::Float),
        ("as_bool", SlotKind::Bool),
        ("as_string", SlotKind::Object),
    ]
    .into_iter()
    .find(|(key, _)| object.contains_key(*key))
    .map(|(_, kind)| kind)
}

/// Read a program's boundary off its serialized form.
pub fn plan(parsed: &ParsedPT2) -> Result<BoundaryPlan> {
    // TEMPORARY (LUM-1580): a size computed from tensor data is refused by
    // name here, before anything is planned over it.
    crate::data_dependent::refuse(parsed)?;
    let graph = &parsed.program.graph_module.graph;
    let signature = &parsed.program.graph_module.signature;

    // Every value name a node takes as an operand, and the symbol each
    // integer argument defines.
    let operands = parsed.operand_names();
    let definitions = parsed.integer_symbol_definitions();

    // Held inputs (lifted tensor constants) are not arguments.
    let held: HashSet<String> = parsed
        .classify_inputs()
        .into_iter()
        .filter_map(|kind| match kind {
            InputKind::Buffer { graph_name, .. } => Some(graph_name),
            InputKind::UserInput { .. } => None,
        })
        .collect();

    // The inputs a mutation writes into are read: the program binds their
    // storage.
    let mut written: HashSet<&str> = HashSet::new();
    for spec in &signature.output_specs {
        if let OutputSpec::UserInputMutation(mutation) = spec {
            written.insert(mutation.user_input_name.as_str());
        }
    }

    let mut inputs = Vec::new();
    for (position, tref) in graph.inputs.iter().enumerate() {
        let name = tref.value_name().unwrap_or_default();
        if !name.is_empty() && held.contains(name) {
            continue;
        }
        let (kind, binds) = if tref.as_tensor.is_some() {
            (SlotKind::Tensor, None)
        } else if let Some(scalar) = &tref.as_sym_int {
            (SlotKind::Int, definitions.get(&scalar.as_name).cloned())
        } else if tref.as_sym_float.is_some() {
            (SlotKind::Float, None)
        } else if tref.as_sym_bool.is_some() {
            (SlotKind::Bool, None)
        } else {
            // A constant argument: the signature states what it is.
            let kind = match signature.input_specs.get(position) {
                Some(InputSpec::UserInput(spec)) => constant_kind(&spec.arg),
                _ => None,
            };
            (kind.unwrap_or(SlotKind::Object), None)
        };
        let axes = match (kind, parsed.tensor_meta(name)) {
            (SlotKind::Tensor, Some(meta)) => meta
                .sizes
                .iter()
                .map(|size| size.symbol_name().and_then(bare_symbol_of_expr))
                .collect(),
            _ => Vec::new(),
        };
        inputs.push(InputSlot {
            graph_name: name.to_string(),
            kind,
            read: !name.is_empty() && (operands.contains(name) || written.contains(name)),
            binds,
            axes,
        });
    }

    let mut plan = BoundaryPlan {
        inputs,
        ..Default::default()
    };

    // Export node name of each mutation row -> its row.
    let mut writeback_by_name: HashMap<&str, usize> = HashMap::new();
    for (position, tref) in graph.outputs.iter().enumerate() {
        let spec = signature.output_specs.get(position);
        let mutation_target = match spec {
            Some(OutputSpec::UserInputMutation(mutation)) => Some(mutation.user_input_name.clone()),
            _ => None,
        };

        // A mutation writes an input's storage and is not an output leaf.
        // torch emits it before the user output that returns the same
        // node, and that user output IS the writeback.
        if mutation_target.is_some() {
            let name = tref
                .value_name()
                .ok_or_else(|| anyhow!("graph output has no tensor name: {tref:?}"))?;
            writeback_by_name.insert(name, plan.rows.len());
            plan.rows.push(OutputRow {
                graph_name: name.to_string(),
                position,
                mutation_target,
                returned: false,
            });
            continue;
        }

        // A literal leaf has no value name: the signature states it.
        if let Some(OutputSpec::UserOutput(output)) = spec
            && let Some(kind) = constant_kind_of_json(&output.arg)
        {
            plan.outputs.push(OutputSlot {
                graph_name: String::new(),
                kind,
                source: OutputSource::Literal,
            });
            continue;
        }

        let name = tref
            .value_name()
            .ok_or_else(|| anyhow!("graph output has no tensor name: {tref:?}"))?;
        let symbolic = if tref.as_sym_int.is_some() {
            Some(SlotKind::Int)
        } else if tref.as_sym_float.is_some() {
            Some(SlotKind::Float)
        } else if tref.as_sym_bool.is_some() {
            Some(SlotKind::Bool)
        } else {
            None
        };
        let (kind, source) = if let Some(&row) = writeback_by_name.get(name) {
            plan.rows[row].returned = true;
            (SlotKind::Tensor, OutputSource::Program { row })
        } else if let Some((slot, argument)) = plan.argument(name) {
            (argument.kind, OutputSource::Input { slot })
        } else if let Some(kind) = symbolic {
            (kind, OutputSource::Expression)
        } else {
            // Two leaves naming different nodes are two rows even when they
            // translate to one value: each gets its own buffer.
            let row = plan.rows.len();
            plan.rows.push(OutputRow {
                graph_name: name.to_string(),
                position,
                mutation_target: None,
                returned: true,
            });
            (SlotKind::Tensor, OutputSource::Program { row })
        };
        plan.outputs.push(OutputSlot {
            graph_name: name.to_string(),
            kind,
            source,
        });
    }
    Ok(plan)
}

/// Where a call states each dimension in `needed`: an integer argument
/// that IS the dimension, else the first tensor axis, in slot order, whose
/// extent is the dimension alone. torch reads an integer argument that is a
/// symbol as defining it, so one is preferred. The rule needs nothing of
/// torch beyond positional arguments that are tensors or integers.
///
/// A dimension no argument states on its own (it appears only inside a
/// compound extent such as `2*s0`) is refused by name: a call would have no
/// value for it. `symbols` maps each PT2 symbol name to its dimension.
pub fn dimension_table(
    plan: &BoundaryPlan,
    symbols: &HashMap<String, Symbol>,
    needed: impl IntoIterator<Item = Symbol>,
) -> Result<Vec<Dimension>> {
    let mut statements: Vec<Dimension> = Vec::new();
    let mut state = |symbol: Symbol, stated: Stated| {
        if !statements.iter().any(|known| known.symbol == symbol) {
            statements.push(Dimension { symbol, stated });
        }
    };
    let named = |name: &Option<String>| name.as_deref().and_then(|name| symbols.get(name).copied());
    for (slot, input) in plan.inputs.iter().enumerate() {
        if input.kind == SlotKind::Int
            && let Some(symbol) = named(&input.binds)
        {
            state(symbol, Stated::Integer { slot });
        }
    }
    for (slot, input) in plan.inputs.iter().enumerate() {
        for (axis, name) in input.axes.iter().enumerate() {
            if let Some(symbol) = named(name) {
                state(symbol, Stated::Axis { slot, axis });
            }
        }
    }

    let mut needed: Vec<Symbol> = needed.into_iter().collect();
    needed.sort_by_key(|symbol| symbol.to_string());
    needed.dedup();
    let missing: Vec<String> = needed
        .iter()
        .filter(|symbol| !statements.iter().any(|known| known.symbol == **symbol))
        .map(|symbol| format!("`{symbol}`"))
        .collect();
    let one = missing.len() == 1;
    ensure!(
        missing.is_empty(),
        "the program uses dimension{} {}, and no argument of a call states {}: a call states \
         a dimension by an integer argument that is the dimension, or by a tensor axis whose \
         extent is the dimension alone",
        if one { "" } else { "s" },
        missing.join(", "),
        if one { "it" } else { "them" },
    );
    // The table names what the code object uses and nothing more, in slot
    // order.
    statements.retain(|dimension| needed.contains(&dimension.symbol));
    Ok(statements)
}

/// Every dimension an output leaf names.
fn leaf_symbols(leaves: &[Leaf]) -> impl Iterator<Item = Symbol> + '_ {
    leaves.iter().flat_map(|leaf| match leaf {
        Leaf::Integer { expr } | Leaf::Bool { expr } => expr.to_symbols(),
        _ => Vec::new(),
    })
}

/// The boundary tables of the code object of a translated program: what
/// every backend's code object states the same way.
///
/// A tensor argument the program reads is input `i` of the translation's
/// inputs, which is the order of every backend's own input table. `leaves`
/// is the frontend's output leaf rows.
///
/// The program's dimensions are every symbol its translation names, which
/// is also what its search ranges over: one may appear in no boundary shape
/// and have no hint (an integer argument read only as a value, `t * n`).
/// Each is stated by an argument, as is every dimension a leaf or a check
/// names, or the program is refused by name.
pub fn code_boundary(
    translation: &crate::translate::Translation,
    leaves: &str,
) -> Result<Boundary> {
    let plan = &translation.boundary;
    let actions = plan
        .inputs
        .iter()
        .map(|slot| {
            Ok(match slot.kind {
                SlotKind::Tensor if slot.read => SlotAction::Read {
                    input: translation
                        .inputs
                        .iter()
                        .position(|input| input.graph_name == slot.graph_name)
                        .ok_or_else(|| {
                            anyhow!(
                                "argument {:?} is read by the program but is not one of its \
                                 inputs",
                                slot.graph_name
                            )
                        })?,
                },
                _ => SlotAction::Skip,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let leaves = crate::leaves::parse(leaves, &translation.symbols)?;
    let checks: Vec<Check> = plan
        .checks
        .iter()
        .map(|check| Check {
            condition: check.condition,
            message: check.message.clone(),
        })
        .collect();
    let shapes = translation
        .inputs
        .iter()
        .map(|input| &input.shape)
        .chain(translation.outputs.iter().map(|output| &output.shape));
    let needed: Vec<Symbol> = translation
        .symbols
        .values()
        .copied()
        .chain(shapes.flatten().flat_map(|extent| extent.to_symbols()))
        .chain(checks.iter().flat_map(|check| check.condition.to_symbols()))
        .chain(leaf_symbols(&leaves))
        .collect();
    Ok(Boundary {
        slots: plan.inputs.iter().map(|slot| slot.kind).collect(),
        slot_names: plan
            .inputs
            .iter()
            .map(|slot| slot.graph_name.clone())
            .collect(),
        actions,
        dimensions: dimension_table(plan, &translation.symbols, needed)?,
        leaves,
        checks,
    })
}

/// The boundary tables of the code object of a graph that computes
/// nothing: it forwards arguments, sizes and constants, and no slot is read
/// by a program.
pub fn forwarding_boundary(parsed: &ParsedPT2, leaves: &str) -> Result<Boundary> {
    let plan = plan(parsed)?;
    let symbols = parsed.build_sym_dim_map().sym_to_symbol;
    let leaves = crate::leaves::parse(leaves, &symbols)?;
    let dimensions = dimension_table(&plan, &symbols, leaf_symbols(&leaves).collect::<Vec<_>>())?;
    Ok(Boundary::forwarding(
        plan.inputs.iter().map(|slot| slot.kind).collect(),
        plan.inputs
            .iter()
            .map(|slot| slot.graph_name.clone())
            .collect(),
        leaves,
        dimensions,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tensor(name: &str, read: bool, axes: &[Option<&str>]) -> InputSlot {
        InputSlot {
            graph_name: name.to_string(),
            kind: SlotKind::Tensor,
            read,
            binds: None,
            axes: axes.iter().map(|axis| axis.map(str::to_string)).collect(),
        }
    }

    fn integer(name: &str, binds: Option<&str>) -> InputSlot {
        InputSlot {
            graph_name: name.to_string(),
            kind: SlotKind::Int,
            read: binds.is_some(),
            binds: binds.map(str::to_string),
            axes: Vec::new(),
        }
    }

    fn symbols(names: &[&str]) -> HashMap<String, Symbol> {
        names
            .iter()
            .map(|name| (name.to_string(), Symbol::new(name)))
            .collect()
    }

    /// An integer argument that is a dimension states it, as torch reads
    /// it; else the first tensor axis whose extent is the dimension alone,
    /// whether or not the program reads that tensor. The table names only
    /// the dimensions asked for.
    #[test]
    fn each_dimension_is_stated_by_one_argument() {
        let (s0, s1, s2) = (Symbol::new("s0"), Symbol::new("s1"), Symbol::new("s2"));
        let plan = BoundaryPlan {
            inputs: vec![
                tensor("x", true, &[Some("s0"), None, Some("s2")]),
                integer("n", Some("s0")),
                tensor("unused", false, &[Some("s1")]),
            ],
            ..Default::default()
        };
        let table = dimension_table(&plan, &symbols(&["s0", "s1", "s2"]), [s1, s0]).unwrap();
        assert_eq!(
            table,
            [
                Dimension {
                    symbol: s0,
                    stated: Stated::Integer { slot: 1 },
                },
                Dimension {
                    symbol: s1,
                    stated: Stated::Axis { slot: 2, axis: 0 },
                },
            ]
        );
        assert!(!table.iter().any(|dimension| dimension.symbol == s2));
    }

    /// A dimension that appears only inside a compound extent (`2*s3`) has
    /// no argument that states it, so the program is refused by name rather
    /// than run with a value no call gave.
    #[test]
    fn a_dimension_no_argument_states_alone_is_refused() {
        let plan = BoundaryPlan {
            inputs: vec![tensor("x", true, &[None, Some("s0")])],
            ..Default::default()
        };
        let symbols = symbols(&["s0", "s3"]);
        let error = dimension_table(&plan, &symbols, [Symbol::new("s3"), Symbol::new("s0")])
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("the program uses dimension `s3`, and no argument of a call states it"),
            "{error}"
        );
    }
}

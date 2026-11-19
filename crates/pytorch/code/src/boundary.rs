//! The boundary tables of a code object: torch's side of a call.
//!
//! These say what a call's arguments are, where each dimension's value is
//! read from them, and where its outputs come from. They say nothing about
//! how a backend reads a tensor or what it runs, so they are the same for
//! every backend.

use anyhow::{Result, bail, ensure};
use luminal::prelude::{DynMap, IntExpr, Symbol};
use luminal_torch_slots::SlotKind;
use serde::{Deserialize, Serialize};

/// The part of a code object that every backend states the same way. A
/// backend's code object holds one flattened beside its own tables, so the
/// saved form has these fields at its top level.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Boundary {
    /// What kind of value each argument slot holds, in call order.
    pub slots: Vec<SlotKind>,
    /// Each slot's graph name, which a refusal names the argument by. Empty
    /// for a constant argument, which has none.
    pub slot_names: Vec<String>,
    /// What a call does with each slot. One per slot.
    pub actions: Vec<SlotAction>,
    /// One per output leaf, in torch's order.
    pub leaves: Vec<Leaf>,
    /// The conditions torch asserted on the call's dimensions.
    pub checks: Vec<Check>,
    /// Every dimension the code object names, and the one place a call
    /// states it. Each call reads all of them from its own arguments
    /// ([`Boundary::dims_of_call`]), so nothing carries over from the call
    /// before it.
    pub dimensions: Vec<Dimension>,
}

/// What a call does with one argument slot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SlotAction {
    /// A tensor the program reads, as input `input` of the backend's own
    /// input table. How it is read (bound in place, or copied) is the
    /// backend's.
    Read { input: usize },
    /// The program does not read it. Where [`Boundary::dimensions`] says the
    /// slot states a dimension, a call reads that one value from it and
    /// nothing else.
    Skip,
}

/// One dimension, and where a call states it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Dimension {
    pub symbol: Symbol,
    pub stated: Stated,
}

/// Where a call states one dimension: an argument whose value is that
/// dimension alone.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Stated {
    /// The integer argument in `slot` is the dimension.
    Integer { slot: usize },
    /// The extent of axis `axis` of the tensor argument in `slot` is the
    /// dimension.
    Axis { slot: usize, axis: usize },
}

impl Stated {
    pub fn slot(&self) -> usize {
        match self {
            Self::Integer { slot } | Self::Axis { slot, .. } => *slot,
        }
    }
}

/// Where the value of one output leaf comes from.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Leaf {
    /// The tensor in a row of the backend's own row table. `scalar` unboxes
    /// a rank-zero tensor to the Python scalar the graph returned.
    Row {
        row: usize,
        scalar: bool,
    },
    /// The caller's own argument, returned as it is.
    Argument {
        slot: usize,
    },
    /// An integer computed from the call's dimensions.
    Integer {
        expr: IntExpr,
    },
    /// A bool computed from the call's dimensions: a condition read as 1 or
    /// 0.
    Bool {
        expr: IntExpr,
    },
    Literal(Literal),
}

/// A value written in the program.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Literal {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
}

/// A condition torch asserts at run time, read as 1 or 0 over the program's
/// dimensions, with the message torch raises when it does not hold.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Check {
    pub condition: IntExpr,
    pub message: String,
}

impl Boundary {
    /// The boundary of a graph that reads no argument: every slot is
    /// skipped, and the leaves forward arguments, sizes and constants.
    pub fn forwarding(
        slots: Vec<SlotKind>,
        slot_names: Vec<String>,
        leaves: Vec<Leaf>,
        dimensions: Vec<Dimension>,
    ) -> Self {
        Self {
            actions: vec![SlotAction::Skip; slots.len()],
            slots,
            slot_names,
            leaves,
            checks: Vec::new(),
            dimensions,
        }
    }

    /// What must hold for the tables to index one another and the backend's
    /// own. Checked once at load, so a call never indexes out of range and
    /// never meets a dimension it has no value for.
    ///
    /// `arguments` has one entry per input of the backend's input table:
    /// whether a call supplies it (`true`) or the program holds it as a
    /// constant. `rows` is the length of the backend's row table. A backend
    /// states its own tables' dimensions with [`Boundary::ensure_stated`].
    pub fn validate(&self, arguments: &[bool], rows: usize) -> Result<()> {
        if self.actions.len() != self.slots.len() || self.slot_names.len() != self.slots.len() {
            bail!(
                "a code object states {} slots and {} slot actions",
                self.slots.len(),
                self.actions.len()
            );
        }
        for (slot, action) in self.actions.iter().enumerate() {
            if let SlotAction::Read { input } = action {
                ensure!(
                    arguments.get(*input) == Some(&true),
                    "slot {slot} reads input {input}, which is not an argument of the code \
                     object"
                );
            }
        }
        for (position, dimension) in self.dimensions.iter().enumerate() {
            let symbol = dimension.symbol;
            ensure!(
                self.dimensions[..position]
                    .iter()
                    .all(|earlier| earlier.symbol != symbol),
                "dimension {symbol} is stated twice"
            );
            let (slot, kind) = match dimension.stated {
                Stated::Integer { slot } => (slot, SlotKind::Int),
                Stated::Axis { slot, .. } => (slot, SlotKind::Tensor),
            };
            ensure!(
                self.slots.get(slot) == Some(&kind),
                "dimension {symbol} is stated by slot {slot}, which does not hold {} {}",
                if kind == SlotKind::Int { "an" } else { "a" },
                kind.name()
            );
        }
        for (position, leaf) in self.leaves.iter().enumerate() {
            let in_range = match leaf {
                Leaf::Row { row, .. } => *row < rows,
                Leaf::Argument { slot } => *slot < self.slots.len(),
                Leaf::Integer { expr } | Leaf::Bool { expr } => {
                    self.ensure_stated(expr, format_args!("output leaf {position}"))?;
                    true
                }
                Leaf::Literal(_) => true,
            };
            if !in_range {
                bail!("output leaf {position} names a row or slot the code object does not have");
            }
        }
        for check in &self.checks {
            self.ensure_stated(
                &check.condition,
                format_args!("the check {:?}", check.message),
            )?;
        }
        Ok(())
    }

    /// Refuse `expr` when it names a dimension no argument of a call
    /// states. `what` names where it appears.
    pub fn ensure_stated(&self, expr: &IntExpr, what: impl std::fmt::Display) -> Result<()> {
        for symbol in expr.to_symbols() {
            ensure!(
                self.dimensions
                    .iter()
                    .any(|dimension| dimension.symbol == symbol),
                "{what} names dimension {symbol}, which no argument of a call states"
            );
        }
        Ok(())
    }

    /// The value of every dimension at one call, and nothing else.
    ///
    /// `value` reads one dimension's statement from the call's arguments:
    /// the integer, or the axis's extent. A dimension is never negative.
    pub fn dims_of_call(&self, mut value: impl FnMut(&Dimension) -> Result<i64>) -> Result<DynMap> {
        let mut dims = DynMap::default();
        for dimension in &self.dimensions {
            let stated = value(dimension)?;
            let Ok(unsigned) = usize::try_from(stated) else {
                let name = &self.slot_names[dimension.stated.slot()];
                bail!(
                    "argument '{name}' is {stated}: it states dimension {}, and a dimension's \
                     value is unsigned in this runtime (LUM-1337)",
                    dimension.symbol
                );
            };
            dims.insert(dimension.symbol, unsigned);
        }
        Ok(dims)
    }

    /// The first condition torch asserted that does not hold at `dims`.
    pub fn failed_check(&self, dims: &DynMap) -> Option<&Check> {
        self.checks
            .iter()
            .find(|check| check.condition.exec(dims) == Some(0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Boundary {
        let n = Symbol::new("s0");
        let m = Symbol::new("s1");
        Boundary {
            slots: vec![SlotKind::Tensor, SlotKind::Int, SlotKind::Tensor],
            slot_names: vec!["x".into(), "n".into(), "unused".into()],
            actions: vec![
                SlotAction::Read { input: 0 },
                SlotAction::Skip,
                SlotAction::Skip,
            ],
            leaves: vec![
                Leaf::Row {
                    row: 0,
                    scalar: false,
                },
                Leaf::Argument { slot: 2 },
                Leaf::Integer {
                    expr: IntExpr::from(n) * IntExpr::from(m),
                },
                Leaf::Literal(Literal::None),
                Leaf::Literal(Literal::Float(1.5)),
            ],
            checks: vec![Check {
                condition: IntExpr::from(n),
                message: "n must not be zero".into(),
            }],
            dimensions: vec![
                Dimension {
                    symbol: n,
                    stated: Stated::Integer { slot: 1 },
                },
                // An argument the program does not read states a dimension
                // too.
                Dimension {
                    symbol: m,
                    stated: Stated::Axis { slot: 2, axis: 1 },
                },
            ],
        }
    }

    /// One call's arguments, as `dims_of_call` reads them: the integer in
    /// slot 1 and the shape of the tensor in slot 2.
    fn call(n: i64, unused: &[i64]) -> impl FnMut(&Dimension) -> Result<i64> + '_ {
        move |dimension| match dimension.stated {
            Stated::Integer { slot: 1 } => Ok(n),
            Stated::Axis { slot: 2, axis } => Ok(unused[axis]),
            other => bail!("read {other:?}"),
        }
    }

    /// The saved form reads back as the same tables, and writing it again
    /// gives the same text: nothing in the tables depends on the process
    /// that wrote them.
    #[test]
    fn the_tables_round_trip_through_their_saved_form() {
        let boundary = sample();
        let text = serde_json::to_string(&boundary).unwrap();
        let read: Boundary = serde_json::from_str(&text).unwrap();
        assert_eq!(serde_json::to_string(&read).unwrap(), text);
        assert_eq!(read.actions, boundary.actions);
        assert_eq!(read.dimensions, boundary.dimensions);
        assert!(
            text.contains(r#""slots":["tensor","int","tensor"]"#),
            "{text}"
        );
        assert!(text.contains(r#"{"read":{"input":0}}"#), "{text}");
        assert!(
            text.contains(r#"{"symbol":"s1","stated":{"axis":{"slot":2,"axis":1}}}"#),
            "{text}"
        );
        match (&read.leaves[2], &boundary.leaves[2]) {
            (Leaf::Integer { expr }, Leaf::Integer { expr: wanted }) => assert_eq!(expr, wanted),
            other => panic!("leaf 2 read back as {other:?}"),
        }
    }

    /// Each call's dimensions are read from that call's arguments alone:
    /// a value from an earlier call never reaches a later one, and every
    /// dimension the table names has a value.
    #[test]
    fn a_calls_dimensions_are_its_own() {
        let boundary = sample();
        let (n, m) = (Symbol::new("s0"), Symbol::new("s1"));
        let first = boundary.dims_of_call(call(3, &[9, 4])).unwrap();
        assert_eq!(first, [(n, 3), (m, 4)].into_iter().collect());
        let second = boundary.dims_of_call(call(5, &[9, 7])).unwrap();
        assert_eq!(second, [(n, 5), (m, 7)].into_iter().collect());

        let error = boundary
            .dims_of_call(call(-2, &[9, 4]))
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("argument 'n' is -2: it states dimension s0"),
            "{error}"
        );
    }

    /// Tables that index outside one another, or outside the backend's own,
    /// are refused at load, so a call never has to check.
    #[test]
    fn tables_that_disagree_are_refused() {
        // Input 0 is an argument, input 1 a constant; one row.
        let arguments = [true, false];
        sample().validate(&arguments, 1).unwrap();
        let refused =
            |boundary: Boundary| boundary.validate(&arguments, 1).unwrap_err().to_string();

        let mut boundary = sample();
        boundary.leaves.push(Leaf::Row {
            row: 7,
            scalar: false,
        });
        assert!(refused(boundary).contains("output leaf 5"));

        let mut boundary = sample();
        boundary.actions.pop();
        assert!(refused(boundary).contains("3 slots and 2"));

        // A slot reads an argument, never a constant the program holds.
        let mut boundary = sample();
        boundary.actions[0] = SlotAction::Read { input: 1 };
        assert!(refused(boundary).contains("slot 0 reads input 1"));
        let mut boundary = sample();
        boundary.actions[0] = SlotAction::Read { input: 2 };
        assert!(boundary.validate(&arguments, 1).is_err());
    }

    /// Every dimension a leaf or a check names is stated by exactly one
    /// argument of the right kind, or the code object is refused at load.
    #[test]
    fn a_dimension_no_argument_states_is_refused_at_load() {
        let arguments = [true, false];
        let refused =
            |boundary: Boundary| boundary.validate(&arguments, 1).unwrap_err().to_string();

        let mut boundary = sample();
        boundary.dimensions.remove(1);
        let error = refused(boundary);
        assert!(
            error.contains("output leaf 2 names dimension s1, which no argument of a call states"),
            "{error}"
        );

        let mut boundary = sample();
        boundary.dimensions.remove(0);
        let error = refused(boundary);
        assert!(error.contains("names dimension s0"), "{error}");

        let mut boundary = sample();
        boundary.dimensions[1].symbol = Symbol::new("s0");
        assert!(refused(boundary).contains("dimension s0 is stated twice"));

        // An integer is stated by an integer slot, an axis by a tensor slot.
        let mut boundary = sample();
        boundary.dimensions[0].stated = Stated::Integer { slot: 0 };
        assert!(refused(boundary).contains("slot 0, which does not hold an int"));
        let mut boundary = sample();
        boundary.dimensions[1].stated = Stated::Axis { slot: 1, axis: 0 };
        assert!(refused(boundary).contains("slot 1, which does not hold a tensor"));
        let mut boundary = sample();
        boundary.dimensions[1].stated = Stated::Axis { slot: 9, axis: 0 };
        assert!(refused(boundary).contains("slot 9"));

        let boundary = sample();
        let error = boundary
            .ensure_stated(&IntExpr::from(Symbol::new("s7")), "row \"out\"")
            .unwrap_err()
            .to_string();
        assert!(error.contains("row \"out\" names dimension s7"), "{error}");
    }

    #[test]
    fn a_check_fails_only_at_dimensions_that_break_it() {
        let boundary = sample();
        let held = boundary.dims_of_call(call(3, &[1, 1])).unwrap();
        assert!(boundary.failed_check(&held).is_none());
        let zero = boundary.dims_of_call(call(0, &[1, 1])).unwrap();
        let failed = boundary.failed_check(&zero).expect("n is zero");
        assert_eq!(failed.message, "n must not be zero");
    }
}

//! The steps of a call that read only the boundary tables: the arguments
//! and the call's dimensions, slot by slot, and the output leaves.
//!
//! Between the two a backend does what is its own: it reads each tensor its
//! way, runs its program at the call's dimensions and produces its rows.

use anyhow::anyhow;
use luminal::prelude::{DynMap, IntExpr};
use luminal_torch_slots::{TensorInfo, read_int, read_tensor};
use pyo3::exceptions::{PyRuntimeError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyFloat, PyList, PyString};

use crate::boundary::{Boundary, Leaf, Literal, SlotAction, Stated};

/// A Rust error as the Python error a call raises. A Python error that
/// passed through Rust is raised again as itself.
pub fn to_py(error: anyhow::Error) -> PyErr {
    if let Some(python) = error
        .chain()
        .find_map(|cause| cause.downcast_ref::<PyErr>())
    {
        return Python::attach(|py| python.clone_ref(py));
    }
    PyRuntimeError::new_err(format!("{error:#}"))
}

/// The name of a value's type, for a refusal.
pub fn type_name(value: &Bound<'_, PyAny>) -> String {
    value
        .get_type()
        .name()
        .map(|name| name.to_string())
        .unwrap_or_else(|_| "object".to_string())
}

/// One tensor argument the program reads.
pub struct TensorArgument {
    /// The argument slot it was passed in.
    pub slot: usize,
    /// The input of the backend's input table it is read as.
    pub input: usize,
    pub info: TensorInfo,
}

/// What a call's arguments state, read slot by slot.
pub struct Arguments {
    /// The tensors the program reads, in slot order.
    pub tensors: Vec<TensorArgument>,
    /// The value of every dimension at this call, each read from the one
    /// argument that states it.
    pub dims: DynMap,
}

/// A tensor slot's value as the slot readers see it, refused by the slot's
/// name when it is not a tensor.
fn tensor_in(args: &Bound<'_, PyList>, slot: usize, name: &str) -> PyResult<TensorInfo> {
    let value = args.get_item(slot)?;
    read_tensor(&value).map_err(|_| {
        PyTypeError::new_err(format!(
            "argument '{name}' is a tensor slot and was called with a {}",
            type_name(&value)
        ))
    })
}

impl Boundary {
    /// Read a call's arguments: each tensor the program reads, and each
    /// dimension from the argument the dimension table names. Nothing else
    /// is looked at. `runtime` names the package in the refusal of a call
    /// with the wrong number of arguments.
    pub fn read_arguments(&self, args: &Bound<'_, PyList>, runtime: &str) -> PyResult<Arguments> {
        if args.len() != self.slots.len() {
            return Err(PyRuntimeError::new_err(format!(
                "{runtime} expected {} inputs, got {}",
                self.slots.len(),
                args.len()
            )));
        }
        let mut tensors = Vec::new();
        for (slot, action) in self.actions.iter().enumerate() {
            if let SlotAction::Read { input } = action {
                tensors.push(TensorArgument {
                    slot,
                    input: *input,
                    info: tensor_in(args, slot, &self.slot_names[slot])?,
                });
            }
        }
        let dims = self
            .dims_of_call(|dimension| {
                let name = &self.slot_names[dimension.stated.slot()];
                match dimension.stated {
                    Stated::Integer { slot } => {
                        let value = args.get_item(slot)?;
                        Ok(read_int(&value).map_err(|_| {
                            PyTypeError::new_err(format!(
                                "argument '{name}' is an integer slot and was called with a {}",
                                type_name(&value)
                            ))
                        })?)
                    }
                    Stated::Axis { slot, axis } => {
                        // A tensor the program reads was read above.
                        let read;
                        let info = match tensors.iter().find(|tensor| tensor.slot == slot) {
                            Some(tensor) => &tensor.info,
                            None => {
                                read = tensor_in(args, slot, name)?;
                                &read
                            }
                        };
                        info.shape.get(axis).copied().ok_or_else(|| {
                            anyhow!(
                                "argument '{name}' has no axis {axis} to read dimension {} from",
                                dimension.symbol
                            )
                        })
                    }
                }
            })
            .map_err(to_py)?;
        Ok(Arguments { tensors, dims })
    }

    /// The value of every output leaf of a call, in torch's order. `rows`
    /// holds the tensor of each row of the backend's row table, and `dims`
    /// the call's dimensions.
    pub fn outputs<'py>(
        &self,
        args: &Bound<'py, PyList>,
        rows: &[Bound<'py, PyAny>],
        dims: &DynMap,
    ) -> PyResult<Bound<'py, PyList>> {
        let py = args.py();
        let mut values: Vec<Bound<'py, PyAny>> = Vec::with_capacity(self.leaves.len());
        for leaf in &self.leaves {
            values.push(match leaf {
                Leaf::Row { row, scalar } => {
                    let tensor = rows[*row].clone();
                    // A Python scalar the graph returns was boxed into a
                    // rank-zero tensor for the program.
                    if *scalar {
                        tensor.call_method0("item")?
                    } else {
                        tensor
                    }
                }
                Leaf::Argument { slot } => args.get_item(*slot)?,
                Leaf::Integer { expr } => scalar(expr, dims)?.into_pyobject(py)?.into_any(),
                Leaf::Bool { expr } => PyBool::new(py, scalar(expr, dims)? != 0)
                    .to_owned()
                    .into_any(),
                Leaf::Literal(literal) => match literal {
                    Literal::None => py.None().into_bound(py),
                    Literal::Bool(value) => PyBool::new(py, *value).to_owned().into_any(),
                    Literal::Int(value) => value.into_pyobject(py)?.into_any(),
                    Literal::Float(value) => PyFloat::new(py, *value).into_any(),
                    Literal::Str(value) => PyString::new(py, value).into_any(),
                },
            });
        }
        PyList::new(py, values)
    }
}

/// A symbolic scalar leaf at a call's dimensions.
fn scalar(expr: &IntExpr, dims: &DynMap) -> PyResult<usize> {
    expr.exec(dims)
        .ok_or_else(|| PyRuntimeError::new_err(format!("unbound AOT output dimension: {expr}")))
}

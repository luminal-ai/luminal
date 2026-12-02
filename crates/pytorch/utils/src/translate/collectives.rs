//! PyTorch's functional collectives (`torch.ops._c10d_functional`), lowered
//! onto core's AllGather and local operations, so the program itself
//! communicates.
//!
//! An AllGather stacks one equal-shaped tensor from each rank of a group, in
//! the group's order. Each collective is that stack, read locally:
//! - `all_gather_into_tensor` concatenates the stack along the first axis;
//! - `all_reduce` reduces it over the ranks, adding (multiplying, taking the
//!   least or greatest) the ranks' tensors in the group's order, so every
//!   rank computes the same values; `avg` is the sum divided by the size;
//! - `reduce_scatter_tensor` is this rank's chunk of that reduction;
//! - `broadcast` is the source rank's tensor;
//! - `all_to_all_single` with equal chunks is this rank's chunk of every
//!   rank's tensor, concatenated in the group's order;
//! - `wait_tensor` is its input: the program runs each collective to
//!   completion where it stands.
//!
//! The group a collective names is resolved by the compiling process: its
//! size and this rank's index in it arrive with the program
//! ([`crate::pt2_schema::CollectiveGroup`]). Each AllGather of a group is
//! numbered in the program's order, which every rank shares.

use anyhow::{Result, anyhow, bail, ensure};
use luminal::prelude::*;

use super::Translator;
use crate::pt2_schema::{Argument, CollectiveGroup, Node};

/// A string argument of `node`.
fn string_arg(node: &Node, index: usize) -> Result<String> {
    let input = node
        .inputs
        .get(index)
        .ok_or_else(|| anyhow!("{}: no argument {index}", node.target))?;
    match &input.arg {
        Argument::Other(value) => value
            .get("as_string")
            .unwrap_or(value)
            .as_str()
            .map(str::to_string)
            .ok_or_else(|| anyhow!("{}: argument {:?} is not a string", node.target, input.name)),
        _ => bail!("{}: argument {:?} is not a string", node.target, input.name),
    }
}

impl Translator<'_> {
    /// The group the collective `node` names (its `group_name` argument at
    /// `index`), as the compiling process resolved it.
    fn collective_group(&mut self, node: &Node, index: usize) -> Result<(String, CollectiveGroup)> {
        let name = string_arg(node, index)?;
        let group = self
            .parsed
            .program
            .collective_groups
            .get(&name)
            .cloned()
            .ok_or_else(|| {
                anyhow!(
                    "{}: process group {name:?} was not resolved when the program was \
                     prepared",
                    node.target
                )
            })?;
        ensure!(
            group.size > 0 && group.rank < group.size,
            "{}: process group {name:?} states rank {} of {}",
            node.target,
            group.rank,
            group.size
        );
        self.collective_groups.insert(name.clone());
        Ok((name, group))
    }

    /// `x` from every rank of the group, stacked on a new first axis in the
    /// group's order.
    fn gathered(&mut self, x: GraphTensor, name: &str, group: &CollectiveGroup) -> GraphTensor {
        let sequence = self
            .collective_sequence
            .entry(name.to_string())
            .or_insert(0);
        let gathered = x.all_gather(name, group.size, *sequence);
        *sequence += 1;
        gathered
    }

    /// Reduce a stack over its first axis by `op`, rank by rank in the
    /// group's order.
    fn reduce_ranks(node: &Node, stack: GraphTensor, size: usize, op: &str) -> Result<GraphTensor> {
        let rank = |i: usize| stack.slice_along(i..i + 1, 0).squeeze(0);
        let combine: fn(GraphTensor, GraphTensor) -> GraphTensor = match op {
            "sum" | "avg" => |a, b| a + b,
            "product" | "prod" => |a, b| a * b,
            "min" => |a, b| a.minimum(b),
            "max" => |a, b| a.maximum(b),
            other => bail!("{}: reduction {other:?} is not lowered", node.target),
        };
        let mut reduced = rank(0);
        for i in 1..size {
            reduced = combine(reduced, rank(i));
        }
        if op == "avg" {
            ensure!(
                matches!(
                    reduced.dtype,
                    DType::F32 | DType::F64 | DType::F16 | DType::Bf16
                ),
                "{}: an average of {:?} values is not lowered",
                node.target,
                reduced.dtype
            );
            reduced /= size as f32;
        }
        Ok(reduced)
    }

    /// The value of the functional collective `target` (with its
    /// `_c10d_functional.` namespace) at `node`.
    pub(super) fn translate_collective(
        &mut self,
        node: &Node,
        target: &str,
    ) -> Result<GraphTensor> {
        let op = target
            .strip_prefix("_c10d_functional.")
            .and_then(|op| op.strip_suffix(".default"))
            .unwrap_or(target);
        match op {
            "wait_tensor" => self.operand(&node.inputs[0]),
            "all_gather_into_tensor" => {
                let x = self.operand(&node.inputs[0])?;
                let size = usize::try_from(self.get_int_arg(node, 1)?)?;
                let (name, group) = self.collective_group(node, 2)?;
                ensure!(
                    size == group.size,
                    "{target}: gathers {size} ranks of process group {name:?}, which has {}",
                    group.size
                );
                let stack = self.gathered(x, &name, &group);
                Ok(if x.rank() == 0 {
                    stack
                } else {
                    stack.merge_dims(0, 1)
                })
            }
            "all_reduce" => {
                let x = self.operand(&node.inputs[0])?;
                let reduction = string_arg(node, 1)?;
                let (name, group) = self.collective_group(node, 2)?;
                let stack = self.gathered(x, &name, &group);
                Self::reduce_ranks(node, stack, group.size, &reduction)
            }
            "reduce_scatter_tensor" => {
                let x = self.operand(&node.inputs[0])?;
                let reduction = string_arg(node, 1)?;
                let size = usize::try_from(self.get_int_arg(node, 2)?)?;
                let (name, group) = self.collective_group(node, 3)?;
                ensure!(
                    size == group.size,
                    "{target}: scatters to {size} ranks of process group {name:?}, which has {}",
                    group.size
                );
                ensure!(x.rank() > 0, "{target}: a scalar cannot be scattered");
                let stack = self.gathered(x, &name, &group);
                let reduced = Self::reduce_ranks(node, stack, group.size, &reduction)?;
                let chunk = reduced.dims()[0] / group.size;
                let start = chunk * group.rank;
                Ok(reduced.slice_along(start..start + chunk, 0))
            }
            "broadcast" => {
                let x = self.operand(&node.inputs[0])?;
                let source = usize::try_from(self.get_int_arg(node, 1)?)?;
                let (name, group) = self.collective_group(node, 2)?;
                ensure!(
                    source < group.size,
                    "{target}: source rank {source} is outside process group {name:?} of {}",
                    group.size
                );
                let stack = self.gathered(x, &name, &group);
                Ok(stack.slice_along(source..source + 1, 0).squeeze(0))
            }
            "all_to_all_single" => {
                let x = self.operand(&node.inputs[0])?;
                let receives = self.get_int_exprs_arg(node, 1)?;
                let sends = self.get_int_exprs_arg(node, 2)?;
                let (name, group) = self.collective_group(node, 3)?;
                ensure!(
                    receives.len() == group.size && sends.len() == group.size,
                    "{target}: split sizes for {} and {} ranks in process group {name:?} of {}",
                    receives.len(),
                    sends.len(),
                    group.size
                );
                // Equal chunks: every rank sends chunk `r` of its tensor to
                // rank `r`. Uneven splits need each peer's sizes, which
                // only that peer knows.
                let chunk = sends[0];
                ensure!(
                    receives.iter().chain(&sends).all(|split| *split == chunk),
                    "{target}: uneven split sizes are not lowered (receives {receives:?}, \
                     sends {sends:?})"
                );
                ensure!(x.rank() > 0, "{target}: a scalar cannot be exchanged");
                let stack = self.gathered(x, &name, &group);
                let start = chunk * group.rank;
                Ok(stack.slice_along(start..start + chunk, 1).merge_dims(0, 1))
            }
            _ => bail!(
                "collective `{}` is not lowered; the program communicates through it",
                node.target
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_support::*;
    use crate::pt2_schema::CollectiveGroup;

    const FLOAT: u32 = 7;

    /// Translate `nodes` with process group `g` resolved as this rank's
    /// `rank` of `size`.
    fn translate(
        nodes: Vec<crate::pt2_schema::Node>,
        tensors: &[(&str, u32, &[i64])],
        output: &str,
        rank: usize,
        size: usize,
    ) -> anyhow::Result<crate::translate::Translation> {
        let mut parsed = parsed_nodes(nodes, tensors, &["x"], &[output]);
        parsed
            .program
            .collective_groups
            .insert("g".to_string(), CollectiveGroup { rank, size });
        crate::translate::translate(&parsed)
    }

    fn rendered(translation: &crate::translate::Translation) -> String {
        let output = translation.outputs[0].tensor;
        translation.graph.logical.render(&[output]).unwrap()
    }

    /// An all_reduce is an AllGather of the group, reduced over its ranks;
    /// the program names the group the runtime binds.
    #[test]
    fn an_all_reduce_gathers_the_group_and_reduces_it() {
        let translation = translate(
            vec![
                node(
                    "torch.ops._c10d_functional.all_reduce.default",
                    vec![
                        tensor_input("input", "x"),
                        string("reduce_op", "sum"),
                        string("group_name", "g"),
                    ],
                    &["r"],
                ),
                node(
                    "torch.ops._c10d_functional.wait_tensor.default",
                    vec![tensor_input("tensor", "r")],
                    &["y"],
                ),
            ],
            &[
                ("x", FLOAT, &[2, 3]),
                ("r", FLOAT, &[2, 3]),
                ("y", FLOAT, &[2, 3]),
            ],
            "y",
            1,
            3,
        )
        .unwrap();
        let text = rendered(&translation);
        assert!(text.contains("LogicalAllGather"), "{text}");
        assert!(text.contains("\"g\" 3 0"), "{text}");
        assert_eq!(translation.collective_groups, vec!["g".to_string()]);
        assert_eq!(translation.outputs[0].shape.len(), 2);
    }

    /// Each AllGather of a group is numbered in the program's order.
    #[test]
    fn collectives_of_one_group_are_numbered_in_order() {
        let gather = |from: &str, to: &str| {
            node(
                "torch.ops._c10d_functional.all_gather_into_tensor.default",
                vec![
                    tensor_input("input", from),
                    scalar_int("group_size", 2),
                    string("group_name", "g"),
                ],
                &[to],
            )
        };
        let translation = translate(
            vec![gather("x", "a"), gather("a", "y")],
            &[
                ("x", FLOAT, &[1, 3]),
                ("a", FLOAT, &[2, 3]),
                ("y", FLOAT, &[4, 3]),
            ],
            "y",
            0,
            2,
        )
        .unwrap();
        let text = rendered(&translation);
        assert!(
            text.contains("\"g\" 2 0") && text.contains("\"g\" 2 1"),
            "{text}"
        );
    }

    /// A reduce_scatter keeps this rank's chunk of the reduction.
    #[test]
    fn a_reduce_scatter_keeps_this_ranks_chunk() {
        let translation = translate(
            vec![node(
                "torch.ops._c10d_functional.reduce_scatter_tensor.default",
                vec![
                    tensor_input("input", "x"),
                    string("reduce_op", "sum"),
                    scalar_int("group_size", 3),
                    string("group_name", "g"),
                ],
                &["y"],
            )],
            &[("x", FLOAT, &[6, 4]), ("y", FLOAT, &[2, 4])],
            "y",
            2,
            3,
        )
        .unwrap();
        let dims = translation.outputs[0].shape.clone();
        assert_eq!(dims[0].to_usize(), Some(2), "{dims:?}");
    }

    /// Uneven all_to_all splits, and a group the compiling process did not
    /// resolve, are refused by name.
    #[test]
    fn what_is_not_lowered_is_refused_by_name() {
        let exchange = node(
            "torch.ops._c10d_functional.all_to_all_single.default",
            vec![
                tensor_input("input", "x"),
                ints("output_split_sizes", &[1, 2]),
                ints("input_split_sizes", &[2, 1]),
                string("group_name", "g"),
            ],
            &["y"],
        );
        let error = translate(
            vec![exchange],
            &[("x", FLOAT, &[3, 2]), ("y", FLOAT, &[3, 2])],
            "y",
            0,
            2,
        )
        .err()
        .expect("uneven splits are refused");
        assert!(
            format!("{error:#}").contains("uneven split sizes"),
            "{error:#}"
        );

        let mut parsed = parsed_nodes(
            vec![node(
                "torch.ops._c10d_functional.all_reduce.default",
                vec![
                    tensor_input("input", "x"),
                    string("reduce_op", "sum"),
                    string("group_name", "unknown"),
                ],
                &["y"],
            )],
            &[("x", FLOAT, &[2]), ("y", FLOAT, &[2])],
            &["x"],
            &["y"],
        );
        parsed.program.collective_groups.clear();
        let error = crate::translate::translate(&parsed).err().expect("refused");
        assert!(
            format!("{error:#}").contains("\"unknown\" was not resolved"),
            "{error:#}"
        );
    }
}

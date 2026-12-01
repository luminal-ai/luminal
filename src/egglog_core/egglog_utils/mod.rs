//! IntExpr-level egglog machinery: the base interval/expression
//! lattice (`base`), the rule-authoring DSL (`api`), the serialized
//! e-graph snapshot, the read-API snapshot (`snapshot`), and
//! shortest-form IntExpr extraction.
//!
//! M3 Step 4b: their HLIR<->egglog compile ladder (hlir_to_egglog,
//! egglog_to_llir, choice-set search, run_egglog report machinery) is
//! DELETED — what survives is exactly what `IntExpr::simplify` /
//! `egglog_equal` (shape/expression.rs) consume.

pub mod api;
pub mod base;
pub mod eclass;
pub mod snapshot;

pub use egraph_serialize::{ClassId, NodeId};

use crate::{
    prelude::{FxHashMap, FxHashSet},
    shape::IntExpr,
};
use egglog::{ArcSort, EGraph, Value};

#[derive(Debug, Clone)]
///  This is snapshot of an EGraph with Rust native hash maps and sets for enabling more native traversal / algorithm writing.
///  The name comes from the serialize egraph crates, which returns a ETermDAG, which caused issues, so this is a homebrew semi-static egraph
pub struct SerializedEGraph {
    pub enodes: FxHashMap<NodeId, (String, Vec<ClassId>)>,
    pub eclasses: FxHashMap<ClassId, (String, Vec<NodeId>)>,
    pub node_to_class: FxHashMap<NodeId, ClassId>,
    pub roots: Vec<ClassId>,
}

impl SerializedEGraph {
    /// This is an opinionated function which does more than strictly take the state of the egglog object.
    /// It also filters out "[...]" nodes and then changes the structure from the e-termDAG that egraph-serialize
    /// produces to a strict egraph, where the children of e-classes are e-nodes.
    pub fn new(egraph: &EGraph, root_eclasses: Vec<(ArcSort, Value)>) -> Self {
        let s = egraph.serialize(egglog::SerializeConfig {
            root_eclasses,
            max_functions: None,
            include_temporary_functions: false,
            max_calls_per_function: None,
        });
        // Convert to SerializedEGraph
        let mut classes = FxHashMap::default();
        for (node_id, node) in s.egraph.nodes.iter().filter(|(_, node)| !node.subsumed) {
            classes
                .entry(node.eclass.clone())
                .or_insert(vec![])
                .push(node_id.clone())
        }
        let mut s_egraph = SerializedEGraph {
            roots: s.egraph.root_eclasses,
            node_to_class: s
                .egraph
                .nodes
                .iter()
                .filter(|(_, enode)| !enode.subsumed)
                .map(|(n, enode)| (n.clone(), enode.eclass.clone()))
                .collect(),
            enodes: s
                .egraph
                .nodes
                .iter()
                .filter(|(_, enode)| !enode.subsumed)
                .map(|(n, enode)| {
                    (
                        n.clone(),
                        (
                            enode.op.clone(),
                            enode
                                .children
                                .iter()
                                .map(|n| s.egraph.nodes[n].eclass.clone())
                                .collect(),
                        ),
                    )
                })
                .collect(),
            eclasses: s
                .egraph
                .class_data
                .iter()
                .filter_map(|(c, eclass)| {
                    classes
                        .get(c)
                        .map(|nodes| (c.clone(), (eclass.typ.clone().unwrap(), nodes.clone())))
                })
                .collect(),
        };
        // Strip out all [...] enodes
        s_egraph.enodes.retain(|_, (label, _)| label != "[...]");
        loop {
            let mut to_remove = vec![];
            for (id, (_, children)) in &s_egraph.enodes {
                if children.iter().any(|c| {
                    s_egraph.eclasses.get(c).is_none_or(|(_, nodes)| {
                        !nodes.iter().any(|n| s_egraph.enodes.contains_key(n))
                    })
                }) {
                    to_remove.push(id.clone());
                }
            }
            for n in &to_remove {
                s_egraph.enodes.remove(n);
            }
            if to_remove.is_empty() {
                break;
            }
        }
        // Correct the eclass mapping
        for (_, enodes) in s_egraph.eclasses.values_mut() {
            enodes.retain(|n| s_egraph.enodes.contains_key(n));
        }
        s_egraph.eclasses.retain(|_, (_, c)| !c.is_empty());
        s_egraph
            .node_to_class
            .retain(|n, _| s_egraph.enodes.contains_key(n));
        s_egraph
    }
}

pub fn extract_expr<'a>(
    egraph: &'a SerializedEGraph,
    node: &'a NodeId,
    expr_cache: &mut FxHashMap<&'a NodeId, IntExpr>,
) -> Option<IntExpr> {
    if let Some(e) = expr_cache.get(node) {
        return Some(*e);
    }

    /// The node to pick in every class reachable from `root` to spell that
    /// class with the fewest nodes, and that node count.
    ///
    /// Sizes are relaxed bottom-up until none improves, so a cycle in the
    /// e-graph (`x` and `x + 0` share a class) cannot hide a term: a class
    /// has a size as soon as one of its nodes has all its children sized,
    /// whatever order the classes are visited in. A size never depends on
    /// the path that reached the class, so it is the same for every user.
    /// Among the nodes of a class that reach its size, the first one is
    /// picked.
    fn shortest_terms<'a>(
        egraph: &'a SerializedEGraph,
        root: &'a ClassId,
    ) -> FxHashMap<&'a ClassId, (usize, &'a NodeId)> {
        let mut reachable = vec![root];
        let mut seen = FxHashSet::default();
        seen.insert(root);
        let mut next = 0;
        while let Some(&class) = reachable.get(next) {
            next += 1;
            for node in &egraph.eclasses[class].1 {
                for child in &egraph.enodes[node].1 {
                    if seen.insert(child) {
                        reachable.push(child);
                    }
                }
            }
        }

        // The size of the term a node spells, once all its children have one.
        fn size_of<'a>(
            egraph: &'a SerializedEGraph,
            best: &FxHashMap<&'a ClassId, (usize, &'a NodeId)>,
            node: &'a NodeId,
        ) -> Option<usize> {
            let (op, children) = &egraph.enodes[node];
            if op == "[...]" {
                return None;
            }
            children.iter().try_fold(1usize, |size, child| {
                best.get(child).map(|(child_size, _)| size + child_size)
            })
        }

        let mut best: FxHashMap<&ClassId, (usize, &NodeId)> = FxHashMap::default();
        let mut improved = true;
        while improved {
            improved = false;
            for &class in &reachable {
                for node in &egraph.eclasses[class].1 {
                    let Some(size) = size_of(egraph, &best, node) else {
                        continue;
                    };
                    if best.get(class).is_none_or(|(old, _)| size < *old) {
                        best.insert(class, (size, node));
                        improved = true;
                    }
                }
            }
        }

        // The loop kept whichever node reached the final size first, which
        // depends on the order the sizes arrived in. Settle ties by position
        // in the class instead. Sizes do not change, so neither does any
        // other class's choice.
        for &class in &reachable {
            let Some(&(size, _)) = best.get(class) else {
                continue;
            };
            let first = egraph.eclasses[class]
                .1
                .iter()
                .find(|node| size_of(egraph, &best, node) == Some(size));
            if let Some(first) = first {
                best.insert(class, (size, first));
            }
        }
        best
    }

    /// The picked nodes of `class`'s term in pre-order. A picked node's
    /// children are strictly smaller than it, so this terminates.
    fn push_term<'a>(
        egraph: &'a SerializedEGraph,
        best: &FxHashMap<&'a ClassId, (usize, &'a NodeId)>,
        class: &'a ClassId,
        trajectory: &mut Vec<&'a NodeId>,
    ) {
        let node = best[class].1;
        trajectory.push(node);
        for child in &egraph.enodes[node].1 {
            push_term(egraph, best, child, trajectory);
        }
    }

    let root = &egraph.node_to_class[node];
    let best = shortest_terms(egraph, root);
    best.get(root)?;
    let mut traj = Vec::new();
    push_term(egraph, &best, root, &mut traj);
    fn build_expression(
        egraph: &SerializedEGraph,
        trajectory: &[&NodeId],
        current: &mut usize,
    ) -> IntExpr {
        let nid = trajectory[*current];
        let op = egraph.enodes[nid].0.as_str();
        match op {
            // unary math
            "MNeg" | "MRecip" => {
                *current += 1;
                let c0 = build_expression(egraph, trajectory, current);
                match op {
                    "MNeg" => c0 * -1,
                    "MRecip" => 1 / c0,
                    _ => unreachable!(),
                }
            }
            // binary math
            "MAdd" | "MSub" | "MMul" | "MDiv" | "MMod" | "MMin" | "MMax" | "MAnd" | "MOr"
            | "MGte" | "MLt" | "MFloorTo" | "MCeilDiv" => {
                *current += 1;
                let lhs = build_expression(egraph, trajectory, current);
                *current += 1;
                let rhs = build_expression(egraph, trajectory, current);
                match op {
                    "MAdd" => lhs + rhs,
                    "MSub" => lhs - rhs,
                    "MMul" => lhs * rhs,
                    "MDiv" => lhs / rhs,
                    "MMod" => lhs % rhs,
                    "MMin" => lhs.min(rhs),
                    "MMax" => lhs.max(rhs),
                    "MAnd" => lhs & rhs,
                    "MOr" => lhs | rhs,
                    "MGte" => lhs.gte(rhs),
                    "MLt" => lhs.lt(rhs),
                    "MCeilDiv" => lhs.ceil_div(rhs),
                    "MFloorTo" => lhs / rhs * rhs, // TODO: real floorto in IntExpr
                    _ => unreachable!(),
                }
            }
            // wrappers around a literal/var child
            "MNum" | "MVar" => {
                *current += 1;
                build_expression(egraph, trajectory, current)
            }
            "MIter" => IntExpr::from('z'),
            op if op.starts_with("Boxed(\"") => {
                // Anchored strip, full name — the old chars().next()
                // TRUNCATED multi-char names ("s77" -> 's', a silent
                // collision; the PR #396 headline bug, killed here too).
                let name = op
                    .strip_prefix("Boxed(\"")
                    .and_then(|rest| rest.strip_suffix("\")"))
                    .unwrap_or_else(|| panic!("malformed boxed M-var {op:?}"));
                IntExpr::from(crate::shape::Symbol::new(name))
            }
            op if op.starts_with("\"#") => {
                // The coordinate atom's M-var spelling (see expr_to_term).
                let axis: u8 = op
                    .trim_matches('"')
                    .trim_start_matches('#')
                    .parse()
                    .unwrap_or_else(|_| panic!("malformed coord M-var '{op}'"));
                IntExpr::new(vec![crate::shape::Term::Coord(axis)])
            }
            // A bare `MVar`'s string child: egglog serializes the symbol as a
            // quoted literal node (`"s21"`), which the `MVar` arm lands on
            // directly. Parse it into the same `Symbol` the boxed form yields.
            op if op.starts_with('"') && op.ends_with('"') => {
                let name = crate::shape::Symbol::decode_serialized(op)
                    .unwrap_or_else(|| panic!("malformed M-var {op:?}"));
                IntExpr::from(crate::shape::Symbol::new(name))
            }
            op => op
                .parse::<i64>()
                .map(IntExpr::from)
                .or_else(|_| op.replace('"', "").parse::<char>().map(IntExpr::from))
                .unwrap_or_else(|_| panic!("unsupported expression op '{op}'")),
        }
    }
    let e = build_expression(egraph, &traj, &mut 0);
    expr_cache.insert(node, e);
    Some(e)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shape::expr;

    /// A node as `(id, op, child classes)`.
    type Node<'a> = (&'a str, &'a str, &'a [&'a str]);
    /// A class as `(id, nodes)`.
    type Class<'a> = (&'a str, &'a [Node<'a>]);

    fn serialized(classes: &[Class]) -> SerializedEGraph {
        let mut egraph = SerializedEGraph {
            enodes: FxHashMap::default(),
            eclasses: FxHashMap::default(),
            node_to_class: FxHashMap::default(),
            roots: vec![classes[0].0.into()],
        };
        for (class, nodes) in classes {
            let class = ClassId::from(*class);
            let mut members = vec![];
            for (node, op, children) in *nodes {
                let node = NodeId::from(*node);
                let children = children.iter().map(|child| ClassId::from(*child)).collect();
                egraph
                    .enodes
                    .insert(node.clone(), (op.to_string(), children));
                egraph.node_to_class.insert(node.clone(), class.clone());
                members.push(node);
            }
            egraph
                .eclasses
                .insert(class, ("IntExpr".to_string(), members));
        }
        egraph
    }

    #[test]
    fn a_class_first_reached_inside_a_cycle_keeps_its_term() {
        // d = e + 1, far = d + 1, and e is both `c` and `far - 2`, so the
        // classes form the cycle d -> e -> far -> d. Reaching `far` through
        // `e` while `d` is still being spelled finds no term for it there;
        // that must not decide what `far` is for the root, which uses `far`
        // directly: its term is (c + 1) + 1.
        let egraph = serialized(&[
            ("root", &[("root-mul", "MMul", &["d", "far"])]),
            ("d", &[("d-add", "MAdd", &["e", "one"])]),
            (
                "e",
                &[
                    ("e-sub", "MSub", &["far", "two"]),
                    ("e-var", "MVar", &["name"]),
                ],
            ),
            ("far", &[("far-add", "MAdd", &["d", "one"])]),
            ("one", &[("one-num", "MNum", &["i64-1"])]),
            ("two", &[("two-num", "MNum", &["i64-2"])]),
            ("i64-1", &[("lit-1", "1", &[])]),
            ("i64-2", &[("lit-2", "2", &[])]),
            ("name", &[("lit-c", "\"c\"", &[])]),
        ]);
        let root = NodeId::from("root-mul");
        let d = expr('c') + 1;
        assert_eq!(
            extract_expr(&egraph, &root, &mut FxHashMap::default()),
            Some(d * (d + 1))
        );
    }
}

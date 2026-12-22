use crate::prelude::*;
use std::fmt::Debug;

use petgraph::graph::NodeIndex;
use tinyvec::ArrayVec;

/// A tensor on the graph.
///
/// Graphs can be built by performing operations on these tensors.
/// ```rust
/// use luminal::prelude::*;
/// let mut cx = Graph::new();
/// let a = cx.tensor(vec![3], DType::F32);
/// let b = cx.tensor(vec![3], DType::F32);
/// let c = a + b;
/// // The graph `cx` now has `a` and `b` loading nodes, and an add node resulting in `c`
/// ```
#[derive(Clone, Copy)]
pub struct GraphTensor {
    pub id: NodeIndex,
    pub graph_ref: *mut Graph,
    /// The tensor's ordered logical dims — the ONLY shape state a handle
    /// carries (the ShapeTracker died with the HLIR pipeline at M3 Step 4;
    /// strides/contiguity/sizing are the compiler's business — views are
    /// explicit logical structure, layout is binding vocabulary). R-D
    /// ruling 2026-08-26: this is a CACHE of the recorder's dims for the
    /// current value, refreshed from `LogicalGraph::value_dims` by
    /// `with_logical` after every record call — never hand-maintained.
    pub(crate) dims: ArrayVec<[IntExpr; 10]>,
    pub dtype: DType,
}

impl From<&GraphTensor> for GraphTensor {
    fn from(value: &GraphTensor) -> Self {
        *value
    }
}

impl GraphTensor {
    /// Create a GraphTensor from a NodeIndex and its logical dims.
    pub fn from_id(
        id: NodeIndex,
        shape: impl ToShape,
        graph_ref: *mut Graph,
        dtype: DType,
    ) -> Self {
        Self {
            id,
            graph_ref,
            dims: shape.to_shape().into_iter().collect(),
            dtype,
        }
    }

    /// Adopt the recorded logical value: the handle's id BECOMES the
    /// value (`GraphTensor.id` is the canonical SSA identity, PR #423)
    /// AND the dims derive from the recorder (R-D ruling 2026-08-26,
    /// reasserted 2026-09-01: the recorder's dims are THE dims; no
    /// frontend method keeps parallel dims arithmetic).
    pub(crate) fn with_logical(mut self, value: crate::graph::ValueId) -> Self {
        self.id = value;
        self.dims = self
            .graph()
            .logical
            .value_dims(value)
            .iter()
            .cloned()
            .collect();
        self
    }

    /// Get a mutable reference to the graph this tensor belongs to
    #[allow(clippy::mut_from_ref)]
    pub fn graph(&self) -> &mut Graph {
        unsafe { self.graph_ref.as_mut().unwrap() }
    }

    /// Name this value in the logical graph (a `LogicalTensorNamed`
    /// annotation) so a runtime can bind it by name. Nothing else: what
    /// is an output, and where its bytes live, is stated by the runtime's
    /// binding, never by the model.
    pub fn named(&self, name: &str) -> GraphTensor {
        let source = *self;
        let dims = source.dims();
        self.graph().logical.name(&(source.id, dims), name);
        source
    }

    pub fn dims(&self) -> Vec<IntExpr> {
        self.dims.to_vec()
    }

    /// Dim agreement for elementwise ops: structural equality is the
    /// fast path; a structural mismatch falls back to PROPER equality
    /// saturation per dim (`IntExpr::egglog_equal` — ruling
    /// 2026-08-13: `a + b` and `b + a` are the same extent, and the
    /// authoring surface must know it, not panic on spelling).
    /// Require the two tensors' dims to be equal on every call; `false`
    /// when the ranks differ or a pair of dims cannot be
    /// ([`crate::logical::LogicalGraph::require_extents_equal`]).
    pub(crate) fn require_dims_equal(&self, rhs: &GraphTensor) -> bool {
        let (a, b) = (self.dims(), rhs.dims());
        a.len() == b.len()
            && a.iter()
                .zip(&b)
                .all(|(x, y)| self.require_extents_equal(*x, *y))
    }

    /// Whether two extents are equal on every call, under the facts the
    /// graph states ([`crate::logical::LogicalGraph::extents_agree`]).
    pub(crate) fn extents_agree(&self, left: IntExpr, right: IntExpr) -> bool {
        self.graph().logical.extents_agree(left, right)
    }

    /// Require two extents to be equal on every call
    /// ([`crate::logical::LogicalGraph::require_extents_equal`]).
    pub(crate) fn require_extents_equal(&self, left: IntExpr, right: IntExpr) -> bool {
        self.graph().logical.require_extents_equal(left, right)
    }

    /// The tensor's rank — the public shape surface is dims()/rank()
    /// (A2 quarantine; ruling 2026-07-30).
    pub fn rank(&self) -> usize {
        self.dims.len()
    }

    pub fn dims1(&self) -> IntExpr {
        assert_eq!(
            self.rank(),
            1,
            "Shape has {} dimensions, tried to get 1",
            self.rank()
        );
        self.dims[0]
    }
    pub fn dims2(&self) -> (IntExpr, IntExpr) {
        assert_eq!(
            self.rank(),
            2,
            "Shape has {} dimensions, tried to get 2",
            self.rank()
        );
        (self.dims[0], self.dims[1])
    }
    pub fn dims3(&self) -> (IntExpr, IntExpr, IntExpr) {
        assert_eq!(
            self.rank(),
            3,
            "Shape has {} dimensions, tried to get 3",
            self.rank()
        );
        (self.dims[0], self.dims[1], self.dims[2])
    }
    pub fn dims4(&self) -> (IntExpr, IntExpr, IntExpr, IntExpr) {
        assert_eq!(
            self.rank(),
            4,
            "Shape has {} dimensions, tried to get 4",
            self.rank()
        );
        (self.dims[0], self.dims[1], self.dims[2], self.dims[3])
    }
    pub fn dims5(&self) -> (IntExpr, IntExpr, IntExpr, IntExpr, IntExpr) {
        assert_eq!(
            self.rank(),
            5,
            "Shape has {} dimensions, tried to get 5",
            self.rank()
        );
        (
            self.dims[0],
            self.dims[1],
            self.dims[2],
            self.dims[3],
            self.dims[4],
        )
    }
}

impl Debug for GraphTensor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let shape: Vec<IntExpr> = self
            .dims
            .iter()
            .map(|d| d.resolve_vars(&self.graph().dyn_map))
            .collect();
        writeln!(f, "Tensor with Shape: {shape:?}")
    }
}

#[cfg(test)]
mod tests {
    use crate::prelude::*;

    /// A graph whose dimensions `a` and `b` are distinct symbols that the
    /// graph states are equal on every call, and the extents `a + 1` and
    /// `b + 1` that only that fact makes equal.
    fn graph_stating_a_equals_b(state_it: bool) -> (Graph, IntExpr, IntExpr) {
        let mut cx = Graph::new();
        let (a, b) = (IntExpr::from('a'), IntExpr::from('b'));
        if state_it {
            cx.logical.assume(a.gte(b) * b.gte(a));
        }
        (cx, a + 1, b + 1)
    }

    /// One fact gives every shape check the same answer: an elementwise op,
    /// a matmul contraction, a concat, an expand and a split all accept
    /// extents the graph states are equal.
    #[test]
    fn every_shape_check_accepts_extents_a_fact_makes_equal() {
        let (mut cx, a1, b1) = graph_stating_a_equals_b(true);
        let x = cx.tensor(vec![a1], DType::F32);
        let y = cx.tensor(vec![b1], DType::F32);
        assert_eq!((x + y).dims(), vec![a1]);

        let lhs = cx.tensor(vec![IntExpr::from(2), a1], DType::F32);
        let rhs = cx.tensor(vec![b1, IntExpr::from(3)], DType::F32);
        assert_eq!(lhs.matmul(rhs).dims(), vec![IntExpr::from(2), 3.into()]);

        let top = cx.tensor(vec![IntExpr::from(2), a1], DType::F32);
        let bottom = cx.tensor(vec![IntExpr::from(3), b1], DType::F32);
        let joined = top.concat_along(bottom, 0);
        assert_eq!(joined.dims()[1], a1);

        let source = cx.tensor(vec![a1], DType::F32);
        assert_eq!(
            source.expand(vec![b1]).id,
            source.id,
            "an equal axis is no broadcast"
        );

        // `c` is stated to be `4b`, so it splits into rows of 4.
        let c = IntExpr::from('c');
        cx.logical
            .assume(c.gte(IntExpr::from('b') * 4) * (IntExpr::from('b') * 4).gte(c));
        let split = cx.tensor(vec![c], DType::F32).split_dims(0, 4);
        assert_eq!(split.rank(), 2);
    }

    /// Whether recording stated that `left` and `right` must be equal: the
    /// condition the compile e-graph proves at saturation, under the
    /// binding's bounds, or refuses the program for.
    fn states_extents_equal(cx: &Graph, left: IntExpr, right: IntExpr) -> bool {
        cx.logical
            .contracts()
            .contains(&crate::logical_ir::Contract::ExtentsEqual { left, right })
    }

    /// An extent pair that no fact makes equal is not refused while
    /// recording: the shape check states it, and saturation decides it.
    #[test]
    fn shape_checks_state_extents_no_fact_makes_equal() {
        let (mut cx, a1, b1) = graph_stating_a_equals_b(false);
        let x = cx.tensor(vec![a1], DType::F32);
        let y = cx.tensor(vec![b1], DType::F32);
        let _ = x + y;
        assert!(states_extents_equal(&cx, a1, b1), "elementwise");

        let (mut cx, a1, b1) = graph_stating_a_equals_b(false);
        let lhs = cx.tensor(vec![IntExpr::from(2), a1], DType::F32);
        let rhs = cx.tensor(vec![b1, IntExpr::from(3)], DType::F32);
        let _ = lhs.matmul(rhs);
        assert!(states_extents_equal(&cx, a1, b1), "matmul");

        let (mut cx, a1, b1) = graph_stating_a_equals_b(false);
        let top = cx.tensor(vec![IntExpr::from(2), a1], DType::F32);
        let bottom = cx.tensor(vec![IntExpr::from(3), b1], DType::F32);
        let _ = top.concat_along(bottom, 0);
        assert!(states_extents_equal(&cx, a1, b1), "concat");

        let (mut cx, a1, b1) = graph_stating_a_equals_b(false);
        let _ = cx.tensor(vec![a1], DType::F32).expand(vec![b1]);
        assert!(states_extents_equal(&cx, a1, b1), "expand");

        let mut cx = Graph::new();
        let c = IntExpr::from('c');
        let _ = cx.tensor(vec![c], DType::F32).split_dims(0, 4);
        assert!(
            cx.logical.contracts().iter().any(|contract| matches!(
                contract,
                crate::logical_ir::Contract::ExtentsEqual { right, .. } if *right == c
            )),
            "split"
        );
    }

    /// Extents a fact makes equal state no condition.
    #[test]
    fn extents_a_fact_makes_equal_state_no_condition() {
        let (mut cx, a1, b1) = graph_stating_a_equals_b(true);
        let x = cx.tensor(vec![a1], DType::F32);
        let y = cx.tensor(vec![b1], DType::F32);
        let _ = x + y;
        assert!(cx.logical.contracts().is_empty());
    }

    /// Two different literal extents are refused while recording.
    #[test]
    #[should_panic(expected = "matmul contract dim mismatch")]
    fn matmul_refuses_two_different_literal_extents() {
        let mut cx = Graph::new();
        let lhs = cx.tensor(vec![2, 3], DType::F32);
        let rhs = cx.tensor(vec![4, 5], DType::F32);
        let _ = lhs.matmul(rhs);
    }
}

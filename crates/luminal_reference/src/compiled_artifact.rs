//! Versioned, reference-only representation of an elected buffer plan.
//! Loading this representation never runs egglog, extraction, or profiling.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use luminal::buffer_tensor_ir::{BufferAlloc, BufferFree, BufferTensorIrOp};
use luminal::bufferize::{
    Buffer, BufferEdge, BufferId, BufferIrGraph, BufferNode, EdgeKind, InputBinding, OutputBinding,
    Owner, SlotDescriptor,
};
use luminal::dtype::PlanDtype;
use luminal::index_expr::IotaExpr;
use luminal::layout_ir::{Access, FreedBy};
use luminal::layouts::{
    BitOffsetExpressionLayout, DecodedLayout, ElementOffsetExpressionLayout, Layout, LayoutFacts,
    LeftMajorContiguousElementLayout, RightMajorContiguousElementLayout, StridedElementLayout,
};
use luminal::prelude::{NodeIndex, egraph_serialize::ClassId};
use petgraph::graph::DiGraph;
use serde::{Deserialize, Serialize};

use crate::ops;

const SCHEMA_VERSION: u32 = 3;

#[derive(Serialize, Deserialize)]
struct Artifact {
    version: u32,
    bounds: BTreeMap<String, (usize, usize)>,
    input_buffers: Vec<i64>,
    output_buffers: Vec<i64>,
    plan: PlanWire,
}

/// One selected program. Slot identities are local to this artifact;
/// declaration order maps them onto a receiving process's graph bindings.
#[derive(Clone)]
pub struct CompiledProgram {
    pub bounds: luminal::shape::SymbolBounds,
    pub input_buffers: Vec<i64>,
    pub output_buffers: Vec<i64>,
    pub plan: BufferIrGraph<DecodedLayout>,
}

pub fn serialize(program: &CompiledProgram) -> Result<Vec<u8>> {
    serde_json::to_vec(&Artifact {
        version: SCHEMA_VERSION,
        bounds: program
            .bounds
            .iter()
            .map(|(s, r)| (s.to_string(), (r.min(), r.max())))
            .collect(),
        input_buffers: program.input_buffers.clone(),
        output_buffers: program.output_buffers.clone(),
        plan: PlanWire::from_plan(&program.plan)?,
    })
    .context("serializing reference plan")
}

pub fn deserialize(data: &[u8]) -> Result<CompiledProgram> {
    // Check the version before decoding fields that changed with the schema.
    #[derive(Deserialize)]
    struct Version {
        version: u32,
    }
    let version: Version =
        serde_json::from_slice(data).context("parsing reference plan version")?;
    ensure!(
        version.version == SCHEMA_VERSION,
        "unsupported reference plan schema {}",
        version.version
    );
    let artifact: Artifact =
        serde_json::from_slice(data).context("parsing reference plan artifact")?;
    let ranges = artifact
        .bounds
        .into_iter()
        .map(|(name, range)| Ok((luminal::shape::Symbol::try_new_dim(name)?, range)))
        .collect::<Result<Vec<_>>>()?;
    Ok(CompiledProgram {
        bounds: luminal::shape::SymbolBounds::from_ranges(ranges)?,
        input_buffers: artifact.input_buffers,
        output_buffers: artifact.output_buffers,
        plan: artifact.plan.into_plan()?,
    })
}

#[derive(Clone, Serialize, Deserialize)]
enum SpellingWire {
    Right(RightMajorContiguousElementLayout),
    Left(LeftMajorContiguousElementLayout),
    Strided(StridedElementLayout),
    ElementOffset(ElementOffsetExpressionLayout),
    BitOffset(BitOffsetExpressionLayout),
    ElementStrided(luminal::element_stride::ElementStridedLayout),
}

#[derive(Clone, Serialize, Deserialize)]
struct LayoutWire {
    class: ClassId,
    dtype: Option<PlanDtype>,
    spellings: Vec<SpellingWire>,
}

impl LayoutWire {
    fn from_layout(layout: &DecodedLayout) -> Result<Self> {
        let mut spellings = Vec::new();
        for fact in layout.spellings.iter() {
            let any = fact as &dyn std::any::Any;
            let spelling = if let Some(v) = any.downcast_ref::<RightMajorContiguousElementLayout>()
            {
                SpellingWire::Right(v.clone())
            } else if let Some(v) = any.downcast_ref::<LeftMajorContiguousElementLayout>() {
                SpellingWire::Left(v.clone())
            } else if let Some(v) = any.downcast_ref::<StridedElementLayout>() {
                SpellingWire::Strided(v.clone())
            } else if let Some(v) = any.downcast_ref::<ElementOffsetExpressionLayout>() {
                SpellingWire::ElementOffset(v.clone())
            } else if let Some(v) = any.downcast_ref::<BitOffsetExpressionLayout>() {
                SpellingWire::BitOffset(v.clone())
            } else if let Some(v) =
                any.downcast_ref::<luminal::element_stride::ElementStridedLayout>()
            {
                SpellingWire::ElementStrided(v.clone())
            } else {
                bail!("unknown reference layout spelling in {}", layout.class);
            };
            spellings.push(spelling);
        }
        ensure!(
            !spellings.is_empty(),
            "layout {} has no spellings",
            layout.class
        );
        Ok(Self {
            class: layout.class.clone(),
            dtype: layout.dtype,
            spellings,
        })
    }

    fn into_layout(self) -> Result<DecodedLayout> {
        let decoded: Vec<Arc<dyn LayoutFacts>> = self
            .spellings
            .into_iter()
            .map(|spelling| match spelling {
                SpellingWire::Right(v) => Arc::new(v) as Arc<dyn LayoutFacts>,
                SpellingWire::Left(v) => Arc::new(v) as Arc<dyn LayoutFacts>,
                SpellingWire::Strided(v) => Arc::new(v) as Arc<dyn LayoutFacts>,
                SpellingWire::ElementOffset(v) => Arc::new(v) as Arc<dyn LayoutFacts>,
                SpellingWire::BitOffset(v) => Arc::new(v) as Arc<dyn LayoutFacts>,
                SpellingWire::ElementStrided(v) => Arc::new(v) as Arc<dyn LayoutFacts>,
            })
            .collect();
        ensure!(
            !decoded.is_empty(),
            "layout {} has no spellings",
            self.class
        );
        Ok(DecodedLayout {
            class: self.class,
            dtype: self.dtype,
            spellings: luminal::egglog_utils::eclass::Spellings::<Layout>::from_decoded(decoded),
        })
    }
}

#[derive(Serialize, Deserialize)]
struct BufferWire {
    id: BufferId,
    access: Access,
    freed_by: FreedBy,
    owner: Owner,
    label: String,
    lit: Option<i64>,
    backs: ClassId,
    layout: LayoutWire,
}

#[derive(Serialize, Deserialize)]
struct SlotWire {
    value: ClassId,
    buffer: BufferId,
    layout: LayoutWire,
}

#[derive(Serialize, Deserialize)]
struct OutputWire {
    index: usize,
    value: ClassId,
    buffer: BufferId,
    layout: LayoutWire,
}

#[derive(Serialize, Deserialize)]
struct OpWire {
    kind: String,
    payload: serde_json::Value,
}

#[derive(Serialize, Deserialize)]
enum NodeWire {
    Input(Vec<(ClassId, BufferId)>),
    Compute {
        op: OpWire,
        reads: Vec<BufferId>,
        writes: Vec<BufferId>,
        ties: Vec<(usize, usize)>,
        operand_info: Vec<SlotWire>,
        result_info: Vec<SlotWire>,
    },
    Copy {
        src: BufferId,
        dst: BufferId,
    },
    CopyValue {
        src: BufferId,
        dst: BufferId,
        layout: LayoutWire,
    },
    Output(Vec<OutputWire>),
}

#[derive(Serialize, Deserialize)]
struct EdgeWire {
    from: usize,
    to: usize,
    buffer: BufferId,
    port: String,
    kind: EdgeKind,
}

#[derive(Serialize, Deserialize)]
struct PlanWire {
    nodes: Vec<NodeWire>,
    edges: Vec<EdgeWire>,
    buffers: Vec<BufferWire>,
    value_buffer: Vec<(ClassId, BufferId)>,
    outputs: Vec<usize>,
}

impl PlanWire {
    fn from_plan(plan: &BufferIrGraph<DecodedLayout>) -> Result<Self> {
        use petgraph::visit::EdgeRef;
        let ids: HashMap<_, _> = plan
            .dag
            .node_indices()
            .enumerate()
            .map(|(i, id)| (id, i))
            .collect();
        let slot = |s: &SlotDescriptor<DecodedLayout>| -> Result<SlotWire> {
            Ok(SlotWire {
                value: s.value.clone(),
                buffer: s.buffer.clone(),
                layout: LayoutWire::from_layout(&s.layout)?,
            })
        };
        let nodes = plan
            .dag
            .node_indices()
            .map(|id| -> Result<NodeWire> {
                Ok(match &plan.dag[id] {
                    BufferNode::BufferInput { slots } => NodeWire::Input(
                        slots
                            .iter()
                            .map(|s| (s.value.clone(), s.buffer.clone()))
                            .collect(),
                    ),
                    BufferNode::Compute {
                        op,
                        reads,
                        writes,
                        ties,
                        operand_info,
                        result_info,
                    } => NodeWire::Compute {
                        op: OpWire::from_op(op.as_ref())?,
                        reads: reads.clone(),
                        writes: writes.clone(),
                        ties: ties.clone(),
                        operand_info: operand_info.iter().map(&slot).collect::<Result<_>>()?,
                        result_info: result_info.iter().map(&slot).collect::<Result<_>>()?,
                    },
                    BufferNode::BufferCopy { src, dst, .. } => NodeWire::Copy {
                        src: src.clone(),
                        dst: dst.clone(),
                    },
                    BufferNode::BufferCopyValue { src, dst, layout } => NodeWire::CopyValue {
                        src: src.clone(),
                        dst: dst.clone(),
                        layout: LayoutWire::from_layout(layout)?,
                    },
                    BufferNode::BufferOutput { slots } => NodeWire::Output(
                        slots
                            .iter()
                            .map(|s| -> Result<_> {
                                Ok(OutputWire {
                                    index: s.index,
                                    value: s.value.clone(),
                                    buffer: s.buffer.clone(),
                                    layout: LayoutWire::from_layout(&s.layout)?,
                                })
                            })
                            .collect::<Result<_>>()?,
                    ),
                })
            })
            .collect::<Result<_>>()?;
        let edges = plan
            .dag
            .edge_references()
            .map(|e| EdgeWire {
                from: ids[&e.source()],
                to: ids[&e.target()],
                buffer: e.weight().buffer.clone(),
                port: e.weight().port.clone(),
                kind: e.weight().kind,
            })
            .collect();
        let buffers = plan
            .buffers
            .values()
            .map(|b| -> Result<_> {
                Ok(BufferWire {
                    id: b.id.clone(),
                    access: b.access,
                    freed_by: b.freed_by,
                    owner: b.owner,
                    label: b.label.clone(),
                    lit: b.lit,
                    backs: b.backs.clone(),
                    layout: LayoutWire::from_layout(&b.layout)?,
                })
            })
            .collect::<Result<_>>()?;
        let value_buffer = plan
            .value_buffer
            .iter()
            .map(|(v, b)| (v.clone(), b.clone()))
            .collect();
        let outputs = plan.outputs.iter().map(|id| ids[id]).collect();
        Ok(Self {
            nodes,
            edges,
            buffers,
            value_buffer,
            outputs,
        })
    }

    fn into_plan(self) -> Result<BufferIrGraph<DecodedLayout>> {
        let mut dag = DiGraph::new();
        for node in self.nodes {
            let slot = |s: SlotWire| -> Result<SlotDescriptor<DecodedLayout>> {
                Ok(SlotDescriptor {
                    value: s.value,
                    buffer: s.buffer,
                    layout: s.layout.into_layout()?,
                })
            };
            let node = match node {
                NodeWire::Input(slots) => BufferNode::BufferInput {
                    slots: slots
                        .into_iter()
                        .map(|(value, buffer)| InputBinding { value, buffer })
                        .collect(),
                },
                NodeWire::Compute {
                    op,
                    reads,
                    writes,
                    ties,
                    operand_info,
                    result_info,
                } => BufferNode::Compute {
                    op: op.into_op()?,
                    reads,
                    writes,
                    ties,
                    operand_info: operand_info.into_iter().map(&slot).collect::<Result<_>>()?,
                    result_info: result_info.into_iter().map(&slot).collect::<Result<_>>()?,
                },
                NodeWire::Copy { src, dst } => BufferNode::BufferCopy { src, dst },
                NodeWire::CopyValue { src, dst, layout } => BufferNode::BufferCopyValue {
                    src,
                    dst,
                    layout: layout.into_layout()?,
                },
                NodeWire::Output(slots) => BufferNode::BufferOutput {
                    slots: slots
                        .into_iter()
                        .map(|s| -> Result<_> {
                            Ok(OutputBinding {
                                index: s.index,
                                value: s.value,
                                buffer: s.buffer,
                                layout: s.layout.into_layout()?,
                            })
                        })
                        .collect::<Result<_>>()?,
                },
            };
            dag.add_node(node);
        }
        for edge in self.edges {
            ensure!(
                edge.from < dag.node_count() && edge.to < dag.node_count(),
                "artifact edge refers to a missing node"
            );
            dag.add_edge(
                NodeIndex::new(edge.from),
                NodeIndex::new(edge.to),
                BufferEdge {
                    buffer: edge.buffer,
                    port: edge.port,
                    kind: edge.kind,
                },
            );
        }
        let buffers = self
            .buffers
            .into_iter()
            .map(|b| -> Result<_> {
                let id = b.id;
                Ok((
                    id.clone(),
                    Buffer {
                        id,
                        access: b.access,
                        freed_by: b.freed_by,
                        owner: b.owner,
                        label: b.label,
                        lit: b.lit,
                        backs: b.backs,
                        layout: b.layout.into_layout()?,
                    },
                ))
            })
            .collect::<Result<HashMap<_, _>>>()?;
        let value_buffer = self.value_buffer.into_iter().collect();
        let outputs = self
            .outputs
            .into_iter()
            .map(|id| {
                ensure!(
                    id < dag.node_count(),
                    "artifact output refers to a missing node"
                );
                Ok(NodeIndex::new(id))
            })
            .collect::<Result<_>>()?;
        Ok(BufferIrGraph {
            dag,
            buffers,
            value_buffer,
            outputs,
        })
    }
}

impl OpWire {
    fn from_op(op: &dyn BufferTensorIrOp) -> Result<Self> {
        let any = op.as_any();
        macro_rules! unit { ($($ty:ty),* $(,)?) => { $(if any.is::<$ty>() {
            return Ok(Self { kind: stringify!($ty).into(), payload: serde_json::Value::Null });
        })* }; }
        unit!(
            BufferAlloc,
            BufferFree,
            luminal::buffer_tensor_ir::Poison,
            ops::AndDps,
            ops::OrDps,
            ops::NotDps,
            ops::AddFunctionalDps,
            ops::MulFunctionalDps,
            ops::WrappingAddFunctionalDps,
            ops::WrappingMulFunctionalDps,
            ops::DivFunctionalDps,
            ops::TruncDivFunctionalDps,
            ops::TruncRemFunctionalDps,
            ops::ModFunctionalDps,
            ops::CastDps,
            ops::TruncCastDps,
            ops::RoundingCastDps,
            ops::CeilFunctionalDps,
            ops::FloorFunctionalDps,
            ops::RoundFunctionalDps,
            ops::TruncFunctionalDps,
            ops::ExpFunctionalDps,
            ops::Exp2FunctionalDps,
            ops::Log2FunctionalDps,
            ops::RecipFunctionalDps,
            ops::SinFunctionalDps,
            ops::CosFunctionalDps,
            ops::SqrtFunctionalDps,
            ops::LessThanDps,
            ops::SelectFunctionalDps,
            ops::TanhFunctionalDps,
            ops::HypotFunctionalDps
        );
        let (kind, payload) = if let Some(v) = any.downcast_ref::<ops::BitsToBoolsDps>() {
            ("ops::BitsToBoolsDps", serde_json::json!(v.width))
        } else if let Some(v) = any.downcast_ref::<ops::BoolsToBitsDps>() {
            ("ops::BoolsToBitsDps", serde_json::json!(v.width))
        } else if let Some(v) = any.downcast_ref::<ops::AllGatherDps>() {
            ("ops::AllGatherDps", serde_json::json!((&v.spec, v.dtype)))
        } else if let Some(v) = any.downcast_ref::<ops::ConstantDps>() {
            ("ops::ConstantDps", serde_json::json!(v.value.to_bits()))
        } else if let Some(v) = any.downcast_ref::<ops::GatherDps>() {
            ("ops::GatherDps", serde_json::json!(v.rank))
        } else if let Some(v) = any.downcast_ref::<ops::ScatterFunctionalDps>() {
            ("ops::ScatterFunctionalDps", serde_json::json!(v.rank))
        } else if let Some(v) = any.downcast_ref::<ops::ReduceSumDps>() {
            ("ops::ReduceSumDps", serde_json::json!(v.axis))
        } else if let Some(v) = any.downcast_ref::<ops::WrappingReduceSumDps>() {
            ("ops::WrappingReduceSumDps", serde_json::json!(v.axis))
        } else if let Some(v) = any.downcast_ref::<ops::ReduceMaxDps>() {
            ("ops::ReduceMaxDps", serde_json::json!(v.axis))
        } else if let Some(v) = any.downcast_ref::<ops::LeftSequentialScanSumDps>() {
            ("ops::LeftSequentialScanSumDps", serde_json::json!(v.axis))
        } else if let Some(v) = any.downcast_ref::<ops::LeftSequentialScanProdDps>() {
            ("ops::LeftSequentialScanProdDps", serde_json::json!(v.axis))
        } else if let Some(v) = any.downcast_ref::<ops::LeftSequentialScanMaxDps>() {
            ("ops::LeftSequentialScanMaxDps", serde_json::json!(v.axis))
        } else if let Some(v) = any.downcast_ref::<ops::WrappingLeftSequentialScanSumDps>() {
            (
                "ops::WrappingLeftSequentialScanSumDps",
                serde_json::json!(v.axis),
            )
        } else if let Some(v) = any.downcast_ref::<ops::WrappingLeftSequentialScanProdDps>() {
            (
                "ops::WrappingLeftSequentialScanProdDps",
                serde_json::json!(v.axis),
            )
        } else if let Some(v) = any.downcast_ref::<ops::PolygammaFunctionalDps>() {
            ("ops::PolygammaFunctionalDps", serde_json::json!(v.order))
        } else if let Some(v) = any.downcast_ref::<ops::RoundDecimalsFunctionalDps>() {
            (
                "ops::RoundDecimalsFunctionalDps",
                serde_json::json!(v.decimals),
            )
        } else if let Some(v) = any.downcast_ref::<ops::IotaDps>() {
            ("ops::IotaDps", serde_json::to_value(&v.expr)?)
        } else if let Some(v) = any.downcast_ref::<ops::IndexMapApplyMaterializeDps>() {
            (
                if v.guard_empty {
                    "ops::PaddedViewDps"
                } else {
                    "ops::IndexMapApplyMaterializeDps"
                },
                serde_json::to_value(&v.entries)?,
            )
        } else {
            bail!("reference artifact cannot encode operation {}", op.label());
        };
        Ok(Self {
            kind: kind.into(),
            payload,
        })
    }

    fn into_op(self) -> Result<Box<dyn BufferTensorIrOp>> {
        macro_rules! unit { ($($ty:path),* $(,)?) => { $(if self.kind == stringify!($ty) {
            ensure!(self.payload.is_null(), "unit operation has a payload");
            return Ok(Box::new($ty));
        })* }; }
        unit!(
            BufferAlloc,
            BufferFree,
            luminal::buffer_tensor_ir::Poison,
            ops::AndDps,
            ops::OrDps,
            ops::NotDps,
            ops::AddFunctionalDps,
            ops::MulFunctionalDps,
            ops::WrappingAddFunctionalDps,
            ops::WrappingMulFunctionalDps,
            ops::DivFunctionalDps,
            ops::TruncDivFunctionalDps,
            ops::TruncRemFunctionalDps,
            ops::ModFunctionalDps,
            ops::CastDps,
            ops::TruncCastDps,
            ops::RoundingCastDps,
            ops::CeilFunctionalDps,
            ops::FloorFunctionalDps,
            ops::RoundFunctionalDps,
            ops::TruncFunctionalDps,
            ops::ExpFunctionalDps,
            ops::Exp2FunctionalDps,
            ops::Log2FunctionalDps,
            ops::RecipFunctionalDps,
            ops::SinFunctionalDps,
            ops::CosFunctionalDps,
            ops::SqrtFunctionalDps,
            ops::LessThanDps,
            ops::SelectFunctionalDps,
            ops::TanhFunctionalDps,
            ops::HypotFunctionalDps
        );
        let kind = self.kind.as_str();
        let payload = self.payload;
        Ok(match kind {
            "ops::BitsToBoolsDps" => Box::new(ops::BitsToBoolsDps {
                width: serde_json::from_value(payload)?,
            }),
            "ops::BoolsToBitsDps" => Box::new(ops::BoolsToBitsDps {
                width: serde_json::from_value(payload)?,
            }),
            "ops::AllGatherDps" => {
                let (spec, dtype) = serde_json::from_value(payload)?;
                Box::new(ops::AllGatherDps { spec, dtype })
            }
            "ops::ConstantDps" => Box::new(ops::ConstantDps {
                value: f64::from_bits(serde_json::from_value(payload)?),
            }),
            "ops::GatherDps" => Box::new(ops::GatherDps {
                rank: serde_json::from_value(payload)?,
            }),
            "ops::ScatterFunctionalDps" => Box::new(ops::ScatterFunctionalDps {
                rank: serde_json::from_value(payload)?,
            }),
            "ops::ReduceSumDps" => Box::new(ops::ReduceSumDps {
                axis: serde_json::from_value(payload)?,
            }),
            "ops::WrappingReduceSumDps" => Box::new(ops::WrappingReduceSumDps {
                axis: serde_json::from_value(payload)?,
            }),
            "ops::ReduceMaxDps" => Box::new(ops::ReduceMaxDps {
                axis: serde_json::from_value(payload)?,
            }),
            "ops::LeftSequentialScanSumDps" => Box::new(ops::LeftSequentialScanSumDps {
                axis: serde_json::from_value(payload)?,
            }),
            "ops::LeftSequentialScanProdDps" => Box::new(ops::LeftSequentialScanProdDps {
                axis: serde_json::from_value(payload)?,
            }),
            "ops::LeftSequentialScanMaxDps" => Box::new(ops::LeftSequentialScanMaxDps {
                axis: serde_json::from_value(payload)?,
            }),
            "ops::WrappingLeftSequentialScanSumDps" => {
                Box::new(ops::WrappingLeftSequentialScanSumDps {
                    axis: serde_json::from_value(payload)?,
                })
            }
            "ops::WrappingLeftSequentialScanProdDps" => {
                Box::new(ops::WrappingLeftSequentialScanProdDps {
                    axis: serde_json::from_value(payload)?,
                })
            }
            "ops::PolygammaFunctionalDps" => Box::new(ops::PolygammaFunctionalDps {
                order: serde_json::from_value(payload)?,
            }),
            "ops::RoundDecimalsFunctionalDps" => Box::new(ops::RoundDecimalsFunctionalDps {
                decimals: serde_json::from_value(payload)?,
            }),
            "ops::IotaDps" => Box::new(ops::IotaDps {
                expr: serde_json::from_value::<Option<IotaExpr>>(payload)?,
            }),
            "ops::IndexMapApplyMaterializeDps" | "ops::PaddedViewDps" => {
                Box::new(ops::IndexMapApplyMaterializeDps {
                    guard_empty: kind == "ops::PaddedViewDps",
                    entries: serde_json::from_value(payload)?,
                })
            }
            _ => bail!("unknown reference operation kind {kind}"),
        })
    }
}

#[cfg(test)]
mod tests {
    use luminal::graph::Graph;
    use luminal::prelude::DType;
    use luminal::shape::IntExpr;

    use crate::{ReferenceRuntime, TypedBuffer};

    #[test]
    fn selected_plan_round_trips_without_search() {
        let mut graph = Graph::new();
        let a = graph.tensor(vec![2, 2], DType::F32);
        let b = graph.tensor(vec![2, 2], DType::F32);
        let result = a + b;
        let mut leader = ReferenceRuntime::load(&graph).unwrap();
        let data = [
            (a.id, TypedBuffer::F32(vec![1.; 4])),
            (b.id, TypedBuffer::F32(vec![2.; 4])),
        ]
        .into_iter()
        .collect();
        leader
            .search(
                &Default::default(),
                &Default::default(),
                &data,
                &crate::harness_search_options(),
            )
            .unwrap();
        let output_buffer = crate::ReferenceBindings::leaves(&graph.logical).outputs()[0].buffer;
        let bytes = leader
            .serialize_compiled(&[a.id, b.id], &[output_buffer])
            .unwrap();

        let mut follower = ReferenceRuntime::default();
        let output_buffers = follower
            .deserialize_compiled(
                &bytes,
                &[a.id, b.id],
                &[result.id],
                crate::runtime::DEFAULT_MEMORY_BUDGET_BYTES,
            )
            .unwrap();
        assert_eq!(output_buffers.len(), 1);
        follower.set_data(a.id, vec![3.; 4]);
        follower.set_data(b.id, vec![4.; 4]);
        follower.execute().unwrap();
        assert_eq!(follower.get_f32(result.id).unwrap(), &vec![7.; 4]);
    }

    /// Every operation the runtime executes is one an artifact can hold:
    /// these four were executable and not encodable, so a saved program
    /// that used one could not be written.
    #[test]
    fn tanh_hypot_polygamma_and_round_decimals_round_trip_without_search() {
        let mut graph = Graph::new();
        let a = graph.tensor(vec![4], DType::F32);
        let b = graph.tensor(vec![4], DType::F32);
        let outputs = [a.tanh(), a.hypot(b), a.polygamma(1), a.round_decimals(2)];
        let mut leader = ReferenceRuntime::load(&graph).unwrap();
        let first = vec![0.5, 1.25, 2.0, 3.75];
        let second = vec![1.0, -2.0, 0.5, 4.0];
        let data = [
            (a.id, TypedBuffer::F32(first.clone())),
            (b.id, TypedBuffer::F32(second.clone())),
        ]
        .into_iter()
        .collect();
        leader
            .search(
                &Default::default(),
                &Default::default(),
                &data,
                &crate::harness_search_options(),
            )
            .unwrap();
        leader.set_data(a.id, first.clone());
        leader.set_data(b.id, second.clone());
        leader.execute().unwrap();
        let expected: Vec<Vec<f32>> = outputs
            .iter()
            .map(|output| leader.get_f32(output.id).unwrap().clone())
            .collect();
        let output_buffers: Vec<_> = crate::ReferenceBindings::leaves(&graph.logical)
            .outputs()
            .iter()
            .map(|output| output.buffer)
            .collect();
        let bytes = leader
            .serialize_compiled(&[a.id, b.id], &output_buffers)
            .unwrap();

        let mut follower = ReferenceRuntime::default();
        let ids: Vec<_> = outputs.iter().map(|output| output.id).collect();
        follower
            .deserialize_compiled(
                &bytes,
                &[a.id, b.id],
                &ids,
                crate::runtime::DEFAULT_MEMORY_BUDGET_BYTES,
            )
            .unwrap();
        follower.set_data(a.id, first);
        follower.set_data(b.id, second);
        follower.execute().unwrap();
        for (output, expected) in outputs.iter().zip(expected) {
            assert_eq!(follower.get_f32(output.id).unwrap(), &expected);
        }
    }

    #[test]
    fn bounded_scan_program_round_trips_without_search() {
        use luminal::shape::SymbolBounds;
        let mut graph = Graph::new();
        let x = graph.tensor(vec![IntExpr::from('n'), 2.into()], DType::F32);
        // Axis 1 must survive serialization; folding axis 0 changes the result.
        let out = x.cumsum(vec![1]).cumprod(vec![1]).cummax(vec![1]);
        let output = crate::ReferenceBindings::leaves(&graph.logical).outputs()[0].buffer;
        let bounds = SymbolBounds::from_ranges([('n'.into(), (1, 4))]).unwrap();
        let dims = [('n'.into(), 2)].into_iter().collect();
        let data = [(x.id, TypedBuffer::F32(vec![-1., 3., -2., 5.]))]
            .into_iter()
            .collect();
        let mut leader = ReferenceRuntime::load(&graph).unwrap();
        leader
            .search(&bounds, &dims, &data, &crate::harness_search_options())
            .unwrap();
        let bytes = leader.serialize_compiled(&[x.id], &[output]).unwrap();
        let mut follower = ReferenceRuntime::default();
        follower
            .deserialize_compiled(
                &bytes,
                &[x.id],
                &[out.id],
                crate::runtime::DEFAULT_MEMORY_BUDGET_BYTES,
            )
            .unwrap();
        assert_eq!(follower.bounds(), &bounds);
        for extent in [1, 4] {
            follower.set_dim('n', extent);
            follower.set_data(x.id, [-1., 3.].repeat(extent));
            follower.execute().unwrap();
            assert_eq!(
                follower.get_f32(out.id).unwrap(),
                &[-1., -1.].repeat(extent)
            );
        }
    }

    #[test]
    fn bounded_program_round_trip_without_search() {
        use luminal::shape::{DynMap, SymbolBounds};
        let mut graph = Graph::new();
        let x = graph.tensor(vec![IntExpr::from('s'), 2.into()], DType::F32);
        let y = graph.tensor(vec![IntExpr::from('s'), 2.into()], DType::F32);
        let out = x + y;
        let output = crate::ReferenceBindings::leaves(&graph.logical).outputs()[0].buffer;
        let mut leader = ReferenceRuntime::load(&graph).unwrap();
        let bounds = SymbolBounds::from_ranges([('s'.into(), (2, 8))]).unwrap();
        let dims: DynMap = [('s'.into(), 3)].into_iter().collect();
        let data = [
            (x.id, TypedBuffer::F32(vec![1.; 6])),
            (y.id, TypedBuffer::F32(vec![2.; 6])),
        ]
        .into_iter()
        .collect();
        leader
            .search(&bounds, &dims, &data, &crate::harness_search_options())
            .unwrap();
        let bytes = leader.serialize_compiled(&[x.id, y.id], &[output]).unwrap();
        let mut follower = ReferenceRuntime::default();
        follower
            .deserialize_compiled(
                &bytes,
                &[x.id, y.id],
                &[out.id],
                crate::runtime::DEFAULT_MEMORY_BUDGET_BYTES,
            )
            .unwrap();
        assert_eq!(follower.bounds(), &bounds);
        for size in [4, 7] {
            follower.set_dim('s', size);
            follower.set_data(x.id, vec![3.; size * 2]);
            follower.set_data(y.id, vec![4.; size * 2]);
            follower.execute().unwrap();
            assert_eq!(follower.get_f32(out.id).unwrap(), &vec![7.; size * 2]);
        }
        follower.set_dim('s', 9);
        assert!(
            follower
                .execute()
                .unwrap_err()
                .to_string()
                .contains("outside")
        );
        assert!(
            super::deserialize(br#"{"version":1,"plans":[]}"#)
                .err()
                .unwrap()
                .to_string()
                .contains("unsupported reference plan schema 1")
        );
    }
}

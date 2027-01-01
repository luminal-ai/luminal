//! Search profiling uses the serving graph path. Preparation/instantiation is
//! outside the timed trials. Trials measure device execution and synchronization.
//! The profiling caller owns candidate storage and restores staged inputs per trial,
//! before each trial's clock starts: restoring is the same host-to-device copy
//! for every candidate, so timing it would rank plans by transfer noise.
//! Only inputs a trial can overwrite are restored; the rest (weights, usually)
//! keep the bytes the candidate's first upload gave them.
use anyhow::Result;

use std::time::{Duration, Instant};

use luminal::bufferize::{BufferId, BufferIrGraph, BufferNode};
use luminal::layouts::DecodedLayout;
use luminal::prelude::{FxHashMap, FxHashSet};

use crate::arena::ArenaSlice;
use crate::device::{CudaExecutable, CudaMemory};
use crate::host_buffer::HostBuffer;
use crate::lowered::{LoweredProgram, Step};
use crate::search::early_stop_exceeded;

/// What a timed candidate produced.
#[derive(Debug, Clone, Copy)]
pub enum Measurement {
    /// The candidate's MEAN cost per timed execution. `completed_trials`
    /// is how many trials that mean is over — fewer than `trials` when
    /// the early stop fired (the partial mean is still >= the lower
    /// bound that lost, so it is still a loss when ranked).
    Timed {
        mean_nanos: u128,
        completed_trials: usize,
    },
    /// The timed run exceeded the caller's budget. The candidate is NOT
    /// ranked: a partial mean under a timeout is not a measurement of
    /// the plan, it is a measurement of the budget.
    TimedOut {
        elapsed_nanos: u128,
        completed_trials: usize,
    },
}

/// Why a candidate produced no measurement — classified, because the
/// search accounts the two differently (D10: *"runtimes can choose how
/// to handle failures at different points"*).
#[derive(Debug)]
pub enum ProfileFailure {
    /// COMPILE / STAGE / WARM UP failed. An ordinary unfit candidate,
    /// counted with the bufferize refusals: a plan whose kernels NVRTC
    /// will not compile, whose staged payload does not match the plan's
    /// geometry, or which the executor refuses (the escape guard, a
    /// missing binding) is a plan this backend cannot run — the search
    /// drops it and tries others. It never fails the ladder.
    Prepare(anyhow::Error),
    /// A TIMED TRIAL failed after the warmup had already succeeded. The
    /// same plan ran once and then did not: that is a genuine execution
    /// refusal (an OOM at a larger slab, a launch failure), and it is
    /// counted as one.
    Execute(anyhow::Error),
}

impl std::fmt::Display for ProfileFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ProfileFailure::Prepare(err) => write!(f, "prepare: {err:#}"),
            ProfileFailure::Execute(err) => write!(f, "execute: {err:#}"),
        }
    }
}

/// Compile and instantiate once, warm up once, then time the same execution
/// path used for serving: parameter binding, graph launch, synchronization.
/// The profiling harness restores tensor inputs before each timed trial.
/// Timeouts cover timed trials only. The caller releases candidate graphs and
/// arena afterwards, retaining the shared context and compiled module cache.
#[allow(clippy::too_many_arguments)]
pub fn profile_candidate_at(
    device: &mut CudaExecutable,
    plan: &BufferIrGraph<DecodedLayout>,
    staged: &FxHashMap<i64, &HostBuffer>,
    trials: usize,
    best_so_far: Option<u128>,
    candidate_timeout: Option<Duration>,
    shapes: &crate::symbolic::ShapeEnv,
    arena_budget: Option<usize>,
) -> Result<Measurement, ProfileFailure> {
    profile_candidate_external_at(
        device,
        plan,
        staged,
        &Default::default(),
        trials,
        best_so_far,
        candidate_timeout,
        shapes,
        arena_budget,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn profile_candidate_external_at(
    device: &mut CudaExecutable,
    plan: &BufferIrGraph<DecodedLayout>,
    staged: &FxHashMap<i64, &HostBuffer>,
    external_ptrs: &FxHashMap<i64, crate::device::ExternalPtr>,
    trials: usize,
    best_so_far: Option<u128>,
    candidate_timeout: Option<Duration>,
    shapes: &crate::symbolic::ShapeEnv,
    arena_budget: Option<usize>,
) -> Result<Measurement, ProfileFailure> {
    // 1. PREPARE: compile + stage + one untimed run (warmup + validity).
    luminal::collective::ensure_local_profile(plan).map_err(ProfileFailure::Prepare)?;
    let mut candidate =
        PreparedCandidate::new(device, plan, staged, external_ptrs, shapes, arena_budget)
            .map_err(ProfileFailure::Prepare)?;
    candidate.run().map_err(ProfileFailure::Prepare)?;

    let total = trials.max(1);
    let mut sum = 0u128;
    for trial in 0..total {
        // Mutable/donated inputs are restored by the profiling harness, not the executable.
        sum += candidate.run().map_err(ProfileFailure::Execute)?.as_nanos();
        let completed = trial + 1;
        if completed == total {
            break;
        }
        // TIMEOUT, checked between trials.
        if candidate_timeout.is_some_and(|budget| sum > budget.as_nanos()) {
            return Ok(Measurement::TimedOut {
                elapsed_nanos: sum,
                completed_trials: completed,
            });
        }
        // 3. EARLY STOP (#386), on the lower bound of the final mean.
        if best_so_far.is_some_and(|best| early_stop_exceeded(sum / total as u128, best, 1.0)) {
            return Ok(Measurement::Timed {
                mean_nanos: sum / completed as u128,
                completed_trials: completed,
            });
        }
    }
    // A single trial that ran longer than the whole budget is a timeout
    // too — the between-trials check cannot see it, and reporting it as
    // a measurement would rank a plan the caller asked not to wait for.
    if candidate_timeout.is_some_and(|budget| sum > budget.as_nanos()) {
        return Ok(Measurement::TimedOut {
            elapsed_nanos: sum,
            completed_trials: total,
        });
    }
    Ok(Measurement::Timed {
        mean_nanos: sum / total as u128,
        completed_trials: total,
    })
}

/// One fully compiled candidate with private profiling storage. Construction
/// performs every fallible compilation/capture step but launches no model
/// work. Coordinated collective search can therefore establish an all-rank
/// readiness barrier before the first authored collective is entered.
pub(crate) struct PreparedCandidate<'a> {
    device: &'a mut CudaExecutable,
    plan: &'a BufferIrGraph<DecodedLayout>,
    external_ptrs: &'a FxHashMap<i64, crate::device::ExternalPtr>,
    shapes: &'a crate::symbolic::ShapeEnv,
    inputs: FxHashMap<i64, std::borrow::Cow<'a, HostBuffer>>,
    /// The inputs a trial can overwrite, restored before every trial.
    restore: FxHashSet<BufferId>,
    arena: CudaMemory,
    staging: crate::device::CudaStaging,
}

impl<'a> PreparedCandidate<'a> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        device: &'a mut CudaExecutable,
        plan: &'a BufferIrGraph<DecodedLayout>,
        staged: &'a FxHashMap<i64, &'a HostBuffer>,
        external_ptrs: &'a FxHashMap<i64, crate::device::ExternalPtr>,
        shapes: &'a crate::symbolic::ShapeEnv,
        arena_budget: Option<usize>,
    ) -> anyhow::Result<Self> {
        let inputs = prepare_candidate(device, plan, staged, external_ptrs, shapes, arena_budget)?;
        let mut arena = CudaMemory::new(device.stream().clone(), device.slab_bytes())?;
        let mut staging = device.allocate_staging(device.stats().staging_bytes)?;
        initialize_inputs(device, plan, &mut arena, &inputs, &shapes.values, None)?;
        let restore = trial_restore_buffers(plan, device.program()?);
        device.prepare_external(arena.arena(), &mut staging, &shapes.values, external_ptrs)?;
        Ok(Self {
            device,
            plan,
            external_ptrs,
            shapes,
            inputs,
            restore,
            arena,
            staging,
        })
    }

    /// Restore the inputs an execution can overwrite, then execute once.
    /// Returns the execution's time, from launch through synchronization;
    /// the restore is not timed.
    pub(crate) fn run(&mut self) -> anyhow::Result<Duration> {
        initialize_inputs(
            self.device,
            self.plan,
            &mut self.arena,
            &self.inputs,
            &self.shapes.values,
            Some(&self.restore),
        )?;
        let start = Instant::now();
        self.device.execute_external(
            self.arena.arena(),
            &mut self.staging,
            &self.shapes.values,
            self.external_ptrs,
        )?;
        Ok(start.elapsed())
    }
}

/// Static-plan entry point retained for lower-level callers.
pub fn profile_candidate(
    device: &mut CudaExecutable,
    plan: &BufferIrGraph<DecodedLayout>,
    staged: &FxHashMap<i64, &HostBuffer>,

    trials: usize,
    best: Option<u128>,
    timeout: Option<Duration>,
) -> Result<Measurement, ProfileFailure> {
    profile_candidate_at(
        device,
        plan,
        staged,
        trials,
        best,
        timeout,
        &Default::default(),
        None,
    )
}

/// Prepare a candidate at its explicit profiling assignment. Supplied payloads
/// must cover that shape; the profiling harness explicitly initializes absent payloads.
fn prepare_candidate<'a>(
    device: &mut CudaExecutable,
    plan: &BufferIrGraph<DecodedLayout>,
    staged: &FxHashMap<i64, &'a HostBuffer>,
    external_ptrs: &FxHashMap<i64, crate::device::ExternalPtr>,

    shapes: &crate::symbolic::ShapeEnv,
    arena_budget: Option<usize>,
) -> anyhow::Result<FxHashMap<i64, std::borrow::Cow<'a, HostBuffer>>> {
    let mut owned = FxHashMap::default();
    for buffer in plan.buffers.values() {
        if let Some(lit) = buffer.lit
            && let Some(data) = staged.get(&lit)
        {
            let bytes = crate::symbolic::bytes(&buffer.layout, &shapes.values)?;
            anyhow::ensure!(
                data.bytes.len() >= bytes,
                "profiling input {lit} has {} bytes but its declared profiling shape requires {bytes}",
                data.bytes.len()
            );
            let data = std::borrow::Cow::Borrowed(*data);
            owned.insert(lit, data);
        }
    }
    // Caller-owned read-only boundaries use their live pointers. Every other
    // boundary receives a private stand-in in this profiling invocation.
    let bindings = external_ptrs.keys().copied().collect();
    device.install_with_bindings(
        (plan.clone(), shapes.bounds.clone()),
        bindings,
        arena_budget,
    )?;
    Ok(owned)
}

/// The boundary buffers an execution of `program` can overwrite: those whose
/// arena range overlaps a range the program writes. That is every buffer a
/// compute step writes or produces, every copy destination, the parameter
/// block and every library call's workspace. Overlap, not identity, decides:
/// the memory planner may place a written buffer over a read-only input once
/// the input's last reader has run, so an input the plan never writes can
/// still be overwritten. Caller-owned memory has no arena range and is never
/// restored.
fn trial_restore_buffers(
    plan: &BufferIrGraph<DecodedLayout>,
    program: &LoweredProgram,
) -> FxHashSet<BufferId> {
    let mut written_buffers: Vec<&BufferId> = vec![];
    let mut written: Vec<ArenaSlice> = vec![program.parameters];
    for node in plan.dag.node_weights() {
        match node {
            BufferNode::BufferCopy { dst, .. } | BufferNode::BufferCopyValue { dst, .. } => {
                written_buffers.push(dst)
            }
            BufferNode::Compute {
                op,
                writes,
                result_info,
                ..
            } => {
                // Allocation markers reserve storage; they write no bytes.
                let any = op.as_any();
                if any.is::<luminal::buffer_tensor_ir::BufferAlloc>()
                    || any.is::<luminal::buffer_tensor_ir::BufferFree>()
                {
                    continue;
                }
                written_buffers.extend(writes.iter().chain(result_info.iter().map(|r| &r.buffer)));
            }
            BufferNode::BufferInput { .. } | BufferNode::BufferOutput { .. } => {}
        }
    }
    for step in &program.steps {
        match step {
            Step::Copy(copy) => written_buffers.push(&copy.dst),
            Step::Host(host) => {
                written_buffers.push(&host.dest);
                written.push(host.workspace);
            }
            Step::Kernel(_) => {}
        }
    }
    written.extend(
        written_buffers
            .into_iter()
            .filter_map(|id| program.slice(id)),
    );
    plan.buffers
        .values()
        .filter(|buffer| buffer.lit.is_some())
        .filter(|buffer| {
            program
                .slice(&buffer.id)
                .is_some_and(|home| written.iter().any(|&w| overlaps(home, w)))
        })
        .map(|buffer| buffer.id.clone())
        .collect()
}

/// Whether two arena ranges share a byte. An empty range shares none.
fn overlaps(a: ArenaSlice, b: ArenaSlice) -> bool {
    a.bytes > 0
        && b.bytes > 0
        && a.offset < b.offset.saturating_add(b.reserved())
        && b.offset < a.offset.saturating_add(a.reserved())
}

/// Profiling owns data preparation. Missing payloads are explicit synthetic zeros
/// here; the executable never fabricates or uploads tensor data. With `only`,
/// initialize just those buffers and leave the rest as they are.
fn initialize_inputs(
    device: &CudaExecutable,
    plan: &BufferIrGraph<DecodedLayout>,
    arena: &mut CudaMemory,
    inputs: &FxHashMap<i64, std::borrow::Cow<'_, HostBuffer>>,
    dims: &luminal::shape::DynMap,
    only: Option<&FxHashSet<BufferId>>,
) -> anyhow::Result<()> {
    for buffer in plan.buffers.values().filter(|b| b.lit.is_some()) {
        if only.is_some_and(|only| !only.contains(&buffer.id)) {
            continue;
        }
        let Some(home) = device.program()?.slice(&buffer.id) else {
            continue;
        };
        let bytes = crate::symbolic::bytes(&buffer.layout, dims)?;
        if let Some(data) = inputs.get(&buffer.lit.unwrap()) {
            anyhow::ensure!(
                Some(data.dtype) == buffer.layout.dtype,
                "profiling input dtype mismatch"
            );
            anyhow::ensure!(data.bytes.len() == bytes, "profiling input size mismatch");
            arena.write(home.offset, &data.bytes)?;
        } else {
            arena.write(home.offset, &vec![0; bytes])?;
        }
    }
    Ok(())
}

/// Validate a finalist using a private profiling environment.
pub(crate) fn warmup_candidate(
    device: &mut CudaExecutable,
    plan: &BufferIrGraph<DecodedLayout>,
    inputs: &FxHashMap<i64, &HostBuffer>,
    external_ptrs: &FxHashMap<i64, crate::device::ExternalPtr>,
    shapes: &crate::symbolic::ShapeEnv,
    arena_budget: Option<usize>,
) -> anyhow::Result<()> {
    luminal::collective::ensure_local_profile(plan)?;
    let inputs = prepare_candidate(device, plan, inputs, external_ptrs, shapes, arena_budget)?;
    let mut arena = CudaMemory::new(device.stream().clone(), device.slab_bytes())?;
    initialize_inputs(device, plan, &mut arena, &inputs, &shapes.values, None)?;
    let mut staging = device.allocate_staging(device.stats().staging_bytes)?;
    device.execute_external(arena.arena(), &mut staging, &shapes.values, external_ptrs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bindings::CudaBindings;
    use crate::device::CudaDevice;
    use crate::runtime::CudaRuntime;
    use luminal::layout_ir::{Access, FreedBy};
    use luminal::prelude::*;

    /// Search `graph` under `bindings` with `data`, and return the runtime
    /// (for its tensor-to-buffer maps) and the plan it elected.
    fn searched(
        graph: &Graph,
        bindings: CudaBindings,
        data: &[(NodeIndex, Vec<f32>)],
    ) -> (CudaRuntime, BufferIrGraph<DecodedLayout>) {
        let mut runtime =
            CudaRuntime::load_with(graph, bindings, crate::ops::cuda_registry()).unwrap();
        let data = data
            .iter()
            .map(|(id, values)| (*id, HostBuffer::from(values.clone())))
            .collect();
        runtime
            .search(
                &Default::default(),
                &Default::default(),
                &data,
                &crate::harness_search_options(),
            )
            .unwrap();
        let plan = runtime.plan().unwrap().clone();
        (runtime, plan)
    }

    fn buffer_of(plan: &BufferIrGraph<DecodedLayout>, lit: i64) -> BufferId {
        plan.buffers
            .values()
            .find(|buffer| buffer.lit == Some(lit))
            .unwrap()
            .id
            .clone()
    }

    fn read_f32(memory: &CudaMemory, slice: ArenaSlice, len: usize) -> Vec<f32> {
        let mut bytes = vec![0u8; len * 4];
        memory.read(slice.offset, &mut bytes).unwrap();
        HostBuffer::new(luminal::dtype::PlanDtype::F32, bytes)
            .unwrap()
            .as_f32()
            .unwrap()
    }

    #[test]
    fn overlap_means_a_shared_reserved_byte() {
        let slice = |offset, bytes| ArenaSlice { offset, bytes };
        let reserved = slice(0, 1).reserved();
        assert!(overlaps(slice(0, 4), slice(0, 4)));
        assert!(overlaps(slice(0, 4), slice(reserved - 1, 4)));
        assert!(!overlaps(slice(0, 4), slice(reserved, 4)));
        assert!(!overlaps(slice(reserved, 4), slice(0, 4)));
        assert!(!overlaps(slice(0, 0), slice(0, 4)));
        assert!(!overlaps(slice(0, 4), slice(0, 0)));
    }

    #[test]
    fn read_only_inputs_are_not_restored_and_outputs_are() {
        let mut graph = Graph::new();
        let x = graph.tensor(vec![2, 4], DType::F32);
        let w = graph.tensor(vec![4, 3], DType::F32);
        let y = x.matmul(w);
        let mut bindings = CudaBindings::new();
        let x_lit = bindings.input(x.id);
        let w_lit = bindings.input(w.id);
        let y_lit = bindings.output(y.id);
        let (_runtime, plan) = searched(
            &graph,
            bindings,
            &[(x.id, vec![1.0; 8]), (w.id, vec![1.0; 12])],
        );

        let mut device = CudaDevice::new(0).unwrap().executable();
        prepare_candidate(
            &mut device,
            &plan,
            &Default::default(),
            &Default::default(),
            &Default::default(),
            None,
        )
        .unwrap();
        let restore = trial_restore_buffers(&plan, device.program().unwrap());
        assert!(!restore.contains(&buffer_of(&plan, x_lit)));
        assert!(!restore.contains(&buffer_of(&plan, w_lit)));
        assert!(
            restore.contains(&buffer_of(&plan, y_lit)),
            "the written output must be restored"
        );
    }

    #[test]
    fn a_read_only_input_under_a_written_buffer_is_restored() {
        let mut graph = Graph::new();
        let x = graph.tensor(vec![4], DType::F32);
        let y = x + 1.0;
        let mut bindings = CudaBindings::new();
        let x_lit = bindings.input(x.id);
        bindings.declare(x_lit, Access::ReadOnly, FreedBy::Program);
        let y_lit = bindings.output(y.id);
        let (_runtime, plan) = searched(&graph, bindings, &[(x.id, vec![1.0; 4])]);

        let mut device = CudaDevice::new(0).unwrap().executable();
        prepare_candidate(
            &mut device,
            &plan,
            &Default::default(),
            &Default::default(),
            &Default::default(),
            None,
        )
        .unwrap();
        let (x_id, y_id) = (buffer_of(&plan, x_lit), buffer_of(&plan, y_lit));
        // A copy of the program in which the memory planner placed the
        // output over the input, as it may once the input's reader has run.
        let mut program: LoweredProgram =
            serde_json::from_str(&serde_json::to_string(device.program().unwrap()).unwrap())
                .unwrap();
        let x_offset = program.slice(&x_id).unwrap().offset;
        assert!(!trial_restore_buffers(&plan, &program).contains(&x_id));
        program
            .buffers
            .get_mut(&y_id)
            .unwrap()
            .slice
            .as_mut()
            .unwrap()
            .offset = x_offset;
        assert!(
            trial_restore_buffers(&plan, &program).contains(&x_id),
            "an input overlapped by a written buffer must be restored"
        );
    }

    /// The end-to-end contract: an input the plan updates in place is
    /// restored before every trial, so every trial computes from the same
    /// values, while a read-only input uploaded once keeps its bytes.
    #[test]
    fn an_input_updated_in_place_is_restored_every_trial_and_read_only_ones_persist() {
        let mut graph = Graph::new();
        let state = graph.tensor(vec![4], DType::F32);
        let inc = graph.tensor(vec![4], DType::F32);
        let total = state.sum(vec![0]);
        let next = state + inc;
        let mut bindings = CudaBindings::new();
        let state_lit = bindings.input(state.id);
        bindings.declare(state_lit, Access::ReadWrite, FreedBy::Caller);
        let inc_lit = bindings.input(inc.id);
        let total_lit = bindings.output(total.id);
        bindings.output_on(next.id, state_lit);
        let state_values = vec![1.0f32, 2.0, 3.0, 4.0];
        let inc_values = vec![10.0f32; 4];
        let (_runtime, plan) = searched(
            &graph,
            bindings,
            &[
                (state.id, state_values.clone()),
                (inc.id, inc_values.clone()),
            ],
        );

        let state_data = HostBuffer::from(state_values);
        let inc_data = HostBuffer::from(inc_values);
        let staged: FxHashMap<i64, &HostBuffer> = [(state_lit, &state_data), (inc_lit, &inc_data)]
            .into_iter()
            .collect();
        let external = FxHashMap::default();
        let shapes = crate::symbolic::ShapeEnv::default();
        let mut device = CudaDevice::new(0).unwrap().executable();
        let mut candidate =
            PreparedCandidate::new(&mut device, &plan, &staged, &external, &shapes, None).unwrap();

        let (state_id, inc_id) = (buffer_of(&plan, state_lit), buffer_of(&plan, inc_lit));
        assert!(candidate.restore.contains(&state_id));
        assert!(!candidate.restore.contains(&inc_id));

        let program = candidate.device.program().unwrap();
        let state_slice = program.slice(&state_id).unwrap();
        let total_slice = program.slice(&buffer_of(&plan, total_lit)).unwrap();
        for _ in 0..3 {
            candidate.run().unwrap();
            assert_eq!(read_f32(&candidate.arena, total_slice, 1), vec![10.0]);
            assert_eq!(
                read_f32(&candidate.arena, state_slice, 4),
                vec![11.0, 12.0, 13.0, 14.0]
            );
        }
    }
}

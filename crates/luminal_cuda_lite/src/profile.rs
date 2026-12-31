//! Search profiling uses the serving graph path. Preparation/instantiation is
//! outside the timed trials. Trials measure device execution and synchronization.
//! The profiling caller owns candidate storage and restores staged inputs per trial,
//! before each trial's clock starts: restoring is the same host-to-device copy
//! for every candidate, so timing it would rank plans by transfer noise.
use anyhow::Result;

use std::time::{Duration, Instant};

use luminal::bufferize::BufferIrGraph;
use luminal::layouts::DecodedLayout;
use luminal::prelude::FxHashMap;

use crate::device::{CudaExecutable, CudaMemory};
use crate::host_buffer::HostBuffer;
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
        initialize_inputs(device, plan, &mut arena, &inputs, &shapes.values)?;
        device.prepare_external(arena.arena(), &mut staging, &shapes.values, external_ptrs)?;
        Ok(Self {
            device,
            plan,
            external_ptrs,
            shapes,
            inputs,
            arena,
            staging,
        })
    }

    /// Restore the staged inputs, then execute once. Returns the execution's
    /// time, from launch through synchronization; the restore is not timed.
    pub(crate) fn run(&mut self) -> anyhow::Result<Duration> {
        initialize_inputs(
            self.device,
            self.plan,
            &mut self.arena,
            &self.inputs,
            &self.shapes.values,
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

/// Profiling owns data preparation. Missing payloads are explicit synthetic zeros
/// here; the executable never fabricates or uploads tensor data.
fn initialize_inputs(
    device: &CudaExecutable,
    plan: &BufferIrGraph<DecodedLayout>,
    arena: &mut CudaMemory,
    inputs: &FxHashMap<i64, std::borrow::Cow<'_, HostBuffer>>,
    dims: &luminal::shape::DynMap,
) -> anyhow::Result<()> {
    for buffer in plan.buffers.values().filter(|b| b.lit.is_some()) {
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
    initialize_inputs(device, plan, &mut arena, &inputs, &shapes.values)?;
    let mut staging = device.allocate_staging(device.stats().staging_bytes)?;
    device.execute_external(arena.arena(), &mut staging, &shapes.values, external_ptrs)
}

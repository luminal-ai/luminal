//! Device-measured implementation search. Candidate selection requires a GPU.

use std::time::{Duration, Instant};

use anyhow::{Result, anyhow, ensure};
use rand::SeedableRng;
use rand::rngs::StdRng;

use crate::extractor::{self, Genome};
use luminal::bufferize::BufferIrGraph;
use luminal::prelude::egraph_serialize;
use luminal::prelude::{FxHashMap, FxHashSet};

// The pieces that decide nothing, in core since Phase 8. Re-exported
// under this module's own name: every public path this crate used to
// offer still resolves (`crate::search::early_stop_exceeded` is
// `profile.rs`'s, and the tests read `RefusalBreakdown` off the
// outcome).
pub use luminal::search_support::{
    CaptureAwareStderr, ProducerIndex, RefusalBreakdown, SearchProgress, SearchTimings,
    bufferize_cycle_tripwire, early_stop_exceeded, log_channel_enabled, mutate_genome,
    mutate_genome_reporting, mutate_genome_with_seed, sample_genome, sample_genome_correlated,
    sample_genome_reporting, sample_genome_with_seed,
};

#[derive(Debug, Clone)]
pub struct CompileOptions {
    pub generations: usize,
    pub generation_size: usize,
    /// Point mutations per offspring. Mutations hit ANY producer class —
    /// dead rows included, deliberately: a dead-row mutation is free now and
    /// pre-stages the choice a later route flip lands on.
    pub mutations: usize,
    pub trials: usize,
    pub seed: u64,
    /// Print live search progress to stderr (`Start` / `Faster` /
    /// `Slower x{n}`). ON by default, matching main's
    /// `CompileOptions::search_log`; overridden by `SEARCH_LOG=0`/`1`
    /// or `LUMINAL_LOG=1`. The same progress is reported as `tracing`
    /// events on `luminal::search` whatever this says
    /// ([`luminal::search_support::SearchProgress`]).
    pub search_log: bool,
    /// Keep the e-graph the search explored (serialized, after the
    /// serialized-graph post-passes) on [`SearchOutcome::egraph`], to
    /// render it after search. OFF by default: a saturated e-graph can
    /// be large, and is otherwise dropped when the search returns.
    pub keep_egraph: bool,
    /// PER-CANDIDATE BUDGET FOR THE TIMED RUN — and for nothing else
    /// (ruling, 2026-09-03: *"timeout should just cover run"*). The
    /// clock starts at the first TIMED trial, after the candidate has
    /// been compiled and warmed, and is checked BETWEEN trials; a
    /// candidate that exceeds it is not ranked and is counted under
    /// [`RefusalBreakdown::timed_out`]. `None` = no budget.
    ///
    /// It is deliberately NOT a compile budget: NVRTC time is paid once
    /// per distinct kernel source across the whole search (the device's
    /// persistent module cache), so charging it to whichever candidate
    /// happened to hit a cold cache would time out plans for a cost
    /// their successors do not pay.
    pub candidate_timeout: Option<Duration>,
    /// Ranked candidates retained for per-program fallback. Additional plans
    /// are extracted only when an earlier candidate fails final validation.
    pub keep_finalists: usize,
    /// Maximum bytes for the entire arena. Search caps this by available CUDA
    /// memory (or uses that capacity when None), prunes individually impossible
    /// materializations, and rejects candidate arenas over the limit before
    /// allocation. Final validation enforces the same per-program budget.
    pub device_budget_bytes: Option<usize>,
    /// Maximum peak bytes occupied by program-owned intermediates, operation
    /// workspaces, and the dynamic-parameter block. `None` derives each
    /// candidate's default from the usable device arena minus that candidate's
    /// exact peak boundary storage (inputs and escaping outputs). An explicit
    /// value overrides that default; the total arena budget remains mandatory.
    pub intermediate_budget_bytes: Option<usize>,
    /// Prune individual intermediate materializations above this size before
    /// extraction, preserving boundary storage and zero-copy view alternatives.
    pub max_intermediate_bytes: Option<usize>,
    /// Custom edits after serialization and before mandatory memory pruning.
    pub serialized_graph_passes: Vec<crate::egraph_postpass::SerializedGraphPostPass>,
}

impl Default for CompileOptions {
    fn default() -> Self {
        Self {
            generations: 8,
            generation_size: 8,
            mutations: 2,
            trials: 3,
            seed: 0,
            search_log: true,
            keep_egraph: false,
            candidate_timeout: None,
            keep_finalists: 4,
            device_budget_bytes: None,
            intermediate_budget_bytes: None,
            max_intermediate_bytes: None,
            serialized_graph_passes: Vec::new(),
        }
    }
}

impl CompileOptions {
    /// Enable or disable live search progress logging — main's
    /// `CompileOptions::search_log(enabled)` builder, re-expressed.
    pub fn search_log(mut self, enabled: bool) -> Self {
        self.search_log = enabled;
        self
    }

    fn search_log_enabled(&self) -> bool {
        log_channel_enabled(self.search_log, "SEARCH_LOG")
    }
}

#[derive(Debug, Clone)]
pub struct SearchOutcome {
    pub best_plan: BufferIrGraph<luminal::layouts::DecodedLayout>,
    pub best_genome: Genome,
    pub memory_pruning: crate::egraph_postpass::MemoryPruning,
    pub best_nanos: u128,
    /// Usable device arena resolved for this search after applying the caller's
    /// optional total cap.
    pub arena_budget_bytes: usize,
    /// Peak program-owned intermediate allowance used for candidate admission.
    /// When the caller did not override it, this is the arena budget minus the
    /// finalized plan's exact peak boundary storage.
    pub intermediate_budget_bytes: usize,
    /// Plans actually profiled (distinct fingerprints).
    pub plans_profiled: usize,
    /// Proposed genomes rejected because their extracted plan fingerprint was
    /// already admitted earlier in the search. Duplicate phenotypes never
    /// consume a generation slot.
    pub fingerprint_hits: usize,
    /// Wall-clock attribution across the pipeline stages — the
    /// programmatic answer to "what is the search time actually spent
    /// on" (no env vars; read it from the outcome).
    pub timings: SearchTimings,
    /// What rejected genomes were rejected FOR (diagnosis ruling
    /// 2026-08-07: understand the breakdown, no auto-repair).
    pub refusal_breakdown: RefusalBreakdown,
    /// Measured candidates, fastest first. `best_*` identifies the finalized
    /// candidate at `finalist_rank`, which can differ from the first measurement.
    pub ranked: Vec<(u128, Genome)>,
    /// Candidates refused during finalization of this program.
    pub finalist_rejections: usize,
    /// Rank of the finalized program in the measured candidate ordering.
    pub finalist_rank: usize,
    /// The e-graph the search explored, serialized and after the
    /// serialized-graph post-passes: `Some` only when
    /// [`CompileOptions::keep_egraph`] asked for it. The runtime's
    /// `search`, which owns the e-graph, moves it here;
    /// [`search_implementations`] borrows its caller's e-graph and leaves
    /// this `None`.
    pub egraph: Option<egraph_serialize::EGraph>,
}

/// Borrowed device and input data for one compilation.
pub enum Evaluator<'a> {
    /// ON-DEVICE MEASUREMENT ([`crate::profile::profile_candidate`]) on
    /// a persistent device — the module cache and the slab are the
    /// runtime's, so kernel compilation is paid once per distinct source
    /// across the search rather than once per candidate.
    ///
    /// The profiling harness borrows `staged` by BufferLit id and explicitly
    /// uploads it before timed execution. It is a map of
    /// references and not of payloads on purpose: a full-size model's
    /// weights are gigabytes on the host and the search must not hold a
    /// second copy of them.
    #[cfg(feature = "device")]
    Device {
        device: &'a mut crate::device::CudaExecutable,
        staged: &'a FxHashMap<i64, &'a crate::host_buffer::HostBuffer>,
        external_ptrs: &'a FxHashMap<i64, crate::device::ExternalPtr>,
    },
    /// Rank-zero evaluator for a collective program. The coordinator alone
    /// samples, extracts, bufferizes, and ranks genomes. Already-bufferized
    /// plans are sent to workers and every rank enters the fixed profiling
    /// sequence together.
    #[cfg(feature = "device")]
    CollectiveCoordinator {
        device: &'a mut crate::device::CudaExecutable,
        staged: &'a FxHashMap<i64, &'a crate::host_buffer::HostBuffer>,
        external_ptrs: &'a FxHashMap<i64, crate::device::ExternalPtr>,
        coordinator: &'a mut crate::collective_search::Coordinator,
    },
    /// The lifetime placeholder for builds WITHOUT the `device` feature,
    /// so [`search_implementations`]'s signature is the same in both.
    /// Searching with this placeholder always returns an error.
    #[cfg(not(feature = "device"))]
    #[doc(hidden)]
    NoDevice(std::marker::PhantomData<&'a ()>),
}

impl Evaluator<'_> {
    fn begin_collective(
        &mut self,
        _graph: &egraph_serialize::EGraph,
        _index: &ProducerIndex,
        options: &CompileOptions,
        arena_budget_bytes: usize,
    ) -> Result<()> {
        #[cfg(feature = "device")]
        if let Self::CollectiveCoordinator {
            device,
            coordinator,
            ..
        } = self
        {
            coordinator.begin(device.stream(), options.trials, arena_budget_bytes)?;
        }
        let _ = (options, arena_budget_bytes);
        Ok(())
    }

    fn arena_budget(&self, requested: Option<usize>) -> Result<usize> {
        #[cfg(feature = "device")]
        {
            let device = match self {
                Self::Device { device, .. } | Self::CollectiveCoordinator { device, .. } => device,
            };
            let available = device.available_arena_bytes()?;
            Ok(requested.map_or(available, |limit| limit.min(available)))
        }
        #[cfg(not(feature = "device"))]
        {
            let _ = requested;
            Err(anyhow!("device search requires a GPU"))
        }
    }

    fn measure(
        &mut self,
        plan: &BufferIrGraph<luminal::layouts::DecodedLayout>,
        _genome: &Genome,
        options: &CompileOptions,
        shapes: &crate::symbolic::ShapeEnv,
        best_nanos: Option<u128>,
    ) -> Priced {
        #[cfg(feature = "device")]
        {
            if let Self::CollectiveCoordinator {
                device,
                staged,
                external_ptrs,
                coordinator,
            } = self
            {
                let stream = device.stream().clone();
                if let Err(error) = coordinator.candidate(&stream, plan) {
                    return Priced::PrepareFailed(format!("send collective candidate: {error:#}"));
                }
                let prepared = crate::profile::PreparedCandidate::new(
                    device,
                    plan,
                    staged,
                    external_ptrs,
                    shapes,
                    options.device_budget_bytes,
                );
                let local_ready = prepared.is_ok();
                let ready = match coordinator.all_ready(&stream, local_ready) {
                    Ok(ready) => ready,
                    Err(error) => {
                        return Priced::PrepareFailed(format!(
                            "collective candidate readiness: {error:#}"
                        ));
                    }
                };
                if !ready {
                    return Priced::PrepareFailed(match prepared {
                        Ok(_) => "another rank could not prepare the candidate".into(),
                        Err(error) => format!("{error:#}"),
                    });
                }
                let mut prepared = prepared.expect("all ranks reported ready");
                let mut sum = 0u128;
                for run in crate::collective_search::fixed_profile_runs(options.trials) {
                    let trial = Instant::now();
                    let ran = prepared.run();
                    let elapsed = trial.elapsed().as_nanos();
                    let all_ran = match coordinator.all_ready(&stream, ran.is_ok()) {
                        Ok(ready) => ready,
                        Err(error) => {
                            return Priced::ExecuteFailed(format!(
                                "collective trial consensus: {error:#}"
                            ));
                        }
                    };
                    if !all_ran {
                        return Priced::ExecuteFailed(match ran {
                            Ok(_) => format!("another rank failed the candidate {run:?}"),
                            Err(error) => format!("{error:#}"),
                        });
                    }
                    if run == crate::collective_search::ProfileRun::Trial {
                        let local = u64::try_from(elapsed).unwrap_or(u64::MAX);
                        let distributed = match coordinator.max_nanos(&stream, local) {
                            Ok(nanos) => nanos,
                            Err(error) => {
                                return Priced::ExecuteFailed(format!(
                                    "collective trial timing consensus: {error:#}"
                                ));
                            }
                        };
                        sum += u128::from(distributed);
                    }
                }
                if options
                    .candidate_timeout
                    .is_some_and(|budget| sum > budget.as_nanos())
                {
                    drop(prepared);
                    device.uninstall();
                    return Priced::TimedOut(format!(
                        "collective candidate exceeded the timed-run budget after {} fixed trial(s), {:.3} ms elapsed",
                        options.trials.max(1),
                        sum as f64 / 1e6
                    ));
                }
                let cost = sum / options.trials.max(1) as u128;
                drop(prepared);
                device.uninstall();
                return Priced::Cost(cost);
            }
            let Self::Device {
                device,
                staged,
                external_ptrs,
            } = self
            else {
                unreachable!()
            };
            let measured = crate::profile::profile_candidate_external_at(
                device,
                plan,
                staged,
                external_ptrs,
                options.trials,
                best_nanos,
                options.candidate_timeout,
                shapes,
                options.device_budget_bytes,
            );
            device.uninstall();
            match measured {
                Ok(crate::profile::Measurement::Timed { mean_nanos, .. }) => {
                    Priced::Cost(mean_nanos)
                }
                Ok(crate::profile::Measurement::TimedOut {
                    elapsed_nanos,
                    completed_trials,
                }) => Priced::TimedOut(format!(
                    "candidate exceeded the timed-run budget after \
                     {completed_trials} trial(s), {:.3} ms elapsed",
                    elapsed_nanos as f64 / 1e6
                )),
                Err(crate::profile::ProfileFailure::Prepare(err)) => {
                    Priced::PrepareFailed(format!("{err:#}"))
                }
                Err(crate::profile::ProfileFailure::Execute(err)) => {
                    Priced::ExecuteFailed(format!("{err:#}"))
                }
            }
        }
        #[cfg(not(feature = "device"))]
        {
            let _ = (plan, _genome, options, shapes, best_nanos);
            Priced::PrepareFailed(
                "candidate search requires the `device` feature and a CUDA GPU".into(),
            )
        }
    }

    /// Lend this evaluator to the search driver (which runs
    /// one search per Cartesian combination and must hand the SAME
    /// device to each).
    pub fn reborrow(&mut self) -> Evaluator<'_> {
        match self {
            #[cfg(feature = "device")]
            Evaluator::Device {
                device,
                staged,
                external_ptrs,
            } => Evaluator::Device {
                device,
                staged,
                external_ptrs,
            },
            #[cfg(feature = "device")]
            Evaluator::CollectiveCoordinator {
                device,
                staged,
                external_ptrs,
                coordinator,
            } => Evaluator::CollectiveCoordinator {
                device,
                staged,
                external_ptrs,
                coordinator,
            },
            #[cfg(not(feature = "device"))]
            Evaluator::NoDevice(marker) => Evaluator::NoDevice(*marker),
        }
    }

    fn external_bindings(&self) -> std::collections::BTreeSet<i64> {
        #[cfg(feature = "device")]
        {
            match self {
                Self::Device { external_ptrs, .. }
                | Self::CollectiveCoordinator { external_ptrs, .. } => {
                    external_ptrs.keys().copied().collect()
                }
            }
        }
        #[cfg(not(feature = "device"))]
        {
            Default::default()
        }
    }

    /// Does this evaluator measure on a device?
    fn is_device(&self) -> bool {
        #[cfg(feature = "device")]
        {
            matches!(
                self,
                Evaluator::Device { .. } | Evaluator::CollectiveCoordinator { .. }
            )
        }
        #[cfg(not(feature = "device"))]
        {
            false
        }
    }
}

/// INSERT ONE MEASURED CANDIDATE INTO THE RANKING (Phase 5), keeping
/// `ranked` sorted fastest-first and no longer than `keep`.
///
/// TIES GO AFTER (main's `report_evolving` rule, `genetic.rs:469-479`):
/// the insertion point is the FIRST position whose metric the newcomer
/// strictly beats, so an equal-cost incumbent keeps the better rank.
/// That is what makes `ranked[0]` the same genome the incumbent logic
/// crowns — the incumbent is only replaced on a strict improvement too.
fn rank_insert(ranked: &mut Vec<(u128, Genome)>, nanos: u128, genome: &Genome, keep: usize) {
    let keep = keep.max(1);
    if ranked.len() >= keep && ranked.last().is_some_and(|(worst, _)| nanos >= *worst) {
        return; // cannot displace anyone
    }
    let position = ranked
        .iter()
        .position(|(metric, _)| nanos < *metric)
        .unwrap_or(ranked.len());
    ranked.insert(position, (nanos, genome.clone()));
    ranked.truncate(keep);
}

/// The fastest measured candidate and its extracted plan.
struct Best {
    nanos: u128,
    genome: Genome,
    plan: BufferIrGraph<luminal::layouts::DecodedLayout>,
    intermediate_budget_bytes: usize,
}

/// The closest arena-refused genome. It is never admitted or measured, but it
/// provides a mutation parent when no executable incumbent exists yet. This
/// gives the hard memory constraint a gradient without weakening it: children
/// still must pass both exact arena checks before profiling.
struct MemoryGuide {
    score: (usize, usize, usize),
    genome: Genome,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ProposalKind {
    CorrelatedRestart,
    IndependentRestart,
    Mutate,
}

/// Choose exploration versus local improvement. A memory-refused guide is not
/// a feasible incumbent: while it is all we have, repeated global restarts
/// remain part of every generation so a coherent implementation family across
/// a large repeated graph stays reachable.
fn proposal_kind(has_feasible: bool, has_memory_guide: bool, attempt: usize) -> ProposalKind {
    if !has_feasible && !has_memory_guide {
        return if attempt.is_multiple_of(2) {
            ProposalKind::CorrelatedRestart
        } else {
            ProposalKind::IndependentRestart
        };
    }
    if !has_feasible && attempt.is_multiple_of(8) {
        ProposalKind::CorrelatedRestart
    } else if !has_feasible && attempt % 8 == 1 {
        ProposalKind::IndependentRestart
    } else {
        ProposalKind::Mutate
    }
}

impl MemoryGuide {
    fn consider(
        current: &mut Option<Self>,
        genome: &Genome,
        arena_overage: usize,
        intermediate_overage: usize,
        slab_bytes: usize,
    ) {
        let score = (
            arena_overage.max(intermediate_overage),
            arena_overage.saturating_add(intermediate_overage),
            slab_bytes,
        );
        if current.as_ref().is_none_or(|guide| score < guide.score) {
            *current = Some(Self {
                score,
                genome: genome.clone(),
            });
        }
    }
}

pub(crate) fn resolve_intermediate_budget(
    arena_budget_bytes: usize,
    peak_boundary_bytes: usize,
    requested: Option<usize>,
) -> usize {
    requested
        .unwrap_or_else(|| arena_budget_bytes.saturating_sub(peak_boundary_bytes))
        .min(arena_budget_bytes)
}

/// What pricing one candidate produced. A cost is ranked; the other
/// three are accounted and the candidate is dropped.
///
/// Only the device evaluator can produce the last three, so a
/// device-free build constructs `Cost` alone.
#[cfg_attr(not(feature = "device"), allow(dead_code))]
enum Priced {
    Cost(u128),
    /// The timed run exceeded [`CompileOptions::candidate_timeout`].
    TimedOut(String),
    /// Compile / stage / warmup failed — an ordinary unfit candidate
    /// (D10), counted with the bufferize refusals.
    PrepareFailed(String),
    /// A timed trial failed after the warmup had succeeded.
    ExecuteFailed(String),
}

/// PLACEMENT FEASIBILITY of one genome's plan. An output bound External
/// sits on the caller's own buffer: a plan that elects that slot as a view
/// of ANOTHER caller buffer, or lets two External slots bound on different
/// buffers share one escape cell, cannot be installed on this boundary —
/// the caller allocated distinct storage. That is a refusal of THIS genome,
/// and the search tries others (a materializing candidate, where the
/// e-graph offers one). The runtime's retarget keeps the same rule as its
/// final tripwire.
fn external_placement_feasible(
    plan: &BufferIrGraph<luminal::layouts::DecodedLayout>,
    outputs: &[crate::bindings::Bound],
) -> Result<(), String> {
    let mut cell_owner: FxHashMap<luminal::bufferize::BufferId, i64> = FxHashMap::default();
    for node in plan.dag.node_weights() {
        let luminal::bufferize::BufferNode::BufferOutput { slots } = node else {
            continue;
        };
        for slot in slots {
            let Some(bound) = outputs.get(slot.index) else {
                continue;
            };
            if bound.placement != crate::bindings::Placement::External {
                continue;
            }
            let Some(cell) = plan.buffers.get(&slot.buffer) else {
                continue;
            };
            match cell.lit {
                Some(lit) if lit == bound.buffer => {}
                Some(other) => {
                    return Err(format!(
                        "output v{} is bound External on buffer {} but this plan elects it \
                         as a view of caller buffer {other}",
                        bound.value.index(),
                        bound.buffer
                    ));
                }
                None => {
                    if let Some(first) = cell_owner.insert(slot.buffer.clone(), bound.buffer)
                        && first != bound.buffer
                    {
                        return Err(format!(
                            "outputs bound External on buffers {first} and {} share one \
                             escape cell {:?}",
                            bound.buffer, slot.buffer
                        ));
                    }
                }
            }
        }
    }
    Ok(())
}

/// THE SELECTION LOOP for this backend: the caller supplies its OWN
/// matcher vocabulary and its OWN allow list — both are properties of
/// the runtime INSTANCE, chosen when it was loaded (see
/// [`crate::CudaRuntime::load_with_registry`]), not of this crate. The
/// vocabulary is BORROWED: one instance runs many extractions (every
/// genome), and `dyn OpMatcher` is
/// not clonable, so the list lives in the runtime and is lent here.
/// Deterministic for a fixed seed.
///
/// Candidates are always compiled, warmed and measured on the device.
// The evaluator is mutated (reborrowed per candidate) only by the
// device arm, which a device-free build compiles out.
#[cfg_attr(not(feature = "device"), allow(unused_mut))]
pub fn search_implementations(
    egraph: &mut egraph_serialize::EGraph,
    program: &SearchProgram,
    shapes: &crate::symbolic::ShapeEnv,
    options: &CompileOptions,
    allow_override: Option<Vec<&'static str>>,
    matchers: &[Box<dyn luminal::layout_ir::OpMatcher>],
    mut evaluator: Evaluator<'_>,
) -> Result<SearchOutcome> {
    ensure!(
        evaluator.is_device(),
        "candidate search requires the `device` feature and a CUDA GPU"
    );
    let mut timings = SearchTimings::default();
    let analysis_start = Instant::now();
    let decoders = luminal::egglog_snippet::decoder_registry_for(matchers)?;
    let arena_budget_bytes = evaluator.arena_budget(options.device_budget_bytes)?;
    let external_bindings = evaluator.external_bindings();
    let intermediate_budget_override = options
        .intermediate_budget_bytes
        .map(|requested| requested.min(arena_budget_bytes));
    let mut resolved_options = options.clone();
    resolved_options.device_budget_bytes = Some(arena_budget_bytes);
    resolved_options.intermediate_budget_bytes = intermediate_budget_override;
    resolved_options.max_intermediate_bytes =
        match (options.max_intermediate_bytes, intermediate_budget_override) {
            (Some(materialization), Some(intermediates)) => {
                Some(materialization.min(intermediates))
            }
            (materialization, intermediates) => materialization.or(intermediates),
        };
    let options = &resolved_options;
    let memory_pruning = crate::egraph_postpass::run(
        egraph,
        &crate::egraph_postpass::PostPassContext {
            decoders: &decoders,
            bounds: &shapes.bounds,
            arena_budget_bytes,
            external_buffers: &external_bindings,
            max_intermediate_bytes: options.max_intermediate_bytes,
            matchers,
        },
        &options.serialized_graph_passes,
    )?;
    if options.search_log_enabled() && memory_pruning.oversized_tensors > 0 {
        eprintln!(
            "Arena memory pass: removed {} oversized tensors and {} producer classes ({} nodes), budget {:.2} GiB",
            memory_pruning.oversized_tensors,
            memory_pruning.producer_classes,
            memory_pruning.removed_nodes,
            arena_budget_bytes as f64 / 1073741824.0
        );
    }
    if options.search_log_enabled() {
        if let Some(intermediate_budget_bytes) = intermediate_budget_override {
            eprintln!(
                "Arena budgets: total {:.2} GiB, intermediates {:.2} GiB (override)",
                arena_budget_bytes as f64 / 1073741824.0,
                intermediate_budget_bytes as f64 / 1073741824.0,
            );
        } else {
            eprintln!(
                "Arena budget: total {:.2} GiB; each candidate's intermediate cap subtracts its exact peak boundary storage",
                arena_budget_bytes as f64 / 1073741824.0,
            );
        }
    }

    // The allow list narrows the caller's matcher set; None = the whole set.
    let allow = allow_override;
    let mut session =
        extractor::ExtractionSession::new_with_matcher_set(egraph, allow.as_deref(), matchers);
    let index = session.producer_index();
    evaluator.begin_collective(egraph, &index, options, arena_budget_bytes)?;
    timings.analysis_nanos = analysis_start.elapsed().as_nanos();
    // An empty index is NOT an error: a graph with no searchable producer
    // classes (pure identity — every output is an input value) has a
    // one-point genome space, the empty genome. The search still profiles
    // that single candidate; the fingerprint cache collapses the rest.
    let classes: Vec<_> = index.keys().cloned().collect();
    let mut rng = StdRng::seed_from_u64(options.seed);

    // TWO-PHASE SAMPLING over the candidate graph's COMPONENTS
    // (ruling 2026-08-07, generalized 2026-09-02). See
    // [`extractor::SamplingSpace`] for the criterion: a choice cycle
    // can only close inside a strongly connected component of the
    // candidate graph, so components ARE the re-description groups —
    // Copy⟷Copy layout welds and the cuBLASLt collapse's
    // `x ≡ Tᵀ(x)` two-logical-value 2-cycle alike, with no op-name
    // pattern list anywhere. Generation 0 samples a FOREST inside each
    // component (see [`sample_genome`]); mutation admits a flip only
    // when it closes no cycle (see [`mutate_genome`]). Everything
    // outside a component is sampled freely: its edges leave the
    // component and the condensation is a DAG.
    let space = session.sampling_space(&index);

    let random_genome = |rng: &mut StdRng| sample_genome(&index, &space, rng);
    let mutate = |parent: &Genome, rng: &mut StdRng, count: usize| {
        mutate_genome(parent, &index, &space, &classes, rng, count)
    };

    // fingerprint → measured nanos (the dedup cache).
    let mut cache: FxHashMap<u64, u128> = FxHashMap::default();
    // THE VIEW the layout decoders read through: this e-graph plus this
    // matcher set's `(sort, constructor)` decoders. Built once — the
    // view indexes classes through the serialized graph's own
    // `classes()` cache, so every later class lookup is a map hit.
    let view = luminal::egglog_utils::eclass::EGraphView::new(egraph, &decoders);
    // THE DECODED-LAYOUT CACHE, one per search and CALLER-OWNED
    // (`decode_layout_table` takes it by `&mut`). Decoding is a pure
    // function of `(layout class, dtype)`, and the table is VALUE-keyed
    // per candidate — so a cache that did not span candidates would
    // re-decode every distinct layout class once per candidate.
    // `egraph` is fixed for this loop, which is what makes the
    // `ClassId` keys comparable across candidates.
    let mut layout_cache = luminal::layouts::LayoutDecodeCache::new();
    let mut plans_profiled = 0usize;
    let mut fingerprint_hits = 0usize;
    // Refusal accounting, minimal form (Step 5 down-payment): keep the
    // first few refusal reasons so a fully-refused search names its
    // causes instead of shrugging.
    let mut refusals: Vec<String> = Vec::new();
    let mut breakdown = RefusalBreakdown::default();
    // THE RANKED MEASURED GENOMES (Phase 5): the finalist fallback list.
    // Only NEWLY PROFILED candidates enter it — a fingerprint cache hit
    // is the same plan under a different genome, and two identical
    // finalists at two ranks would waste the retained candidates on one
    // choice.
    let mut ranked: Vec<(u128, Genome)> = Vec::new();
    let mut best: Option<Best> = None;
    let mut memory_guide: Option<MemoryGuide> = None;
    // Live progress: `tracing` events on `luminal::search`, always; and
    // the terminal display (#391) on stderr (via the capture-aware
    // adapter, so test output stays clean, and never on a caller's
    // stdout) only when the option (or `SEARCH_LOG`) asks for it.
    let mut progress =
        SearchProgress::with_display(options.search_log_enabled().then_some(CaptureAwareStderr));

    for generation in 0..options.generations {
        // A generation contains feasible PHENOTYPES, not merely proposed
        // genomes. Mutation is transactional: retain the parent, propose a
        // child, extract and arena-plan it, and admit it only after the exact
        // physical-lifetime plan is within budget. Rejection does not repair
        // the child into some other graph; the closest memory refusal becomes
        // the next proposal's mutation parent until an executable incumbent
        // exists, including when the caller requests only one generation.
        // This keeps genotype diversity meaningful because duplicate plans do
        // not consume population slots either.
        let max_attempts = options.generation_size.saturating_mul(32).max(1);
        let mut attempts = 0usize;
        let mut admitted = 0usize;
        let mut generation_fingerprints: FxHashSet<u64> = FxHashSet::default();
        while admitted < options.generation_size && attempts < max_attempts {
            let genome = match proposal_kind(best.is_some(), memory_guide.is_some(), attempts) {
                ProposalKind::CorrelatedRestart => {
                    sample_genome_correlated(&index, &space, &mut rng)
                }
                ProposalKind::IndependentRestart => random_genome(&mut rng),
                ProposalKind::Mutate => {
                    let parent = best
                        .as_ref()
                        .map(|incumbent| &incumbent.genome)
                        .or_else(|| memory_guide.as_ref().map(|guide| &guide.genome))
                        .expect("mutation proposal requires a parent genome");
                    mutate(parent, &mut rng, options.mutations)
                }
            };
            attempts += 1;
            // Extraction failure = invalid genome (cycle, contract breach):
            // discard; a fresh proposal is the repair.
            let extract_start = Instant::now();
            let extracted = session.extract_with_genome(&genome);
            timings.extract_nanos += extract_start.elapsed().as_nanos();
            let graph = match extracted {
                Ok(Some(graph)) => graph,
                Ok(None) => {
                    breakdown.extract_refusals += 1;
                    if refusals.len() < 8 {
                        refusals.push("extract: no boundary reached".to_string());
                    }
                    continue;
                }
                Err(err) => {
                    breakdown.extract_refusals += 1;
                    let (cycle, dead_end, summary) = session.failure_breakdown();
                    if cycle {
                        breakdown.with_choice_cycles += 1;
                        // THE SAMPLER INVARIANT (2026-09-02). Sampling
                        // and mutation both keep the genome's
                        // chosen-edge graph acyclic, so the ONLY way a
                        // sampled genome can reach the extractor with a
                        // choice cycle is the documented full-list
                        // fallback (a component position with no
                        // acyclic option at all — its own diagnosis).
                        // A choice cycle on an ACYCLIC chosen-edge
                        // graph means the sampler's notion of a
                        // candidate's inputs has drifted from the
                        // planner's: a bug, and it stops the search
                        // instead of quietly costing genomes.
                        let edges = space.chosen_edges(&index, &genome);
                        ensure!(
                            extractor::edges_have_cycle(&edges),
                            "sampler invariant violated: choice cycle in a sampled genome \
                             whose chosen-edge graph is acyclic — the sampler's candidate \
                             inputs disagree with the extractor's; {summary}"
                        );
                    }
                    if dead_end {
                        breakdown.with_dead_ends += 1;
                    }
                    if breakdown.exemplars.len() < 4 {
                        breakdown.exemplars.push(summary.clone());
                    }
                    if refusals.len() < 8 {
                        // The breakdown names WHY (dead-end classes carry
                        // the unproven-Int-op note and its attestation
                        // door), not just that extraction failed.
                        refusals.push(format!("extract: {err:#}; {summary}"));
                    }
                    continue;
                }
            };
            let fingerprint = extractor::plan_fingerprint(&graph);
            if cache.contains_key(&fingerprint) || !generation_fingerprints.insert(fingerprint) {
                fingerprint_hits += 1;
                continue;
            }
            let build_start = Instant::now();
            // Decode the elected layouts and bufferize before admission: the
            // arena planner consumes this exact plan, so its certificate is
            // the same one device installation will enforce.
            let dps = luminal::dps::dps_rewrite(&graph);
            let built = luminal::layouts::decode_layout_table(
                &view,
                &dps,
                "implementation search",
                &mut layout_cache,
            )
            .and_then(|table| luminal::bufferize::bufferize(&dps, &table));
            timings.plan_build_nanos += build_start.elapsed().as_nanos();
            let plan = match built {
                Ok(plan) => plan,
                Err(err) => {
                    bufferize_cycle_tripwire(&err, &index, &space, &genome)?;
                    breakdown.plan_build_refusals += 1;
                    if refusals.len() < 8 {
                        refusals.push(format!("bufferize: {err:#}"));
                    }
                    continue;
                }
            };
            if let Err(why) = external_placement_feasible(&plan, &program.outputs) {
                breakdown.plan_build_refusals += 1;
                if refusals.len() < 8 {
                    refusals.push(format!("placement: {why}"));
                }
                continue;
            }
            let arena =
                match crate::storage::plan_storage(&plan, &shapes.bounds, &external_bindings) {
                    Ok(arena) => arena,
                    Err(err) => {
                        breakdown.plan_build_refusals += 1;
                        if refusals.len() < 8 {
                            refusals.push(format!("arena planning: {err:#}"));
                        }
                        continue;
                    }
                };
            let arena_overage = arena.slab_bytes.saturating_sub(arena_budget_bytes);
            let intermediate_budget_bytes = resolve_intermediate_budget(
                arena_budget_bytes,
                arena.peak_boundary_bytes,
                intermediate_budget_override,
            );
            let intermediate_overage = arena
                .peak_intermediate_bytes
                .saturating_sub(intermediate_budget_bytes);
            if arena_overage > 0 || intermediate_overage > 0 {
                MemoryGuide::consider(
                    &mut memory_guide,
                    &genome,
                    arena_overage,
                    intermediate_overage,
                    arena.slab_bytes,
                );
                breakdown.arena_refusals += 1;
                if refusals.len() < 8 {
                    refusals.push(if arena_overage > 0 && intermediate_overage > 0 {
                        format!(
                            "arena: {} bytes exceeds total budget {arena_budget_bytes}; peak intermediates {} bytes exceed budget {intermediate_budget_bytes}",
                            arena.slab_bytes, arena.peak_intermediate_bytes
                        )
                    } else if arena_overage > 0 {
                        format!(
                            "arena: {} bytes exceeds total budget {arena_budget_bytes}",
                            arena.slab_bytes
                        )
                    } else {
                        format!(
                            "arena: peak intermediates {} bytes exceed budget {intermediate_budget_bytes}",
                            arena.peak_intermediate_bytes
                        )
                    });
                }
                continue;
            }

            admitted += 1;
            let profile_start = Instant::now();
            let priced = evaluator.measure(
                &plan,
                &genome,
                options,
                shapes,
                best.as_ref().map(|incumbent| incumbent.nanos),
            );
            timings.profile_nanos += profile_start.elapsed().as_nanos();
            let nanos = match priced {
                Priced::Cost(nanos) => nanos,
                Priced::TimedOut(note) => {
                    breakdown.timed_out += 1;
                    if refusals.len() < 8 {
                        refusals.push(format!("timed out: {note}"));
                    }
                    continue;
                }
                Priced::PrepareFailed(note) => {
                    breakdown.plan_build_refusals += 1;
                    if refusals.len() < 8 {
                        refusals.push(format!("device prepare: {note}"));
                    }
                    continue;
                }
                Priced::ExecuteFailed(note) => {
                    breakdown.execute_refusals += 1;
                    if refusals.len() < 8 {
                        refusals.push(format!("execute: {note}"));
                    }
                    continue;
                }
            };
            cache.insert(fingerprint, nanos);
            plans_profiled += 1;
            rank_insert(&mut ranked, nanos, &genome, options.keep_finalists);
            let improved = best
                .as_ref()
                .is_none_or(|incumbent| nanos < incumbent.nanos);
            // The first profiled plan is the baseline; every later one
            // is reported against the best.
            progress.candidate(improved, nanos);
            if improved {
                best = Some(Best {
                    nanos,
                    genome: genome.clone(),
                    plan,
                    intermediate_budget_bytes,
                });
            }
        }

        if best.is_none() && generation + 1 == options.generations {
            break;
        }
    }

    progress.finish();
    let best = best.ok_or_else(|| {
        anyhow!("no candidate genome produced an executable plan; refusals: {refusals:#?}")
    })?;
    let _ = program; // Boundary metadata is retained by the runtime.
    Ok(SearchOutcome {
        best_plan: best.plan,
        best_genome: best.genome,
        memory_pruning,
        best_nanos: best.nanos,
        arena_budget_bytes,
        intermediate_budget_bytes: best.intermediate_budget_bytes,
        plans_profiled,
        fingerprint_hits,
        timings,
        refusal_breakdown: breakdown,
        ranked,
        // Final validation has not run yet; the runtime fills these fields.
        finalist_rejections: 0,
        finalist_rank: 1,
        egraph: None,
    })
}

// ===========================================================================
// PHASE 5: FINALIST VALIDATION — how a searched winner becomes
// an INSTALLED plan.
// ===========================================================================

/// Compile, stage and execute the finalist once on the device. The candidate
/// timeout covers timed trials only, so it does not apply to this warmup.
pub fn finalist_validate(
    pending: &crate::finalists::PendingFinalist,
    _options: &CompileOptions,
    evaluator: &mut Evaluator<'_>,
) -> Result<(), String> {
    #[cfg(feature = "device")]
    {
        if matches!(evaluator, Evaluator::CollectiveCoordinator { .. }) {
            return match evaluator.measure(
                &pending.plan,
                &pending.genome,
                _options,
                &pending.shapes,
                None,
            ) {
                Priced::Cost(_) => Ok(()),
                Priced::TimedOut(error)
                | Priced::PrepareFailed(error)
                | Priced::ExecuteFailed(error) => Err(format!(
                    "collective validation of ranked #{}: {error}",
                    pending.rank
                )),
            };
        }
        let Evaluator::Device {
            device,
            staged,
            external_ptrs,
        } = evaluator
        else {
            unreachable!()
        };
        let ran = crate::profile::warmup_candidate(
            device,
            &pending.plan,
            staged,
            external_ptrs,
            &pending.shapes,
            _options.device_budget_bytes,
        );
        device.uninstall();
        ran.map_err(|err| format!("device warmup of ranked #{}: {err:#}", pending.rank))?;
        Ok(())
    }
    #[cfg(not(feature = "device"))]
    {
        let _ = (pending, evaluator);
        Err("finalist validation requires the `device` feature and a CUDA GPU".into())
    }
}

/// Select one program's first feasible ranked candidate. Budgets belong to
/// this search; applications compose independently selected programs.
pub fn select_finalist(
    mut finalists: crate::finalists::Finalists<'_>,
    options: &CompileOptions,
    evaluator: &mut Evaluator<'_>,
) -> Result<(crate::finalists::PendingFinalist, usize)> {
    let mut validate = |candidate: &crate::finalists::PendingFinalist| {
        if let Some(budget) = options.device_budget_bytes
            && candidate.arena.slab_bytes > budget
        {
            return Err(format!(
                "program requires {} arena bytes, budget {budget}",
                candidate.arena.slab_bytes
            ));
        }
        if let Some(budget) = options.intermediate_budget_bytes
            && candidate.arena.peak_intermediate_bytes > budget
        {
            return Err(format!(
                "program requires {} peak intermediate bytes, budget {budget}",
                candidate.arena.peak_intermediate_bytes
            ));
        }
        finalist_validate(candidate, options, evaluator)
    };
    if !finalists.ensure(0, &mut validate) {
        return Err(anyhow!(finalists.failure_message()));
    }
    let rejections = finalists.rejections();
    Ok((finalists.take(0).expect("validated finalist"), rejections))
}

#[derive(Debug, Clone)]
pub struct SearchProgram {
    pub text: String,
    pub inputs: Vec<crate::bindings::Bound>,
    pub outputs: Vec<crate::bindings::Bound>,
}

/// Small deterministic search configuration for tests and examples.
pub fn harness_search_options() -> CompileOptions {
    CompileOptions {
        generations: 2,
        generation_size: 4,
        mutations: 2,
        trials: 1,
        seed: 0,
        search_log: false,
        ..CompileOptions::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn automatic_intermediate_budget_subtracts_boundaries_and_overrides_clamp_to_arena() {
        assert_eq!(resolve_intermediate_budget(1_000, 400, None), 600);
        assert_eq!(resolve_intermediate_budget(1_000, 1_200, None), 0);
        assert_eq!(resolve_intermediate_budget(1_000, 400, Some(750)), 750);
        assert_eq!(resolve_intermediate_budget(1_000, 400, Some(1_500)), 1_000);
    }

    #[test]
    fn memory_guide_keeps_the_closest_refused_genome() {
        let first = Genome::default();
        let mut second = Genome::default();
        second.choices.insert(
            "class".into(),
            extractor::ProducerChoice {
                enode: luminal::prelude::egraph_serialize::NodeId::from("node"),
                output_index: 0,
            },
        );
        let mut guide = None;
        MemoryGuide::consider(&mut guide, &first, 500, 0, 1_500);
        MemoryGuide::consider(&mut guide, &second, 100, 50, 1_100);
        let guide = guide.expect("one guide retained");
        assert_eq!(guide.score, (100, 150, 1_100));
        assert_eq!(guide.genome.choices.len(), 1);
    }

    #[test]
    fn memory_guide_keeps_global_restarts_until_a_feasible_incumbent_exists() {
        assert_eq!(
            (0..16)
                .map(|attempt| proposal_kind(false, true, attempt))
                .collect::<Vec<_>>(),
            vec![
                ProposalKind::CorrelatedRestart,
                ProposalKind::IndependentRestart,
                ProposalKind::Mutate,
                ProposalKind::Mutate,
                ProposalKind::Mutate,
                ProposalKind::Mutate,
                ProposalKind::Mutate,
                ProposalKind::Mutate,
                ProposalKind::CorrelatedRestart,
                ProposalKind::IndependentRestart,
                ProposalKind::Mutate,
                ProposalKind::Mutate,
                ProposalKind::Mutate,
                ProposalKind::Mutate,
                ProposalKind::Mutate,
                ProposalKind::Mutate,
            ]
        );
        assert!(
            (0..16).all(|attempt| proposal_kind(true, true, attempt) == ProposalKind::Mutate),
            "once a feasible incumbent exists, proposals locally improve it"
        );
        assert_eq!(
            proposal_kind(false, false, 2),
            ProposalKind::CorrelatedRestart,
            "without a guide the generation keeps drawing global candidates"
        );
        assert_eq!(
            proposal_kind(false, true, 2),
            ProposalKind::Mutate,
            "the first memory refusal becomes a mutation parent immediately"
        );
    }
}

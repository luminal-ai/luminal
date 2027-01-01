//! THE DEVICE EVALUATOR, on a device (`device` feature only) — Phase 4
//! of the #420/#422 rejoin.
//!
//! CUDA-lite search ranks candidates by measured device time
//! (`crate::profile`, mirroring `luminal_reference`'s evaluator). This
//! suite is the probe that the whole path works end to end on real
//! hardware:
//!
//! * a device-profiled search over the mini-llama decode block completes
//!   at the shared harness budget with candidates actually profiled and
//!   ZERO plan-build refusals (nothing failed to compile, stage or warm
//!   up);
//! * the plan it elects still produces the reference runtime's numbers,
//!   to the fidelity battery's tolerance — a search that measures must
//!   not also change the answer;
//! * a zero budget times every candidate out, and the refusal accounting
//!   says so by name rather than reporting an execution failure.
#![cfg(feature = "device")]

mod support;
use luminal::dtype::DType;
use luminal::graph::Graph;
use luminal::prelude::{FxHashMap, NodeIndex};
use luminal::shape::IntExpr;
use luminal_cuda_lite::{CompileOptions, CudaRuntime, HostBuffer};
use luminal_reference::TypedBuffer;
use model_zoo::mini::llama3::MiniLlama3;
#[cfg(feature = "device")]
use support::TestTransfers;

/// The examples' seeding discipline, verbatim.
fn weights(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (((i * 37 + seed * 101 + 13) % 121) as f32 / 100.0) - 0.6)
        .collect()
}

const VOCAB: usize = 5;
const D: usize = 8;

type MiniLlama3Fixture = (
    Graph,
    Vec<(NodeIndex, Vec<f32>)>,
    Vec<(NodeIndex, Vec<i32>)>,
    NodeIndex,
);

/// The mini-llama3 decode step: embedding gather, QKV projections, the
/// KV-cache scatter/gather, attention, the SwiGLU MLP and the output
/// projection — the smallest graph in this crate's suite that exercises
/// every kernel family the device executor has.
fn mini_llama3_fixture() -> MiniLlama3Fixture {
    let mut cx = Graph::new();
    let model = MiniLlama3::new(VOCAB, D, 12, 4, 2, 1, &mut cx);
    let ids = cx.tensor(vec![1], DType::Int);
    let k_cache = cx.tensor(vec![4, 4], DType::F32);
    let v_cache = cx.tensor(vec![4, 4], DType::F32);
    let gather_idx = cx.tensor(vec![2], DType::Int);
    let scatter_idx = cx.tensor(vec![1], DType::Int);
    let caches = vec![(k_cache, v_cache)];
    let (logits, _caches_out) =
        model.forward(ids, &caches, gather_idx, scatter_idx, IntExpr::from(1usize));

    let block = &model.blocks[0];
    let floats: Vec<(NodeIndex, Vec<f32>)> = vec![
        (model.embed.id, weights(VOCAB * D, 1)),
        (block.wq_weight.id, weights(D * D, 2)),
        (block.wk_weight.id, weights(D * 4, 3)),
        (block.wv_weight.id, weights(D * 4, 4)),
        (block.wo_weight.id, weights(D * D, 5)),
        (block.gate_weight.id, weights(D * 12, 6)),
        (block.up_weight.id, weights(D * 12, 7)),
        (block.down_weight.id, weights(12 * D, 8)),
        (k_cache.id, weights(16, 9)),
        (v_cache.id, weights(16, 10)),
    ];
    let ints: Vec<(NodeIndex, Vec<i32>)> = vec![
        (ids.id, vec![3i32]),
        (gather_idx.id, vec![0i32, 1]),
        (scatter_idx.id, vec![1i32]),
    ];
    (cx, floats, ints, logits.id)
}

/// Read a device output through its RETURNED LAYOUT (the
/// escape-and-disclose contract; `device_fidelity.rs`'s `walked_dense`).
fn walked_dense(rt: &CudaRuntime, arena_rt: &support::Allocation, out: NodeIndex) -> Vec<f32> {
    let (data, binding) = rt
        .download(arena_rt, out)
        .expect("escape-and-disclose fetch");
    let bytes = data
        .as_f32()
        .unwrap_or_else(|err| panic!("output is not f32: {err}"));
    luminal_cuda_lite::layouts::dense_f32(&bytes, &binding.layout)
        .expect("the returned layout reads dense over its backing buffer")
}

/// The fidelity battery's tolerance, verbatim.
fn assert_close(want: &[f32], got: &[f32], what: &str) {
    assert_eq!(want.len(), got.len(), "{what}: length mismatch");
    for (i, (w, g)) in want.iter().zip(got).enumerate() {
        let tol = 1e-5f32.max(w.abs() * 1e-5);
        assert!(
            (w - g).abs() <= tol,
            "{what}: element {i} diverges — reference {w} vs device {g}"
        );
    }
}

#[test]
fn device_profiled_search_ranks_by_measurement_and_keeps_the_numbers() {
    let (cx, floats, ints, out) = mini_llama3_fixture();

    // The reference answer, from the host runtime's own search.
    let staged: Vec<(NodeIndex, TypedBuffer)> = floats
        .iter()
        .map(|(id, v)| (*id, TypedBuffer::from(v.clone())))
        .chain(
            ints.iter()
                .map(|(id, v)| (*id, TypedBuffer::from(v.clone()))),
        )
        .collect();
    let reference = luminal_reference::harness::run_reference(&cx, &staged);
    let want = reference.get_f32(out).expect("reference logits").clone();

    // The default evaluator must rank by measured device time. Keep the
    // small harness budget, but inherit profiling from production defaults.
    let data: FxHashMap<NodeIndex, HostBuffer> = floats
        .iter()
        .map(|(id, v)| (*id, HostBuffer::from(v.clone())))
        .chain(
            ints.iter()
                .map(|(id, v)| (*id, HostBuffer::from(v.clone()))),
        )
        .collect();
    let options = CompileOptions {
        generations: 2,
        generation_size: 4,
        trials: 1,
        search_log: false,
        ..CompileOptions::default()
    };
    let mut rt = CudaRuntime::load(&cx).expect("cuda load");
    let start = std::time::Instant::now();
    let outcome = rt
        .search(&Default::default(), &Default::default(), &data, &options)
        .expect("device-profiled search finds a plan");
    let mut arena_rt = support::allocate_arena(&rt).expect("allocate execution arena");
    let mut staging_arena_rt = rt.allocate_staging().expect("allocate execution arena");
    let search_ms = start.elapsed().as_millis();

    println!(
        "device-profiled mini-llama3: search {search_ms} ms | plans profiled {} | \
         fingerprint hits {} | [{}]",
        outcome.plans_profiled,
        outcome.fingerprint_hits,
        outcome.timings.summary()
    );
    println!(
        "device-profiled mini-llama3: winner {:.6} ms measured on device | refusals {}",
        outcome.best_nanos as f64 / 1e6,
        outcome.refusal_breakdown.summary()
    );

    assert!(
        outcome.plans_profiled > 0,
        "no plan was profiled on the device"
    );
    assert!(
        rt.graph_stats()
            .expect("default search must create a CUDA device")
            .launches
            > 0,
        "default search must execute candidates before serving"
    );
    let b = &outcome.refusal_breakdown;
    assert_eq!(
        (b.plan_build_refusals, b.execute_refusals, b.timed_out),
        (0, 0, 0),
        "a device-profiled search of this fixture expects no compile/execute \
         failures and no timeouts: {}",
        b.summary()
    );
    // A MEASUREMENT, not a byte count: the two are unrelated numbers and
    // a whole kernel launch cannot be a handful of nanoseconds.
    assert!(
        outcome.best_nanos > 1_000,
        "winner measured {} ns — that is not a device execution",
        outcome.best_nanos
    );

    // The plan the measurement elected still computes the same thing.
    for (id, v) in &floats {
        rt.upload(&mut arena_rt, *id, v.clone()).unwrap();
    }
    for (id, v) in &ints {
        rt.upload(&mut arena_rt, *id, v.clone()).unwrap();
    }
    rt.execute(arena_rt.arena(), &mut staging_arena_rt)
        .expect("device execute of the profiled winner");
    let got = walked_dense(&rt, &arena_rt, out);
    assert_close(&want, &got, "device-profiled mini-llama3 logits");
}

/// Arena feasibility is part of offspring admission, not a late device
/// preparation failure. This budget is larger than every individual tensor in
/// the fixture (so the serialized-graph pruning pass cannot decide the result)
/// but smaller than the live physical arena of every complete plan.
#[test]
fn over_budget_offspring_never_reach_device_profiling() {
    let (cx, floats, ints, _out) = mini_llama3_fixture();
    let data: FxHashMap<NodeIndex, HostBuffer> = floats
        .iter()
        .map(|(id, v)| (*id, HostBuffer::from(v.clone())))
        .chain(
            ints.iter()
                .map(|(id, v)| (*id, HostBuffer::from(v.clone()))),
        )
        .collect();
    let options = CompileOptions {
        generations: 1,
        generation_size: 2,
        trials: 1,
        search_log: false,
        device_budget_bytes: Some(1024),
        ..CompileOptions::default()
    };
    let mut rt = CudaRuntime::load(&cx).expect("cuda load");
    let err = rt
        .search(&Default::default(), &Default::default(), &data, &options)
        .expect_err("every complete mini-llama plan exceeds a 1 KiB arena");
    let message = format!("{err:#}");
    assert!(
        message.contains("arena:") && message.contains("exceeds total budget 1024"),
        "the rejection must come from pre-profile arena admission: {message}"
    );
}

/// THE TIMEOUT COVERS THE TIMED RUN (ruling: *"timeout should just cover
/// run"*). A zero budget cannot be met by any candidate, so every one of
/// them times out, none is ranked, and the search refuses — naming the
/// timeout rather than reporting an execution failure, which is the
/// distinction `RefusalBreakdown::timed_out` exists to keep.
#[test]
fn a_zero_budget_times_every_candidate_out_and_says_so() {
    let (cx, floats, ints, _out) = mini_llama3_fixture();
    let data: FxHashMap<NodeIndex, HostBuffer> = floats
        .iter()
        .map(|(id, v)| (*id, HostBuffer::from(v.clone())))
        .chain(
            ints.iter()
                .map(|(id, v)| (*id, HostBuffer::from(v.clone()))),
        )
        .collect();
    let options = CompileOptions {
        candidate_timeout: Some(std::time::Duration::ZERO),
        ..luminal_cuda_lite::harness_search_options()
    };
    let mut rt = CudaRuntime::load(&cx).expect("cuda load");
    let err = rt
        .search(&Default::default(), &Default::default(), &data, &options)
        .expect_err("a zero timed-run budget leaves no candidate ranked");
    let text = format!("{err:#}");
    assert!(
        text.contains("timed out"),
        "the refusal must name the timeout, not something else: {text}"
    );
}

/// PHASE 5 ON DEVICE: the finalist hard filter is a real warmup, and the
/// aggregate device budget is enforced against real arena slabs.
///
///  * `CompileOptions::device_budget_bytes: Some(0)` cannot hold even the
///    fixture's required boundary tensors. The memory post-pass must reject
///    it before launching any candidate, naming the arena budget.
///  * With the budget lifted, the same search installs its own winner
///    (rank 1, zero rejections) and the installed plan executes.
#[test]
fn the_finalist_filter_warms_up_on_device_and_the_budget_is_enforced() {
    let (cx, floats, ints, _out) = mini_llama3_fixture();
    let data: FxHashMap<NodeIndex, HostBuffer> = floats
        .iter()
        .map(|(id, v)| (*id, HostBuffer::from(v.clone())))
        .chain(
            ints.iter()
                .map(|(id, v)| (*id, HostBuffer::from(v.clone()))),
        )
        .collect();

    // A budget nothing meets: reject impossible materializations before warmup.
    let mut rt = CudaRuntime::load(&cx).expect("cuda load");
    let err = rt
        .search(
            &Default::default(),
            &Default::default(),
            &data,
            &CompileOptions {
                keep_finalists: 3,
                device_budget_bytes: Some(0),
                ..luminal_cuda_lite::harness_search_options()
            },
        )
        .expect_err("a zero device budget leaves no viable plan set");
    let text = format!("{err:#}");
    assert!(
        text.contains("0-byte arena budget"),
        "the refusal must name the budget: {text}"
    );
    assert!(
        text.contains("memory pruning removed required"),
        "required boundaries must make an impossible budget fail early: {text}"
    );
    assert_eq!(rt.graph_stats().unwrap().launches, 0);

    // Budget lifted: the search installs its own winner and it runs.
    let mut rt = CudaRuntime::load(&cx).expect("cuda load");
    let outcome = rt
        .search(
            &Default::default(),
            &Default::default(),
            &data,
            &CompileOptions {
                keep_finalists: 3,
                device_budget_bytes: Some(usize::MAX),
                ..luminal_cuda_lite::harness_search_options()
            },
        )
        .expect("a budget nothing exceeds installs the winner");
    let mut arena_rt = support::allocate_arena(&rt).expect("allocate execution arena");
    let mut staging_arena_rt = rt.allocate_staging().expect("allocate execution arena");
    assert_eq!(
        outcome.finalist_rejections, 0,
        "an unreachable budget must reject nothing"
    );
    for (id, v) in &floats {
        rt.upload(&mut arena_rt, *id, v.clone()).unwrap();
    }
    for (id, v) in &ints {
        rt.upload(&mut arena_rt, *id, v.clone()).unwrap();
    }
    rt.execute(arena_rt.arena(), &mut staging_arena_rt)
        .expect("the plan the lattice installed executes on the device");
}

/// Search ranks candidates by their execution, not by restoring their
/// inputs. Every trial copies the staged inputs back to the device first;
/// that copy is the same for every candidate, so it must not be timed. Here
/// one 256 MiB input feeds a four-element computation: restoring it takes
/// milliseconds, executing the plan microseconds. The bound is set by timing
/// an upload of the same input on this machine. On an L40S the profiler's own
/// restore is about 5x faster than that upload (24 ms vs 128 ms) and the plan
/// runs in about 12 us, so the 100x bound separates a timed restore from an
/// untimed one with a wide margin either way.
#[test]
fn profiled_time_excludes_restoring_staged_inputs() {
    const LEN: usize = 64 << 20;
    let mut cx = Graph::new();
    let x = cx.tensor(vec![LEN], DType::F32);
    let out = x.slice(vec![(0usize, 4usize)]) * 2.0;
    let values: Vec<f32> = (0..LEN).map(|i| (i % 7) as f32).collect();
    let data: FxHashMap<NodeIndex, HostBuffer> = [(x.id, HostBuffer::from(values.clone()))]
        .into_iter()
        .collect();
    let options = CompileOptions {
        generations: 1,
        generation_size: 2,
        trials: 3,
        search_log: false,
        ..CompileOptions::default()
    };
    let mut rt = CudaRuntime::load(&cx).expect("cuda load");
    let outcome = rt
        .search(&Default::default(), &Default::default(), &data, &options)
        .expect("search finds a plan");

    // The cost of one restore of this input: the fastest of three uploads.
    let mut arena = support::allocate_arena(&rt).expect("allocate execution arena");
    let restore_nanos = (0..3)
        .map(|_| {
            let start = std::time::Instant::now();
            rt.upload(&mut arena, x.id, values.clone()).unwrap();
            start.elapsed().as_nanos()
        })
        .min()
        .unwrap();
    println!(
        "best candidate {:.3} ms, one 256 MiB restore {:.3} ms",
        outcome.best_nanos as f64 / 1e6,
        restore_nanos as f64 / 1e6
    );
    assert!(
        outcome.best_nanos * 100 < restore_nanos,
        "a four-element plan measured {} ns, over 1/100 of the time to upload \
         its 256 MiB input ({restore_nanos} ns): the restore is being timed",
        outcome.best_nanos
    );

    // The plan still computes the right thing.
    let mut staging = rt.allocate_staging().expect("allocate staging");
    rt.execute(arena.arena(), &mut staging).expect("execute");
    assert_eq!(
        rt.read_f32(&arena, out.id).unwrap(),
        vec![0.0, 2.0, 4.0, 6.0]
    );
}

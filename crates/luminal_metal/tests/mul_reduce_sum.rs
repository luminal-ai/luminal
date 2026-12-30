#![cfg(target_os = "macos")]
mod support;
use luminal::shape::IntExpr;
use luminal::{bufferize::BufferNode, dtype::DType, graph::Graph};
use luminal_metal::ops::matmul::{Matmul, MatmulMatcher, simdgroup_matrix_supported};
use luminal_metal::{MetalRuntime, RegisteredOp, harness_search_options, metal_registry_filtered};
#[cfg(target_os = "macos")]
use support::TestTransfers;

#[test]
fn fused_dot_handles_broadcast_views_and_dynamic_contraction() {
    let mut g = Graph::new();
    let a = g.tensor(vec![IntExpr::from(3), 'k'.into()], DType::F32);
    let b = g.tensor(vec![IntExpr::from(2), 'k'.into()], DType::F32);
    let out = a.matmul(b.t());
    // Require the fused operation to prove that its own generated shader runs.
    let mut rt = MetalRuntime::load_with_registry(
        &g,
        metal_registry_filtered(|row| {
            !matches!(row.label(), "ReduceSumGeneric" | "MatmulSimdgroup")
        }),
    )
    .unwrap();
    rt.search(
        &luminal::shape::SymbolBounds::from_ranges([('k'.into(), (0, 7))]).unwrap(),
        &[('k'.into(), 3)].into_iter().collect(),
        &[(a.id, vec![1f32; 9].into()), (b.id, vec![1f32; 6].into())]
            .into_iter()
            .collect(),
        &harness_search_options(),
    )
    .unwrap();
    let mut arena_rt = support::allocate_arena(&rt).expect("allocate execution arena");
    assert!(rt.plan().unwrap().dag.node_weights().any(
        |node| matches!(node, BufferNode::Compute{op,..} if op.label() == "MulReduceSumGeneric")
    ));
    for k in [7, 1, 0, 4] {
        let av: Vec<f32> = (0..3 * k).map(|i| (i as f32 - 5.) * 0.25).collect();
        let bv: Vec<f32> = (0..2 * k).map(|i| (i as f32 - 3.) * 0.5).collect();
        let want: Vec<f32> = (0..6)
            .map(|i| (0..k).fold(0., |acc, j| acc + av[i / 2 * k + j] * bv[i % 2 * k + j]))
            .collect();
        rt.set_dim('k', k);
        rt.upload(&mut arena_rt, a.id, av).unwrap();
        rt.upload(&mut arena_rt, b.id, bv).unwrap();
        rt.execute(arena_rt.buffer()).unwrap();
        let (data, binding) = rt.download(&arena_rt, out.id).unwrap();
        let actual =
            luminal_metal::layouts::dense_f32(&data.as_f32().unwrap(), &binding.layout).unwrap();
        assert_eq!(actual, want);
    }
}

#[test]
fn fused_dot_does_not_contract_multiply_and_add() {
    let mut g = Graph::new();
    let a = g.tensor(vec![2], DType::F32);
    let b = g.tensor(vec![2], DType::F32);
    let out = (a * b).sum(vec![0]);
    let mut rt = MetalRuntime::load_with_registry(
        &g,
        metal_registry_filtered(|row| row.label() != "ReduceSumGeneric"),
    )
    .unwrap();
    rt.search(
        &Default::default(),
        &Default::default(),
        &[(a.id, vec![1f32; 2].into()), (b.id, vec![1f32; 2].into())]
            .into_iter()
            .collect(),
        &harness_search_options(),
    )
    .unwrap();
    let mut arena_rt = support::allocate_arena(&rt).expect("allocate execution arena");
    rt.upload(&mut arena_rt, a.id, vec![-1f32, 1. + f32::EPSILON])
        .unwrap();
    rt.upload(&mut arena_rt, b.id, vec![1f32, 1. - f32::EPSILON])
        .unwrap();
    rt.execute(arena_rt.buffer()).unwrap();
    assert_eq!(rt.read_f32(&arena_rt, out.id).unwrap(), vec![0f32]);
}

#[test]
fn default_search_measures_a_matmul_chain() {
    use luminal_metal::CompileOptions;
    let mut graph = Graph::new();
    let input = graph.tensor(vec![4, 32], DType::F32);
    let weight = graph.tensor(vec![32, 32], DType::F32);
    let mut value = input;
    for _ in 0..6 {
        value = value.matmul(weight);
    }
    let output = value;
    let mut runtime = MetalRuntime::load(&graph).unwrap();
    let outcome = runtime
        .search(
            &Default::default(),
            &Default::default(),
            &[
                (input.id, vec![1f32; 128].into()),
                (weight.id, vec![1f32; 1024].into()),
            ]
            .into_iter()
            .collect(),
            &CompileOptions {
                generations: 1,
                generation_size: 1,
                search_log: false,
                ..Default::default()
            },
        )
        .unwrap();
    let mut arena_runtime = support::allocate_arena(&runtime).expect("allocate execution arena");
    assert!(outcome.plans_profiled > 0);
    assert!(outcome.best_nanos > 0);
    let values: Vec<_> = (0..128).map(|i| i as f32 / 16.).collect();
    let identity: Vec<_> = (0..1024)
        .map(|i| if i / 32 == i % 32 { 1. } else { 0. })
        .collect();
    runtime
        .upload(&mut arena_runtime, input.id, values.clone())
        .unwrap();
    runtime
        .upload(&mut arena_runtime, weight.id, identity)
        .unwrap();
    runtime.execute(arena_runtime.buffer()).unwrap();
    assert_eq!(runtime.read_f32(&arena_runtime, output.id).unwrap(), values);
}

#[test]
fn deep_fork_join_search_executes_without_cost_overflow() {
    use luminal_metal::CompileOptions;
    let mut graph = Graph::new();
    let input = graph.tensor(vec![4, 32], DType::F32);
    let weight = graph.tensor(vec![32, 32], DType::F32);
    let mut value = input;
    // Repeated joins have exponentially many paths but linear graph depth.
    // Extraction must remain finite without a recursive byte estimate.
    for _ in 0..32 {
        let projected = value.matmul(weight);
        let twice = projected + projected;
        value = twice + twice;
    }
    let output = value;
    let mut runtime = MetalRuntime::load(&graph).unwrap();
    runtime
        .search(
            &Default::default(),
            &Default::default(),
            &[
                (input.id, vec![1f32; 128].into()),
                (weight.id, vec![1f32; 1024].into()),
            ]
            .into_iter()
            .collect(),
            &CompileOptions {
                generations: 1,
                generation_size: 1,
                search_log: false,
                ..Default::default()
            },
        )
        .unwrap();
    let mut arena_runtime = support::allocate_arena(&runtime).expect("allocate execution arena");
    let values: Vec<_> = (0..128).map(|i| i as f32 / 16.).collect();
    let identity: Vec<_> = (0..1024)
        .map(|i| if i / 32 == i % 32 { 1. } else { 0. })
        .collect();
    runtime
        .upload(&mut arena_runtime, input.id, values.clone())
        .unwrap();
    runtime
        .upload(&mut arena_runtime, weight.id, identity)
        .unwrap();
    runtime.execute(arena_runtime.buffer()).unwrap();
    assert_eq!(
        runtime.read_f32(&arena_runtime, output.id).unwrap(),
        values.iter().map(|x| x * 4f32.powi(32)).collect::<Vec<_>>()
    );
}

fn run_matmul_row(rt: &mut MetalRuntime, arena: &mut support::Allocation) -> bool {
    rt.execute(arena.buffer()).unwrap();
    rt.plan().unwrap().dag.node_weights().any(
        |node| matches!(node, BufferNode::Compute { op, .. } if op.label() == "MatmulSimdgroup"),
    )
}

fn tiled_matmul_only() -> Vec<RegisteredOp> {
    // Without a copy, the kernel must read transposed and broadcast operands in place.
    metal_registry_filtered(|row| {
        !matches!(
            row.label(),
            "MulReduceSumGeneric" | "ReduceSumGeneric" | "CopyGeneric" | "IndexMapApplyMaterialize"
        )
    })
}

#[test]
fn tiled_matmul_reads_both_orientations_over_dynamic_extents() {
    if !simdgroup_matrix_supported() {
        return;
    }
    // 70 and 27 clip the 64-wide edge tiles; 27 = -1 mod 7 keeps x unlike its transpose.
    // Dyadic inputs keep every partial sum exact, so tile order cannot change the result.
    let wv: Vec<f32> = (0..70 * 27).map(|i| (i % 5) as f32 * 0.5 - 1.).collect();
    let xv = |s: usize| -> Vec<f32> { (0..s * 27).map(|i| (i % 7) as f32 * 0.25 - 0.75).collect() };
    let vv: Vec<f32> = (0..27).map(|i| (i % 3) as f32 * 0.5 - 0.5).collect();
    let want_vw: Vec<f32> = (0..3 * 70)
        .map(|o| (0..27).fold(0., |acc, p| acc + vv[p] * wv[o % 70 * 27 + p]))
        .collect();
    // An F16, BF16 or TF32 accumulator (row 0) or a TF32 load (row 1) rounds 1 + 2^-20 to 1.
    let (mut av, mut bv, p) = (vec![0f32; 18], vec![0f32; 27], 1. + 2f32.powi(-20));
    (av[0], av[1], av[9], bv[0], bv[3]) = (1., 2f32.powi(-20), p, 1., 1.);
    let want_ab = vec![p, 0., 0., p, 0., 0.];
    let mut g = Graph::new();
    let x = g.tensor(vec![IntExpr::from('s'), 27.into()], DType::F32);
    let (w, v, a, b) = (
        g.tensor(vec![70, 27], DType::F32),
        g.tensor(vec![27], DType::F32),
        g.tensor(vec![2, 9], DType::F32),
        g.tensor(vec![9, 3], DType::F32),
    );
    let ab = a.matmul(b);
    let (xw, xx) = (x.matmul(w.t()), x.t().matmul(x));
    let vw = v.expand_dim(0, 3).matmul(w.t());
    let mut rt = MetalRuntime::load_with_registry(&g, tiled_matmul_only()).unwrap();
    rt.search(
        &luminal::shape::SymbolBounds::from_ranges([('s'.into(), (0, 130))]).unwrap(),
        &[('s'.into(), 37)].into_iter().collect(),
        &[
            (x.id, xv(37).into()),
            (w.id, wv.clone().into()),
            (v.id, vv.clone().into()),
            (a.id, av.clone().into()),
            (b.id, bv.clone().into()),
        ]
        .into_iter()
        .collect(),
        &harness_search_options(),
    )
    .unwrap();
    let mut arena = support::allocate_arena(&rt).unwrap();
    for s in [37, 1, 0, 130] {
        let xs = xv(s);
        let want_xw: Vec<f32> = (0..s * 70)
            .map(|o| (0..27).fold(0., |acc, p| acc + xs[o / 70 * 27 + p] * wv[o % 70 * 27 + p]))
            .collect();
        let want_xx: Vec<f32> = (0..27 * 27)
            .map(|o| (0..s).fold(0., |acc, p| acc + xs[p * 27 + o / 27] * xs[p * 27 + o % 27]))
            .collect();
        rt.set_dim('s', s);
        rt.upload(&mut arena, x.id, xs.clone()).unwrap();
        rt.upload(&mut arena, w.id, wv.clone()).unwrap();
        rt.upload(&mut arena, v.id, vv.clone()).unwrap();
        rt.upload(&mut arena, a.id, av.clone()).unwrap();
        rt.upload(&mut arena, b.id, bv.clone()).unwrap();
        assert!(run_matmul_row(&mut rt, &mut arena));
        for (name, id, want) in [
            ("vw", vw.id, &want_vw),
            ("xw", xw.id, &want_xw),
            ("xx", xx.id, &want_xx),
            ("ab", ab.id, &want_ab),
        ] {
            assert_eq!(&rt.read_f32(&arena, id).unwrap(), want, "s={s} {name}");
        }
    }
}

#[test]
fn tiled_matmul_rule_matches_f32_products_only() {
    // The row is added by hand so the rule is saturated on every runner.
    let fires = |m, dtype| {
        let mut g = Graph::new();
        let x = g.tensor(vec![m, 16], dtype);
        let w = g.tensor(vec![4, 16], dtype);
        let _ = x.matmul(w.t());
        let mut rows = metal_registry_filtered(|row| row.label() != "MatmulSimdgroup");
        rows.push(RegisteredOp::new(
            Box::new(MatmulMatcher),
            Box::new(Matmul::default()),
        ));
        let rt = MetalRuntime::load_with_registry(&g, rows).unwrap();
        let egraph = rt.saturated_egraph(&Default::default()).unwrap();
        egraph
            .nodes
            .values()
            .any(|n| n.op == "LayoutTensorOpMatmulSimdgroup")
    };
    assert!(fires(8, DType::F32));
    assert!(!fires(1, DType::F32));
    assert!(!fires(8, DType::F16));
}

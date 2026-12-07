//! Exact Int add, mul, sum and division are refused on CUDA when they can overflow.
#![cfg(feature = "device")]

mod support;

use luminal::prelude::*;
use luminal_cuda_lite::{CudaRuntime, harness_search_options};
use support::TestTransfers;

/// Plan and run on the GPU. `None` means the compiler refused the graph.
fn run(graph: &Graph, output: GraphTensor, inputs: &[(GraphTensor, Vec<i32>)]) -> Option<Vec<i32>> {
    let mut runtime = CudaRuntime::load(graph).unwrap();
    for (input, data) in inputs {
        let lower = *data.iter().min().unwrap() as i64;
        let upper = *data.iter().max().unwrap() as i64;
        runtime.bind_value_range(input.id, lower, upper).unwrap();
    }
    let profile = inputs
        .iter()
        .map(|(input, data)| (input.id, data.clone().into()))
        .collect();
    runtime
        .search(
            &Default::default(),
            &Default::default(),
            &profile,
            &harness_search_options(),
        )
        .ok()?;
    let mut arena = support::allocate_arena(&runtime).unwrap();
    let mut staging = runtime.allocate_staging().unwrap();
    for (input, data) in inputs {
        runtime.upload(&mut arena, input.id, data.clone()).unwrap();
    }
    runtime.execute(arena.arena(), &mut staging).unwrap();
    Some(runtime.read_i32(&arena, output.id).unwrap())
}

fn constant(graph: &mut Graph, value: i32, n: usize) -> GraphTensor {
    graph.constant_i32(value).expand_rhs(vec![n])
}

#[test]
fn overflowing_product_is_refused() {
    // 65536 * 65536 wraps to 0, so this used to compute 100 / 0.
    let mut graph = Graph::new();
    let x = graph.iota(vec![3], |c| c[0] + 65_535);
    let out = constant(&mut graph, 100, 3).trunc_div(x * x);
    assert_eq!(run(&graph, out, &[]), None);
}

#[test]
fn overflowing_add_is_refused() {
    let mut graph = Graph::new();
    let a = constant(&mut graph, 1 << 30, 3);
    let out = constant(&mut graph, 100, 3).trunc_div(a + a + a + a);
    assert_eq!(run(&graph, out, &[]), None);
}

#[test]
fn overflowing_sum_is_refused() {
    let mut graph = Graph::new();
    let rows = graph.iota(vec![3, 4], |c| c[1] + 1_073_741_821);
    let out = constant(&mut graph, 100, 3).trunc_div(rows.sum(vec![1]));
    assert_eq!(run(&graph, out, &[]), None);
}

#[test]
fn overflowing_division_is_refused() {
    // i32::MIN / -1 is 2^31, one past i32::MAX.
    let mut graph = Graph::new();
    let a = constant(&mut graph, i32::MIN, 3);
    let b = constant(&mut graph, -1, 3);
    assert_eq!(run(&graph, a.trunc_div(b), &[]), None);
}

#[test]
fn wrapped_index_does_not_reach_gather() {
    // Mathematically arange(8); wrapped it is [0, 1, -2, -1, ...].
    let mut graph = Graph::new();
    let data = graph.iota(vec![8], |c| c[0] * 10 + 100);
    let scale = constant(&mut graph, 1 << 30, 8);
    let index = (graph.arange(8) * scale).trunc_div(scale);
    let out = data.gather_elements(index, 0);
    assert_eq!(run(&graph, out, &[]), None);
}

#[test]
fn in_range_arithmetic_still_runs() {
    let mut graph = Graph::new();
    let x = graph.iota(vec![3], |c| c[0] + 2);
    let out = constant(&mut graph, 100, 3).trunc_div(x * x);
    assert_eq!(run(&graph, out, &[]), Some(vec![25, 11, 6]));
}

#[test]
fn wrapping_mul_still_wraps() {
    let mut graph = Graph::new();
    let x = graph.iota(vec![2], |c| c[0] + 65_536);
    let out = x.wrapping_mul(x);
    let expected = vec![0, 65_537i32.wrapping_mul(65_537)];
    assert_eq!(run(&graph, out, &[]), Some(expected));
}

#[test]
fn input_arithmetic_runs_with_a_declared_range() {
    let mut graph = Graph::new();
    let ids = graph.tensor(vec![5usize], DType::Int);
    let out = ids * 3usize;
    let data = vec![0, 1, 2, 3, 4];
    assert_eq!(run(&graph, out, &[(ids, data)]), Some(vec![0, 3, 6, 9, 12]));

    // No range: ids could be any i32, so ids * 3 is not proven to fit.
    let mut runtime = CudaRuntime::load(&graph).unwrap();
    assert!(
        runtime
            .search(
                &Default::default(),
                &Default::default(),
                &Default::default(),
                &harness_search_options(),
            )
            .is_err()
    );
    assert!(runtime.bind_value_range(ids.id, 4, 0).is_err());
}

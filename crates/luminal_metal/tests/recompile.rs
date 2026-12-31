#![cfg(target_os = "macos")]
//! A second `compile` must run the new plan, not the one still installed
//! from the first call.
mod support;
use luminal::{
    dtype::DType,
    graph::Graph,
    shape::{IntExpr, SymbolBounds},
};
use luminal_metal::MetalRuntime;
use support::TestTransfers;

#[test]
fn recompiling_with_new_bounds_executes_the_new_plan() {
    let mut graph = Graph::new();
    let x = graph.tensor(vec![IntExpr::from('a'), 2.into()], DType::F32);
    let y = graph.tensor(vec![IntExpr::from('a'), 2.into()], DType::F32);
    let out = x * y + x;
    let mut runtime = MetalRuntime::load(&graph).unwrap();

    let n = 4usize;
    let dims = [('a'.into(), n)].into_iter().collect();
    let x_values: Vec<f32> = (0..n * 2).map(|i| i as f32 + 1.0).collect();
    let y_values: Vec<f32> = (0..n * 2).map(|i| 10.0 * (i as f32 + 1.0)).collect();
    let expected: Vec<f32> = x_values
        .iter()
        .zip(&y_values)
        .map(|(x, y)| x * y + x)
        .collect();

    let mut offsets = vec![];
    for upper in [8usize, 64] {
        let bounds = SymbolBounds::from_ranges([('a'.into(), (1, upper))]).unwrap();
        runtime.compile(&bounds, &dims).unwrap();
        runtime.set_dim('a', n);
        offsets.push((
            runtime.input_arena_range(x.id).unwrap().offset,
            runtime.output_arena_range(out.id).unwrap().offset,
        ));

        let mut arena = support::allocate_arena(&runtime).unwrap();
        runtime.upload(&mut arena, x.id, x_values.clone()).unwrap();
        runtime.upload(&mut arena, y.id, y_values.clone()).unwrap();
        runtime.execute(arena.buffer()).unwrap();

        assert_eq!(
            runtime.read_f32(&arena, out.id).unwrap(),
            expected,
            "output after compile with a <= {upper}"
        );
        let home = runtime.input_arena_range(x.id).unwrap();
        let x_after: Vec<f32> = arena
            .read(home.offset, home.bytes)
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|bytes| f32::from_le_bytes(*bytes))
            .collect();
        assert_eq!(x_after, x_values, "input x after compile with a <= {upper}");
    }
    // The wider bounds must actually move the buffers, or this test would
    // pass against a stale program too.
    assert_ne!(offsets[0], offsets[1], "the recompile kept every offset");
}

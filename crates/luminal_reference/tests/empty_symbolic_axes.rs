//! A padded read can have a nonempty output even when its source is empty.

use luminal::prelude::*;
use luminal::shape::{DynMap, SymbolBounds};
use luminal_reference::{ReferenceRuntime, TypedBuffer, harness_search_options};
use rustc_hash::FxHashMap;

fn values(len: usize) -> Vec<f32> {
    (0..len).map(|i| i as f32 + 1.0).collect()
}

/// Each input's extent as a function of the symbolic size.
type Inputs<'a> = &'a [(petgraph::prelude::NodeIndex, fn(usize) -> usize)];

/// Compile once, then execute the same plan at every size in
/// the range, checking each against `expected(s)`.
///
/// `inputs` maps each bound input tensor to its extent; input values are
/// `1..=extent` so expectations are exact.
fn run_every_size(
    cx: &Graph,
    symbol: char,
    range: (usize, usize),
    inputs: Inputs<'_>,
    out: petgraph::prelude::NodeIndex,
    expected: impl Fn(usize) -> Vec<f32>,
) {
    let bounds = SymbolBounds::from_ranges([(symbol.into(), range)]).unwrap();
    let profile: DynMap = [(symbol.into(), range.1)].into_iter().collect();
    let stage = |size: usize| -> FxHashMap<_, _> {
        inputs
            .iter()
            .map(|&(id, extent)| (id, TypedBuffer::F32(values(extent(size)))))
            .collect()
    };
    let mut runtime = ReferenceRuntime::load(cx).unwrap();
    runtime
        .search(
            &bounds,
            &profile,
            &stage(range.1),
            &harness_search_options(),
        )
        .unwrap();
    for size in range.0..=range.1 {
        runtime.set_dim(symbol, size);
        for &(id, extent) in inputs {
            runtime.set_data(id, values(extent(size)));
        }
        runtime
            .execute()
            .unwrap_or_else(|e| panic!("size {size}: execute failed: {e:#}"));
        let want = expected(size);
        let got = runtime.get_f32(out).unwrap();
        assert_eq!(got.len(), want.len(), "size {size}");
        for (a, b) in got.iter().zip(&want) {
            assert_eq!(a.to_bits(), b.to_bits(), "size {size}: {got:?} != {want:?}");
        }
    }
}

/// `cat([past, new], 0)` with `past: [s]`, `s` in `[0, 8]` — fails at `s = 0`.
#[test]
fn concat_with_empty_source_at_runtime() {
    let mut cx = Graph::new();
    let s = IntExpr::from('s');
    let past = cx.tensor(vec![s], DType::F32);
    let new = cx.tensor(vec![1], DType::F32);
    let out = past.concat_along(new, 0);
    run_every_size(
        &cx,
        's',
        (0, 8),
        &[(past.id, |s| s), (new.id, |_| 1)],
        out.id,
        |s| (1..=s as i64).map(|i| i as f32).chain([1.0]).collect(),
    );
}

/// `cat([x[1:], new], 0)` — a sliding cache whose slice is empty at `s = 1`
/// even though the declared range starts at 1.
#[test]
fn concat_with_empty_slice_at_runtime() {
    let mut cx = Graph::new();
    let s = IntExpr::from('s');
    let cache = cx.tensor(vec![s], DType::F32);
    let new = cx.tensor(vec![1], DType::F32);
    let out = cache
        .slice_along(IntExpr::from(1)..s, 0)
        .concat_along(new, 0);
    run_every_size(
        &cx,
        's',
        (1, 8),
        &[(cache.id, |s| s), (new.id, |_| 1)],
        out.id,
        |s| (2..=s as i64).map(|i| i as f32).chain([1.0]).collect(),
    );
}

/// The fill must keep its sign even when the entire output is padding.
#[test]
fn pad_with_empty_source_at_runtime() {
    let mut cx = Graph::new();
    let s = IntExpr::from('s');
    let cache = cx.tensor(vec![s], DType::F32);
    let out = cache
        .slice_along(IntExpr::from(1)..s, 0)
        .pad_along(0, 1, 0, -0.0);
    run_every_size(&cx, 's', (1, 8), &[(cache.id, |s| s)], out.id, |s| {
        (2..=s as i64).map(|i| i as f32).chain([-0.0]).collect()
    });
}

#[test]
fn empty_right_operand_on_inner_axis() {
    let mut cx = Graph::new();
    let s = IntExpr::from('s');
    let left = cx.tensor(vec![2, 1], DType::F32);
    let right = cx.tensor(vec![2.into(), s], DType::F32);
    let out = left.concat_along(right, 1);
    run_every_size(
        &cx,
        's',
        (0, 4),
        &[(left.id, |_| 2), (right.id, |n| 2 * n)],
        out.id,
        |n| {
            let rhs = values(2 * n);
            [vec![1.], rhs[..n].to_vec(), vec![2.], rhs[n..].to_vec()].concat()
        },
    );
}

#[test]
fn saved_plan_pads_an_empty_axis_with_the_requested_fill() {
    use luminal_reference::{ReferenceBindings, runtime::DEFAULT_MEMORY_BUDGET_BYTES};
    let mut cx = Graph::new();
    let x = cx.tensor(vec![IntExpr::from('s')], DType::F32);
    let out = x.pad_along(1, 1, 0, 7.);
    let output = ReferenceBindings::leaves(&cx.logical).outputs()[0].buffer;
    let mut rt = ReferenceRuntime::load(&cx).unwrap();
    rt.search(
        &SymbolBounds::from_ranges([('s'.into(), (0, 4))]).unwrap(),
        &[('s'.into(), 2)].into_iter().collect(),
        &[(x.id, TypedBuffer::F32(vec![1., 2.]))]
            .into_iter()
            .collect(),
        &harness_search_options(),
    )
    .unwrap();
    let bytes = rt.serialize_compiled(&[x.id], &[output]).unwrap();
    let mut loaded = ReferenceRuntime::default();
    loaded
        .deserialize_compiled(&bytes, &[x.id], &[out.id], DEFAULT_MEMORY_BUDGET_BYTES)
        .unwrap();
    for n in [0, 3, 0] {
        loaded.set_dim('s', n);
        loaded.set_data(x.id, values(n));
        loaded.execute().unwrap();
        assert_eq!(
            loaded.get_f32(out.id).unwrap(),
            &[vec![7.], values(n), vec![7.]].concat()
        );
    }
}

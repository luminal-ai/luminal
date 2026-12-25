//! Dynamic pad/concat over an axis that is EMPTY at run time: the declared
//! range admits the size, the clamped source view's `min(coord, dim - 1)`
//! index is -1, and the materialize kernel must treat a view of an empty
//! parent as unread rather than indexing it.

use luminal::prelude::*;
use luminal::shape::{DynMap, SymbolBounds};
use luminal_reference::{ReferenceRuntime, TypedBuffer, harness_search_options};
use rustc_hash::FxHashMap;

fn values(len: usize) -> Vec<f32> {
    (0..len).map(|i| i as f32 + 1.0).collect()
}

/// Each input's extent as a function of the symbolic size.
type Inputs<'a> = &'a [(petgraph::prelude::NodeIndex, fn(usize) -> usize)];

/// Compile once under `bounds`, then execute the SAME plan at every size in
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
        assert_eq!(got, want.as_slice(), "size {size}: {got:?} != {want:?}");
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

/// `F.pad(x[1:], (0,0,0,1))` — pad the (possibly empty) slice by one fill on
/// the right; the range excludes 0 yet `x[1:]` is empty at `s = 1`.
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

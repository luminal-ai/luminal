//! CL-2 fidelity battery (`device` feature only): every graph runs on
//! BOTH executors — the reference host runtime and the CUDA device —
//! from the same search options and inputs, and outputs must agree to
//! tight tolerance. This exercises the CL-1b expression codegen
//! (iota, materialize via slice/pad movement, gather, scatter) plus
//! the elementwise/reduce core.
#![cfg(feature = "device")]

mod support;
use luminal::dtype::DType;
use luminal::graph::Graph;
use luminal::prelude::{FxHashMap, NodeIndex};
use luminal::shape::IntExpr;
use luminal::shape::SliceRange;
use luminal_cuda_lite::CudaRuntime;
use luminal_cuda_lite::HostBuffer;
use luminal_reference::TypedBuffer;
#[cfg(feature = "device")]
use support::TestTransfers;

/// Read the device output DENSELY through its RETURNED LAYOUT
/// (escape-and-disclose + the corrected contract, 2026-08-31): a
/// view-elected output returns its BACKING buffer's bytes (possibly
/// parent-sized) plus the elected layout `L`, and the honest comparison
/// EVALUATES that layout at each coordinate. The hop-chain walker is
/// gone with the hop machinery; the reader is this runtime evaluating
/// its OWN vocabulary (`layouts::dense_f32`). A dense election evaluates
/// the identity, so this stays the universal readback.
fn walked_dense(rt: &CudaRuntime, arena_rt: &support::Allocation, out: NodeIndex) -> Vec<f32> {
    let (data, binding) = rt
        .download(arena_rt, out)
        .expect("escape-and-disclose fetch");
    let bytes = data
        .as_f32()
        .unwrap_or_else(|err| panic!("output is not f32: {err}"));
    // The value's shape and read path both come from the RETURNED
    // LAYOUT; there is no `dims` field and no hop chain any more.
    luminal_cuda_lite::layouts::dense_f32(&bytes, &binding.layout)
        .expect("the returned layout reads dense over its backing buffer")
}

fn run_both(cx: &Graph, inputs: &[(NodeIndex, Vec<f32>)], out: NodeIndex) -> (Vec<f32>, Vec<f32>) {
    // Reference side.
    let staged: Vec<(NodeIndex, TypedBuffer)> = inputs
        .iter()
        .map(|(id, v)| (*id, v.clone().into()))
        .collect();
    let reference = luminal_reference::harness::run_reference(cx, &staged);
    let want = reference.get_f32(out).expect("reference output").clone();

    // Device side.
    let mut rt = CudaRuntime::load(cx).expect("cuda load");
    // THE TWO RUNTIMES TAKE DIFFERENT HOST PAYLOADS (ruling D4,
    // 2026-09-03): the reference side stages `TypedBuffer` (its kernels
    // read typed slices), the CL side `HostBuffer` (bytes plus a dtype
    // tag, ready for an H2D copy). Same numbers, staged twice.
    let data: FxHashMap<NodeIndex, HostBuffer> = inputs
        .iter()
        .map(|(id, v)| (*id, v.clone().into()))
        .collect();
    rt.search(
        &Default::default(),
        &Default::default(),
        &data,
        &luminal_cuda_lite::harness_search_options(),
    )
    .expect("cuda search");
    let mut arena_rt = support::allocate_arena(&rt).expect("allocate execution arena");
    let mut staging_arena_rt = rt.allocate_staging().expect("allocate execution arena");
    for (id, v) in inputs {
        rt.upload(&mut arena_rt, *id, v.clone()).unwrap();
    }
    rt.execute(arena_rt.arena(), &mut staging_arena_rt)
        .expect("device execute");
    let got = walked_dense(&rt, &arena_rt, out);
    (want, got)
}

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
fn elementwise_chain() {
    let mut cx = Graph::new();
    let a = cx.tensor(vec![2usize, 3usize], DType::F32);
    let b = cx.tensor(vec![2usize, 3usize], DType::F32);
    let out = ((a + b) * a).sqrt().exp();
    let (want, got) = run_both(
        &cx,
        &[
            (a.id, vec![1.0, 2., 3., 4., 5., 6.]),
            (b.id, vec![0.5, 1., 1.5, 2., 2.5, 3.]),
        ],
        out.id,
    );
    assert_close(&want, &got, "elementwise chain");
}

#[test]
fn reduce_and_broadcast() {
    let mut cx = Graph::new();
    let a = cx.tensor(vec![3usize, 4usize], DType::F32);
    // Softmax-ish: exp(x) / sum(exp(x)) over the last axis.
    let e = a.exp();
    let out = e / e.sum(vec![1]).expand_dim(1, 4);
    let (want, got) = run_both(
        &cx,
        &[(a.id, (0..12).map(|i| i as f32 * 0.25).collect())],
        out.id,
    );
    assert_close(&want, &got, "softmax-ish");
}

#[test]
fn movement_materialize() {
    let mut cx = Graph::new();
    let a = cx.tensor(vec![4usize, 5usize], DType::F32);
    // slice + pad => index-map materialize territory.
    let out = a
        .slice(vec![(1..3).bounds(), (1..4).bounds()])
        .pad(vec![(1usize, 0usize), (0usize, 2usize)], 0.);
    let (want, got) = run_both(&cx, &[(a.id, (0..20).map(|i| i as f32).collect())], out.id);
    assert_close(&want, &got, "slice+pad materialize");
}

#[test]
fn iota_arange() {
    let mut cx = Graph::new();
    let idx = cx.arange(6usize);
    let a = cx.tensor(vec![6usize], DType::F32);
    let out = a * idx.cast(luminal::dtype::DType::F32);
    let (want, got) = run_both(&cx, &[(a.id, vec![2.0; 6])], out.id);
    assert_close(&want, &got, "arange*x");
}

#[test]
fn gather_rows() {
    let mut cx = Graph::new();
    let table = cx.tensor(vec![5usize, 3usize], DType::F32);
    let rows = cx.arange(2usize); // rows 0 and 1
    let out = table.gather1d(rows);
    let (want, got) = run_both(
        &cx,
        &[(table.id, (0..15).map(|i| i as f32).collect())],
        out.id,
    );
    assert_close(&want, &got, "gather1d");
}

#[test]
fn scatter_write() {
    let mut cx = Graph::new();
    let init = cx.tensor(vec![6usize], DType::F32);
    let src = cx.tensor(vec![2usize], DType::F32);
    let coords = cx.arange(2usize); // write positions 0 and 1
    let out = init.scatter(&[coords], src);
    let (want, got) = run_both(
        &cx,
        &[(init.id, vec![10.0; 6]), (src.id, vec![-1.0, -2.0])],
        out.id,
    );
    assert_close(&want, &got, "scatter");
}

/// Scan results are integers in f32 here, so both the reference and the
/// device must hit them exactly: a fused or reassociated fold would not.
fn assert_exact_both(want: &[f32], got: &[f32], expected: &[f32], what: &str) {
    assert_eq!(want, expected, "{what}: reference diverges from the fact");
    assert_eq!(got, expected, "{what}: device diverges from the fact");
}

#[test]
fn cumsum_rank1() {
    let mut cx = Graph::new();
    let a = cx.tensor(vec![4usize], DType::F32);
    let out = a.cumsum(vec![0]);
    let (want, got) = run_both(&cx, &[(a.id, vec![1.0, 2., 3., 4.])], out.id);
    assert_exact_both(&want, &got, &[1.0, 3., 6., 10.], "cumsum [1,2,3,4]");
}

#[test]
fn cumprod_carries_signs() {
    let mut cx = Graph::new();
    let a = cx.tensor(vec![4usize], DType::F32);
    let out = a.cumprod(vec![0]);
    let (want, got) = run_both(&cx, &[(a.id, vec![-1.0, 2., -3., 4.])], out.id);
    assert_exact_both(&want, &got, &[-1.0, -2., 6., 24.], "cumprod [-1,2,-3,4]");
}

#[test]
fn cummax_is_the_running_maximum() {
    let mut cx = Graph::new();
    let a = cx.tensor(vec![8usize], DType::F32);
    let out = a.cummax(vec![0]);
    let (want, got) = run_both(
        &cx,
        &[(a.id, vec![-5.0, -3., -9., -1., -7., -2., -8., -4.])],
        out.id,
    );
    assert_exact_both(
        &want,
        &got,
        &[-5.0, -3., -3., -1., -1., -1., -1., -1.],
        "cummax [-5,-3,-9,-1,-7,-2,-8,-4]",
    );
}

#[test]
fn prod_along_rows() {
    let mut cx = Graph::new();
    let a = cx.tensor(vec![2usize, 2usize], DType::F32);
    let out = a.prod(vec![1]);
    let (want, got) = run_both(&cx, &[(a.id, vec![-2.0, 3., -2., -3.])], out.id);
    assert_exact_both(&want, &got, &[-6.0, 6.], "prod over rows");
}

/// Axis 0 of a rank-2 value exercises the kernel's outer/inner split: the
/// scanned axis is not the innermost, so each thread strides by the row.
#[test]
fn cumsum_along_the_outer_axis() {
    let mut cx = Graph::new();
    let a = cx.tensor(vec![3usize, 2usize], DType::F32);
    let out = a.cumsum(vec![0]);
    let (want, got) = run_both(&cx, &[(a.id, vec![1.0, 2., 3., 4., 5., 6.])], out.id);
    assert_exact_both(
        &want,
        &got,
        &[1.0, 2., 4., 6., 9., 12.],
        "cumsum along axis 0",
    );
}

/// The scanned axis is the outer one, so each thread strides by the row.
#[test]
fn cummax_along_the_outer_axis() {
    let mut cx = Graph::new();
    let a = cx.tensor(vec![3usize, 2usize], DType::F32);
    let out = a.cummax(vec![0]);
    let (want, got) = run_both(&cx, &[(a.id, vec![-1.0, 6., 3., -2., 2., 5.])], out.id);
    assert_exact_both(
        &want,
        &got,
        &[-1.0, 6., 3., 6., 3., 6.],
        "cummax along axis 0",
    );
}

/// All-negative integers separate a correct identity from a zero or a
/// converted float one: any seed above the inputs would reach the output.
#[test]
fn int_cummax_over_negatives() {
    let input = vec![-7i32, -9, -3, -5];
    let mut cx = Graph::new();
    let a = cx.tensor(vec![4usize], DType::Int);
    let out = a.cummax(vec![0]);
    let mut rt = CudaRuntime::load(&cx).expect("device load");
    let data: FxHashMap<NodeIndex, HostBuffer> =
        [(a.id, input.clone().into())].into_iter().collect();
    rt.search(
        &Default::default(),
        &Default::default(),
        &data,
        &luminal_cuda_lite::harness_search_options(),
    )
    .expect("device search");
    let mut arena = support::allocate_arena(&rt).expect("allocate execution arena");
    rt.upload(&mut arena, a.id, input).expect("upload input");
    let mut staging = rt.allocate_staging().expect("dimension staging");
    rt.execute(arena.arena(), &mut staging)
        .expect("device execute");
    assert_eq!(rt.read_i32(&arena, out.id).unwrap(), vec![-7, -7, -3, -3]);
}

/// Exact equality position by position, where a NaN in `expected` demands a
/// NaN on both sides.
fn assert_exact_both_with_nan(want: &[f32], got: &[f32], expected: &[f32], what: &str) {
    assert_eq!(want.len(), expected.len(), "{what}: reference length");
    assert_eq!(got.len(), expected.len(), "{what}: device length");
    for (i, e) in expected.iter().enumerate() {
        if e.is_nan() {
            assert!(
                want[i].is_nan(),
                "{what}: reference element {i} is {} not NaN",
                want[i]
            );
            assert!(
                got[i].is_nan(),
                "{what}: device element {i} is {} not NaN",
                got[i]
            );
        } else {
            assert_eq!(want[i], *e, "{what}: reference element {i}");
            assert_eq!(got[i], *e, "{what}: device element {i}");
        }
    }
}

/// `max` is IEEE 754-2019 `maximum`: a NaN in a slice is that slice's maximum.
#[test]
fn max_propagates_nan() {
    let mut cx = Graph::new();
    let a = cx.tensor(vec![2usize, 2usize], DType::F32);
    let out = a.max(vec![1]);
    let (want, got) = run_both(&cx, &[(a.id, vec![1.0, f32::NAN, 3., 2.])], out.id);
    assert_exact_both_with_nan(&want, &got, &[f32::NAN, 3.0], "max over rows with a NaN");
}

/// Reductions over the innermost axis fold each output across a group of
/// warp lanes. The shapes cover a single element, groups with idle lanes
/// (extents 3 and 33), a full warp, a long tail (extent 1000), and a last
/// block whose outputs are partly out of range (300 rows). Every value is a
/// multiple of 1/8 and every partial sum fits in the f32 significand, so the
/// sum is exact in any association order and is compared exactly.
#[test]
fn innermost_reductions_across_lane_groups() {
    for (rows, extent) in [
        (5usize, 1usize),
        (5, 3),
        (7, 32),
        (9, 33),
        (300, 7),
        (2, 1000),
    ] {
        let values: Vec<f32> = (0..rows * extent)
            .map(|i| ((i * 37 % 101) as f32 - 50.) / 8.)
            .collect();
        let expected_sum: Vec<f32> = values.chunks(extent).map(|row| row.iter().sum()).collect();
        let mut cx = Graph::new();
        let a = cx.tensor(vec![rows, extent], DType::F32);
        let out = a.sum(vec![1]);
        let (want, got) = run_both(&cx, &[(a.id, values.clone())], out.id);
        assert_exact_both(
            &want,
            &got,
            &expected_sum,
            &format!("sum of {rows}x{extent}"),
        );

        // Put a NaN in every third row, at a lane other than lane 0.
        let mut with_nan = values;
        for row in (0..rows).step_by(3) {
            with_nan[row * extent + (row * 7 + 1) % extent] = f32::NAN;
        }
        let expected_max: Vec<f32> = with_nan
            .chunks(extent)
            .map(|row| {
                if row.iter().any(|v| v.is_nan()) {
                    f32::NAN
                } else {
                    row.iter().copied().fold(f32::NEG_INFINITY, f32::max)
                }
            })
            .collect();
        let mut cx = Graph::new();
        let a = cx.tensor(vec![rows, extent], DType::F32);
        let out = a.max(vec![1]);
        let (want, got) = run_both(&cx, &[(a.id, with_nan)], out.id);
        assert_exact_both_with_nan(
            &want,
            &got,
            &expected_max,
            &format!("max of {rows}x{extent}"),
        );
    }
}

/// Reductions over an axis that is not innermost, with few outputs, split
/// each output's axis across slices of a block. The `[outer, extent, inner]`
/// shapes cover 32 slices for three outputs (most of the block's columns
/// out of range), idle slices (extent 5 under 8 slices), blocks whose
/// outputs span two outer indices (`inner` 70 under 16 columns), two
/// slices, and enough outputs (5000) for one thread each. Values and sums
/// are exact in any order, as above.
#[test]
fn strided_reductions_across_slices() {
    for (outer, extent, inner) in [
        (1usize, 1000usize, 3usize),
        (1, 5, 64),
        (4, 300, 70),
        (1, 2, 4096),
        (1, 7, 5000),
    ] {
        // The index-order fold of each output, with NaN propagation for max.
        let expected = |data: &[f32], max: bool| -> Vec<f32> {
            let mut out = Vec::with_capacity(outer * inner);
            for o in 0..outer {
                for i in 0..inner {
                    let column = (0..extent).map(|r| data[(o * extent + r) * inner + i]);
                    out.push(if !max {
                        column.sum()
                    } else if column.clone().any(f32::is_nan) {
                        f32::NAN
                    } else {
                        column.fold(f32::NEG_INFINITY, f32::max)
                    });
                }
            }
            out
        };
        let shape = format!("{outer}x{extent}x{inner}");
        let values: Vec<f32> = (0..outer * extent * inner)
            .map(|i| ((i * 37 % 101) as f32 - 50.) / 8.)
            .collect();
        let mut cx = Graph::new();
        let a = cx.tensor(vec![outer, extent, inner], DType::F32);
        let out = a.sum(vec![1]);
        let (want, got) = run_both(&cx, &[(a.id, values.clone())], out.id);
        assert_exact_both(
            &want,
            &got,
            &expected(&values, false),
            &format!("sum of {shape}"),
        );

        // Put a NaN in every third output, at varying reduced positions.
        let mut with_nan = values;
        for o in 0..outer {
            for i in (0..inner).step_by(3) {
                let r = (i * 7 + 1) % extent;
                with_nan[(o * extent + r) * inner + i] = f32::NAN;
            }
        }
        let mut cx = Graph::new();
        let a = cx.tensor(vec![outer, extent, inner], DType::F32);
        let out = a.max(vec![1]);
        let (want, got) = run_both(&cx, &[(a.id, with_nan.clone())], out.id);
        assert_exact_both_with_nan(
            &want,
            &got,
            &expected(&with_nan, true),
            &format!("max of {shape}"),
        );
    }
}

/// Search and run `cx` on the device with one input, and download `out`.
fn run_device(cx: &Graph, input: NodeIndex, data: HostBuffer, out: NodeIndex) -> HostBuffer {
    let mut rt = CudaRuntime::load(cx).expect("device load");
    let inputs: FxHashMap<NodeIndex, HostBuffer> = [(input, data.clone())].into_iter().collect();
    rt.search(
        &Default::default(),
        &Default::default(),
        &inputs,
        &luminal_cuda_lite::harness_search_options(),
    )
    .expect("device search");
    let mut arena = support::allocate_arena(&rt).expect("allocate execution arena");
    rt.upload(&mut arena, input, data).expect("upload input");
    let mut staging = rt.allocate_staging().expect("dimension staging");
    rt.execute(arena.arena(), &mut staging)
        .expect("device execute");
    rt.download(&arena, out).expect("download output").0
}

/// Integer sums wrap, and wrapping addition is associative, so a sum split
/// across slices equals the index-order wrapping sum exactly.
#[test]
fn int_strided_sum_across_slices_wraps() {
    let (extent, inner) = (600usize, 5usize);
    let input: Vec<i32> = (0..extent * inner)
        .map(|i| i32::MAX - (i as i32 * 7919) % 1000)
        .collect();
    let expected: Vec<i32> = (0..inner)
        .map(|i| (0..extent).fold(0i32, |acc, r| acc.wrapping_add(input[r * inner + i])))
        .collect();
    let mut cx = Graph::new();
    let a = cx.tensor(vec![extent, inner], DType::Int);
    let out = a.sum(vec![0]);
    let got = run_device(&cx, a.id, input.into(), out.id);
    assert_eq!(got.as_i32().unwrap(), expected);
}

/// A 16-bit maximum also splits across slices, keeping its partial values
/// in shared memory of its own type.
#[test]
fn half_strided_max_across_slices() {
    let (extent, inner) = (300usize, 6usize);
    // Multiples of 1/8 below 7 in magnitude: exact in F16 and BF16.
    let mut values: Vec<f32> = (0..extent * inner)
        .map(|i| ((i * 37 % 101) as f32 - 50.) / 8.)
        .collect();
    // Six outputs take 32 slices. Give output `i` a unique maximum in slice
    // `i + 1`, so each maximum has to cross shared memory.
    let expected: Vec<f32> = (0..inner).map(|i| 7. + i as f32 / 8.).collect();
    for (i, &max) in expected.iter().enumerate() {
        values[(64 + i + 1) * inner + i] = max;
    }
    for (dtype, plan_dtype) in [
        (DType::F16, luminal::dtype::PlanDtype::F16),
        (DType::Bf16, luminal::dtype::PlanDtype::Bf16),
    ] {
        let bytes: Vec<u8> = values
            .iter()
            .flat_map(|&v| match dtype {
                DType::F16 => half::f16::from_f32(v).to_bits().to_ne_bytes(),
                _ => half::bf16::from_f32(v).to_bits().to_ne_bytes(),
            })
            .collect();
        let mut cx = Graph::new();
        let a = cx.tensor(vec![extent, inner], dtype);
        let out = a.max(vec![0]).cast(DType::F32);
        let data = HostBuffer::new(plan_dtype, bytes).unwrap();
        let got = run_device(&cx, a.id, data, out.id);
        assert_eq!(got.as_f32().unwrap(), expected, "{dtype:?}");
    }
}

/// Once the running maximum meets a NaN it stays NaN.
#[test]
fn cummax_propagates_nan() {
    let mut cx = Graph::new();
    let a = cx.tensor(vec![4usize], DType::F32);
    let out = a.cummax(vec![0]);
    let (want, got) = run_both(&cx, &[(a.id, vec![1.0, f32::NAN, 2., 3.])], out.id);
    assert_exact_both_with_nan(
        &want,
        &got,
        &[1.0, f32::NAN, f32::NAN, f32::NAN],
        "cummax after a NaN",
    );
}

/// Scan loops and row strides use the live dimension while storage covers the
/// entire declared domain. The test owns and reuses that device allocation.
#[test]
fn scan_chain_runs_across_one_declared_domain() {
    let mut graph = Graph::new();
    let x = graph.tensor(vec![IntExpr::from('n'), 2.into()], DType::F32);
    let out = x.cumsum(vec![0]).cumprod(vec![0]).cummax(vec![0]);
    let bounds = luminal::shape::SymbolBounds::from_ranges([('n'.into(), (1, 6))]).unwrap();
    let dims = [('n'.into(), 3)].into_iter().collect();
    let data = [(x.id, HostBuffer::from([-1f32, 2.].repeat(3)))]
        .into_iter()
        .collect();
    let mut rt = CudaRuntime::load(&graph).unwrap();
    rt.search(
        &bounds,
        &dims,
        &data,
        &luminal_cuda_lite::harness_search_options(),
    )
    .unwrap();
    let mut arena = support::allocate_arena(&rt).unwrap();
    let mut staging = rt.allocate_staging().unwrap();
    for extent in [1, 6, 2, 5] {
        let input = [-1f32, 2.].repeat(extent);
        let mut sum = [0f32; 2];
        let mut prod = [1f32; 2];
        let mut max = [f32::NEG_INFINITY; 2];
        let mut expected = Vec::new();
        for row in input.as_chunks::<2>().0 {
            for col in 0..2 {
                sum[col] += row[col];
                prod[col] *= sum[col];
                max[col] = max[col].max(prod[col]);
                expected.push(max[col]);
            }
        }
        rt.set_dim('n', extent);
        rt.upload(&mut arena, x.id, input).unwrap();
        rt.execute(arena.arena(), &mut staging).unwrap();
        assert_eq!(walked_dense(&rt, &arena, out.id), expected);
    }
}

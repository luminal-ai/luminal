#![cfg(target_os = "macos")]
//! Boolean, encoding-bit, wrapping-integer and direct float operations must
//! give the reference backend's results on device.

mod support;

use half::f16;
use luminal::dtype::{DType, PlanDtype};
use luminal::graph::Graph;
use luminal::prelude::{CompactSnapshotExt, FxHashMap, GraphTensor};
use luminal::shape::{IntExpr, SymbolBounds};
use luminal_metal::ops::metal_matchers;
use luminal_metal::{HostBuffer, MetalBindings, MetalRuntime, harness_search_options};
use luminal_reference::{ReferenceRuntime, TypedBuffer, harness::run_reference};
use rand::{Rng, SeedableRng, rngs::StdRng};
use support::TestTransfers;

fn halves(values: Vec<f16>) -> HostBuffer {
    let bytes = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
    HostBuffer::new(PlanDtype::F16, bytes).unwrap()
}

fn as_halves(data: &HostBuffer) -> Vec<f16> {
    assert_eq!(data.dtype, PlanDtype::F16);
    let (values, rest) = data.bytes.as_chunks::<2>();
    assert!(rest.is_empty());
    values.iter().map(|v| f16::from_ne_bytes(*v)).collect()
}

fn typed(data: &HostBuffer) -> TypedBuffer {
    match data.dtype {
        PlanDtype::F32 => data.as_f32().unwrap().into(),
        PlanDtype::F16 => as_halves(data).into(),
        PlanDtype::Int => data.as_i32().unwrap().into(),
        PlanDtype::Int64 => data.as_i64().unwrap().into(),
        PlanDtype::Bool8 => TypedBuffer::bool8(data.bytes.clone()).unwrap(),
        other => panic!("no reference payload for {other:?}"),
    }
}

fn reference_output(rt: &ReferenceRuntime, out: GraphTensor) -> HostBuffer {
    match out.dtype {
        DType::F32 => rt.get_f32(out.id).unwrap().clone().into(),
        DType::F16 => halves(rt.get_f16(out.id).unwrap().clone()),
        DType::Int => rt.get_i32(out.id).unwrap().clone().into(),
        DType::I64 => rt.get_i64(out.id).unwrap().clone().into(),
        DType::Bool => HostBuffer::bool8(rt.get_bool8(out.id).unwrap().clone()).unwrap(),
        other => panic!("no reference readback for {other:?}"),
    }
}

fn search(graph: &Graph, inputs: &[(GraphTensor, HostBuffer)]) -> anyhow::Result<MetalRuntime> {
    let data: FxHashMap<_, _> = inputs.iter().map(|(x, v)| (x.id, v.clone())).collect();
    let mut rt = MetalRuntime::load(graph)?;
    rt.search(
        &Default::default(),
        &Default::default(),
        &data,
        &harness_search_options(),
    )?;
    Ok(rt)
}

/// `(reference, device)` for every output.
fn run_both(
    graph: &Graph,
    inputs: &[(GraphTensor, HostBuffer)],
    outputs: &[GraphTensor],
) -> Vec<(HostBuffer, HostBuffer)> {
    let staged: Vec<_> = inputs.iter().map(|(x, v)| (x.id, typed(v))).collect();
    let reference = run_reference(graph, &staged);
    let mut rt = search(graph, inputs).expect("metal search");
    let mut arena = support::allocate_arena(&rt).unwrap();
    for (x, v) in inputs {
        rt.upload(&mut arena, x.id, v.clone()).unwrap();
    }
    rt.execute(arena.buffer()).unwrap();
    outputs
        .iter()
        .map(|&out| {
            let (device, _) = rt.download(&arena, out.id).unwrap();
            (reference_output(&reference, out), device)
        })
        .collect()
}

fn assert_same_bytes(
    graph: &Graph,
    inputs: &[(GraphTensor, HostBuffer)],
    outputs: &[(&str, GraphTensor)],
) {
    let tensors: Vec<_> = outputs.iter().map(|(_, out)| *out).collect();
    for ((name, _), (want, got)) in outputs.iter().zip(run_both(graph, inputs, &tensors)) {
        assert!(!want.is_empty(), "{name} compared nothing");
        assert_eq!(got.bytes, want.bytes, "{name}");
    }
}

/// Representable values between two floats; a NaN equals only another NaN.
fn ulps(a: f32, b: f32) -> u64 {
    if a.is_nan() || b.is_nan() {
        return if a.is_nan() && b.is_nan() {
            0
        } else {
            u64::MAX
        };
    }
    let ordered = |v: f32| {
        let magnitude = i64::from(v.to_bits() & 0x7fff_ffff);
        if v.is_sign_negative() {
            -magnitude
        } else {
            magnitude
        }
    };
    ordered(a).abs_diff(ordered(b))
}

fn assert_same_halves(name: &str, inputs: &[f16], want: &HostBuffer, got: &HostBuffer) {
    let (want, got) = (as_halves(want), as_halves(got));
    assert_eq!(want.len(), inputs.len());
    for ((x, want), got) in inputs.iter().zip(want).zip(got) {
        assert!(
            want.to_bits() == got.to_bits() || (want.is_nan() && got.is_nan()),
            "{name}({x:e}): reference {want:e}, device {got:e}"
        );
    }
}

fn every_half() -> Vec<f16> {
    (0..=u16::MAX).map(f16::from_bits).collect()
}

fn random_bools(rng: &mut StdRng, n: usize) -> HostBuffer {
    HostBuffer::bool8((0..n).map(|_| rng.random_range(0..2)).collect()).unwrap()
}

#[test]
fn boolean_algebra_reads_dense_permuted_and_broadcast_operands() {
    let mut g = Graph::new();
    let a = g.tensor(vec![3, 5], DType::Bool);
    let b = g.tensor(vec![5, 3], DType::Bool);
    let row = g.tensor(vec![5], DType::Bool);
    let turned = b.permute(vec![1, 0]);
    let repeated = row.expand_dim(0, 3);
    let outputs = [
        ("and", a.logical_and(turned)),
        ("or", a.logical_or(turned)),
        ("not", a.logical_not()),
        ("and broadcast", turned.logical_and(repeated)),
        ("or broadcast", repeated.logical_or(a)),
        ("not permuted", turned.logical_not()),
    ];
    let mut rng = StdRng::seed_from_u64(1);
    let inputs = [(a, 15), (b, 15), (row, 5)].map(|(x, n)| (x, random_bools(&mut rng, n)));
    assert_same_bytes(&g, &inputs, &outputs);
}

#[test]
fn boolean_algebra_accepts_comparisons() {
    let mut g = Graph::new();
    let x = g.tensor(vec![4], DType::F32);
    let y = g.tensor(vec![4], DType::F32);
    let ordered = x.lt(y).logical_or(y.lt(x));
    let outputs = [
        ("ordered", ordered.cast(DType::Int)),
        ("unordered", ordered.logical_not().cast(DType::Int)),
    ];
    let inputs = [
        (x, vec![1., 2., f32::NAN, 4.].into()),
        (y, vec![2., 2., 3., -4.].into()),
    ];
    assert_same_bytes(&g, &inputs, &outputs);
}

#[test]
fn bits_round_trip_preserves_every_encoding() {
    let mut g = Graph::new();
    let i = g.tensor(vec![4], DType::Int);
    let l = g.tensor(vec![4], DType::I64);
    let f = g.tensor(vec![6], DType::F32);
    let h = g.tensor(vec![4], DType::F16);
    let b = g.tensor(vec![3], DType::Bool);
    let invert = |x: GraphTensor| x.bits_to_bools().logical_not().bools_to_bits(x.dtype);
    let outputs = [
        ("i32 bits", i.bits_to_bools()),
        ("i32 inverted", invert(i)),
        ("i64 bits", l.bits_to_bools()),
        ("i64 inverted", invert(l)),
        ("f32 bits", f.bits_to_bools()),
        ("f32", f.bits_to_bools().bools_to_bits(DType::F32)),
        ("f32 as i32", f.bits_to_bools().bools_to_bits(DType::Int)),
        ("f16", h.bits_to_bools().bools_to_bits(DType::F16)),
        ("bool", b.bits_to_bools()),
    ];
    // Signed zeros, infinities, NaN payloads and subnormals are encodings here.
    let floats = [
        0x8000_0000,
        0x7f80_0000,
        0xff80_0000,
        0x7fc0_1234,
        1,
        0x007f_ffff,
    ];
    let inputs = [
        (i, vec![i32::MIN, -1, 0x1234_5678, i32::MAX].into()),
        (
            l,
            vec![i64::MIN, -1, 0x0123_4567_89ab_cdef, i64::MAX].into(),
        ),
        (f, floats.map(f32::from_bits).to_vec().into()),
        (
            h,
            halves([0x8000, 0x7e55, 1, 0xfbff].map(f16::from_bits).to_vec()),
        ),
        (b, HostBuffer::bool8(vec![1, 0, 1]).unwrap()),
    ];
    assert_same_bytes(&g, &inputs, &outputs);
}

#[test]
fn bit_conversions_read_noncontiguous_inputs() {
    let mut g = Graph::new();
    let x = g.tensor(vec![4, 3], DType::Int);
    let row = g.tensor(vec![3], DType::Int);
    let bits = g.tensor(vec![32, 5], DType::Bool);
    let outputs = [
        ("permuted unpack", x.permute(vec![1, 0]).bits_to_bools()),
        ("broadcast unpack", row.expand_dim(0, 2).bits_to_bools()),
        (
            "permuted pack",
            bits.permute(vec![1, 0]).bools_to_bits(DType::Int),
        ),
        (
            "sliced pack",
            x.bits_to_bools()
                .slice_along(8..24, 2)
                .bools_to_bits(DType::F16)
                .bits_to_bools(),
        ),
        (
            "two words per row",
            x.permute(vec![1, 0])
                .bits_to_bools()
                .merge_dims(1, 2)
                .bools_to_bits(DType::I64),
        ),
    ];
    let mut rng = StdRng::seed_from_u64(2);
    let inputs = [
        (
            x,
            (0..12).map(|_| rng.random()).collect::<Vec<i32>>().into(),
        ),
        (row, vec![i32::MIN, 0x0f0f_00ff, -2].into()),
        (bits, random_bools(&mut rng, 160)),
    ];
    assert_same_bytes(&g, &inputs, &outputs);
}

#[test]
fn scalar_unpack_gains_a_bit_axis() {
    let mut g = Graph::new();
    let x = g.tensor(Vec::<usize>::new(), DType::Int);
    let outputs = [
        ("bits", x.bits_to_bools()),
        ("packed", x.bits_to_bools().bools_to_bits(DType::Int)),
    ];
    assert_same_bytes(&g, &[(x, vec![0x5a00_ff01].into())], &outputs);
}

/// The signed limits, then random values over the full range.
fn wide_i32(rng: &mut StdRng, n: usize) -> HostBuffer {
    let mut values = vec![i32::MAX, i32::MAX, i32::MIN, -1, i32::MIN, 1];
    values.resize_with(n, || rng.random());
    values.into()
}

fn wide_i64(rng: &mut StdRng, n: usize) -> HostBuffer {
    let mut values = vec![i64::MAX, i64::MAX, i64::MIN, -1, i64::MIN, 1];
    values.resize_with(n, || rng.random());
    values.into()
}

fn check_wrapping_binary(dtype: DType, wide: fn(&mut StdRng, usize) -> HostBuffer) {
    let mut g = Graph::new();
    let a = g.tensor(vec![3, 4], dtype);
    let b = g.tensor(vec![4, 3], dtype);
    let row = g.tensor(vec![4], dtype);
    let turned = b.permute(vec![1, 0]);
    let repeated = row.expand_dim(0, 3);
    let outputs = [
        ("add doubled", a.wrapping_add(a)),
        ("mul squared", a.wrapping_mul(a)),
        ("add permuted", a.wrapping_add(turned)),
        ("mul permuted", a.wrapping_mul(turned)),
        ("add broadcast", turned.wrapping_add(repeated)),
        ("mul broadcast", repeated.wrapping_mul(a)),
    ];
    let mut rng = StdRng::seed_from_u64(3);
    let inputs = [(a, 12), (b, 12), (row, 4)].map(|(x, n)| (x, wide(&mut rng, n)));
    assert_same_bytes(&g, &inputs, &outputs);
}

#[test]
fn wrapping_add_and_mul_wrap_at_the_dtype_width() {
    check_wrapping_binary(DType::Int, wide_i32);
    check_wrapping_binary(DType::I64, wide_i64);
}

fn check_wrapping_folds(dtype: DType, wide: fn(&mut StdRng, usize) -> HostBuffer) {
    let mut g = Graph::new();
    let x = g.tensor(vec![3, 4, 5], dtype);
    let turned = x.permute(vec![2, 0, 1]);
    let outputs = [
        ("sum last", x.wrapping_sum(vec![2])),
        ("sum first", x.wrapping_sum(vec![0])),
        ("sum outer pair", x.wrapping_sum(vec![0, 2])),
        ("sum permuted", turned.wrapping_sum(vec![1])),
        ("prod middle", x.wrapping_prod(vec![1])),
        ("cumsum last", x.wrapping_cumsum(vec![2])),
        ("cumsum first", x.wrapping_cumsum(vec![0])),
        ("cumsum permuted", turned.wrapping_cumsum(vec![1])),
        ("cumprod middle", x.wrapping_cumprod(vec![1])),
        ("cumprod permuted", turned.wrapping_cumprod(vec![2])),
    ];
    let mut rng = StdRng::seed_from_u64(4);
    assert_same_bytes(&g, &[(x, wide(&mut rng, 60))], &outputs);
}

#[test]
fn wrapping_folds_wrap_along_every_axis() {
    check_wrapping_folds(DType::Int, wide_i32);
    check_wrapping_folds(DType::I64, wide_i64);
}

#[test]
fn wrapping_folds_follow_dynamic_extents() {
    let mut g = Graph::new();
    let x = g.tensor(vec![IntExpr::from('n'), 2.into()], DType::Int);
    let sum = x.wrapping_sum(vec![0]);
    let scan = x.wrapping_cumprod(vec![0]);
    let mut rt = MetalRuntime::load(&g).unwrap();
    rt.search(
        &SymbolBounds::from_ranges([('n'.into(), (0, 4))]).unwrap(),
        &[('n'.into(), 2)].into_iter().collect(),
        &[(x.id, vec![1i32; 4].into())].into_iter().collect(),
        &harness_search_options(),
    )
    .unwrap();
    let mut arena = support::allocate_arena(&rt).unwrap();
    let values = [i32::MAX, i32::MIN, i32::MAX, -1, 3, 5, -7, i32::MIN];
    for n in [4usize, 0, 1, 3] {
        rt.set_dim('n', n);
        rt.upload(&mut arena, x.id, values[..n * 2].to_vec())
            .unwrap();
        rt.execute(arena.buffer()).unwrap();
        let (mut total, mut running, mut scanned) = ([0i32; 2], [1i32; 2], vec![]);
        for (i, &v) in values[..n * 2].iter().enumerate() {
            total[i % 2] = total[i % 2].wrapping_add(v);
            running[i % 2] = running[i % 2].wrapping_mul(v);
            scanned.push(running[i % 2]);
        }
        assert_eq!(rt.read_i32(&arena, sum.id).unwrap(), total, "n = {n}");
        assert_eq!(rt.read_i32(&arena, scan.id).unwrap(), scanned, "n = {n}");
    }
}

const SPECIAL: [f32; 14] = [
    0.0,
    -0.0,
    1.0,
    -3.0,
    0.5,
    1e-45,
    -1e-40,
    f32::MIN_POSITIVE,
    1e-20,
    1e38,
    f32::MAX,
    f32::INFINITY,
    f32::NEG_INFINITY,
    f32::NAN,
];

/// Every pair of special values, then pairs of nearby magnitude across the
/// whole exponent range, subnormals and overflow included. The exact result of
/// (16777215, 8192) is halfway between two floats.
fn hypot_operands() -> (Vec<f32>, Vec<f32>) {
    let mut pairs: Vec<(f32, f32)> = SPECIAL
        .iter()
        .flat_map(|&a| SPECIAL.map(|b| (a, b)))
        .collect();
    pairs.extend([(3.0, 4.0), (16777215.0, 8192.0)]);
    let mut rng = StdRng::seed_from_u64(5);
    while pairs.len() < 4096 {
        let exponent = rng.random_range(0i32..255);
        let mut draw = |exponent: i32| {
            let sign_and_mantissa = rng.random::<u32>() & 0x807f_ffff;
            f32::from_bits((exponent.clamp(0, 254) as u32) << 23 | sign_and_mantissa)
        };
        let gap = (pairs.len() % 31) as i32 - 15;
        pairs.push((draw(exponent), draw(exponent + gap)));
    }
    pairs.into_iter().unzip()
}

#[test]
fn hypot_is_correctly_rounded_over_the_whole_range() {
    let (a, b) = hypot_operands();
    let half_a: Vec<f16> = a.iter().map(|v| f16::from_f32(*v)).collect();
    let half_b: Vec<f16> = b.iter().map(|v| f16::from_f32(*v)).collect();
    let mut g = Graph::new();
    let x = g.tensor(vec![a.len()], DType::F32);
    let y = g.tensor(vec![b.len()], DType::F32);
    let half_x = g.tensor(vec![a.len()], DType::F16);
    let half_y = g.tensor(vec![b.len()], DType::F16);
    let out = x.hypot(y);
    let half_out = half_x.hypot(half_y);
    let inputs = [
        (x, a.clone().into()),
        (y, b.clone().into()),
        (half_x, halves(half_a.clone())),
        (half_y, halves(half_b)),
    ];
    let results = run_both(&g, &inputs, &[out, half_out]);
    let (want, got) = (
        results[0].0.as_f32().unwrap(),
        results[0].1.as_f32().unwrap(),
    );
    for i in 0..a.len() {
        let (p, q) = (f64::from(a[i]), f64::from(b[i]));
        let exact = if p.is_infinite() || q.is_infinite() {
            f32::INFINITY
        } else {
            (p * p + q * q).sqrt() as f32
        };
        assert!(
            exact.to_bits() == got[i].to_bits() || (exact.is_nan() && got[i].is_nan()),
            "hypot({:e}, {:e}): expected {exact:e}, device {:e}",
            a[i],
            b[i],
            got[i]
        );
        assert!(
            ulps(want[i], got[i]) <= 1,
            "hypot({:e}, {:e}): reference {:e}, device {:e}",
            a[i],
            b[i],
            want[i],
            got[i]
        );
    }
    assert_same_halves("hypot", &half_a, &results[1].0, &results[1].1);
}

#[test]
fn float_operations_read_noncontiguous_inputs() {
    let mut g = Graph::new();
    let x = g.tensor(vec![3, 2], DType::F32);
    let row = g.tensor(vec![3], DType::F32);
    let turned = x.permute(vec![1, 0]);
    let outputs = [
        ("hypot", turned.hypot(row.expand_dim(0, 2))),
        ("round_decimals", turned.round_decimals(1)),
    ];
    let digamma = turned.polygamma(0);
    let inputs = [
        (x, vec![1.25, -2.35, 3.45, 4.55, -5.65, 6.75].into()),
        (row, vec![4., -12., 0.75].into()),
    ];
    assert_same_bytes(&g, &inputs, &outputs);
    let results = run_both(&g, &inputs, &[digamma]);
    let (want, got) = (
        results[0].0.as_f32().unwrap(),
        results[0].1.as_f32().unwrap(),
    );
    for (want, got) in want.into_iter().zip(got) {
        assert!((want - got).abs() <= 2e-6, "{want} against {got}");
    }
}

#[test]
fn round_decimals_matches_bit_for_bit() {
    let mut rng = StdRng::seed_from_u64(6);
    let mut values = SPECIAL.to_vec();
    values.extend([
        -123.45, -2.675, 0.005, 1.2345, 0.125, 0.375, 2.5, -2.5, 25.0,
    ]);
    while values.len() < 4096 {
        values.push(match values.len() % 3 {
            0 => f32::from_bits(rng.random()),
            1 => rng.random_range(-1000.0..1000.0),
            _ => rng.random_range(-4000i32..4000) as f32 / 8.0,
        });
    }
    let mut g = Graph::new();
    let x = g.tensor(vec![values.len()], DType::F32);
    let h = g.tensor(vec![1 << 16], DType::F16);
    // 39 and beyond scale by infinity, which the reference also does.
    let decimals = [-40i64, -38, -5, -1, 0, 1, 2, 5, 37, 39];
    let half_decimals = [-5i64, -1, 0, 2, 5];
    let outputs: Vec<_> = decimals
        .iter()
        .map(|d| x.round_decimals(*d))
        .chain(half_decimals.iter().map(|d| h.round_decimals(*d)))
        .collect();
    let inputs = [(x, values.clone().into()), (h, halves(every_half()))];
    let results = run_both(&g, &inputs, &outputs);
    for (d, (want, got)) in decimals.iter().zip(&results) {
        let (want, got) = (want.as_f32().unwrap(), got.as_f32().unwrap());
        for ((x, want), got) in values.iter().zip(want).zip(got) {
            assert!(
                want.to_bits() == got.to_bits() || (want.is_nan() && got.is_nan()),
                "round_decimals({x:e}, {d}): reference {want:e}, device {got:e}"
            );
        }
    }
    for (d, (want, got)) in half_decimals.iter().zip(&results[decimals.len()..]) {
        assert_same_halves(&format!("round_decimals {d}"), &every_half(), want, got);
    }
}

/// Poles, their neighbours, half-integers, and both ends of the range.
fn polygamma_inputs() -> Vec<f32> {
    let mut values = SPECIAL.to_vec();
    values.extend([
        10.0, 100.0, 1e6, 1e17, 9.5e18, 8.6e37, 3e38, 1.4616321, 1e-6, -1e-6, 1e-38, -1e-38, 3e-39,
        -3e-39, -0.5, -2.5, -100.2, -1e10,
    ]);
    for center in 0..40 {
        let center = -(center as f32) / 2.0;
        for step in [-3i32, -1, 0, 1, 3] {
            values.push(f32::from_bits(center.to_bits().saturating_add_signed(step)));
        }
    }
    let mut rng = StdRng::seed_from_u64(7);
    while values.len() < 4096 {
        values.push(match values.len() % 3 {
            0 => 10f32.powf(rng.random_range(-6.0..6.0)),
            1 => rng.random_range(-120.0..0.0),
            _ => rng.random_range(0.0..20.0),
        });
    }
    values
}

#[test]
fn digamma_and_trigamma_match_through_poles_and_range_ends() {
    let values = polygamma_inputs();
    let mut g = Graph::new();
    let x = g.tensor(vec![values.len()], DType::F32);
    let digamma = x.polygamma(0);
    let trigamma = x.polygamma(1);
    let results = run_both(&g, &[(x, values.clone().into())], &[digamma, trigamma]);
    let floats = |i: usize| {
        let (want, got): &(HostBuffer, HostBuffer) = &results[i];
        (want.as_f32().unwrap(), got.as_f32().unwrap())
    };
    let (want, got) = floats(0);
    for ((&x, want), got) in values.iter().zip(want).zip(got) {
        // Digamma is a difference of large terms, so its rounding error is
        // relative to the largest of them, not to a result near a root.
        let reflected = if x < 0.0 {
            let angle = std::f64::consts::PI * f64::from(x).fract();
            (std::f64::consts::PI / angle.tan()).abs() as f32
        } else {
            0.0
        };
        let term = reflected.max((1.0 + x.abs()).ln()).max(1.0 / x.abs());
        let close = (want - got).abs() <= 8.0 * f32::EPSILON * term.max(1.0);
        assert!(
            ulps(want, got) == 0 || (want.is_finite() && got.is_finite() && close),
            "digamma({x:e}): reference {want:e}, device {got:e}"
        );
    }
    let (want, got) = floats(1);
    for ((x, want), got) in values.iter().zip(want).zip(got) {
        assert!(
            ulps(want, got) <= 16,
            "trigamma({x:e}): reference {want:e}, device {got:e}"
        );
    }
}

#[test]
fn half_digamma_and_trigamma_round_from_f32() {
    let values = every_half();
    let mut g = Graph::new();
    let x = g.tensor(vec![values.len()], DType::F16);
    let outputs = [x.polygamma(0), x.polygamma(1)];
    let results = run_both(&g, &[(x, halves(values.clone()))], &outputs);
    for (order, (want, got)) in results.iter().enumerate() {
        for ((x, want), got) in values.iter().zip(as_halves(want)).zip(as_halves(got)) {
            let steps = (i32::from(want.to_bits()) - i32::from(got.to_bits())).abs();
            assert!(
                steps <= 1 || (want.is_nan() && got.is_nan()),
                "polygamma({order}, {x:e}): reference {want:e}, device {got:e}"
            );
        }
    }
}

/// `Bool8` is a plan dtype with no frontend spelling, so this drives the match
/// rules directly.
#[test]
fn bools_pack_into_every_supported_dtype_but_bool8() {
    for (dtype, width, packs) in [
        ("Int", 32, true),
        ("Int64", 64, true),
        ("F32", 32, true),
        ("F16", 16, true),
        ("Bool8", 8, false),
    ] {
        let script = format!(
            r#"
(let bits_shape (ShapeLit (IntExprCons (IntLit {width}) (IntExprNil))))
(let bits (LogicalTensorInputLit (LogicalIdLit "bits") bits_shape (Bool)))
(let bits_tensor (LayoutTensorLit bits
  (RightMajorContiguousElementLayoutLit bits_shape (BitWidthLit 1))))
(let packed (LogicalBoolsToBits bits ({dtype})))
(let packed_tensor (LayoutTensorLit packed
  (RightMajorContiguousElementLayoutLit
    (ShapeLit (IntExprCons (IntLit 1) (IntExprNil))) (BitWidthLit {width}))))
(let input (BufferLit 0))
(set (buffer-access-of input) (ReadOnly))
(set (buffer-freed-by input) (CallerFrees))
(let output (BufferLit 1))
(set (buffer-access-of output) (ReadWrite))
(set (buffer-freed-by output) (CallerFrees))
(let inputs (BufferInputLit
  (BufferTensorCons (BufferTensorLit bits_tensor input) (BufferTensorNil))))
(let outputs (BufferOutputLit
  (BufferTensorCons (BufferTensorLit packed_tensor output) (BufferTensorNil))))
"#
        );
        let program = format!(
            "{}{script}{}",
            luminal::egglog_snippet::assembled_program_for(&metal_matchers()),
            MetalBindings::SCHEDULE
        );
        let mut egraph = luminal::egglog_snippet::new_egraph();
        egraph.parse_and_run_program(None, &program).unwrap();
        let matched = egraph
            .serialize_compact_filtered(|_| true)
            .nodes
            .values()
            .any(|node| node.op == "LayoutTensorOpBoolsToBitsGeneric");
        assert_eq!(matched, packs, "{dtype}");
    }
}

/// The reference sums higher orders in F64, and one F32 rounding quantum is a
/// subnormal the GPU flushes. Neither has a faithful F32 kernel.
#[test]
fn unfaithful_metadata_is_refused() {
    let refused: [fn(GraphTensor) -> GraphTensor; 3] = [
        |x| x.polygamma(2),
        |x| x.polygamma(7),
        |x| x.round_decimals(38),
    ];
    for build in refused {
        let mut g = Graph::new();
        let x = g.tensor(vec![4], DType::F32);
        let out = build(x);
        assert_eq!(out.dtype, DType::F32);
        assert!(search(&g, &[(x, vec![1f32, 2., 3., 4.].into())]).is_err());
    }
}

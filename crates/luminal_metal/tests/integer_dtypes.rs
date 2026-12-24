//! I8, U8, I16 and U64 on the device, compared bit for bit with the
//! reference runtime or with Rust's own integer arithmetic.
#![cfg(target_os = "macos")]

mod support;
use std::fmt::Debug;

use luminal::dtype::{DType, PlanDtype};
use luminal::graph::Graph;
use luminal::prelude::{FxHashMap, GraphTensor, NodeIndex};
use luminal::shape::{IntExpr, SliceRange, SymbolBounds};
use luminal_metal::bindings::MetalBindings;
use luminal_metal::ops::RegisteredOp;
use luminal_metal::{
    HostBuffer, MetalRuntime, harness_search_options, metal_registry, metal_registry_filtered,
};
use luminal_reference::bindings::ReferenceBindings;
use luminal_reference::{ReferenceRuntime, TypedBuffer};
use rand::{Rng, SeedableRng, distr::StandardUniform, prelude::Distribution, rngs::StdRng};
use support::TestTransfers;

trait Element: Copy + Debug + PartialEq + Ord + 'static {
    const DTYPE: DType;
    const PLAN: PlanDtype;
    /// The minimum, the maximum, zero, one, zero minus one, and a high bit.
    const EDGES: [Self; 6];
    fn bytes(values: &[Self]) -> Vec<u8>;
    fn wrapping_add(self, rhs: Self) -> Self;
    fn wrapping_mul(self, rhs: Self) -> Self;
}

macro_rules! element {
    ($ty:ident, $dtype:ident, $plan:ident) => {
        impl Element for $ty {
            const DTYPE: DType = DType::$dtype;
            const PLAN: PlanDtype = PlanDtype::$plan;
            const EDGES: [Self; 6] = [
                $ty::MIN,
                $ty::MAX,
                0,
                1,
                (0 as $ty).wrapping_sub(1),
                $ty::MAX / 2 + 1,
            ];
            fn bytes(values: &[Self]) -> Vec<u8> {
                values.iter().flat_map(|v| v.to_ne_bytes()).collect()
            }
            fn wrapping_add(self, rhs: Self) -> Self {
                $ty::wrapping_add(self, rhs)
            }
            fn wrapping_mul(self, rhs: Self) -> Self {
                $ty::wrapping_mul(self, rhs)
            }
        }
    };
}
element!(i8, I8, I8);
element!(u8, U8, U8);
element!(i16, I16, I16);
element!(i32, Int, Int);
element!(i64, I64, Int64);
element!(u64, U64, UInt64);

fn host<T: Element>(values: &[T]) -> HostBuffer {
    HostBuffer::new(T::PLAN, T::bytes(values)).expect("a dtype with device storage")
}

/// The edge codes, then uniform codes from a fixed seed.
fn samples<T: Element>(len: usize, seed: u64) -> Vec<T>
where
    StandardUniform: Distribution<T>,
{
    let mut rng = StdRng::seed_from_u64(seed);
    let start = seed as usize;
    (0..len)
        .map(|i| match T::EDGES.get(i) {
            Some(_) => T::EDGES[(i + start) % T::EDGES.len()],
            None => rng.random(),
        })
        .collect()
}

fn transpose<T: Copy>(values: &[T], rows: usize, cols: usize) -> Vec<T> {
    (0..cols)
        .flat_map(|col| (0..rows).map(move |row| values[row * cols + col]))
        .collect()
}

fn to_reference(buffer: &HostBuffer) -> TypedBuffer {
    macro_rules! decode {
        ($ty:ident) => {
            buffer
                .bytes
                .chunks_exact(size_of::<$ty>())
                .map(|chunk| $ty::from_ne_bytes(chunk.try_into().unwrap()))
                .collect::<Vec<$ty>>()
        };
    }
    match buffer.dtype {
        PlanDtype::I8 => TypedBuffer::I8(decode!(i8)),
        PlanDtype::U8 => TypedBuffer::U8(buffer.bytes.clone()),
        PlanDtype::I16 => TypedBuffer::I16(decode!(i16)),
        PlanDtype::Int => TypedBuffer::I32(decode!(i32)),
        PlanDtype::Int64 => TypedBuffer::I64(decode!(i64)),
        PlanDtype::UInt64 => TypedBuffer::U64(decode!(u64)),
        PlanDtype::F32 => TypedBuffer::F32(decode!(f32)),
        PlanDtype::Bool8 => TypedBuffer::bool8(buffer.bytes.clone()).unwrap(),
        other => panic!("no reference payload for {other:?}"),
    }
}

fn reference_bytes(rt: &ReferenceRuntime, output: GraphTensor) -> Vec<u8> {
    macro_rules! encode {
        ($values:expr) => {
            $values
                .unwrap()
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect()
        };
    }
    match output.dtype {
        DType::I8 => encode!(rt.get_i8(output.id)),
        DType::U8 => encode!(rt.get_u8(output.id)),
        DType::I16 => encode!(rt.get_i16(output.id)),
        DType::Int => encode!(rt.get_i32(output.id)),
        DType::I64 => encode!(rt.get_i64(output.id)),
        DType::U64 => encode!(rt.get_u64(output.id)),
        DType::F16 => encode!(rt.get_f16(output.id)),
        DType::F32 => encode!(rt.get_f32(output.id)),
        DType::Bool => rt.get_bool8(output.id).unwrap().clone(),
        other => panic!("no reference reader for {other:?}"),
    }
}

/// Dense row-major bytes of an output, whichever layout the search elected.
fn metal_bytes(rt: &MetalRuntime, arena: &support::Allocation, output: NodeIndex) -> Vec<u8> {
    let (data, binding) = rt.download(arena, output).unwrap();
    let width = luminal_metal::host_buffer::dtype_bytes(data.dtype).unwrap();
    let dims = binding.layout.literal_extents().expect("static extents");
    let numel: usize = dims.iter().product();
    (0..numel)
        .flat_map(|flat| {
            let mut rest = flat;
            let mut coords = vec![0; dims.len()];
            for axis in (0..dims.len()).rev() {
                coords[axis] = rest % dims[axis];
                rest /= dims[axis];
            }
            let at = luminal_metal::layouts::element_index(&binding.layout, &coords).unwrap();
            data.bytes[at * width..(at + 1) * width].to_vec()
        })
        .collect()
}

fn run_metal(
    cx: &Graph,
    registry: Vec<RegisteredOp>,
    inputs: &[(NodeIndex, HostBuffer)],
    outputs: &[GraphTensor],
) -> Vec<Vec<u8>> {
    let ids: Vec<_> = outputs.iter().map(|output| output.id).collect();
    let mut rt =
        MetalRuntime::load_with(cx, MetalBindings::dense(&cx.logical, &ids), registry).unwrap();
    let data: FxHashMap<_, _> = inputs.iter().cloned().collect();
    rt.search(
        &Default::default(),
        &Default::default(),
        &data,
        &harness_search_options(),
    )
    .expect("metal search");
    let mut arena = support::allocate_arena(&rt).unwrap();
    for (id, payload) in inputs {
        rt.upload(&mut arena, *id, payload.clone()).unwrap();
    }
    rt.execute(arena.buffer()).unwrap();
    ids.iter().map(|id| metal_bytes(&rt, &arena, *id)).collect()
}

/// Metal must produce the reference runtime's exact bytes, both with every
/// kernel available and with movement left to the reading kernels.
fn assert_matches_reference(
    cx: &Graph,
    inputs: &[(NodeIndex, HostBuffer)],
    outputs: &[(&str, GraphTensor)],
) {
    let tensors: Vec<_> = outputs.iter().map(|(_, tensor)| *tensor).collect();
    let ids: Vec<_> = tensors.iter().map(|tensor| tensor.id).collect();
    let staged: Vec<_> = inputs
        .iter()
        .map(|(id, payload)| (*id, to_reference(payload)))
        .collect();
    let reference = luminal_reference::harness::run_reference_bound(
        cx,
        ReferenceBindings::dense(&cx.logical, &ids),
        &staged,
        &[],
    );
    let views_only = metal_registry_filtered(|op| op.label() != "IndexMapApplyMaterialize");
    for (route, registry) in [("full", metal_registry()), ("views", views_only)] {
        let got = run_metal(cx, registry, inputs, &tensors);
        for ((name, tensor), got) in outputs.iter().zip(got) {
            let want = reference_bytes(&reference, *tensor);
            assert_eq!(got, want, "{name} ({:?}, {route} registry)", tensor.dtype);
        }
    }
}

/// Search must find no plan; returns its error text.
fn refusal(cx: &Graph, inputs: &[(NodeIndex, HostBuffer)]) -> String {
    let mut rt = match MetalRuntime::load(cx) {
        Ok(rt) => rt,
        Err(error) => return format!("{error:#}"),
    };
    let data: FxHashMap<_, _> = inputs.iter().cloned().collect();
    let found = rt.search(
        &Default::default(),
        &Default::default(),
        &data,
        &harness_search_options(),
    );
    match found {
        Ok(_) => panic!("Metal accepted:\n{}", rt.plan().unwrap().summary()),
        Err(error) => format!("{error:#}"),
    }
}

fn transfers<T: Element>()
where
    StandardUniform: Distribution<T>,
{
    let mut cx = Graph::new();
    let x = cx.tensor(vec![3, 5], T::DTYPE);
    let turned = x.permute(vec![1, 0]);
    let values = samples::<T>(15, 1);
    let got = run_metal(
        &cx,
        metal_registry(),
        &[(x.id, host(&values))],
        &[x, turned],
    );
    assert_eq!(got[0], T::bytes(&values));
    assert_eq!(got[1], T::bytes(&transpose(&values, 3, 5)));
}

fn arithmetic<T: Element>()
where
    StandardUniform: Distribution<T>,
{
    let mut cx = Graph::new();
    let a = cx.tensor(vec![4, 6], T::DTYPE);
    let b = cx.tensor(vec![6, 4], T::DTYPE);
    let row = cx.tensor(vec![6], T::DTYPE);
    let turned = b.permute(vec![1, 0]);
    let spread = row.expand_dim(0, 4);
    let (sum, product) = (a + turned, a * turned);
    let outputs = [
        ("add", sum),
        ("mul", product),
        ("sub", a - turned),
        ("neg", -a),
        ("add broadcast", a + spread),
        ("mul broadcast", spread * a),
    ];
    let (av, bv) = (samples::<T>(24, 2), samples::<T>(24, 3));
    let inputs = [
        (a.id, host(&av)),
        (b.id, host(&bv)),
        (row.id, host(&samples::<T>(6, 4))),
    ];
    assert_matches_reference(&cx, &inputs, &outputs);

    // The same results from Rust's own integers, without the reference.
    let pairs: Vec<_> = av.into_iter().zip(transpose(&bv, 6, 4)).collect();
    let wrapped =
        |f: fn(T, T) -> T| T::bytes(&pairs.iter().map(|&(a, b)| f(a, b)).collect::<Vec<_>>());
    let got = run_metal(&cx, metal_registry(), &inputs[..2], &[sum, product]);
    assert_eq!(got[0], wrapped(T::wrapping_add));
    assert_eq!(got[1], wrapped(T::wrapping_mul));
}

fn comparisons<T: Element>()
where
    StandardUniform: Distribution<T>,
{
    let mut cx = Graph::new();
    let a = cx.tensor(vec![4, 6], T::DTYPE);
    let b = cx.tensor(vec![6, 4], T::DTYPE);
    let turned = b.permute(vec![1, 0]);
    let less = a.lt(turned);
    let outputs = [
        ("lt", less),
        ("gt", a.gt(turned)),
        ("le", a.le(turned)),
        ("ge", a.ge(turned)),
        ("eq", a.eq(turned)),
        ("ne", a.ne(turned)),
        ("select", less.select(a, turned)),
        ("maximum", a.maximum(turned)),
        ("minimum", a.minimum(turned)),
    ];
    let av = samples::<T>(24, 5);
    let mut bt = samples::<T>(24, 6);
    // Equal pairs, among them the extremes.
    for i in [0, 1, 7, 23] {
        bt[i] = av[i];
    }
    let bv = transpose(&bt, 4, 6);
    assert_matches_reference(&cx, &[(a.id, host(&av)), (b.id, host(&bv))], &outputs);

    let got = run_metal(
        &cx,
        metal_registry(),
        &[(a.id, host(&av)), (b.id, host(&bv))],
        &[less],
    );
    let want: Vec<u8> = av.iter().zip(&bt).map(|(a, b)| u8::from(a < b)).collect();
    assert_eq!(got[0], want);
}

fn casts<T: Element>()
where
    StandardUniform: Distribution<T>,
{
    let mut cx = Graph::new();
    let x = cx.tensor(vec![3, 6], T::DTYPE);
    let int = cx.tensor(vec![18], DType::Int);
    let long = cx.tensor(vec![18], DType::I64);
    let flag = cx.tensor(vec![4], DType::Bool);
    let turned = x.permute(vec![1, 0]);
    let mut outputs = vec![
        ("from Int", int.cast(T::DTYPE)),
        ("from Int64", long.cast(T::DTYPE)),
        ("from Bool", flag.cast(T::DTYPE)),
        ("to Int", turned.cast(DType::Int)),
        ("to Int64", turned.cast(DType::I64)),
        ("to I8", turned.cast(DType::I8)),
        ("to U8", turned.cast(DType::U8)),
        ("to I16", turned.cast(DType::I16)),
        ("to U64", turned.cast(DType::U64)),
    ];
    if T::DTYPE != DType::U64 {
        outputs.push(("to F32", turned.cast(DType::F32)));
        outputs.push(("to Bool", turned.cast(DType::Bool)));
    }
    if matches!(T::DTYPE, DType::I8 | DType::U8) {
        outputs.push(("to F16", turned.cast(DType::F16)));
    }
    outputs.retain(|(_, output)| output.id != turned.id);
    assert_matches_reference(
        &cx,
        &[
            (x.id, host(&samples::<T>(18, 7))),
            (int.id, host(&samples::<i32>(18, 8))),
            (long.id, host(&samples::<i64>(18, 9))),
            (flag.id, HostBuffer::bool8(vec![1, 0, 0, 1]).unwrap()),
        ],
        &outputs,
    );
}

fn moves<T: Element>()
where
    StandardUniform: Distribution<T>,
{
    let mut cx = Graph::new();
    let data = cx.tensor(vec![4, 5], T::DTYPE);
    let updates = cx.tensor(vec![3, 2], T::DTYPE);
    let rows = cx.tensor(vec![2, 3], DType::Int);
    let cols = cx.tensor(vec![2, 3], DType::Int);
    let turned = data.permute(vec![1, 0]);
    let coords = [rows, cols];
    let outputs = [
        ("gather", turned.gather(&coords)),
        (
            "scatter",
            turned.scatter(&coords, updates.permute(vec![1, 0])),
        ),
        (
            "slice",
            turned.slice(vec![(1..4).bounds(), (1..3).bounds()]),
        ),
        (
            "pad",
            turned.pad(vec![(1usize, 0usize), (0usize, 2usize)], 3.),
        ),
    ];
    assert_matches_reference(
        &cx,
        &[
            (data.id, host(&samples::<T>(20, 10))),
            (updates.id, host(&samples::<T>(6, 11))),
            (rows.id, host(&[0, 4, 2, 1, 3, 0])),
            (cols.id, host(&[3, 0, 2, 1, 1, 0])),
        ],
        &outputs,
    );
}

fn folds<T: Element>()
where
    StandardUniform: Distribution<T>,
{
    let mut cx = Graph::new();
    let x = cx.tensor(vec![3, 8], T::DTYPE);
    let turned = x.permute(vec![1, 0]);
    let mut outputs = vec![
        ("sum of rows", x.sum(vec![1])),
        ("sum of strided rows", turned.sum(vec![0])),
        ("sum of all", x.sum(vec![0, 1])),
        ("matmul", x.matmul(turned)),
        ("max of rows", x.max(vec![1])),
        ("max of strided rows", turned.max(vec![0])),
        ("cummax", x.cummax(vec![1])),
        ("strided cummax", turned.cummax(vec![0])),
    ];
    if T::DTYPE == DType::U64 {
        outputs.push(("cumsum", x.cumsum(vec![1])));
        outputs.push(("strided cumsum", turned.cumsum(vec![0])));
        outputs.push(("cumprod", x.cumprod(vec![1])));
    }
    let mut values = samples::<T>(24, 12);
    // The middle row holds only the minimum: a maximum that starts anywhere
    // above it is visible here.
    values[8..16].fill(T::EDGES[0]);
    // The last row overflows on its first addition.
    values[16..18].fill(T::EDGES[1]);
    let inputs = [(x.id, host(&values))];
    assert_matches_reference(&cx, &inputs, &outputs);

    let rows = values.as_chunks::<8>().0;
    let sums: Vec<_> = rows
        .iter()
        .map(|row| row.iter().copied().reduce(T::wrapping_add).unwrap())
        .collect();
    let maxima: Vec<_> = rows.iter().map(|row| *row.iter().max().unwrap()).collect();
    let got = run_metal(
        &cx,
        metal_registry(),
        &inputs,
        &[outputs[0].1, outputs[4].1],
    );
    assert_eq!(got[0], T::bytes(&sums));
    assert_eq!(got[1], T::bytes(&maxima));
}

fn zero_length<T: Element>()
where
    StandardUniform: Distribution<T>,
{
    let mut cx = Graph::new();
    let x = cx.tensor(vec![IntExpr::from(3), 'n'.into()], T::DTYPE);
    let doubled = x + x;
    let sum = doubled.sum(vec![1]);
    let ids = [doubled.id, sum.id];
    let mut rt = MetalRuntime::load_with(
        &cx,
        MetalBindings::dense(&cx.logical, &ids),
        metal_registry(),
    )
    .unwrap();
    rt.search(
        &SymbolBounds::from_ranges([('n'.into(), (0, 5))]).unwrap(),
        &[('n'.into(), 2)].into_iter().collect(),
        &[(x.id, host(&samples::<T>(6, 13)))].into_iter().collect(),
        &harness_search_options(),
    )
    .unwrap();
    let mut arena = support::allocate_arena(&rt).unwrap();
    for n in [5, 0, 1, 0, 4] {
        rt.set_dim('n', n);
        let values = samples::<T>(3 * n, 14);
        rt.upload(&mut arena, x.id, host(&values)).unwrap();
        rt.execute(arena.buffer()).unwrap();
        let twice: Vec<_> = values.iter().map(|&v| v.wrapping_add(v)).collect();
        let sums: Vec<_> = (0..3)
            .map(|row| {
                twice[row * n..(row + 1) * n]
                    .iter()
                    .fold(T::EDGES[2], |acc, &v| acc.wrapping_add(v))
            })
            .collect();
        assert_eq!(rt.download(&arena, doubled.id).unwrap().0, host(&twice));
        assert_eq!(rt.download(&arena, sum.id).unwrap().0, host(&sums));
    }
}

macro_rules! per_dtype {
    ($($ty:ident),*) => { $(
        mod $ty {
            #[test]
            fn transfers_keep_every_code() {
                super::transfers::<$ty>();
            }
            #[test]
            fn arithmetic_wraps() {
                super::arithmetic::<$ty>();
            }
            #[test]
            fn comparisons_use_the_dtypes_own_order() {
                super::comparisons::<$ty>();
            }
            #[test]
            fn casts_match_reference() {
                super::casts::<$ty>();
            }
            #[test]
            fn gather_and_scatter_move_codes() {
                super::moves::<$ty>();
            }
            #[test]
            fn reductions_and_scans_match_reference() {
                super::folds::<$ty>();
            }
            #[test]
            fn zero_length_tensors_replay() {
                super::zero_length::<$ty>();
            }
        }
    )* };
}
per_dtype!(i8, u8, i16, u64);

/// Reciprocal is how the frontend spells integer `/` and `mean`. The
/// reference runtime has no integer or Bool arm for it, or for any float
/// function.
#[test]
fn float_functions_refuse_integers_and_bools() {
    type Unary = fn(GraphTensor) -> GraphTensor;
    let functions: [(&str, Unary); 9] = [
        ("reciprocal", |x| x.reciprocal()),
        ("sqrt", |x| x.sqrt()),
        ("exp2", |x| x.exp2()),
        ("log2", |x| x.log2()),
        ("tanh", |x| x.tanh()),
        ("floor", |x| x.floor()),
        ("ceil", |x| x.ceil()),
        ("round", |x| x.round()),
        ("trunc", |x| x.trunc()),
    ];
    let payloads = [
        (DType::I8, host(&[1i8, 2, 4])),
        (DType::U8, host(&[1u8, 2, 4])),
        (DType::I16, host(&[1i16, 2, 4])),
        (DType::Int, host(&[1i32, 2, 4])),
        (DType::I64, host(&[1i64, 2, 4])),
        (DType::U64, host(&[1u64, 2, 4])),
        (
            DType::Bool,
            HostBuffer::new(PlanDtype::Bool, vec![1, 0, 1]).unwrap(),
        ),
    ];
    for (dtype, payload) in payloads {
        for (name, function) in functions {
            let mut cx = Graph::new();
            let x = cx.tensor(vec![3], dtype);
            function(x);
            let error = refusal(&cx, &[(x.id, payload.clone())]);
            assert!(error.contains("floats only"), "{name} {dtype:?}: {error}");
        }
    }
}

/// Casts the reference rejects for some or all values. A kernel cannot
/// report a bad element, so the pair is refused before it runs.
#[test]
fn lossy_casts_are_refused() {
    let f32s = || HostBuffer::from(vec![1f32, 2., 4.]);
    let f16s = || HostBuffer::new(PlanDtype::F16, vec![0; 6]).unwrap();
    let cases: [(DType, HostBuffer, DType); 5] = [
        (DType::F32, f32s(), DType::U64),
        (DType::F16, f16s(), DType::U64),
        (DType::U64, host(&[1u64, 2, 4]), DType::F32),
        (DType::U64, host(&[1u64, 2, 4]), DType::F16),
        (DType::I16, host(&[1i16, 2, 4]), DType::F16),
    ];
    for (from, payload, to) in cases {
        let mut cx = Graph::new();
        let x = cx.tensor(vec![3], from);
        x.cast(to);
        let error = refusal(&cx, &[(x.id, payload)]);
        assert!(error.contains("Metal cast"), "{from:?} -> {to:?}: {error}");
    }

    let mut cx = Graph::new();
    let x = cx.tensor(vec![3], DType::F32);
    x.trunc_cast(DType::U64);
    let error = refusal(&cx, &[(x.id, f32s())]);
    assert!(error.contains("Metal trunc_cast"), "{error}");
}

/// The reference checks these prefix folds for overflow while it runs.
#[test]
fn narrow_prefix_sums_and_products_are_refused() {
    let payloads = [
        (DType::I8, host(&[1i8, 2, 4])),
        (DType::U8, host(&[1u8, 2, 4])),
        (DType::I16, host(&[1i16, 2, 4])),
    ];
    for (dtype, payload) in payloads {
        for product in [false, true] {
            let mut cx = Graph::new();
            let x = cx.tensor(vec![3], dtype);
            if product {
                x.cumprod(vec![0]);
            } else {
                x.cumsum(vec![0]);
            }
            refusal(&cx, &[(x.id, payload.clone())]);
        }
    }
}

/// The reference runtime stores no U16, so there is nothing to match.
#[test]
fn u16_has_no_device_storage() {
    assert!(HostBuffer::new(PlanDtype::U16, vec![0; 6]).is_err());
}

#[test]
fn u64_constants_and_wrapping_ops_cover_the_whole_range() {
    let mut cx = Graph::new();
    let x = cx.tensor(vec![3, 4], DType::U64);
    let turned = x.permute(vec![1, 0]);
    let pivot = cx.constant_u64((1 << 63) + 1).expand_rhs(vec![4, 3]);
    let outputs = [
        ("constant", pivot * turned),
        ("lt", turned.lt(pivot)),
        ("ge", turned.ge(pivot)),
        ("maximum", turned.maximum(pivot)),
        ("wrapping_add", turned.wrapping_add(pivot)),
        ("wrapping_mul", turned.wrapping_mul(turned)),
        ("wrapping_sum", turned.wrapping_sum(vec![0])),
    ];
    let mut values = samples::<u64>(12, 15);
    values[8..11].copy_from_slice(&[1 << 63, (1 << 63) + 1, (1 << 63) + 2]);
    assert_matches_reference(&cx, &[(x.id, host(&values))], &outputs);
}

//! Byte-level CUDA parity for narrowing to E4M3FN and E5M2.
#![cfg(feature = "device")]

mod support;

use half::{bf16, f16};
use luminal::{dtype::PlanDtype, prelude::*};
use luminal_cuda_lite::{CudaBindings, CudaRuntime, HostBuffer, harness_search_options};
use luminal_reference::{ReferenceBindings, ReferenceRuntime, TypedBuffer, narrow_float::Layout};
use support::TestTransfers;

#[test]
fn f32_to_e4m3fn_matches_reference_at_every_midpoint() {
    let special = [
        (449.0, 0x7e),
        (f32::MAX, 0x7e),
        (f32::INFINITY, 0x7e),
        (f32::from_bits(0x7fc0_1234), 0x7f), // quiet NaN
        (f32::from_bits(0x7f80_0001), 0x7f), // signaling NaN
    ];
    assert_f32_cast(DType::F8E4M3FN, Layout::E4M3FN, 0x7e, &special);
}

#[test]
fn f32_to_e5m2_matches_reference_at_every_midpoint() {
    let special = [
        (f32::from_bits(0x476f_ffff), 0x7b), // just below the overflow tie
        (61440.0, 0x7c),
        (f32::from_bits(0x4770_0001), 0x7c),
        (f32::MAX, 0x7c),
        (f32::INFINITY, 0x7c),
        (f32::from_bits(0x7fc0_1234), 0x7e), // quiet NaN
        (f32::from_bits(0x7f80_0001), 0x7e), // signaling NaN
    ];
    assert_f32_cast(DType::F8E5M2, Layout::E5M2, 0x7b, &special);
}

fn assert_f32_cast(dest: DType, layout: Layout, max_finite: u64, special: &[(f32, u8)]) {
    let (mut values, known_codes): (Vec<_>, Vec<_>) = [(0.0, 0), (f32::from_bits(1), 0)]
        .into_iter()
        .chain(special.iter().copied())
        .flat_map(|(v, code)| {
            [
                (v, code),
                (f32::from_bits(v.to_bits() | 0x8000_0000), code | 0x80),
            ]
        })
        .unzip();
    let levels: Vec<_> = (0..=max_finite)
        .map(|code| layout.decode(code) as f32)
        .collect();
    values.extend(levels.iter().flat_map(|&v| [v, -v]));
    for pair in levels.windows(2) {
        let midpoint = ((pair[0] + pair[1]) * 0.5).to_bits();
        for bits in [midpoint - 1, midpoint, midpoint + 1] {
            values.extend([f32::from_bits(bits), f32::from_bits(bits | 0x8000_0000)]);
        }
    }
    for transpose in [false, true] {
        assert_cast_parity(
            DType::F32,
            TypedBuffer::F32(values.clone()),
            HostBuffer::from(values.clone()),
            dest,
            &known_codes,
            transpose,
        );
    }
}

#[test]
fn f16_to_e4m3fn_matches_reference_for_all_codes() {
    assert_half_cast(DType::F16, PlanDtype::F16, f16::from_bits, DType::F8E4M3FN);
}

#[test]
fn f16_to_e5m2_matches_reference_for_all_codes() {
    assert_half_cast(DType::F16, PlanDtype::F16, f16::from_bits, DType::F8E5M2);
}

#[test]
fn bf16_to_e4m3fn_matches_reference_for_all_codes() {
    assert_half_cast(
        DType::Bf16,
        PlanDtype::Bf16,
        bf16::from_bits,
        DType::F8E4M3FN,
    );
}

#[test]
fn bf16_to_e5m2_matches_reference_for_all_codes() {
    assert_half_cast(DType::Bf16, PlanDtype::Bf16, bf16::from_bits, DType::F8E5M2);
}

fn assert_half_cast<T>(
    dtype: DType,
    plan_dtype: PlanDtype,
    from_bits: impl Fn(u16) -> T,
    dest: DType,
) where
    Vec<T>: Into<TypedBuffer>,
{
    for transpose in [false, true] {
        let values: Vec<_> = (0..=u16::MAX).map(&from_bits).collect();
        let bytes = (0..=u16::MAX).flat_map(u16::to_ne_bytes).collect();
        assert_cast_parity(
            dtype,
            values.into(),
            HostBuffer::new(plan_dtype, bytes).unwrap(),
            dest,
            &[],
            transpose,
        );
    }
}

fn assert_cast_parity(
    dtype: DType,
    reference_input: TypedBuffer,
    input: HostBuffer,
    dest: DType,
    known_codes: &[u8],
    transpose: bool,
) {
    let len = input.len();
    let dtype_width = input.bytes.len() / len;
    let mut graph = Graph::new();
    let x = graph.tensor([len / 2, 2], dtype);
    let source = if transpose { x.permute(vec![1, 0]) } else { x };
    let out = source.cast(dest);
    let mut reference =
        ReferenceRuntime::load_with(&graph, ReferenceBindings::dense(&graph.logical, &[out.id]))
            .unwrap();
    reference
        .compile(&Default::default(), &Default::default())
        .unwrap();
    reference.set_data(x.id, reference_input);
    reference.execute().unwrap();
    let (output_dtype, expected): (_, Vec<_>) = match dest {
        DType::F8E4M3FN => (
            PlanDtype::F8E4M3FN,
            reference
                .get_f8e4m3(out.id)
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect(),
        ),
        DType::F8E5M2 => (
            PlanDtype::F8E5M2,
            reference
                .get_f8e5m2(out.id)
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect(),
        ),
        _ => unreachable!(),
    };
    assert_eq!(expected.len(), len);
    if !transpose {
        assert_eq!(&expected[..known_codes.len()], known_codes);
    }

    let mut runtime = CudaRuntime::load_with(
        &graph,
        CudaBindings::dense(&graph.logical, &[out.id]),
        luminal_cuda_lite::cuda_registry(),
    )
    .unwrap();
    let samples = [(x.id, input.clone())].into_iter().collect();
    runtime
        .search(
            &Default::default(),
            &Default::default(),
            &samples,
            &harness_search_options(),
        )
        .unwrap();
    let mut arena = support::allocate_arena(&runtime).unwrap();
    let mut staging = runtime.allocate_staging().unwrap();
    runtime.upload(&mut arena, x.id, input.clone()).unwrap();
    runtime.execute(arena.arena(), &mut staging).unwrap();
    let (data, _) = runtime.download(&arena, out.id).unwrap();
    assert_eq!(data.dtype, output_dtype);
    assert_eq!(data.bytes.len(), len);
    for (i, (&got, want)) in data.bytes.iter().zip(expected).enumerate() {
        let input_index = if transpose {
            (i % (len / 2)) * 2 + i / (len / 2)
        } else {
            i
        };
        assert_eq!(
            got,
            want,
            "{dtype:?} -> {dest:?}, input bytes {:02x?}, transpose={transpose}, output index={i}",
            &input.bytes[input_index * dtype_width..(input_index + 1) * dtype_width]
        );
    }
}

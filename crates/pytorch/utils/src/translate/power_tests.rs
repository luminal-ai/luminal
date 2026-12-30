use super::Translation;
use super::test_support::*;
use luminal_reference::{ReferenceRuntime, TypedBuffer, harness_search_options};
use rustc_hash::FxHashMap;

fn run(t: &Translation, values: Vec<TypedBuffer>) -> Vec<f32> {
    let data: FxHashMap<_, _> = t
        .inputs
        .iter()
        .zip(&values)
        .map(|(input, value)| (input.tensor, value.clone()))
        .collect();
    let mut runtime = ReferenceRuntime::load(&t.graph).unwrap();
    runtime
        .search(
            &Default::default(),
            &Default::default(),
            &data,
            &harness_search_options(),
        )
        .unwrap();
    for (input, value) in t.inputs.iter().zip(values) {
        runtime.set_data(input.tensor, value);
    }
    runtime.execute().unwrap();
    runtime.get_f32(t.outputs[0].tensor).unwrap().clone()
}

#[test]
fn zero_tensor_exponents_return_one_for_all_real_bases() {
    let t = translate_one(
        node(
            "torch.ops.aten.pow.Tensor_Tensor",
            vec![tensor_input("self", "a"), tensor_input("exponent", "b")],
            &["y"],
        ),
        &[
            ("a", FLOAT, &[1, 7]),
            ("b", FLOAT, &[2, 1]),
            ("y", FLOAT, &[2, 7]),
        ],
        &["a", "b"],
        &["y"],
    );
    let bases = vec![
        0.0,
        -0.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        2.0,
        -2.0,
    ];
    assert_eq!(
        run(
            &t,
            vec![TypedBuffer::F32(bases), TypedBuffer::F32(vec![0.0, -0.0])]
        ),
        vec![1.0; 14]
    );
}

#[test]
fn scalar_bases_also_respect_zero_tensor_exponents() {
    for base in [0.0, -0.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -2.0] {
        let t = translate_one(
            node(
                "torch.ops.aten.pow.Scalar",
                vec![scalar_float("self", base), tensor_input("exponent", "b")],
                &["y"],
            ),
            &[("b", FLOAT, &[2]), ("y", FLOAT, &[2])],
            &["b"],
            &["y"],
        );
        assert_eq!(
            run(&t, vec![TypedBuffer::F32(vec![0.0, -0.0])]),
            vec![1.0; 2],
            "base {base}"
        );
    }
}

/// Bases and exponents covering every branch of C `pow`, which torch's real
/// `pow` follows: signed zeros, both infinities, NaN, `|a| == 1`, negative
/// bases, odd/even/non-integral exponents, and exponents too large for an
/// odd one to exist in F32.
const BASES: [f32; 12] = [
    f32::NEG_INFINITY,
    -2.0,
    -1.5,
    -1.0,
    -0.5,
    -0.0,
    0.0,
    0.5,
    1.0,
    2.0,
    f32::INFINITY,
    f32::NAN,
];
/// Shape extents of the grids, as the schema's `i64` sizes.
const NB: i64 = BASES.len() as i64;
const NE: i64 = EXPONENTS.len() as i64;
const EXPONENTS: [f32; 15] = [
    f32::NEG_INFINITY,
    -3.0,
    -2.0,
    -1.0,
    -0.5,
    -0.0,
    0.0,
    0.5,
    1.0,
    2.0,
    3.0,
    f32::INFINITY,
    f32::NAN,
    16_777_216.0,
    1e30,
];

/// Same NaN-ness, same sign (so `-0.0` and `-inf` are checked), and equal
/// magnitudes up to the rounding of the logarithmic form.
fn assert_pow_matches(got: &[f32], want: &[f32], what: impl Fn(usize) -> String) {
    assert_eq!(got.len(), want.len());
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        let matches = if w.is_nan() {
            g.is_nan()
        } else {
            let close = if w.is_infinite() || w == 0.0 {
                g == w
            } else {
                ((g - w) / w).abs() <= 1e-5
            };
            close && g.is_sign_negative() == w.is_sign_negative()
        };
        assert!(matches, "{}: got {g:?}, want {w:?}", what(i));
    }
}

#[test]
fn tensor_tensor_pow_matches_c_pow_for_every_real_base() {
    let t = translate_one(
        node(
            "torch.ops.aten.pow.Tensor_Tensor",
            vec![tensor_input("self", "a"), tensor_input("exponent", "b")],
            &["y"],
        ),
        &[
            ("a", FLOAT, &[1, NB]),
            ("b", FLOAT, &[NE, 1]),
            ("y", FLOAT, &[NE, NB]),
        ],
        &["a", "b"],
        &["y"],
    );
    let got = run(
        &t,
        vec![
            TypedBuffer::F32(BASES.to_vec()),
            TypedBuffer::F32(EXPONENTS.to_vec()),
        ],
    );
    let want: Vec<f32> = EXPONENTS
        .iter()
        .flat_map(|e| BASES.iter().map(move |a| a.powf(*e)))
        .collect();
    assert_pow_matches(&got, &want, |i| {
        let (e, a) = (EXPONENTS[i / BASES.len()], BASES[i % BASES.len()]);
        format!("pow({a:?}, {e:?})")
    });
}

#[test]
fn scalar_base_pow_matches_c_pow_for_every_real_base() {
    for base in BASES {
        let t = translate_one(
            node(
                "torch.ops.aten.pow.Scalar",
                vec![
                    scalar_float("self", base as f64),
                    tensor_input("exponent", "b"),
                ],
                &["y"],
            ),
            &[("b", FLOAT, &[NE]), ("y", FLOAT, &[NE])],
            &["b"],
            &["y"],
        );
        let got = run(&t, vec![TypedBuffer::F32(EXPONENTS.to_vec())]);
        let want: Vec<f32> = EXPONENTS.iter().map(|e| base.powf(*e)).collect();
        assert_pow_matches(&got, &want, |i| {
            format!("pow({base:?}, {:?})", EXPONENTS[i])
        });
    }
}

#[test]
fn tensor_scalar_pow_matches_torch_for_every_real_base() {
    // Torch lowers 0.5 and -0.5 to sqrt and reciprocal sqrt, which differ
    // from C `pow` at -0.0 and -inf; every other exponent is C `pow`.
    let reference = |a: f32, exponent: f64| {
        if exponent == 0.5 {
            a.sqrt()
        } else if exponent == -0.5 {
            1.0 / a.sqrt()
        } else {
            a.powf(exponent as f32)
        }
    };
    for exponent in [
        0.5,
        -0.5,
        2.5,
        -1.5,
        0.25,
        65.0,
        -65.0,
        1e30,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ] {
        let t = translate_one(
            node(
                "torch.ops.aten.pow.Tensor_Scalar",
                vec![
                    tensor_input("self", "a"),
                    scalar_float("exponent", exponent),
                ],
                &["y"],
            ),
            &[("a", FLOAT, &[NB]), ("y", FLOAT, &[NB])],
            &["a"],
            &["y"],
        );
        let got = run(&t, vec![TypedBuffer::F32(BASES.to_vec())]);
        let want: Vec<f32> = BASES.iter().map(|a| reference(*a, exponent)).collect();
        assert_pow_matches(&got, &want, |i| {
            format!("pow({:?}, {exponent:?})", BASES[i])
        });
    }
}

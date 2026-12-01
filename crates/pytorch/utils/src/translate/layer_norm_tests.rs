//! LayerNorm adds epsilon in the dtype ATen computes in: rounded to f32
//! for F32 and for the half dtypes (their math runs in F32), and the full
//! f64 scalar for F64. Narrowing the scalar first moves every F64 result.

use super::Translation;
use super::test_support::*;
use luminal_reference::{ReferenceRuntime, TypedBuffer, harness_search_options};
use rustc_hash::FxHashMap;

const DOUBLE: u32 = 8;

/// Not representable in f32, so a narrowed epsilon is a different number.
const EPS: f64 = 1e-5;

/// Small enough that epsilon is a visible share of `variance + epsilon`.
const A: f64 = 1e-3;

fn layer_norm(target: &str, dtype: u32) -> Translation {
    let native = target.ends_with("native_layer_norm.default");
    let mut tensors: Vec<(&str, u32, &[i64])> =
        vec![("x", dtype, &[1, 2]), ("out", dtype, &[1, 2])];
    let mut results = vec!["out"];
    if native {
        tensors.extend([("mean", dtype, &[1, 1][..]), ("rstd", dtype, &[1, 1][..])]);
        results.extend(["mean", "rstd"]);
    }
    translate_one(
        node(
            target,
            vec![
                tensor_input("input", "x"),
                ints("normalized_shape", &[2]),
                none("weight"),
                none("bias"),
                scalar_float("eps", EPS),
            ],
            &results,
        ),
        &tensors,
        &["x"],
        &results,
    )
}

fn run(t: &Translation, value: TypedBuffer) -> ReferenceRuntime {
    let data: FxHashMap<_, _> = [(t.inputs[0].tensor, value.clone())].into_iter().collect();
    let mut runtime = ReferenceRuntime::load(&t.graph).unwrap();
    runtime
        .search(
            &Default::default(),
            &Default::default(),
            &data,
            &harness_search_options(),
        )
        .unwrap();
    runtime.set_data(t.inputs[0].tensor, value);
    runtime.execute().unwrap();
    runtime
}

// The row [-A, A] has mean exactly 0, and its two equal squares average to
// `A * A` exactly, so each expectation below is the decomposition's own
// sequence of correctly rounded operations and must match bit for bit.

#[test]
fn f64_layer_norm_adds_the_full_f64_epsilon() {
    let rstd = 1.0 / (A * A + EPS).sqrt();
    let narrowed = 1.0 / (A * A + f64::from(EPS as f32)).sqrt();
    assert_ne!(rstd, narrowed, "the row must tell the two epsilons apart");

    let t = layer_norm("torch.ops.aten.layer_norm.default", DOUBLE);
    let runtime = run(&t, TypedBuffer::F64(vec![-A, A]));
    assert_eq!(
        runtime.get_f64(t.outputs[0].tensor).unwrap(),
        &vec![rstd * -A, rstd * A]
    );
}

#[test]
fn f64_native_layer_norm_statistics_use_the_full_f64_epsilon() {
    let rstd = 1.0 / (A * A + EPS).sqrt();
    let t = layer_norm("torch.ops.aten.native_layer_norm.default", DOUBLE);
    let runtime = run(&t, TypedBuffer::F64(vec![-A, A]));
    assert_eq!(
        runtime.get_f64(t.outputs[0].tensor).unwrap(),
        &vec![rstd * -A, rstd * A]
    );
    assert_eq!(runtime.get_f64(t.outputs[1].tensor).unwrap(), &vec![0.0]);
    assert_eq!(runtime.get_f64(t.outputs[2].tensor).unwrap(), &vec![rstd]);
}

#[test]
fn f32_layer_norm_adds_epsilon_rounded_to_f32() {
    let a = A as f32;
    let rstd = 1.0 / (a * a + EPS as f32).sqrt();
    let t = layer_norm("torch.ops.aten.native_layer_norm.default", FLOAT);
    let runtime = run(&t, TypedBuffer::F32(vec![-a, a]));
    assert_eq!(
        runtime.get_f32(t.outputs[0].tensor).unwrap(),
        &vec![rstd * -a, rstd * a]
    );
    assert_eq!(runtime.get_f32(t.outputs[2].tensor).unwrap(), &vec![rstd]);
}

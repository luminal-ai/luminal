//! Numeric facts about padding modes, sorting and scalar gather, checked on
//! the reference runtime against values PyTorch produces.

use super::test_support::*;
use crate::{pt2_schema::Argument, translate::Translation};
use luminal_reference::{ReferenceRuntime, TypedBuffer, harness_search_options};
use rustc_hash::FxHashMap;

fn run(t: &Translation, values: &[TypedBuffer]) -> ReferenceRuntime {
    let data: FxHashMap<_, _> = t
        .inputs
        .iter()
        .zip(values)
        .map(|(i, v)| (i.tensor, v.clone()))
        .collect();
    let mut rt = ReferenceRuntime::load(&t.graph).unwrap();
    rt.search(
        &Default::default(),
        &Default::default(),
        &data,
        &harness_search_options(),
    )
    .unwrap();
    for (i, v) in t.inputs.iter().zip(values) {
        rt.set_data(i.tensor, v.clone());
    }
    rt.execute().unwrap();
    rt
}

/// A string argument as torch's export schema spells it.
fn exported_string(name: &str, value: &str) -> crate::pt2_schema::NodeInput {
    input(
        name,
        Argument::Other(serde_json::json!({ "as_string": value })),
    )
}

fn padded(mode: &str, shape: &[i64], pad: &[i64], out: &[i64], data: Vec<f32>) -> Vec<f32> {
    let t = translate_one(
        node(
            "torch.ops.aten.pad.default",
            vec![
                tensor_input("self", "x"),
                ints("pad", pad),
                exported_string("mode", mode),
            ],
            &["y"],
        ),
        &[("x", FLOAT, shape), ("y", FLOAT, out)],
        &["x"],
        &["y"],
    );
    let rt = run(&t, &[TypedBuffer::F32(data)]);
    rt.get_f32(t.outputs[0].tensor).unwrap().clone()
}

/// `F.pad(x, (2, 3), mode)` on `[10, 11, 12, 13]`. Reading the mode as
/// anything but its exported string would pad with zeros instead.
#[test]
fn pad_modes_match_torch_on_one_axis() {
    for (mode, expected) in [
        ("reflect", [12., 11., 10., 11., 12., 13., 12., 11., 10.]),
        ("replicate", [10., 10., 10., 11., 12., 13., 13., 13., 13.]),
        ("circular", [12., 13., 10., 11., 12., 13., 10., 11., 12.]),
        ("constant", [0., 0., 10., 11., 12., 13., 0., 0., 0.]),
    ] {
        let actual = padded(
            mode,
            &[1, 1, 4],
            &[2, 3],
            &[1, 1, 9],
            vec![10., 11., 12., 13.],
        );
        assert_eq!(actual, expected, "{mode}");
    }
}

/// `F.pad(arange(12).reshape(1, 1, 3, 4), (1, 2, 2, 1), mode)`.
#[test]
fn pad_modes_match_torch_on_two_axes() {
    let source: Vec<f32> = (0..12).map(|v| v as f32).collect();
    for (mode, expected) in [
        (
            "reflect",
            [
                9., 8., 9., 10., 11., 10., 9., 5., 4., 5., 6., 7., 6., 5., 1., 0., 1., 2., 3., 2.,
                1., 5., 4., 5., 6., 7., 6., 5., 9., 8., 9., 10., 11., 10., 9., 5., 4., 5., 6., 7.,
                6., 5.,
            ],
        ),
        (
            "replicate",
            [
                0., 0., 1., 2., 3., 3., 3., 0., 0., 1., 2., 3., 3., 3., 0., 0., 1., 2., 3., 3., 3.,
                4., 4., 5., 6., 7., 7., 7., 8., 8., 9., 10., 11., 11., 11., 8., 8., 9., 10., 11.,
                11., 11.,
            ],
        ),
        (
            "circular",
            [
                7., 4., 5., 6., 7., 4., 5., 11., 8., 9., 10., 11., 8., 9., 3., 0., 1., 2., 3., 0.,
                1., 7., 4., 5., 6., 7., 4., 5., 11., 8., 9., 10., 11., 8., 9., 3., 0., 1., 2., 3.,
                0., 1.,
            ],
        ),
    ] {
        let actual = padded(
            mode,
            &[1, 1, 3, 4],
            &[1, 2, 2, 1],
            &[1, 1, 6, 7],
            source.clone(),
        );
        assert_eq!(actual, expected, "{mode}");
    }
}

#[test]
fn unknown_pad_mode_is_refused() {
    let error = crate::translate::translate(&parsed_nodes(
        vec![node(
            "torch.ops.aten.pad.default",
            vec![
                tensor_input("self", "x"),
                ints("pad", &[1, 1]),
                exported_string("mode", "symmetric"),
            ],
            &["y"],
        )],
        &[("x", FLOAT, &[1, 1, 4]), ("y", FLOAT, &[1, 1, 6])],
        &["x"],
        &["y"],
    ))
    .err()
    .expect("an unported pad mode must be refused");
    assert!(format!("{error:#}").contains("is not ported"), "{error:#}");
}

fn sorted(descending: bool, data: Vec<f32>) -> (Vec<f32>, Vec<i64>) {
    let n = data.len() as i64;
    let t = translate_one(
        node(
            "torch.ops.aten.sort.default",
            vec![
                tensor_input("self", "x"),
                scalar_int("dim", 0),
                scalar_bool("descending", descending),
            ],
            &["values", "indices"],
        ),
        &[
            ("x", FLOAT, &[n]),
            ("values", FLOAT, &[n]),
            ("indices", LONG, &[n]),
        ],
        &["x"],
        &["values", "indices"],
    );
    let rt = run(&t, &[TypedBuffer::F32(data)]);
    (
        rt.get_f32(t.outputs[0].tensor).unwrap().clone(),
        rt.get_i64(t.outputs[1].tensor).unwrap().clone(),
    )
}

/// torch orders NaN above every number: last ascending, first descending,
/// with the original index breaking ties between NaNs and between equals.
#[test]
fn float_sort_places_nan_as_the_largest_value() {
    let data = vec![
        3.,
        f32::NAN,
        1.,
        f32::NAN,
        1.,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ];
    let (values, indices) = sorted(false, data.clone());
    assert_eq!(indices, [6, 2, 4, 0, 5, 1, 3]);
    assert_eq!(values[..5], [f32::NEG_INFINITY, 1., 1., 3., f32::INFINITY]);
    assert!(values[5].is_nan() && values[6].is_nan(), "{values:?}");

    let (values, indices) = sorted(true, data);
    assert_eq!(indices, [1, 3, 5, 0, 2, 4, 6]);
    assert!(values[0].is_nan() && values[1].is_nan(), "{values:?}");
    assert_eq!(values[2..], [f32::INFINITY, 3., 1., 1., f32::NEG_INFINITY]);
}

/// Integer keys are compared as integers: adjacent values above 2^53 are
/// distinct, which a binary64 sort key cannot represent.
#[test]
fn int64_argsort_is_exact_above_two_to_the_53() {
    let big = 1i64 << 53;
    let data = vec![big + 1, big, big + 2, -big - 1, big];
    for (descending, expected) in [(false, [3, 1, 4, 0, 2]), (true, [2, 0, 1, 4, 3])] {
        let t = translate_one(
            node(
                "torch.ops.aten.argsort.default",
                vec![
                    tensor_input("self", "x"),
                    scalar_int("dim", 0),
                    scalar_bool("descending", descending),
                ],
                &["indices"],
            ),
            &[("x", LONG, &[5]), ("indices", LONG, &[5])],
            &["x"],
            &["indices"],
        );
        let rt = run(&t, &[TypedBuffer::I64(data.clone())]);
        assert_eq!(
            rt.get_i64(t.outputs[0].tensor).unwrap(),
            &expected,
            "descending={descending}"
        );
    }
}

#[test]
fn sort_and_argsort_of_a_scalar_return_it_at_index_zero() {
    let t = translate_one(
        node(
            "torch.ops.aten.sort.default",
            vec![
                tensor_input("self", "x"),
                scalar_int("dim", -1),
                scalar_bool("descending", false),
            ],
            &["values", "indices"],
        ),
        &[
            ("x", FLOAT, &[]),
            ("values", FLOAT, &[]),
            ("indices", LONG, &[]),
        ],
        &["x"],
        &["values", "indices"],
    );
    // The sorted scalar is the operand's own value (the recorder has no
    // storage, so no copy node is recorded); only the index is computed.
    assert_eq!(t.outputs[0].tensor, t.inputs[0].tensor);
    let rt = run(&t, &[TypedBuffer::F32(vec![5.])]);
    assert_eq!(rt.get_i64(t.outputs[1].tensor).unwrap(), &[0]);

    let t = translate_one(
        node(
            "torch.ops.aten.argsort.default",
            vec![tensor_input("self", "x"), scalar_int("dim", 0)],
            &["indices"],
        ),
        &[("x", FLOAT, &[]), ("indices", LONG, &[])],
        &["x"],
        &["indices"],
    );
    let rt = run(&t, &[TypedBuffer::F32(vec![5.])]);
    assert_eq!(rt.get_i64(t.outputs[0].tensor).unwrap(), &[0]);
}

/// `torch.gather(scalar, 0, index)` returns the scalar once per index entry.
#[test]
fn gather_from_a_scalar_takes_the_index_shape() {
    for index_shape in [&[][..], &[2][..]] {
        let count = index_shape.iter().product::<i64>() as usize;
        let t = translate_one(
            node(
                "torch.ops.aten.gather.default",
                vec![
                    tensor_input("self", "x"),
                    scalar_int("dim", 0),
                    tensor_input("index", "index"),
                ],
                &["y"],
            ),
            &[
                ("x", FLOAT, &[]),
                ("index", LONG, index_shape),
                ("y", FLOAT, index_shape),
            ],
            &["x", "index"],
            &["y"],
        );
        let rt = run(
            &t,
            &[TypedBuffer::F32(vec![7.]), TypedBuffer::I64(vec![0; count])],
        );
        assert_eq!(
            rt.get_f32(t.outputs[0].tensor).unwrap(),
            &vec![7.; count],
            "{index_shape:?}"
        );
    }
}

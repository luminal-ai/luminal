use super::test_support::*;
use crate::{
    pt2_parser::ParsedPT2,
    pt2_schema::{
        Argument, DimInt, DimSize, NodeInput, RangeConstraint, SymIntArg, SymIntValue, TensorName,
        TensorsArg,
    },
    translate::Translation,
};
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
fn geometry(p: &mut crate::pt2_parser::ParsedPT2, name: &str, strides: &[i64], offset: i64) {
    let m = p
        .program
        .graph_module
        .graph
        .tensor_values
        .get_mut(name)
        .unwrap();
    m.strides = Some(sizes(strides));
    m.storage_offset = Some(DimSize::Int(DimInt { as_int: offset }));
}

#[test]
fn dynamic_source_constant_crop_keeps_exported_extent_for_broadcast() {
    dynamic_source_crop(false);
}

#[test]
fn dynamic_source_tail_crop_keeps_correlated_exported_extent() {
    dynamic_source_crop(true);
}

fn dynamic_source_crop(tail: bool) {
    use crate::pt2_schema::{DimExpr, ExprValue, RangeConstraint};
    let mut p = parsed_nodes(
        vec![
            node(
                "torch.ops.aten.slice.Tensor",
                vec![
                    tensor_input("self", "x"),
                    scalar_int("dim", 0),
                    scalar_int("start", if tail { 128 } else { 0 }),
                    scalar_int("end", if tail { i64::MAX } else { 64 }),
                    scalar_int("step", 1),
                ],
                &["crop"],
            ),
            node(
                "torch.ops.aten.masked_fill.Scalar",
                vec![
                    tensor_input("self", "crop"),
                    tensor_input("mask", "mask"),
                    scalar_float("value", -999.),
                ],
                &["y"],
            ),
        ],
        &[
            ("x", FLOAT, &[134]),
            ("crop", FLOAT, &[64]),
            ("mask", BOOL, &[64]),
            ("y", FLOAT, &[64]),
        ],
        &["x", "mask"],
        &["y"],
    );
    p.program.graph_module.graph.tensor_values.get_mut("x").unwrap().sizes[0] =
        DimSize::Expr(DimExpr { as_expr: ExprValue {
            expr_str: "FloorDiv(Add(Symbol('position', integer=True, nonnegative=True), Integer(257)), Integer(2))".into(),
            hint: Some(Box::new(crate::pt2_schema::Argument::Int(crate::pt2_schema::IntArg { as_int: 134 }))),
        }});
    p.program.range_constraints.insert(
        "position".into(),
        RangeConstraint {
            min_val: Some(0),
            max_val: Some(32),
        },
    );
    if tail {
        for name in ["crop", "mask", "y"] {
            p.program.graph_module.graph.tensor_values.get_mut(name).unwrap().sizes[0] =
                DimSize::Expr(DimExpr { as_expr: ExprValue {
                    expr_str: "FloorDiv(Add(Symbol('position', integer=True, nonnegative=True), Integer(1)), Integer(2))".into(),
                    hint: Some(Box::new(crate::pt2_schema::Argument::Int(crate::pt2_schema::IntArg { as_int: 6 }))),
                }});
        }
    }
    let t = super::translate(&p).unwrap();
    assert_eq!(
        t.graph.logical.value_dims(t.outputs[0].tensor),
        t.outputs[0].shape.as_slice()
    );
    let symbol = t.symbols["position"];
    let bounds = crate::symbol_bounds(&t, &p).unwrap();
    let dims = [(symbol, 11)].into_iter().collect();
    let output_len = |position: usize| if tail { position.div_ceil(2) } else { 64 };
    let values = |position: usize| -> FxHashMap<_, _> {
        [
            (
                t.inputs[0].tensor,
                TypedBuffer::F32((0..(position + 257) / 2).map(|v| v as f32).collect()),
            ),
            (
                t.inputs[1].tensor,
                TypedBuffer::Bool8(
                    (0..output_len(position))
                        .map(|v| u8::from(v % 3 == 0))
                        .collect(),
                ),
            ),
        ]
        .into_iter()
        .collect()
    };
    let mut rt = ReferenceRuntime::load(&t.graph).unwrap();
    rt.search(&bounds, &dims, &values(11), &harness_search_options())
        .unwrap();
    for position in [0, 11, 32] {
        rt.set_dim(symbol, position);
        for (id, value) in values(position) {
            rt.set_data(id, value);
        }
        rt.execute().unwrap();
        let expected: Vec<_> = (0..output_len(position))
            .map(|v| {
                if v % 3 == 0 {
                    -999.
                } else {
                    (v + if tail { 128 } else { 0 }) as f32
                }
            })
            .collect();
        assert_eq!(rt.get_f32(t.outputs[0].tensor).unwrap(), &expected);
    }
}

#[test]
fn reshape_preserves_logical_order_with_shared_prefixes_and_singletons() {
    for (source, target) in [
        (vec![2, 3, 4], vec![2, 3, 2, 2]),
        (vec![2, 3, 2, 2], vec![2, 3, 4]),
        (vec![2, 3, 4], vec![2, 2, 6]),
        (vec![2, 3], vec![2, 1, 3]),
        (vec![2, 1, 3], vec![2, 3]),
        (vec![2, 1, 1], vec![2]),
        (vec![2], vec![2, 1, 1]),
        (vec![], vec![1, 1]),
        (vec![1, 1], vec![]),
        (vec![2, 0, 4], vec![0, 8]),
    ] {
        let t = translate_nodes(
            vec![node(
                "torch.ops.aten.reshape.default",
                vec![tensor_input("self", "a"), ints("shape", &target)],
                &["y"],
            )],
            &[("a", 5, &source), ("y", 5, &target)],
            &["a"],
            &["y"],
        );
        let values = (0..source.iter().product::<i64>())
            .map(|i| (1 << 54) + i)
            .collect::<Vec<_>>();
        let rt = run(&t, &[TypedBuffer::I64(values.clone())]);
        assert_eq!(
            rt.get_i64(t.outputs[0].tensor).unwrap(),
            &values,
            "{source:?} -> {target:?}"
        );
    }
}
/// A zero-element source reaches every target torch accepts, including a
/// target that is a strict prefix of the source and a zero extent past the
/// first axis, and the view has exactly the target shape: the operand it
/// is added to has that shape, so a mis-shaped view refuses the add.
#[test]
fn view_of_an_empty_tensor_takes_the_target_shape() {
    for (source, target) in [
        (vec![0, 3], vec![0]),
        (vec![0, 3], vec![3, 0]),
        (vec![0, 6], vec![0, 3, 2]),
        (vec![2, 0], vec![0]),
        (vec![0], vec![0, 1, 5]),
    ] {
        let t = translate_nodes(
            vec![
                node(
                    "torch.ops.aten.view.default",
                    vec![tensor_input("self", "a"), ints("size", &target)],
                    &["v"],
                ),
                node(
                    "torch.ops.aten.add.Tensor",
                    vec![tensor_input("self", "v"), tensor_input("other", "b")],
                    &["y"],
                ),
            ],
            &[
                ("a", FLOAT, &source),
                ("b", FLOAT, &target),
                ("v", FLOAT, &target),
                ("y", FLOAT, &target),
            ],
            &["a", "b"],
            &["y"],
        );
        let rt = run(&t, &[TypedBuffer::F32(vec![]), TypedBuffer::F32(vec![])]);
        assert!(
            rt.get_f32(t.outputs[0].tensor).unwrap().is_empty(),
            "{source:?} -> {target:?}"
        );
    }
}
#[test]
fn strided_copy_uses_storage_order_and_allows_repeated_reads() {
    for (shape, stride, offset, want) in [
        (vec![2, 2], vec![1, 3], 1, vec![1, 4, 2, 5]),
        (
            vec![2, 2, 2],
            vec![1, 1, 0],
            0,
            vec![0, 0, 1, 1, 1, 1, 2, 2],
        ),
        (vec![], vec![], 3, vec![3]),
        (vec![0, 2], vec![3, 1], 200, vec![]),
    ] {
        let mut p = parsed_nodes(
            vec![node(
                "torch.ops.aten.as_strided_copy.default",
                vec![
                    tensor_input("self", "a"),
                    ints("size", &shape),
                    ints("stride", &stride),
                    scalar_int("storage_offset", offset),
                ],
                &["y"],
            )],
            &[("a", 5, &[3, 2]), ("y", 5, &shape)],
            &["a"],
            &["y"],
        );
        geometry(&mut p, "a", &[1, 3], 0);
        let t = super::translate(&p).unwrap();
        let rt = run(&t, &[TypedBuffer::I64(vec![0, 3, 1, 4, 2, 5])]);
        assert_eq!(rt.get_i64(t.outputs[0].tensor).unwrap(), &want);
    }
}
#[test]
fn strided_scatter_preserves_self_layout_and_exact_wide_values() {
    let mut p = parsed_nodes(
        vec![node(
            "torch.ops.aten.as_strided_scatter.default",
            vec![
                tensor_input("self", "a"),
                tensor_input("src", "b"),
                ints("size", &[2, 2]),
                ints("stride", &[1, 3]),
                scalar_int("storage_offset", 1),
            ],
            &["y"],
        )],
        &[("a", 5, &[3, 2]), ("b", 5, &[2, 2]), ("y", 5, &[3, 2])],
        &["a", "b"],
        &["y"],
    );
    geometry(&mut p, "a", &[1, 3], 0);
    geometry(&mut p, "y", &[1, 3], 0);
    let t = super::translate(&p).unwrap();
    let rt = run(
        &t,
        &[
            TypedBuffer::I64(vec![0, 3, 1, 4, 2, 5]),
            TypedBuffer::I64(vec![i64::MIN, i64::MAX, (1 << 54) + 1, -1]),
        ],
    );
    assert_eq!(
        rt.get_i64(t.outputs[0].tensor).unwrap(),
        &[0, 3, i64::MIN, i64::MAX, (1 << 54) + 1, -1]
    );
}
#[test]
fn strided_scatter_keeps_backing_updates_outside_visible_slice() {
    let mut p = parsed_nodes(
        vec![
            node(
                "torch.ops.aten.slice.Tensor",
                vec![
                    tensor_input("self", "a"),
                    scalar_int("dim", 0),
                    scalar_int("start", 2),
                    scalar_int("end", 4),
                    scalar_int("step", 1),
                ],
                &["v"],
            ),
            node(
                "torch.ops.aten.as_strided_scatter.default",
                vec![
                    tensor_input("self", "v"),
                    tensor_input("src", "b"),
                    ints("size", &[2]),
                    ints("stride", &[1]),
                    scalar_int("storage_offset", 0),
                ],
                &["s"],
            ),
            node(
                "torch.ops.aten.as_strided_copy.default",
                vec![
                    tensor_input("self", "s"),
                    ints("size", &[6]),
                    ints("stride", &[1]),
                    scalar_int("storage_offset", 0),
                ],
                &["y"],
            ),
        ],
        &[
            ("a", 5, &[6]),
            ("b", 5, &[2]),
            ("v", 5, &[2]),
            ("s", 5, &[2]),
            ("y", 5, &[6]),
        ],
        &["a", "b"],
        &["s", "y"],
    );
    geometry(&mut p, "v", &[1], 2);
    geometry(&mut p, "s", &[1], 0);
    let t = super::translate(&p).unwrap();
    let rt = run(
        &t,
        &[
            TypedBuffer::I64(vec![0, 1, 2, 3, 4, 5]),
            TypedBuffer::I64(vec![9, 8]),
        ],
    );
    assert_eq!(rt.get_i64(t.outputs[0].tensor).unwrap(), &[2, 3]);
    assert_eq!(
        rt.get_i64(t.outputs[1].tensor).unwrap(),
        &[9, 8, 2, 3, 4, 5]
    );
}
#[test]
fn isfinite_classifies_encodings_including_f64_extrema() {
    let t = translate_one(
        node(
            "torch.ops.aten.isfinite.default",
            vec![tensor_input("self", "a")],
            &["y"],
        ),
        &[("a", 8, &[10]), ("y", BOOL, &[10])],
        &["a"],
        &["y"],
    );
    let rt = run(
        &t,
        &[TypedBuffer::F64(vec![
            0.,
            -0.,
            f64::from_bits(1),
            -f64::from_bits(1),
            f64::MAX,
            f64::MIN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            f64::from_bits(0xfff0000000000001),
        ])],
    );
    assert_eq!(
        rt.get_bool8(t.outputs[0].tensor).unwrap(),
        &[1, 1, 1, 1, 1, 1, 0, 0, 0, 0]
    );
}
#[test]
fn isfinite_integer_inputs_are_true_without_lossy_conversion() {
    let t = translate_one(
        node(
            "torch.ops.aten.isfinite.default",
            vec![tensor_input("self", "a")],
            &["y"],
        ),
        &[("a", 5, &[4]), ("y", BOOL, &[4])],
        &["a"],
        &["y"],
    );
    let rt = run(&t, &[TypedBuffer::I64(vec![i64::MIN, i64::MAX, 0, -1])]);
    assert_eq!(rt.get_bool8(t.outputs[0].tensor).unwrap(), &[1, 1, 1, 1]);
}

#[test]
fn isinf_integer_inputs_are_false_without_adding_axes() {
    let t = translate_one(
        node(
            "torch.ops.aten.isinf.default",
            vec![tensor_input("self", "a")],
            &["y"],
        ),
        &[("a", 5, &[4]), ("y", BOOL, &[4])],
        &["a"],
        &["y"],
    );
    let rt = run(&t, &[TypedBuffer::I64(vec![i64::MIN, i64::MAX, 0, -1])]);
    assert_eq!(rt.get_bool8(t.outputs[0].tensor).unwrap(), &[0, 0, 0, 0]);
}
#[test]
fn non_dense_roots_and_inaccessible_storage_are_refused() {
    for (strides, offset) in [(vec![2], 0), (vec![1], 8)] {
        let mut p = parsed_nodes(
            vec![node(
                "torch.ops.aten.as_strided_copy.default",
                vec![
                    tensor_input("self", "a"),
                    ints("size", &[2]),
                    ints("stride", &[1]),
                    scalar_int("storage_offset", 0),
                ],
                &["y"],
            )],
            &[("a", FLOAT, &[4]), ("y", FLOAT, &[2])],
            &["a"],
            &["y"],
        );
        geometry(&mut p, "a", &strides, offset);
        let err = super::translate(&p)
            .err()
            .expect("must not invent inaccessible storage values");
        assert!(format!("{err:#}").contains("backing"));
    }
}

#[test]
fn strided_copy_of_stepped_slice_reads_the_original_backing() {
    let mut p = parsed_nodes(
        vec![
            node(
                "torch.ops.aten.slice.Tensor",
                vec![
                    tensor_input("self", "a"),
                    scalar_int("dim", 0),
                    scalar_int("start", 3),
                    scalar_int("end", 8),
                    scalar_int("step", 2),
                ],
                &["v"],
            ),
            node(
                "torch.ops.aten.as_strided_copy.default",
                vec![
                    tensor_input("self", "v"),
                    ints("size", &[4]),
                    ints("stride", &[1]),
                    scalar_int("storage_offset", 1),
                ],
                &["y"],
            ),
        ],
        &[("a", 5, &[12]), ("v", 5, &[3]), ("y", 5, &[4])],
        &["a"],
        &["y"],
    );
    geometry(&mut p, "v", &[2], 3);
    let t = super::translate(&p).unwrap();
    let rt = run(&t, &[TypedBuffer::I64((0..12).collect())]);
    assert_eq!(rt.get_i64(t.outputs[0].tensor).unwrap(), &[1, 2, 3, 4]);
}

#[test]
fn scatter_alias_defaults_use_native_offset_despite_stale_fake_metadata() {
    let mut p = parsed_nodes(
        vec![
            node(
                "torch.ops.aten.slice.Tensor",
                vec![
                    tensor_input("self", "a"),
                    scalar_int("dim", 0),
                    scalar_int("start", 2),
                    scalar_int("end", 5),
                    scalar_int("step", 1),
                ],
                &["v"],
            ),
            node(
                "torch.ops.aten.as_strided_scatter.default",
                vec![
                    tensor_input("self", "v"),
                    tensor_input("src", "b"),
                    ints("size", &[1]),
                    ints("stride", &[1]),
                    scalar_int("storage_offset", 0),
                ],
                &["s"],
            ),
            node(
                "torch.ops.aten.alias.default",
                vec![tensor_input("self", "s")],
                &["alias"],
            ),
            node(
                "torch.ops.aten.as_strided_copy.default",
                vec![
                    tensor_input("self", "alias"),
                    ints("size", &[2]),
                    ints("stride", &[1]),
                ],
                &["y"],
            ),
        ],
        &[
            ("a", 5, &[12]),
            ("b", 5, &[1]),
            ("v", 5, &[3]),
            ("s", 5, &[3]),
            ("alias", 5, &[3]),
            ("y", 5, &[2]),
        ],
        &["a", "b"],
        &["y"],
    );
    geometry(&mut p, "v", &[1], 2);
    geometry(&mut p, "s", &[1], 0);
    geometry(&mut p, "alias", &[1], 0);
    let t = super::translate(&p).unwrap();
    let rt = run(
        &t,
        &[
            TypedBuffer::I64((0..12).collect()),
            TypedBuffer::I64(vec![90]),
        ],
    );
    assert_eq!(rt.get_i64(t.outputs[0].tensor).unwrap(), &[2, 3]);
}

/// ATen slice endpoints: a negative start or end is relative to the axis
/// extent (`-1` excludes the final element), an open end is `i64::MAX`, and
/// both are clamped into the axis.
#[test]
fn slice_endpoints_follow_aten_normalization_and_clamping() {
    let source: Vec<f32> = (0..6).map(|v| v as f32).collect();
    for (start, end, expected) in [
        (0, -1, &[0., 1., 2., 3., 4.][..]),
        (1, -1, &[1., 2., 3., 4.][..]),
        (-3, -1, &[3., 4.][..]),
        (2, i64::MAX, &[2., 3., 4., 5.][..]),
        (-10, 2, &[0., 1.][..]),
        (4, 100, &[4., 5.][..]),
    ] {
        let t = translate_one(
            node(
                "torch.ops.aten.slice.Tensor",
                vec![
                    tensor_input("self", "x"),
                    scalar_int("dim", 0),
                    scalar_int("start", start),
                    scalar_int("end", end),
                    scalar_int("step", 1),
                ],
                &["y"],
            ),
            &[("x", FLOAT, &[6]), ("y", FLOAT, &[expected.len() as i64])],
            &["x"],
            &["y"],
        );
        let rt = run(&t, &[TypedBuffer::F32(source.clone())]);
        assert_eq!(
            rt.get_f32(t.outputs[0].tensor).unwrap(),
            expected,
            "x[{start}:{end}]"
        );
    }
}

#[test]
fn slice_negative_end_on_an_inner_axis_excludes_the_last_column() {
    let t = translate_one(
        node(
            "torch.ops.aten.slice.Tensor",
            vec![
                tensor_input("self", "x"),
                scalar_int("dim", 1),
                scalar_int("start", 0),
                scalar_int("end", -1),
                scalar_int("step", 1),
            ],
            &["y"],
        ),
        &[("x", FLOAT, &[2, 3]), ("y", FLOAT, &[2, 2])],
        &["x"],
        &["y"],
    );
    let rt = run(&t, &[TypedBuffer::F32(vec![0., 1., 2., 3., 4., 5.])]);
    assert_eq!(rt.get_f32(t.outputs[0].tensor).unwrap(), &[0., 1., 3., 4.]);
}

// ---- a dynamic axis `s0` in `[2, 64]`, traced at 4 ----

const S0: &str = "Symbol('s0', positive=True, integer=True)";

fn sym_int(name: &str, value: &str) -> NodeInput {
    input(
        name,
        Argument::SymInt(SymIntArg {
            as_sym_int: SymIntValue {
                as_name: value.to_string(),
            },
        }),
    )
}

fn recorded(expr: &str, hint: i64) -> serde_json::Value {
    serde_json::json!({ "as_expr": { "expr_str": expr, "hint": { "as_int": hint } } })
}

/// Give the named tensors a recorded leading extent, declare the symbolic
/// integers `last = s0 - 1` and `half = s0 // 2`, and state the range of `s0`.
fn over_a_dynamic_axis(p: &mut ParsedPT2, leading: &[(&str, &str, i64)]) {
    let graph = &mut p.program.graph_module.graph;
    for (name, expr, hint) in leading {
        graph.tensor_values.get_mut(*name).unwrap().sizes[0] =
            serde_json::from_value(recorded(expr, *hint)).unwrap();
    }
    graph.sym_int_values.insert(
        "last".to_string(),
        recorded(&format!("Add({S0}, Integer(-1))"), 3),
    );
    graph.sym_int_values.insert(
        "half".to_string(),
        recorded(&format!("FloorDiv({S0}, Integer(2))"), 2),
    );
    p.program.range_constraints.insert(
        "s0".to_string(),
        RangeConstraint {
            min_val: Some(2),
            max_val: Some(64),
        },
    );
}

/// Search once at the traced extent, then run each extent in `extents` and
/// hand its first output to `check`.
fn run_over_extents(
    p: &ParsedPT2,
    extents: &[usize],
    values: impl Fn(&Translation, usize) -> Vec<TypedBuffer>,
    check: impl Fn(usize, &[f32]),
) {
    let t = super::translate(p).unwrap();
    assert_eq!(
        t.graph.logical.value_dims(t.outputs[0].tensor),
        t.outputs[0].shape.as_slice(),
        "the recorded value has the declared shape"
    );
    let symbol = t.symbols["s0"];
    let bounds = crate::symbol_bounds(&t, p).unwrap();
    let bind = |n: usize| -> FxHashMap<_, _> {
        t.inputs
            .iter()
            .zip(values(&t, n))
            .map(|(input, value)| (input.tensor, value))
            .collect()
    };
    let mut rt = ReferenceRuntime::load(&t.graph).unwrap();
    rt.search(
        &bounds,
        &[(symbol, 4)].into_iter().collect(),
        &bind(4),
        &harness_search_options(),
    )
    .unwrap();
    for &n in extents {
        rt.set_dim(symbol, n);
        for (id, value) in bind(n) {
            rt.set_data(id, value);
        }
        rt.execute().unwrap();
        check(n, rt.get_f32(t.outputs[0].tensor).unwrap());
    }
}

/// `select` along a dynamic axis: a literal index, an index counted from the
/// end, and an index that is itself a symbolic integer.
#[test]
fn select_on_a_dynamic_axis_takes_negative_and_symbolic_indices() {
    type Picked = fn(usize) -> usize;
    let cases: [(NodeInput, Picked); 4] = [
        (scalar_int("index", 1), |_| 1),
        (scalar_int("index", -1), |n| n - 1),
        (sym_int("index", "last"), |n| n - 1),
        (sym_int("index", "half"), |n| n / 2),
    ];
    for (index, picked) in cases {
        let mut p = parsed_nodes(
            vec![node(
                "torch.ops.aten.select.int",
                vec![tensor_input("self", "x"), scalar_int("dim", 0), index],
                &["y"],
            )],
            &[("x", FLOAT, &[4, 3]), ("y", FLOAT, &[3])],
            &["x"],
            &["y"],
        );
        over_a_dynamic_axis(&mut p, &[("x", S0, 4)]);
        run_over_extents(
            &p,
            &[2, 4, 7],
            |_, n| vec![TypedBuffer::F32((0..n * 3).map(|v| v as f32).collect())],
            |n, got| {
                let row = picked(n);
                let expected: Vec<f32> = (0..3).map(|c| (row * 3 + c) as f32).collect();
                assert_eq!(got, &expected, "row {row} of {n}");
            },
        );
    }
}

/// A slice whose step is a symbolic integer proved positive by its range:
/// `x[::s0 - 1]` is the first and the last row.
#[test]
fn slice_takes_a_symbolic_step() {
    let mut p = parsed_nodes(
        vec![node(
            "torch.ops.aten.slice.Tensor",
            vec![
                tensor_input("self", "x"),
                scalar_int("dim", 0),
                scalar_int("start", 0),
                scalar_int("end", i64::MAX),
                sym_int("step", "last"),
            ],
            &["y"],
        )],
        &[("x", FLOAT, &[4, 3]), ("y", FLOAT, &[2, 3])],
        &["x"],
        &["y"],
    );
    over_a_dynamic_axis(&mut p, &[("x", S0, 4)]);
    run_over_extents(
        &p,
        &[3, 4, 7],
        |_, n| vec![TypedBuffer::F32((0..n * 3).map(|v| v as f32).collect())],
        |n, got| {
            let expected: Vec<f32> = [0, n - 1]
                .iter()
                .flat_map(|row| (0..3).map(move |c| (row * 3 + c) as f32))
                .collect();
            assert_eq!(got, &expected, "rows 0 and {} of {n}", n - 1);
        },
    );
}

/// Two complementary windows of a dynamic axis, joined, are the whole axis
/// again. Their extents are `s0 - s0 // 2` and `s0 // 2`; the result is
/// declared `s0`, and a mask of extent `s0` must line up with it.
#[test]
fn complementary_windows_of_a_dynamic_axis_rejoin_to_the_axis() {
    let slice = |start: NodeInput, end: NodeInput, name: &'static str| {
        node(
            "torch.ops.aten.slice.Tensor",
            vec![
                tensor_input("self", "x"),
                scalar_int("dim", 0),
                start,
                end,
                scalar_int("step", 1),
            ],
            &[name],
        )
    };
    let joined = input(
        "tensors",
        Argument::Tensors(TensorsArg {
            as_tensors: ["tail", "head"]
                .iter()
                .map(|name| TensorName {
                    name: name.to_string(),
                })
                .collect(),
        }),
    );
    let mut p = parsed_nodes(
        vec![
            slice(
                sym_int("start", "half"),
                scalar_int("end", i64::MAX),
                "tail",
            ),
            slice(scalar_int("start", 0), sym_int("end", "half"), "head"),
            node(
                "torch.ops.aten.cat.default",
                vec![joined, scalar_int("dim", 0)],
                &["joined"],
            ),
            node(
                "torch.ops.aten.masked_fill.Scalar",
                vec![
                    tensor_input("self", "joined"),
                    tensor_input("mask", "mask"),
                    scalar_float("value", -999.),
                ],
                &["y"],
            ),
        ],
        &[
            ("x", FLOAT, &[4]),
            ("tail", FLOAT, &[2]),
            ("head", FLOAT, &[2]),
            ("joined", FLOAT, &[4]),
            ("mask", BOOL, &[4]),
            ("y", FLOAT, &[4]),
        ],
        &["x", "mask"],
        &["y"],
    );
    let half = format!("FloorDiv({S0}, Integer(2))");
    let rest = format!("Add({S0}, Mul(Integer(-1), {half}))");
    over_a_dynamic_axis(
        &mut p,
        &[
            ("x", S0, 4),
            ("tail", &rest, 2),
            ("head", &half, 2),
            ("joined", S0, 4),
            ("mask", S0, 4),
            ("y", S0, 4),
        ],
    );
    run_over_extents(
        &p,
        &[2, 4, 7],
        |_, n| {
            vec![
                TypedBuffer::F32((0..n).map(|v| v as f32).collect()),
                TypedBuffer::Bool8((0..n).map(|v| u8::from(v % 3 == 0)).collect()),
            ]
        },
        |n, got| {
            let expected: Vec<f32> = (n / 2..n)
                .chain(0..n / 2)
                .enumerate()
                .map(|(i, v)| if i % 3 == 0 { -999. } else { v as f32 })
                .collect();
            assert_eq!(got, &expected, "extent {n}");
        },
    );
}

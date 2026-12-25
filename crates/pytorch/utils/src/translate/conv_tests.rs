//! `aten.convolution`: transposed results against a scatter loop, and refusals.

use luminal_reference::harness::run_reference;

use super::test_support::*;
use crate::pt2_schema::Node;

/// One value per spatial dimension.
struct Options {
    stride: [i64; 2],
    padding: [i64; 2],
    dilation: [i64; 2],
    output_padding: [i64; 2],
    groups: i64,
}

const PLAIN: Options = Options {
    stride: [1, 1],
    padding: [0, 0],
    dilation: [1, 1],
    output_padding: [0, 0],
    groups: 1,
};

fn convolution(transposed: bool, options: &Options) -> Node {
    node(
        "torch.ops.aten.convolution.default",
        vec![
            tensor_input("input", "x"),
            tensor_input("weight", "w"),
            tensor_input("bias", "b"),
            ints("stride", &options.stride),
            ints("padding", &options.padding),
            ints("dilation", &options.dilation),
            scalar_bool("transposed", transposed),
            ints("output_padding", &options.output_padding),
            scalar_int("groups", options.groups),
        ],
        &["y"],
    )
}

/// Integer-valued floats, so that every sum below is exact.
fn data(shape: [i64; 4], modulus: i64) -> Vec<f32> {
    (0..shape.iter().product::<i64>())
        .map(|i| ((i * 7 + 3) % modulus - modulus / 2) as f32)
        .collect()
}

/// The output's shape and values, adding each input element's scaled kernel.
fn scatter(
    x: &[f32],
    x_shape: [i64; 4],
    w: &[f32],
    w_shape: [i64; 4],
    b: &[f32],
    options: &Options,
) -> ([i64; 4], Vec<f32>) {
    let size = |axis: usize| {
        (x_shape[2 + axis] - 1) * options.stride[axis] - 2 * options.padding[axis]
            + options.dilation[axis] * (w_shape[2 + axis] - 1)
            + options.output_padding[axis]
            + 1
    };
    let y_shape = [x_shape[0], w_shape[1] * options.groups, size(0), size(1)];
    let at = |shape: [i64; 4], index: [i64; 4]| {
        (0..4).fold(0, |flat, axis| flat * shape[axis] + index[axis]) as usize
    };
    let mut y = vec![0.0; y_shape.iter().product::<i64>() as usize];
    for (flat, value) in y.iter_mut().enumerate() {
        *value = b[flat / (y_shape[2] * y_shape[3]) as usize % y_shape[1] as usize];
    }
    let group_in = x_shape[1] / options.groups;
    for flat_x in 0..x.len() as i64 {
        let (n, c) = (
            flat_x / (x_shape[1] * x_shape[2] * x_shape[3]),
            flat_x / (x_shape[2] * x_shape[3]) % x_shape[1],
        );
        let i = [flat_x / x_shape[3] % x_shape[2], flat_x % x_shape[3]];
        for flat_w in 0..w_shape[1] * w_shape[2] * w_shape[3] {
            let k = [flat_w / w_shape[3] % w_shape[2], flat_w % w_shape[3]];
            let c_out = flat_w / (w_shape[2] * w_shape[3]);
            let o = [0, 1].map(|axis| {
                i[axis] * options.stride[axis] + k[axis] * options.dilation[axis]
                    - options.padding[axis]
            });
            if (0..y_shape[2]).contains(&o[0]) && (0..y_shape[3]).contains(&o[1]) {
                let channel = c / group_in * w_shape[1] + c_out;
                y[at(y_shape, [n, channel, o[0], o[1]])] +=
                    x[flat_x as usize] * w[at(w_shape, [c, c_out, k[0], k[1]])];
            }
        }
    }
    (y_shape, y)
}

#[test]
fn transposed_convolution_matches_a_scatter_loop() {
    for (x_shape, w_shape, options) in [
        ([2, 3, 4, 5], [3, 2, 2, 3], PLAIN),
        (
            [2, 6, 4, 3],
            [6, 2, 3, 2],
            Options {
                stride: [3, 2],
                padding: [1, 2],
                dilation: [1, 2],
                output_padding: [2, 1],
                groups: 3,
            },
        ),
        // Padding above `dilation * (kernel - 1)` crops the output.
        (
            [1, 2, 6, 5],
            [2, 1, 2, 1],
            Options {
                stride: [2, 1],
                padding: [3, 1],
                groups: 2,
                ..PLAIN
            },
        ),
    ] {
        let (x, w) = (data(x_shape, 11), data(w_shape, 13));
        let b = [5.0, -3.0, 2.0, 7.0, -1.0, 4.0][..(w_shape[1] * options.groups) as usize].to_vec();
        let (y_shape, expected) = scatter(&x, x_shape, &w, w_shape, &b, &options);
        let t = translate_one(
            convolution(true, &options),
            &[
                ("x", FLOAT, &x_shape),
                ("w", FLOAT, &w_shape),
                ("b", FLOAT, &[b.len() as i64]),
                ("y", FLOAT, &y_shape),
            ],
            &["x", "w", "b"],
            &["y"],
        );
        let shape = t.outputs[0].shape.iter().map(|dim| dim.to_usize());
        assert!(shape.eq(y_shape.iter().map(|&dim| Some(dim as usize))));
        let inputs = [x, w, b].map(Into::into);
        let inputs: Vec<_> = t.inputs.iter().map(|i| i.tensor).zip(inputs).collect();
        let rt = run_reference(&t.graph, &inputs);
        assert_eq!(*rt.get_f32(t.outputs[0].tensor).unwrap(), expected);
    }
}

#[test]
fn unsupported_convolutions_are_refused() {
    let padded = |padding| Options {
        padding: [padding; 2],
        ..PLAIN
    };
    let grouped = Options { groups: 2, ..PLAIN };
    let output_padded = Options {
        output_padding: [1, 0],
        ..PLAIN
    };
    for (transposed, options, dtype, reason) in [
        (true, padded(3), FLOAT, "output size 0 of spatial dimension"),
        (
            true,
            padded(4),
            FLOAT,
            "output size -2 of spatial dimension",
        ),
        (true, PLAIN, INT, "Int inputs are not supported"),
        (true, grouped, FLOAT, "invalid group configuration"),
        (
            false,
            output_padded,
            FLOAT,
            "output_padding is not supported for non-transposed convolution",
        ),
    ] {
        let error = crate::translate::translate(&parsed_nodes(
            vec![convolution(transposed, &options)],
            &[
                ("x", dtype, &[1, 3, 4, 4]),
                ("w", dtype, &[3, 3, 3, 3]),
                ("b", dtype, &[3]),
                ("y", dtype, &[1, 3, 6, 6]),
            ],
            &["x", "w", "b"],
            &["y"],
        ))
        .err()
        .expect(reason);
        assert!(format!("{error:#}").contains(reason), "{error:#}");
    }
}

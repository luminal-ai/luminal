use luminal::prelude::*;

/// Two-dimensional average pooling over a channel-first rank-three or
/// rank-four input.
pub fn avg_pool_2d(
    input: GraphTensor,
    kernel: (usize, usize),
    stride: (usize, usize),
) -> GraphTensor {
    assert!(
        kernel.0 > 0 && kernel.1 > 0,
        "pooling kernel must be nonzero"
    );
    assert!(
        stride.0 > 0 && stride.1 > 0,
        "pooling stride must be nonzero"
    );
    let (input, unbatched) = ensure_batched(input);
    let output = pool_windows(
        input,
        [1, 1, kernel.0, kernel.1],
        [1, 1, stride.0, stride.1],
    );
    if unbatched { output.squeeze(0) } else { output }
}

/// Two-dimensional adaptive average pooling over a channel-first rank-three
/// or rank-four input.
pub fn adaptive_avg_pool_2d(input: GraphTensor, output_size: (usize, usize)) -> GraphTensor {
    assert!(
        output_size.0 > 0 && output_size.1 > 0,
        "adaptive pooling output size must be nonzero"
    );
    let (input, unbatched) = ensure_batched(input);
    let [_, _, height, width]: [IntExpr; 4] = input.dims().try_into().unwrap();
    let (oh, ow) = output_size;
    let (h, w) = (height.to_usize(), width.to_usize());
    assert!(
        h != Some(0) && w != Some(0),
        "adaptive pooling requires nonempty spatial dimensions"
    );
    // For n = q * out + r with r in {0, 1}, bin i starts at i * q
    // and has width q + r. Keep the smaller unfold graph for these sizes.
    let output = match (h, w) {
        (Some(h), Some(w)) if h >= oh && w >= ow && h % oh <= 1 && w % ow <= 1 => pool_windows(
            input,
            [1, 1, h / oh + h % oh, w / ow + w % ow],
            [1, 1, h / oh, w / ow],
        ),
        _ => adaptive_windows(input, oh, ow),
    };
    if unbatched { output.squeeze(0) } else { output }
}

fn adaptive_windows(input: GraphTensor, oh: usize, ow: usize) -> GraphTensor {
    let [batch, channels, height, width]: [IntExpr; 4] = input.dims().try_into().unwrap();
    let shape = [batch, channels, oh.into(), ow.into()];
    // A bin spans n/out plus at most (out - 1)/out from rounding its
    // start down. Round that upper bound up to size the gather.
    let span = |n: IntExpr, out: usize| ((n + 2 * (out - 1)) / out).simplify();
    let windows = [
        batch,
        channels,
        oh.into(),
        ow.into(),
        span(height, oh),
        span(width, ow),
    ];
    let start = |i: IntExpr, n: IntExpr, out: usize| i * n / out;
    let length =
        |i: IntExpr, n: IntExpr, out: usize| ((i + 1) * n + (out - 1)) / out - start(i, n, out);
    // Gather must stay in bounds even for lanes that the select discards.
    let values = input.gather(&[
        input.graph().iota(windows, |c| c[0]),
        input.graph().iota(windows, |c| c[1]),
        input.graph().iota(windows, |c| {
            (start(c[2], height, oh) + c[4]).min(height - 1)
        }),
        input
            .graph()
            .iota(windows, |c| (start(c[3], width, ow) + c[5]).min(width - 1)),
    ]);
    let mask = input.graph().iota(windows, |c| {
        c[4].lt(length(c[2], height, oh)) * c[5].lt(length(c[3], width, ow))
    });
    let zero = input.graph().constant_i32(0);
    let valid = zero.expand_rhs(windows).lt(mask);
    let fill = zero.cast(input.dtype).expand_rhs(windows);
    let sum = valid.select(values, fill).sum(vec![4, 5]);
    let area = input.graph().iota(shape, |c| {
        length(c[2], height, oh) * length(c[3], width, ow)
    });
    let divisor = match input.dtype {
        DType::F32 | DType::F64 => area.rounding_cast(input.dtype),
        _ => area.cast(input.dtype),
    };
    sum / divisor
}

fn ensure_batched(input: GraphTensor) -> (GraphTensor, bool) {
    match input.rank() {
        3 => (input.expand_dim(0, 1), true),
        4 => (input, false),
        rank => panic!("2D pooling expects rank 3 or 4 input, got rank {rank}"),
    }
}

fn pool_windows(input: GraphTensor, kernel: impl ToShape, stride: impl ToShape) -> GraphTensor {
    input
        .unfold(kernel, stride, [1, 1, 1, 1])
        .squeeze(4)
        .squeeze(4)
        .mean(vec![4, 5])
}

#[cfg(test)]
mod tests {
    use super::{adaptive_avg_pool_2d, avg_pool_2d};
    use luminal::prelude::*;

    fn assert_close(got: &[f32], expected: &[f32]) {
        assert_eq!(got.len(), expected.len());
        for (index, (got, expected)) in got.iter().zip(expected).enumerate() {
            assert!(
                (got - expected).abs() < 1e-5,
                "element {index}: got {got}, expected {expected}"
            );
        }
    }

    #[test]
    fn avg_pool_2d_batched() {
        let mut cx = Graph::new();
        let input = cx.tensor(vec![1, 1, 4, 4], DType::F32);
        let output = avg_pool_2d(input, (2, 2), (2, 2));

        assert_eq!(
            output.dims(),
            [
                IntExpr::from(1),
                IntExpr::from(1),
                IntExpr::from(2),
                IntExpr::from(2),
            ]
        );
        let rt = luminal_reference::harness::run_reference(
            &cx,
            &[(
                input.id,
                (1..=16)
                    .map(|value| value as f32)
                    .collect::<Vec<_>>()
                    .into(),
            )],
        );
        assert_close(
            rt.get_f32(output.id).expect("pool output"),
            &[3.5, 5.5, 11.5, 13.5],
        );
    }

    #[test]
    fn avg_pool_2d_unbatched() {
        let mut cx = Graph::new();
        let input = cx.tensor(vec![1, 4, 4], DType::F32);
        let output = avg_pool_2d(input, (2, 2), (2, 2));

        assert_eq!(
            output.dims(),
            [IntExpr::from(1), IntExpr::from(2), IntExpr::from(2)]
        );
        let rt = luminal_reference::harness::run_reference(
            &cx,
            &[(
                input.id,
                (1..=16)
                    .map(|value| value as f32)
                    .collect::<Vec<_>>()
                    .into(),
            )],
        );
        assert_close(
            rt.get_f32(output.id).expect("pool output"),
            &[3.5, 5.5, 11.5, 13.5],
        );
    }

    #[test]
    fn adaptive_avg_pool_2d_uses_variable_bin_widths() {
        let mut cx = Graph::new();
        let input = cx.tensor(vec![1, 1, 1, 5], DType::F32);
        let output = adaptive_avg_pool_2d(input, (1, 3));
        let rt = luminal_reference::harness::run_reference(
            &cx,
            &[(input.id, vec![1f32, 2., 3., 4., 5.].into())],
        );
        assert_close(rt.get_f32(output.id).unwrap(), &[1.5, 3., 4.5]);
    }

    #[test]
    fn adaptive_avg_pool_2d_excludes_nan_outside_symbolic_bins() {
        let mut cx = Graph::new();
        let input = cx.tensor(
            [1.into(), 1.into(), 1.into(), IntExpr::from('w')],
            DType::F32,
        );
        let output = adaptive_avg_pool_2d(input, (1, 3));
        cx.set_dim('w', 5);
        let rt = luminal_reference::harness::run_reference(
            &cx,
            &[(input.id, vec![1f32, 2., f32::NAN, 4., 5.].into())],
        );
        let values = rt.get_f32(output.id).unwrap();
        assert_eq!(values[0], 1.5);
        assert!(values[1].is_nan());
        assert_eq!(values[2], 4.5);
    }

    #[test]
    fn adaptive_avg_pool_2d_expands_height_and_reduces_width() {
        let mut cx = Graph::new();
        let input = cx.tensor(vec![1, 2, 5], DType::F32);
        let output = adaptive_avg_pool_2d(input, (3, 3));
        assert_eq!(output.dims(), [1, 3, 3].map(IntExpr::from));
        let values = (1..=10).map(|x| x as f32).collect::<Vec<_>>();
        let rt = luminal_reference::harness::run_reference(&cx, &[(input.id, values.into())]);
        assert_close(
            rt.get_f32(output.id).unwrap(),
            &[1.5, 3., 4.5, 4., 5.5, 7., 6.5, 8., 9.5],
        );
    }

    #[test]
    fn adaptive_avg_pool_2d_uses_overlapping_windows() {
        let mut cx = Graph::new();
        let input = cx.tensor(vec![1, 1, 5, 5], DType::F32);
        let output = adaptive_avg_pool_2d(input, (2, 2));

        assert_eq!(
            output.dims(),
            [
                IntExpr::from(1),
                IntExpr::from(1),
                IntExpr::from(2),
                IntExpr::from(2),
            ]
        );
        let rt = luminal_reference::harness::run_reference(
            &cx,
            &[(
                input.id,
                (1..=25)
                    .map(|value| value as f32)
                    .collect::<Vec<_>>()
                    .into(),
            )],
        );
        assert_close(
            rt.get_f32(output.id).expect("pool output"),
            &[7.0, 9.0, 17.0, 19.0],
        );
    }
}

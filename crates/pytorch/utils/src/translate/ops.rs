//! Category lowerings for the common ATen surface (port batch 1).
//!
//! Each method lowers one ATen target (or family) onto the recorder
//! frontend. The parked translator's ShapeTracker-era helpers are replaced
//! by the recorder's explicit views; `util` carries the shared helpers.

use anyhow::{Context, Result, bail};
use luminal::frontend::binary::MAX_STRUCTURAL_POW;
use luminal::prelude::*;

use super::Translator;
use super::util::{self, normalize_dim};
use crate::pt2_schema::{Argument, Node};

/// Reduction family for the keepdim-aware `sum`/`mean`/`max`/`min`/`prod`.
#[derive(Clone, Copy)]
pub(super) enum ReductionOp {
    Sum,
    Mean,
    Max,
    Min,
    Prod,
}

impl Translator<'_> {
    // ---------------------------------------------------------------
    // Elementwise
    // ---------------------------------------------------------------

    pub(super) fn comparison(
        &mut self,
        node: &Node,
        cmp: impl FnOnce(GraphTensor, GraphTensor) -> GraphTensor,
    ) -> Result<GraphTensor> {
        let a = self.operand(&node.inputs[0])?;
        let b = if let Some(t) = self.optional_tensor_operand(&node.inputs[1])? {
            t
        } else {
            // Unlike arithmetic, torch rounds a comparison's scalar to the
            // operands' common dtype before comparing.
            match self.opmath {
                Some(opmath) => {
                    let literal = self.scalar(&node.inputs[1], opmath.common)?;
                    super::convert(literal, opmath.compute)
                }
                None => self.scalar(&node.inputs[1], a.dtype)?,
            }
        };
        let (a, b) = util::broadcast_binary(a, b);
        Ok(cmp(a, b))
    }

    /// Lower `aten.one_hot` over its valid input domain. ATen requires a LongTensor
    /// whose values are in `[0, num_classes)`; outside that domain it raises rather
    /// than producing a tensor. Export records a concrete positive class count, so
    /// equality against the class coordinate is the operation's exact value semantics.
    pub(super) fn translate_one_hot(&mut self, node: &Node) -> Result<GraphTensor> {
        let input = self.operand(&node.inputs[0])?;
        anyhow::ensure!(
            input.dtype == DType::I64,
            "one_hot requires an int64 input, got {:?}",
            input.dtype
        );
        let num_classes = self.int_arg(&node.inputs[1])?;
        anyhow::ensure!(
            num_classes > 0,
            "one_hot requires an exported positive num_classes, got {num_classes}"
        );
        let num_classes = usize::try_from(num_classes)?;
        let rank = input.rank();
        let mut output_shape = input.dims();
        output_shape.push(num_classes.into());
        let input = input.expand_dim(rank, num_classes);
        let classes = self
            .cx
            .iota(output_shape, move |coordinates| coordinates[rank])
            .cast(DType::I64);
        Ok(input.eq(classes).cast(self.output_meta_dtype(node)?))
    }

    pub(super) fn logical_binary(
        &mut self,
        node: &Node,
        or: bool,
        xor: bool,
    ) -> Result<GraphTensor> {
        let a = self.operand(&node.inputs[0])?;
        let b = self.operand(&node.inputs[1])?;
        let (a, b) = util::broadcast_binary(a, b);
        let (a, b) = (self.truth(a), self.truth(b));
        Ok(if or {
            a.logical_or(b)
        } else if xor {
            a.logical_or(b).logical_and(a.logical_and(b).logical_not())
        } else {
            a.logical_and(b)
        })
    }

    pub(super) fn pow_tensor_scalar(&mut self, node: &Node) -> Result<GraphTensor> {
        let a = self.operand(&node.inputs[0])?;
        let exponent = self.get_float_arg(node, 1)?;
        if Self::torch_wraps(a.dtype) {
            // Torch's integer power is exact repeated multiplication, which
            // wraps modulo 2^w: square-and-multiply through the wrapping
            // family. Torch refuses a negative integer power of an integer.
            anyhow::ensure!(
                exponent >= 0.0 && exponent.fract() == 0.0,
                "integer pow needs a non-negative integer exponent, got {exponent}"
            );
            let mut remaining = exponent as u64;
            let mut result = self.constant_like(a, 1.0);
            let mut base = a;
            while remaining > 0 {
                if remaining & 1 == 1 {
                    result = self.torch_mul(result, base);
                }
                remaining >>= 1;
                if remaining > 0 {
                    base = self.torch_mul(base, base);
                }
            }
            return Ok(result);
        }
        if !super::is_float(a.dtype) {
            return Ok(a.pow(exponent as f32));
        }
        // Torch's tensor-scalar pow lowers these two exponents to sqrt and
        // reciprocal sqrt, which differ from C `pow` at -0.0 and -inf.
        if exponent == 0.5 {
            return Ok(a.sqrt());
        }
        if exponent == -0.5 {
            return Ok(a.sqrt().reciprocal());
        }
        // Small integral exponents are exact repeated multiplication, which
        // keeps the sign of a negative base.
        if exponent.fract() == 0.0 && exponent.abs() <= MAX_STRUCTURAL_POW as f64 {
            return Ok(a.pow(exponent as f32));
        }
        let b = self.constant_like(a, exponent);
        Ok(self.real_pow(a, b))
    }

    pub(super) fn pow_tensor_tensor(&mut self, node: &Node) -> Result<GraphTensor> {
        let a = self.operand(&node.inputs[0])?;
        let b = self.operand(&node.inputs[1])?;
        let (a, b) = util::broadcast_binary(a, b);
        if super::is_float(a.dtype) {
            return Ok(self.real_pow(a, b));
        }
        let result = (b * a.log2()).exp2();
        // The logarithmic form yields NaN for zero exponents at zero or nonfinite bases.
        let zero = self.constant_like(b, 0.0);
        let one = self.constant_like(a, 1.0);
        Ok(b.eq(zero).select(one, result))
    }

    pub(super) fn pow_scalar_base(&mut self, node: &Node) -> Result<GraphTensor> {
        let base = self.get_float_arg(node, 0)?;
        let b = self.operand(&node.inputs[1])?;
        let base = self.floating_scalar(base, b.dtype).expand_rhs(b.dims());
        Ok(self.real_pow(base, b))
    }

    /// Torch's real-valued `pow(a, b)` over already-broadcast float operands
    /// of one dtype: C `pow`, which torch follows everywhere except the
    /// tensor-scalar `±0.5` exponents.
    ///
    /// The magnitude is `2^(b * log2|a|)`. On top of it:
    /// - `b == 0` gives 1 for every `a`, and `a == 1` gives 1 for every `b`,
    ///   NaN included;
    /// - `|a| == 1` gives magnitude 1 for every `b`, where the logarithmic
    ///   form computes `0 * inf`;
    /// - a negative-signed base (`-0.0` and `-inf` included) to an odd
    ///   integral power is negative;
    /// - a finite negative base to a non-integral power is NaN.
    fn real_pow(&mut self, a: GraphTensor, b: GraphTensor) -> GraphTensor {
        let zero = self.constant_like(a, 0.0);
        let one = self.constant_like(a, 1.0);
        let half = self.constant_like(a, 0.5);
        let neg_inf = self.constant_like(a, f64::NEG_INFINITY);
        let nan = self.constant_like(a, f64::NAN);

        let abs = a.abs();
        let magnitude = abs.eq(one).select(one, (b * abs.log2()).exp2());
        // NaN is not integral; ±inf is, and halves to itself, so it is even.
        // Every F32 at or past 2^24 is an even integer, and halving is exact.
        let integral = b.eq(b.trunc());
        let halved = b * half;
        let odd = integral.logical_and(halved.ne(halved.trunc()));
        // The sign bit, read without a bit cast: 1 / -0.0 is -inf.
        let negative = a
            .lt(zero)
            .logical_or(a.eq(zero).logical_and(a.reciprocal().lt(zero)));
        let signed = odd.logical_and(negative).select(-magnitude, magnitude);
        let not_real = a
            .lt(zero)
            .logical_and(a.gt(neg_inf))
            .logical_and(integral.logical_not());
        let result = not_real.select(nan, signed);
        b.eq(zero).logical_or(a.eq(one)).select(one, result)
    }

    pub(super) fn fmod_remainder(&mut self, node: &Node, fmod: bool) -> Result<GraphTensor> {
        let a = self.operand(&node.inputs[0])?;
        let b = if let Some(t) = self.optional_tensor_operand(&node.inputs[1])? {
            t
        } else {
            self.scalar(&node.inputs[1], a.dtype)?
        };
        let (a, b) = util::broadcast_binary(a, b);
        if matches!(
            a.dtype,
            DType::Int | DType::I64 | DType::I8 | DType::I16 | DType::U8
        ) {
            let dtype = a.dtype;
            // Small integers compute in i32. Never pass integer payloads
            // through floating division: even f64 cannot represent all i64s.
            let (a, b) = if matches!(dtype, DType::Int | DType::I64) {
                (a, b)
            } else {
                (a.cast(DType::Int), b.cast(DType::Int))
            };
            let r = a.trunc_rem(b);
            if fmod {
                return Ok(r.cast(dtype));
            }
            let adjust = self.remainder_sign_disagreement(r, b);
            return Ok((r + b * adjust).cast(dtype));
        }
        if fmod {
            return Ok(a % b);
        }
        // Floating Python-style remainder: a - floor(a/b)*b.
        Ok(a - (a / b).floor() * b)
    }

    // ---------------------------------------------------------------
    // Movement
    // ---------------------------------------------------------------

    pub(super) fn translate_view(&mut self, node: &Node) -> Result<GraphTensor> {
        let x = self.operand(&node.inputs[0])?;
        // Prefer the symbolic target (sym-int entries and compound sympy
        // expressions resolve through the parser); fall back to the sym-int
        // list reader, which keeps symbolic entries symbolic.
        let target = match self.resolve_shape_arg(node, 1) {
            Some(target) => target,
            None => self.get_int_exprs_arg(node, 1)?,
        };
        // Export already solved the inferred dimension under its shape
        // guards. Preserve that expression instead of introducing a quotient
        // such as (s * 8) / s which obscures exact divisibility in the recorder.
        let dims = if target.contains(&IntExpr::from(-1i32)) {
            let name = Self::tensor_output_names(node)
                .into_iter()
                .next()
                .ok_or_else(|| anyhow::anyhow!("view has no output metadata"))?;
            let meta = self.tensor_meta(&name)?.clone();
            let inferred = self.boundary_shape(&meta, &name)?;
            target
                .iter()
                .zip(inferred)
                .map(|(given, solved)| {
                    if *given == IntExpr::from(-1i32) {
                        solved
                    } else {
                        *given
                    }
                })
                .collect()
        } else {
            target
        };
        Ok(util::reshape_tensor(x, &dims))
    }

    pub(super) fn translate_flatten(&mut self, node: &Node) -> Result<GraphTensor> {
        let x = self.operand(&node.inputs[0])?;
        let start = normalize_dim(
            node.inputs.get(1).and_then(|i| i.arg.as_int()).unwrap_or(0),
            x.rank(),
        );
        let end = normalize_dim(
            node.inputs
                .get(2)
                .and_then(|i| i.arg.as_int())
                .unwrap_or(-1),
            x.rank(),
        );
        let mut out = x;
        for _ in start..end {
            out = out.merge_dims(start, start + 1);
        }
        Ok(out)
    }

    pub(super) fn translate_slice(&mut self, node: &Node) -> Result<GraphTensor> {
        let x = self.operand(&node.inputs[0])?;
        let rank = x.rank();
        let dim = normalize_dim(self.get_int_arg(node, 1)?, rank);
        let start = match node.inputs.get(2) {
            Some(input) if !matches!(&input.arg, crate::pt2_schema::Argument::Other(value) if value.get("as_none").is_some()) =>
            {
                let expr = self
                    .resolve_arg_as_expression(&input.arg)
                    .ok_or_else(|| anyhow::anyhow!("slice start is not an expression"))?;
                util::normalize_slice_bound(expr, x.dims()[dim])
            }
            _ => IntExpr::from(0),
        };
        let end = match node.inputs.get(3) {
            Some(input) if !matches!(&input.arg, crate::pt2_schema::Argument::Other(value) if value.get("as_none").is_some()) =>
            {
                let expr = self
                    .resolve_arg_as_expression(&input.arg)
                    .ok_or_else(|| anyhow::anyhow!("slice end is not an expression"))?;
                // Negative ATen endpoints are relative to the axis extent;
                // -1 excludes the final element, it is not an open-end sentinel.
                util::normalize_slice_bound(expr, x.dims()[dim])
            }
            _ => x.dims()[dim],
        };
        let ranges = super::sympy::sym_char_ranges(&crate::pt2_parser::SymDimMap {
            sym_to_symbol: self.symbols.clone(),
            ranges: self.ranges.clone(),
        });
        let start =
            super::sympy::simplify_expr_with_ranges(start.max(0).min(x.dims()[dim]), &ranges);
        let end = super::sympy::simplify_expr_with_ranges(
            end.max(0).min(x.dims()[dim]).max(start),
            &ranges,
        );
        let step = match node.inputs.get(4) {
            Some(input) => self
                .resolve_arg_as_expression(&input.arg)
                .ok_or_else(|| anyhow::anyhow!("slice step is not an integer expression"))?,
            None => 1.into(),
        };
        anyhow::ensure!(
            super::sympy::bounds_of_expr(step, &ranges)
                .min
                .is_some_and(|v| v > 0),
            "slice step must be provably positive, got {step}"
        );
        if step != IntExpr::from(1) {
            let name = Self::tensor_output_names(node)
                .into_iter()
                .next()
                .ok_or_else(|| anyhow::anyhow!("slice has no output metadata"))?;
            let shape = self.tensor_meta_to_shape(self.tensor_meta(&name)?)?;
            let start = start.max(0).min(x.dims()[dim]);
            let coords = (0..rank)
                .map(|axis| {
                    self.cx.iota(shape.clone(), |c| {
                        if axis == dim {
                            start + c[axis] * step
                        } else {
                            c[axis]
                        }
                    })
                })
                .collect::<Vec<_>>();
            return Ok(x.gather(&coords));
        }
        // Export has already solved the correlated endpoint constraints. Use
        // its symbolic extent rather than interval-bounding max(p+1,p)-p as
        // independent occurrences of p (which can invent negative lengths).
        // The offset remains the original runtime expression.
        let extent = Self::tensor_output_names(node)
            .first()
            .and_then(|name| self.tensor_meta(name).ok())
            .map(|meta| self.tensor_meta_to_shape(meta))
            .transpose()?
            .map(|shape| shape[dim])
            .unwrap_or_else(|| {
                super::sympy::simplify_expr_with_ranges((end - start).max(0), &ranges)
            });
        // Even a constant crop of a symbolic source needs the exported
        // extent. The generic view would clamp it again (e.g. min(n, 64)),
        // forgetting the constraints that already proved the result is 64.
        if !x.dims()[dim].to_symbols().is_empty()
            || !start.to_symbols().is_empty()
            || !extent.to_symbols().is_empty()
        {
            return Ok(util::axis_slice(x, dim, start, extent));
        }
        let mut ranges: Vec<(IntExpr, IntExpr)> = x.dims().iter().map(|d| (0.into(), *d)).collect();
        ranges[dim] = (start, start + extent);
        Ok(x.slice(ranges))
    }

    pub(super) fn translate_select(&mut self, node: &Node) -> Result<GraphTensor> {
        let x = self.operand(&node.inputs[0])?;
        let dim = normalize_dim(self.get_int_arg(node, 1)?, x.rank());
        let index = self
            .resolve_arg_as_expression(&node.inputs[2].arg)
            .ok_or_else(|| anyhow::anyhow!("select index is not an integer expression"))?;
        let index = util::normalize_slice_bound(index, x.dims()[dim]);
        if !index.to_symbols().is_empty() {
            return Ok(util::axis_slice(x, dim, index, 1.into()).squeeze(dim));
        }
        let mut ranges: Vec<(IntExpr, IntExpr)> = x.dims().iter().map(|d| (0.into(), *d)).collect();
        ranges[dim] = (index, index + 1);
        Ok(x.slice(ranges).squeeze(dim))
    }

    pub(super) fn translate_expand(&mut self, node: &Node) -> Result<GraphTensor> {
        let x = self.operand(&node.inputs[0])?;
        // The result metadata has already applied expand's `-1` keep-axis
        // spelling and retains compound dynamic extents such as `s + 1`.
        // Reading the raw size list can mistake an unbacked SymInt hint for
        // the literal extent (the growing-cache path used to turn `s + 1`
        // into `1`), which attempts to shrink a non-unit axis.
        let name = Self::tensor_output_names(node)
            .into_iter()
            .next()
            .context("expand has no output metadata")?;
        let mut target = self.tensor_meta_to_shape(self.tensor_meta(&name)?)?;
        let rank = target.len();
        let mut out = x;
        while out.rank() < rank {
            out = out.expand_dim(0, 1usize);
        }
        for (axis, source) in out.dims().into_iter().enumerate() {
            if source.simplify().as_num() != Some(1) {
                // Dynamo can leave the first decode's literal sequence hint
                // in repeat_kv's expand list even after the cache extent is
                // promoted to `s + 1`. Expand can only change a proven unit
                // axis; every non-unit (including symbolic) source axis is
                // necessarily a keep-axis on every valid invocation.
                target[axis] = source;
            }
        }
        Ok(out.expand(target))
    }

    /// `repeat(counts)`: tile each axis by its count. A count is a
    /// dimension expression, literal or symbolic. torch refuses a negative
    /// count, so one that torch's ranges do not prove nonnegative is
    /// refused here rather than tiled by whatever it evaluates to. More
    /// counts than axes prepend size-1 axes, as torch does.
    pub(super) fn translate_repeat(&mut self, node: &Node) -> Result<GraphTensor> {
        let mut x = self.operand(&node.inputs[0])?;
        let repeats = self.get_int_exprs_arg(node, 1)?;
        for count in &repeats {
            anyhow::ensure!(
                self.provably_nonnegative(*count),
                "repeat count `{count}` is not proved nonnegative by the program's \
                 dimension ranges"
            );
        }
        anyhow::ensure!(
            repeats.len() >= x.rank(),
            "repeat received {} counts for a rank-{} tensor",
            repeats.len(),
            x.rank()
        );
        while x.rank() < repeats.len() {
            x = x.expand_dim(0, 1usize);
        }
        Ok(x.repeat(repeats))
    }

    pub(super) fn translate_stack(&mut self, node: &Node) -> Result<GraphTensor> {
        let tensors = node.inputs[0]
            .arg
            .as_tensors()
            .ok_or_else(|| anyhow::anyhow!("stack: first operand is not a tensor list"))?;
        let raw_axis = self.named_int_arg(node, "dim").unwrap_or(0);
        let mut values = Vec::with_capacity(tensors.len());
        for t in tensors {
            values.push(
                *self
                    .values
                    .get(&t.name)
                    .ok_or_else(|| anyhow::anyhow!("stack: unknown tensor {}", t.name))?,
            );
        }
        let first = values.first().context("stack: empty tensor list")?;
        let output_rank = first.rank() + 1;
        let axis = if raw_axis < 0 {
            raw_axis + output_rank as i64
        } else {
            raw_axis
        };
        let axis = usize::try_from(axis)
            .ok()
            .filter(|axis| *axis < output_rank)
            .with_context(|| {
                format!("stack: axis {raw_axis} out of range for output rank {output_rank}")
            })?;
        Ok(self.cx.stack(&values, axis))
    }

    // ---------------------------------------------------------------
    // Reductions
    // ---------------------------------------------------------------

    pub(super) fn translate_reduction(
        &mut self,
        node: &Node,
        op: ReductionOp,
    ) -> Result<GraphTensor> {
        let x = self.operand(&node.inputs[0])?;
        let dims = self.optional_int_list(node, 1)?;
        let rank = x.rank();
        // A rank-0 value has no axis: the only dims torch accepts there name
        // nothing, so the reduction and its keepdim are both the identity.
        if rank == 0
            && let Some(&dim) = dims.iter().find(|&&d| d != 0 && d != -1)
        {
            bail!("dim {dim} is out of range for a rank-0 value");
        }
        let axes: Vec<usize> = if rank == 0 || dims.is_empty() {
            (0..rank).collect()
        } else {
            dims.iter().map(|&d| normalize_dim(d, rank)).collect()
        };
        let keepdim = self
            .inputs_bool(node, "keepdim")
            .or_else(|| node.inputs.get(2).and_then(|i| i.arg.as_bool()))
            .unwrap_or(false);
        let result = match op {
            ReductionOp::Sum => self.torch_sum(x, axes.clone()),
            ReductionOp::Mean => x.mean(axes.clone()),
            ReductionOp::Max => x.max(axes.clone()),
            ReductionOp::Min => x.min(axes.clone()),
            ReductionOp::Prod => self.torch_prod(x, axes.clone()),
        };
        Ok(if keepdim {
            keep_axes(result, &axes)
        } else {
            result
        })
    }

    pub(super) fn translate_argextremum(&mut self, node: &Node, max: bool) -> Result<GraphTensor> {
        let x = self.operand(&node.inputs[0])?;
        let keepdim = self
            .inputs_bool(node, "keepdim")
            .or_else(|| node.inputs.get(2).and_then(|i| i.arg.as_bool()))
            .unwrap_or(false);
        let dim = node.inputs.get(1).and_then(|i| i.arg.as_int());
        let rank = x.rank();
        let axes = match dim {
            Some(d) if rank == 0 => {
                anyhow::ensure!(d == 0 || d == -1, "argextremum: scalar dim must be 0 or -1");
                Vec::new()
            }
            Some(d) => vec![normalize_dim(d, rank)],
            None => (0..rank).collect(),
        };
        for &axis in &axes {
            anyhow::ensure!(
                x.dims()[axis].to_usize() != Some(0),
                "argextremum: reduction axis {axis} must be nonempty"
            );
        }
        let result = if rank == 0 {
            self.cx.constant_i32(0)
        } else if dim.is_none() {
            let flat = util::reshape_tensor(x, &[x.dims().into_iter().product()]);
            if max { flat.argmax(0) } else { flat.argmin(0) }
        } else if max {
            x.argmax(axes[0])
        } else {
            x.argmin(axes[0])
        };
        let dtype = self.output_meta_dtype(node).unwrap_or(DType::I64);
        let result = if result.dtype != dtype {
            result.cast(dtype)
        } else {
            result
        };
        Ok(if keepdim {
            keep_axes(result, &axes)
        } else {
            result
        })
    }

    pub(super) fn translate_cumulative(&mut self, node: &Node, prod: bool) -> Result<GraphTensor> {
        let x = self.operand(&node.inputs[0])?;
        // ATen casts BEFORE scanning: absent dtype promotes bool/integer
        // inputs to int64; an explicit dtype overrides that default. PT2's
        // output metadata has already resolved both cases, even when the
        // exported node has no dtype argument or explicit cast. Luminal's
        // scans themselves preserve their operand dtype.
        let result = self.output_meta_dtype(node)?;
        let x = super::convert(x, result);
        let dim = self.get_int_arg(node, 1)?;
        // A rank-0 scan is the identity AFTER the dtype conversion.
        if x.rank() == 0 {
            if dim != 0 && dim != -1 {
                bail!("dim {dim} is out of range for a rank-0 value");
            }
            return Ok(x);
        }
        let dim = normalize_dim(dim, x.rank());
        // The running total accumulates in the result dtype's opmath
        // (ATen's `acc_type`: F32 for F16/BF16) and each partial sum is
        // rounded to the result dtype once. A half-precision scan that
        // rounded every step would drift by whole ulps of the total.
        let compute = super::opmath_compute(result);
        let x = super::convert(x, compute);
        let scanned = self.torch_scan(x, dim, prod);
        Ok(super::convert(scanned, result))
    }

    /// `max.dim` / `min.dim`: values and indices into one graph.
    pub(super) fn translate_dim_extremum(&mut self, node: &Node, max: bool) -> Result<()> {
        let x = self.operand(&node.inputs[0])?;
        let dim = normalize_dim(self.get_int_arg(node, 1)?, x.rank());
        let keepdim = self
            .inputs_bool(node, "keepdim")
            .or_else(|| node.inputs.get(2).and_then(|i| i.arg.as_bool()))
            .unwrap_or(false);
        let (values, indices) = if max {
            (x.max(vec![dim]), x.argmax(dim))
        } else {
            (x.min(vec![dim]), x.argmin(dim))
        };
        let indices = if indices.dtype != DType::I64 {
            indices.cast(DType::I64)
        } else {
            indices
        };
        let (values, indices) = if keepdim {
            (
                values.expand_dim(dim, 1usize),
                indices.expand_dim(dim, 1usize),
            )
        } else {
            (values, indices)
        };
        self.bind_outputs(node, vec![values, indices])
    }

    // ---------------------------------------------------------------
    // Creation and selection
    // ---------------------------------------------------------------

    pub(super) fn translate_full(&mut self, node: &Node, like: bool) -> Result<GraphTensor> {
        let (shape, dtype) = if like {
            let x = self.operand(&node.inputs[0])?;
            (x.dims(), self.output_meta_dtype(node).unwrap_or(x.dtype))
        } else {
            (
                self.get_int_exprs_arg(node, 0)?,
                self.output_meta_dtype(node)?,
            )
        };
        // A symbolic fill (`torch.full(shape, x.shape[0])`) is a scalar like
        // any other; a literal keeps its exact double.
        if let Some(fill) = node.inputs.get(1)
            && matches!(
                fill.arg,
                Argument::SymInt(_) | Argument::Expr(_) | Argument::SymBool(_)
            )
        {
            return Ok(self.scalar(fill, dtype)?.expand_rhs(shape));
        }
        // A fill named by another value of the graph (a symbolic float, a
        // scalar read out of a tensor) is that value, converted.
        if let Some(name) = node.inputs.get(1).and_then(|fill| fill.arg.as_value_name()) {
            let value = self
                .values
                .get(name)
                .copied()
                .with_context(|| format!("{} names unknown scalar {name}", node.target))?;
            return Ok(super::convert(value, dtype).expand_rhs(shape));
        }
        let value = self.get_number_arg(node, 1)?;
        Ok(self.full_tensor(shape, dtype, value))
    }

    pub(super) fn translate_arange(&mut self, node: &Node, _kind: u8) -> Result<GraphTensor> {
        let dtype = self.output_meta_dtype(node)?;
        // PT2 omits default arguments. Read by schema name, and preserve
        // symbolic scalar operands rather than interpreting them as literals.
        // A Python float remains F64 through the progression and is converted
        // only at the declared output boundary; integer/symbolic progressions
        // stay in exact IntExpr arithmetic.
        enum ArangeArg {
            Integer(IntExpr),
            Float(f64),
        }
        let argument = |name: &str, default: i64| -> Result<ArangeArg> {
            let Some(input) = node.inputs.iter().find(|input| input.name == name) else {
                return Ok(ArangeArg::Integer(IntExpr::from(default)));
            };
            if let Some(value) = input.arg.as_float() {
                return Ok(ArangeArg::Float(value));
            }
            if let Some(value) = input.arg.as_bool() {
                return Ok(ArangeArg::Integer(IntExpr::from(i64::from(value))));
            }
            self.resolve_arg_as_expression(&input.arg)
                .map(ArangeArg::Integer)
                .ok_or_else(|| anyhow::anyhow!("{}: unsupported {name} argument", node.target))
        };
        let start = argument("start", 0)?;
        let step = argument("step", 1)?;
        if matches!(&step, ArangeArg::Integer(value) if value.as_num() == Some(0))
            || matches!(&step, ArangeArg::Float(value) if *value == 0.0)
        {
            bail!("arange step must be nonzero");
        }
        // Export provides the exact extent, including ceil division for
        // non-divisible steps and descending ranges. No hint is substituted.
        let name = Self::tensor_output_names(node)
            .into_iter()
            .next()
            .ok_or_else(|| anyhow::anyhow!("arange has no output metadata"))?;
        let meta = self.tensor_meta(&name)?.clone();
        let shape = self.boundary_shape(&meta, &name)?;
        match (start, step) {
            (ArangeArg::Integer(start), ArangeArg::Integer(step)) => Ok(self
                .cx
                .iota(shape, move |coordinates| coordinates[0] * step + start)
                .cast(dtype)),
            (start, step) => {
                let coordinate = self
                    .cx
                    .iota(shape, |coordinates| coordinates[0])
                    .cast(DType::F64);
                let mut materialize = |value| match value {
                    ArangeArg::Integer(expr) => self.cx.constant_i32(expr).cast(DType::F64),
                    ArangeArg::Float(value) => self.cx.constant_f64(value),
                };
                let start = materialize(start);
                let step = materialize(step);
                let shape = coordinate.dims();
                let integer_output = matches!(
                    dtype,
                    DType::Int
                        | DType::I64
                        | DType::U64
                        | DType::I8
                        | DType::U8
                        | DType::I16
                        | DType::U16
                );
                if integer_output {
                    // ATen converts float start/step scalars to the declared
                    // integer dtype before forming the progression.
                    let coordinate = coordinate.trunc_cast(dtype);
                    let start = start.trunc_cast(dtype).expand_rhs(shape.clone());
                    let step = step.trunc_cast(dtype).expand_rhs(shape);
                    Ok(coordinate * step + start)
                } else {
                    let start = start.expand_rhs(shape.clone());
                    let step = step.expand_rhs(shape);
                    Ok((coordinate * step + start).cast(dtype))
                }
            }
        }
    }

    /// `zeros_like`/`ones_like`: a full tensor at the operand's own dims.
    pub(super) fn translate_like_fill(&mut self, node: &Node, value: f64) -> Result<GraphTensor> {
        let x = self.operand(&node.inputs[0])?;
        Ok(self.full_tensor(x.dims(), x.dtype, value))
    }

    pub(super) fn translate_scalar_tensor(&mut self, node: &Node) -> Result<GraphTensor> {
        let dtype = self.output_meta_dtype(node)?;
        self.scalar_operand(&node.inputs[0], dtype)
    }

    pub(super) fn translate_where(
        &mut self,
        node: &Node,
        scalar_other: bool,
    ) -> Result<GraphTensor> {
        let condition = self.operand(&node.inputs[0])?;
        let a = self.operand(&node.inputs[1])?;
        // torch promotes the two branches to the result dtype; the
        // condition is a mask and is never promoted with them.
        let dtype = self.output_meta_dtype(node).unwrap_or(a.dtype);
        let b = if scalar_other {
            self.scalar(&node.inputs[2], dtype)?
        } else {
            self.operand(&node.inputs[2])?
        };
        let a = super::convert(a, dtype);
        let b = super::convert(b, dtype);
        Ok(self.select(condition, a, b))
    }

    pub(super) fn translate_masked_fill_scalar(&mut self, node: &Node) -> Result<GraphTensor> {
        let x = self.operand(&node.inputs[0])?;
        let mask = self.operand(&node.inputs[1])?;
        let fill = self.scalar(&node.inputs[2], x.dtype)?.expand_rhs(x.dims());
        // `masked_fill(mask, value)` = `where(mask, value, x)`.
        Ok(self.select(mask, fill, x))
    }

    pub(super) fn translate_clamp(&mut self, node: &Node) -> Result<GraphTensor> {
        let x = self.operand(&node.inputs[0])?;
        let dtype = self.output_meta_dtype(node)?;
        let mut out = super::convert(x, dtype);
        for name in ["min", "max"] {
            if let Some(input) = node.inputs.iter().find(|input| input.name == name)
                && (input.arg.as_int().is_some() || input.arg.as_float().is_some())
            {
                let bound = self.scalar(input, dtype)?.expand_rhs(x.dims());
                out = if name == "min" {
                    out.maximum(bound)
                } else {
                    out.minimum(bound)
                };
            }
        }
        Ok(out)
    }

    pub(super) fn translate_clamp_tensor(&mut self, node: &Node) -> Result<GraphTensor> {
        let x = self.operand(&node.inputs[0])?;
        let mut out = x;
        if let Some(min) = self.named_tensor_operand(node, "min")? {
            let (out_b, min) = util::broadcast_binary(out, min);
            out = out_b.maximum(min);
        }
        if let Some(max) = self.named_tensor_operand(node, "max")? {
            let (out_b, max) = util::broadcast_binary(out, max);
            out = out_b.minimum(max);
        }
        Ok(out)
    }

    pub(super) fn translate_softmax(&mut self, node: &Node, log: bool) -> Result<GraphTensor> {
        let x = self.operand(&node.inputs[0])?;
        // ATen treats a scalar's dim 0/-1 as a singleton axis. Lower that
        // axis explicitly so max/sum stay in range and infinities retain
        // the same IEEE behavior as a length-one softmax.
        let scalar = x.rank() == 0;
        let x = if scalar { x.expand_dim(0, 1usize) } else { x };
        let dim = normalize_dim(self.get_int_arg(node, 1)?, x.rank());
        let result = if log {
            x.log_softmax(vec![dim])
        } else {
            x.softmax(vec![dim])
        };
        Ok(if scalar { result.squeeze(0) } else { result })
    }

    /// `embedding(weight, indices)`: coordinate gather over `[rows, cols]`.
    /// No flat-index arithmetic: the coordinate form needs no value-range
    /// proof (plain Int math is proof-gated on this branch).
    pub(super) fn translate_embedding(&mut self, node: &Node) -> Result<GraphTensor> {
        let weight = self.operand(&node.inputs[0])?;
        let indices = self.operand(&node.inputs[1])?;
        let d = weight.dims()[1];
        let idx = indices.cast(DType::Int);
        let mut out_dims = idx.dims();
        out_dims.push(d);
        let rows = idx.expand_dim(idx.rank(), d);
        let cols = self.cx.iota(out_dims.clone(), |c| c[c.len() - 1]);
        Ok(weight.gather(&[rows, cols]))
    }

    pub(super) fn translate_item(&mut self, node: &Node) -> Result<()> {
        let x = self.operand(&node.inputs[0])?;
        let scalar = util::reshape_tensor(x, &[]);
        let name = node
            .outputs
            .first()
            .and_then(|output| output.value_name())
            .context("item is missing its scalar output name")?
            .to_string();
        self.values.insert(name, scalar);
        Ok(())
    }

    /// `native_layer_norm(input, normalized_shape, weight?, bias?, eps)`
    /// -> (out, mean, rstd).
    pub(super) fn translate_layer_norm(&mut self, node: &Node) -> Result<()> {
        let x = self.operand(&node.inputs[0])?;
        let normalized: Vec<i64> = self
            .get_ints_arg(node, 1)
            .unwrap_or_else(|_| vec![x.rank() as i64]);
        let weight = self.optional_operand_at_compute(&node.inputs[2])?;
        let bias = self.optional_operand_at_compute(&node.inputs[3])?;
        let eps = self.get_float_arg(node, 4).unwrap_or(1e-5) as f32;
        let rank = x.rank();
        let n = normalized.len().min(rank);
        let axes: Vec<usize> = (rank - n..rank).collect();
        let mut out = x.layer_norm(axes.clone(), eps);
        if let Some(weight) = weight {
            let (o, w) = util::broadcast_binary(out, weight);
            out = o * w;
        }
        if let Some(bias) = bias {
            let (o, b) = util::broadcast_binary(out, bias);
            out = o + b;
        }
        let mean = x.mean(axes.clone());
        let var = x.var_options(axes.clone(), 0);
        let eps_const = self.cx.constant_f32(eps).expand_rhs(var.dims());
        let rstd = (var + eps_const).sqrt().reciprocal();
        // `native_layer_norm` returns (out, mean, rstd) with the normalized
        // axes kept as size-1 extents; `layer_norm` returns just `out`.
        if node.outputs.len() > 1 {
            let mean = keep_axes(mean, &axes);
            let rstd = keep_axes(rstd, &axes);
            self.bind_outputs(node, vec![out, mean, rstd])
        } else {
            self.bind_outputs(node, vec![out])
        }
    }

    /// `inputs` sugar: a named boolean arg.
    fn inputs_bool(&self, node: &Node, name: &str) -> Option<bool> {
        self.named_bool_arg(node, name)
    }

    /// An optional `int[1]?` dim list: absent/None is the empty list. A bare
    /// scalar int named `dim` is the one-element list (`prod.dim_int` spells
    /// `dim` that way); the name is load-bearing because PT2 drops omitted
    /// defaults, so at this index another argument (`correction`) can sit.
    fn optional_int_list(&self, node: &Node, idx: usize) -> Result<Vec<i64>> {
        match node.inputs.get(idx) {
            Some(input) if input.arg.as_ints().is_some() || input.arg.as_sym_ints().is_some() => {
                self.get_ints_arg(node, idx)
            }
            Some(input) if input.name == "dim" => {
                Ok(input.arg.as_int().map_or_else(Vec::new, |dim| vec![dim]))
            }
            _ => Ok(Vec::new()),
        }
    }
}

/// Re-insert the reduced axes as size-1 extents (keepdim).
fn keep_axes(mut t: GraphTensor, axes: &[usize]) -> GraphTensor {
    let mut sorted = axes.to_vec();
    sorted.sort_unstable();
    for axis in sorted {
        t = t.expand_dim(axis, 1usize);
    }
    t
}

#[cfg(test)]
mod stack_tests {
    use super::super::test_support::*;
    use crate::pt2_schema::{Argument, TensorName, TensorsArg};
    use crate::translate::translate;

    #[test]
    fn stack_axes_use_the_output_rank() {
        for input_shape in [vec![], vec![5], vec![2, 3]] {
            let output_rank = input_shape.len() + 1;
            for axis in 0..output_rank {
                for raw_axis in [axis as i64, axis as i64 - output_rank as i64] {
                    let mut shape = input_shape.clone();
                    shape.insert(axis, 2);
                    let parsed = parsed_nodes(
                        vec![node(
                            "torch.ops.aten.stack.default",
                            vec![
                                input(
                                    "tensors",
                                    Argument::Tensors(TensorsArg {
                                        as_tensors: vec![
                                            TensorName { name: "a".into() },
                                            TensorName { name: "b".into() },
                                        ],
                                    }),
                                ),
                                scalar_int("dim", raw_axis),
                            ],
                            &["out"],
                        )],
                        &[
                            ("a", FLOAT, &input_shape),
                            ("b", FLOAT, &input_shape),
                            ("out", FLOAT, &shape),
                        ],
                        &["a", "b"],
                        &["out"],
                    );
                    let translated = translate(&parsed).unwrap();
                    let actual = translated
                        .graph
                        .logical
                        .value_dims(translated.outputs[0].tensor);
                    assert_eq!(
                        actual
                            .iter()
                            .map(|d| d.to_usize().unwrap())
                            .collect::<Vec<_>>(),
                        shape.iter().map(|d| *d as usize).collect::<Vec<_>>(),
                        "axis {raw_axis}"
                    );
                }
            }
        }
    }

    #[test]
    fn stack_rejects_out_of_range_axes() {
        for axis in [-3, 2] {
            let parsed = parsed_nodes(
                vec![node(
                    "torch.ops.aten.stack.default",
                    vec![
                        input(
                            "tensors",
                            Argument::Tensors(TensorsArg {
                                as_tensors: vec![
                                    TensorName { name: "a".into() },
                                    TensorName { name: "b".into() },
                                ],
                            }),
                        ),
                        scalar_int("dim", axis),
                    ],
                    &["out"],
                )],
                &[
                    ("a", FLOAT, &[5]),
                    ("b", FLOAT, &[5]),
                    ("out", FLOAT, &[5, 2]),
                ],
                &["a", "b"],
                &["out"],
            );
            let error = translate(&parsed).err().expect("invalid axis must fail");
            assert!(format!("{error:#}").contains("out of range"));
        }
    }
}

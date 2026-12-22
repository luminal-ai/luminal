//! CUDA kernel operation trait and shared code generation helpers.
//!
//! Each operation implements `KernelOp` and produces CUDA source
//! with fixed dimensions. Generation needs no GPU; `device` compiles and runs it.

use crate::symbolic::Expr;
use anyhow::{Result, bail, ensure};
use luminal::buffer_tensor_ir::BufferTensorIrOp;
use luminal::bufferize::SlotDescriptor;
use luminal::dtype::PlanDtype;
use luminal::index_expr::IotaExpr;
use luminal::layouts::{
    BitOffsetExpressionLayout as BO, DecodedLayout, ElementOffsetExpressionLayout as EO,
    LeftMajorContiguousElementLayout as LM, RightMajorContiguousElementLayout as RM,
    StridedElementLayout as ST,
};

/// Shapes, data types, and physical layouts for one compute node.
///
/// Operands follow plan order, with destinations last. Destinations are also
/// listed separately. All metadata comes from the node's [`SlotDescriptor`]
/// layouts, and indexed reads and writes use [`layout_read_index`].
#[derive(Debug)]
pub struct CodegenCtx {
    pub operand_dims: Vec<Vec<Expr>>,
    pub operand_dtypes: Vec<PlanDtype>,
    pub dest_dims: Vec<Vec<Expr>>,
    pub dest_dtypes: Vec<PlanDtype>,
    /// Read layouts in the same order as `operand_dims`.
    /// View layouts include the full mapping to the underlying buffer.
    pub operand_layouts: Vec<DecodedLayout>,
    /// Write layouts in the same order as `dest_dims`.
    pub dest_layouts: Vec<DecodedLayout>,
}

impl CodegenCtx {
    /// Read shapes and data types from the node's slot layouts.
    /// Preserve symbolic dimensions; refuse missing data types.
    pub fn from_descriptors(
        label: &str,
        operand_info: &[SlotDescriptor<DecodedLayout>],
        result_info: &[SlotDescriptor<DecodedLayout>],
    ) -> Result<Self> {
        let dims_of = |slot: &SlotDescriptor<DecodedLayout>, _role: &str| -> Result<Vec<Expr>> {
            Ok(slot.layout.shape().0.iter().cloned().map(Expr).collect())
        };
        let dtype_of = |slot: &SlotDescriptor<DecodedLayout>, role: &str| -> Result<PlanDtype> {
            slot.layout
                .dtype
                .ok_or_else(|| anyhow::anyhow!("{label} {role} carries no dtype fact"))
        };
        let dest_dims: Vec<Vec<Expr>> = result_info
            .iter()
            .map(|s| dims_of(s, "dest"))
            .collect::<Result<_>>()?;
        Ok(CodegenCtx {
            operand_dims: operand_info
                .iter()
                .map(|s| dims_of(s, "operand"))
                .collect::<Result<_>>()?,
            operand_dtypes: operand_info
                .iter()
                .map(|s| dtype_of(s, "operand"))
                .collect::<Result<_>>()?,
            dest_dims,
            dest_dtypes: result_info
                .iter()
                .map(|s| dtype_of(s, "dest"))
                .collect::<Result<_>>()?,
            operand_layouts: operand_info.iter().map(|s| s.layout.clone()).collect(),
            dest_layouts: result_info.iter().map(|s| s.layout.clone()).collect(),
        })
    }

    /// Return the layout used to compute this operand's read indices.
    pub fn operand_layout(&self, slot: usize) -> &DecodedLayout {
        &self.operand_layouts[slot]
    }

    /// Return the layout used to compute this destination's write indices.
    pub fn dest_layout(&self, slot: usize) -> &DecodedLayout {
        &self.dest_layouts[slot]
    }
}

// Reads use each slot's layout, including any view mappings.
// Generated kernels do not check bounds, bit alignment, or duplicate scatter
// indices. Invalid accesses cause undefined behavior; use `compute-sanitizer`
// to debug them. Any future runtime checks should be enabled by a feature flag.

// Simplify read offset expressions, regardless of how the layout is represented.
// For row-major coordinates derived from `i`, an equivalent offset becomes `i`.

/// An offset of the form `constant + Σ coeffs[axis] * c{axis}`.
/// There is one coefficient per axis, numbered from the first dimension.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Affine {
    constant: i64,
    coeffs: Vec<i64>,
}

impl Affine {
    fn zero(rank: usize) -> Self {
        Affine {
            constant: 0,
            coeffs: vec![0; rank],
        }
    }

    fn constant(v: i64, rank: usize) -> Self {
        Affine {
            constant: v,
            coeffs: vec![0; rank],
        }
    }

    /// The coordinate `c{axis}`, with axes numbered from the first dimension.
    fn coord(axis: usize, rank: usize) -> Self {
        let mut coeffs = vec![0; rank];
        coeffs[axis] = 1;
        Affine {
            constant: 0,
            coeffs,
        }
    }

    /// Build `Σ strides[axis] * c{axis}` with a zero constant.
    fn from_strides(strides: &[usize]) -> Option<Self> {
        Some(Affine {
            constant: 0,
            coeffs: strides
                .iter()
                .map(|&s| i64::try_from(s).ok())
                .collect::<Option<_>>()?,
        })
    }

    /// Return the constant if every coordinate coefficient is zero.
    fn as_constant(&self) -> Option<i64> {
        self.coeffs.iter().all(|&c| c == 0).then_some(self.constant)
    }

    /// Add two offsets. Return `None` on overflow so codegen uses the
    /// original expression.
    fn add(self, other: Self) -> Option<Self> {
        Some(Affine {
            constant: self.constant.checked_add(other.constant)?,
            coeffs: self
                .coeffs
                .iter()
                .zip(&other.coeffs)
                .map(|(a, b)| a.checked_add(*b))
                .collect::<Option<_>>()?,
        })
    }

    fn scale(self, k: i64) -> Option<Self> {
        Some(Affine {
            constant: self.constant.checked_mul(k)?,
            coeffs: self
                .coeffs
                .iter()
                .map(|c| c.checked_mul(k))
                .collect::<Option<_>>()?,
        })
    }

    /// Divide every term by `k` without rounding.
    /// Return `None` if any term is not divisible by `k`, or division overflows.
    fn exact_div(self, k: i64) -> Option<Self> {
        if k == 0 || self.constant % k != 0 || self.coeffs.iter().any(|c| c % k != 0) {
            return None;
        }
        Some(Affine {
            constant: self.constant.checked_div(k)?,
            coeffs: self
                .coeffs
                .iter()
                .map(|c| c.checked_div(k))
                .collect::<Option<_>>()?,
        })
    }
}

/// Try to express an integer expression as a constant plus weighted coordinates.
/// Return `None` for unsupported expressions or overflow; codegen then uses
/// the original expression.
fn affine_of_term(expr: &luminal::layouts::IntExprTerm, rank: usize) -> Option<Affine> {
    use luminal::layouts::IntExprTerm as T;
    match expr {
        T::Lit(v) => Some(Affine::constant(*v, rank)),
        T::Var(_) => None,
        T::Coord { axis_from_end } => {
            let axis = usize::try_from(*axis_from_end).ok().filter(|&a| a < rank)?;
            Some(Affine::coord(rank - 1 - axis, rank))
        }
        T::Add(a, b) => affine_of_term(a, rank)?.add(affine_of_term(b, rank)?),
        T::Mul(a, b) => {
            let (a, b) = (affine_of_term(a, rank)?, affine_of_term(b, rank)?);
            match (a.as_constant(), b.as_constant()) {
                (Some(k), _) => b.scale(k),
                (_, Some(k)) => a.scale(k),
                // Multiplying two coordinate-dependent expressions cannot be simplified here.
                _ => None,
            }
        }
        T::TruncDiv(a, b) => {
            let k = affine_of_term(b, rank)?.as_constant()?;
            affine_of_term(a, rank)?.exact_div(k)
        }
        T::TruncRem(_, _)
        | T::CeilDiv(_, _)
        | T::Min(_, _)
        | T::Max(_, _)
        | T::LessThanCast(_, _) => None,
    }
}

/// Try to express the layout's read offset as a constant plus weighted coordinates.
/// The layout must have fixed dimensions equal to `dims`. Prefer contiguous
/// layouts, then strided layouts, then explicit offset expressions.
fn read_affine(layout: &DecodedLayout, dims: &[usize]) -> Option<Affine> {
    let rank = dims.len();
    if layout.literal_extents().as_deref() != Some(dims) {
        return None;
    }
    // Contiguous layouts provide strides directly.
    if layout.has::<RM>() {
        Affine::from_strides(&literal_strides(dims))
    } else if layout.has::<LM>() {
        let mut strides = vec![1usize; rank];
        for axis in 1..rank {
            strides[axis] = strides[axis - 1] * dims[axis - 1];
        }
        Affine::from_strides(&strides)
    // Other layouts provide offset expressions.
    } else if let Some(st) = layout.first::<ST>() {
        st.chain.iter().try_fold(Affine::zero(rank), |acc, s| {
            acc.add(affine_of_term(s, rank)?)
        })
    } else if let Some(eo) = layout.first::<EO>() {
        affine_of_term(&eo.offset, rank)
    } else if let Some(bo) = layout.first::<BO>() {
        affine_of_term(&bo.offset, rank)?.exact_div(bo.width.0)
    } else {
        None
    }
}

/// Convert a layout integer expression to C using `long long`.
/// Coordinates use `{prefix}{axis}`, numbered from the first dimension.
/// Lower runtime variables; refuse invalid coordinate axes.
fn lower_layout_term(
    expr: &luminal::layouts::IntExprTerm,
    rank: usize,
    prefix: &str,
) -> Result<String> {
    use luminal::layouts::IntExprTerm as T;
    let rec = |e: &T| lower_layout_term(e, rank, prefix);
    Ok(match expr {
        T::Lit(v) => crate::symbolic::integer_literal(*v),
        T::Var(name) => crate::symbolic::variable(name),
        T::Coord { axis_from_end } => {
            let axis = usize::try_from(*axis_from_end)
                .ok()
                .filter(|&a| a < rank)
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "layout read: coordinate axis {axis_from_end} out of rank {rank}"
                    )
                })?;
            format!("{prefix}{}", rank - 1 - axis)
        }
        T::Add(a, b) => format!("({} + {})", rec(a)?, rec(b)?),
        T::Mul(a, b) => format!("({} * {})", rec(a)?, rec(b)?),
        T::TruncDiv(a, b) => format!("({} / {})", rec(a)?, rec(b)?),
        T::TruncRem(a, b) => format!("({} % {})", rec(a)?, rec(b)?),
        T::CeilDiv(a, b) => format!("luminal_ceil_div({}, {})", rec(a)?, rec(b)?),
        T::Min(a, b) => {
            let (a, b) = (rec(a)?, rec(b)?);
            format!("(({a}) < ({b}) ? ({a}) : ({b}))")
        }
        T::Max(a, b) => {
            let (a, b) = (rec(a)?, rec(b)?);
            format!("(({a}) > ({b}) ? ({a}) : ({b}))")
        }
        T::LessThanCast(a, b) => {
            format!("(({}) < ({}) ? 1LL : 0LL)", rec(a)?, rec(b)?)
        }
    })
}

/// How the caller computed the coordinates used by [`layout_read_index`].
///
/// `FlatIndex` means row-major coordinates derived from `i` over `slot_dims`;
/// a matching layout offset can simplify to `i`. `Bound` means independently
/// computed coordinates, so codegen keeps the full offset expression.
#[derive(Debug, Clone, Copy)]
pub enum Coords<'a> {
    FlatIndex { prefix: &'a str },
    Bound { prefix: &'a str },
}

impl<'a> Coords<'a> {
    fn prefix(&self) -> &'a str {
        match self {
            Coords::FlatIndex { prefix } | Coords::Bound { prefix } => prefix,
        }
    }
}

/// Generate C code and an element index for reading an operand's layout.
/// Coordinates use the supplied prefix, with axes numbered from the first dimension.
/// The layout must have fixed dimensions equal to `slot_dims`.
///
/// Return `(code, index_expr)`. If a `FlatIndex` offset simplifies to `i`,
/// return empty code and `"i"`. No runtime bounds checks are generated.
pub fn layout_read_index(
    operand: &str,
    layout: &DecodedLayout,
    slot_dims: &[Expr],
    coords: Coords<'_>,
) -> Result<(String, String)> {
    if matches!(coords, Coords::FlatIndex { .. })
        && layout.has::<RM>()
        && layout.shape().0 == slot_dims.iter().map(|e| e.0.clone()).collect::<Vec<_>>()
    {
        return Ok((String::new(), "i".into()));
    }
    // If the offset equals the row-major index used to compute these
    // coordinates, replace it with `i`.
    if let Coords::FlatIndex { .. } = coords
        && let Some(literals) = slot_dims
            .iter()
            .map(Expr::literal)
            .collect::<Option<Vec<_>>>()
        && let Some(affine) = read_affine(layout, &literals)
    {
        let strides = literal_strides(&literals);
        let is_flat_index = affine.constant == 0
            && (0..slot_dims.len()).all(|axis| {
                // A size-one axis always has coordinate zero, so its coefficient
                // can be ignored.
                literals[axis] == 1 || i64::try_from(strides[axis]) == Ok(affine.coeffs[axis])
            });
        if is_flat_index {
            return Ok((String::new(), "i".to_string()));
        }
    }
    let in_prefix = coords.prefix();
    let rank = slot_dims.len();
    let idx = format!("{operand}_idx");
    let check_domain = |shape: &luminal::layouts::ShapeTerm| -> Result<()> {
        let extents: Vec<Expr> = shape.0.iter().cloned().map(Expr).collect();
        if extents != slot_dims {
            bail!(
                "operand {operand}: layout domain {extents:?} differs from the slot's \
                 value extents {slot_dims:?} — refuse, never reinterpret"
            );
        }
        Ok(())
    };
    // Use the same layout preference as `read_affine`.
    // Return an error if no supported representation is available.
    let offset: String = if let Some(rm) = layout.first::<RM>() {
        check_domain(&rm.shape)?;
        let strides = strides_of(slot_dims);
        if rank == 0 {
            "0LL".to_string()
        } else {
            (0..rank)
                .map(|axis| format!("{in_prefix}{axis} * {}", strides[axis]))
                .collect::<Vec<_>>()
                .join(" + ")
        }
    } else if let Some(lm) = layout.first::<LM>() {
        check_domain(&lm.shape)?;
        let mut strides = vec![Expr::from(1usize); rank];
        for axis in 1..rank {
            strides[axis] = strides[axis - 1].clone() * slot_dims[axis - 1].clone();
        }
        if rank == 0 {
            "0LL".to_string()
        } else {
            (0..rank)
                .map(|axis| format!("{in_prefix}{axis} * {}", strides[axis]))
                .collect::<Vec<_>>()
                .join(" + ")
        }
    } else if let Some(st) = layout.first::<ST>() {
        check_domain(&st.shape)?;
        let summands = st
            .chain
            .iter()
            .map(|s| lower_layout_term(s, rank, in_prefix))
            .collect::<Result<Vec<_>>>()?;
        if summands.is_empty() {
            "0LL".to_string()
        } else {
            summands.join(" + ")
        }
    } else if let Some(eo) = layout.first::<EO>() {
        check_domain(&eo.shape)?;
        lower_layout_term(&eo.offset, rank, in_prefix)?
    } else if let Some(bo) = layout.first::<BO>() {
        check_domain(&bo.shape)?;
        let bits = lower_layout_term(&bo.offset, rank, in_prefix)?;
        let width = bo.width.0;
        // Convert the bit offset to an element index. The compiler must
        // ensure the offset is divisible by the element width.
        let bits_var = format!("{operand}_bits");
        let code = format!(
            "    long long {bits_var} = {bits};\n    long long {idx} = {bits_var} / {width};\n"
        );
        return Ok((code, idx));
    } else {
        bail!(
            "operand {operand}: no lowerable layout spelling — the elected class \
             holds {:?}",
            layout.present()
        );
    };
    Ok((format!("    long long {idx} = {offset};\n"), idx))
}

/// CUDA source for one launch of kernel `k`, with `n` threads.
/// ABI: input pointers, output pointer, then `const long long* params`.
/// The runtime defines each dimension's identifier (`symbolic::variable`) as
/// params[index]. Default launches cover the domain capacity; the kernel must
/// guard threads against its live `n`. Custom geometry can depend on dimensions.
#[derive(Debug)]
pub struct KernelSource {
    pub source: String,
    pub n: Expr,
    pub launch: Option<KernelLaunch>,
}

impl KernelSource {
    pub fn plain(source: String, n: Expr) -> Self {
        Self {
            source,
            n,
            launch: None,
        }
    }
}

/// Optional live launch geometry. Only nodes depending on changed dimensions
/// are patched. Zero grids disable a node; block extents must stay positive.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct KernelLaunch {
    pub grid: [Expr; 3],
    pub block: [Expr; 3],
    pub shared_bytes: Expr,
}
impl KernelLaunch {
    pub fn linear(n: Expr, block: usize) -> Self {
        Self {
            grid: [
                Expr(luminal::layouts::IntExprTerm::CeilDiv(
                    Box::new(n.0),
                    Box::new(Expr::from(block).0),
                )),
                1usize.into(),
                1usize.into(),
            ],
            block: [block.into(), 1usize.into(), 1usize.into()],
            shared_bytes: 0usize.into(),
        }
    }
    pub(crate) fn expressions(&self) -> impl Iterator<Item = &Expr> {
        self.grid
            .iter()
            .chain(&self.block)
            .chain(std::iter::once(&self.shared_bytes))
    }
}

/// An operation's code generator. Its kernels run in order on one stream;
/// for example, scatter copies the input before writing updates.
/// Generation needs no CUDA device and uses the op's own metadata directly.
pub trait KernelOp: BufferTensorIrOp {
    fn codegen(&self, ctx: &CodegenCtx) -> Result<Vec<KernelSource>>;
}

/// Return the CUDA scalar type, or an error for unsupported data types.
/// The half types come from the toolkit's `cuda_fp16.h`/`cuda_bf16.h`; a
/// kernel that mentions them gets those `#include`s prepended (see
/// [`dtype_includes`]) and NVRTC is run with the toolkit include tree — the
/// build embeds that tree so it is available even without a runtime toolkit.
pub(crate) fn cuda_type(dtype: PlanDtype) -> Result<&'static str> {
    Ok(match dtype {
        PlanDtype::F32 => "float",
        PlanDtype::F64 => "double",
        PlanDtype::F16 => "__half",
        PlanDtype::Bf16 => "__nv_bfloat16",
        PlanDtype::Int => "int",
        PlanDtype::Int64 => "long long",
        PlanDtype::UInt64 => "unsigned long long",
        PlanDtype::I8 => "signed char",
        PlanDtype::U8 => "unsigned char",
        PlanDtype::I16 => "short",
        PlanDtype::U16 => "unsigned short",
        PlanDtype::Bool | PlanDtype::Bool8 => "unsigned char",
        other => bail!("cuda-lite has no device type for {other:?}"),
    })
}

/// The NVRTC `#include` directives a kernel needs for the dtypes it mentions.
/// `cuda_fp16.h`/`cuda_bf16.h` are not built into NVRTC; the build script
/// embeds the toolkit's header closure so these always resolve.
pub(crate) fn dtype_includes(dtypes: &[PlanDtype]) -> String {
    let mut includes = String::new();
    if dtypes.contains(&PlanDtype::F16) {
        includes.push_str("#include <cuda_fp16.h>\n");
    }
    if dtypes.contains(&PlanDtype::Bf16) {
        includes.push_str("#include <cuda_bf16.h>\n");
    }
    includes
}

/// Format a number as a CUDA expression accepted by NVRTC.
/// Finite values use scientific notation so C parses them as floating point.
/// NaN and infinities use float bit patterns because NVRTC lacks host math
/// headers. Callers cast the result to the destination type.
pub(crate) fn cuda_f64_literal(v: f64) -> String {
    if v.is_nan() {
        return "__uint_as_float(0x7fc00000u)".to_string();
    }
    if v.is_infinite() {
        return if v.is_sign_positive() {
            "__uint_as_float(0x7f800000u)".to_string()
        } else {
            "__uint_as_float(0xff800000u)".to_string()
        };
    }
    format!("{v:e}")
}

/// The identity of a maximum in the accumulator's own type: a float `-inf`
/// converted to an integer accumulator is undefined, so integers name their
/// minimum and booleans start false.
pub(crate) fn max_identity(dtype: PlanDtype) -> String {
    match dtype {
        PlanDtype::Int => "(-2147483647 - 1)".to_string(),
        PlanDtype::Int64 => "(-9223372036854775807LL - 1LL)".to_string(),
        PlanDtype::Bool | PlanDtype::Bool8 => "0".to_string(),
        _ => cuda_f64_literal(f64::NEG_INFINITY),
    }
}

/// The fold of a maximum: IEEE 754-2019 `maximum` on floats (a NaN on either
/// side propagates), plain comparison on integers.
pub(crate) fn max_fold(dtype: PlanDtype) -> Result<String> {
    Ok(match dtype {
        PlanDtype::F32 | PlanDtype::F64 | PlanDtype::F16 | PlanDtype::Bf16 | PlanDtype::TF32 => {
            format!(
                "(v != v || acc != acc) ? ({ty})({nan}) : (v > acc ? v : acc)",
                ty = cuda_type(dtype)?,
                nan = cuda_f64_literal(f64::NAN)
            )
        }
        _ => "v > acc ? v : acc".to_string(),
    })
}

pub(crate) fn numel(dims: &[Expr]) -> Expr {
    dims.iter().product()
}

/// Generate a two-input elementwise kernel, reading each input through its layout.
pub(crate) fn binary(ctx: &CodegenCtx, expr: &str) -> Result<Vec<KernelSource>> {
    let [a, b, _dest] = ctx.operand_dtypes.as_slice() else {
        bail!(
            "binary op expects two operands + dest, got {}",
            ctx.operand_dtypes.len()
        );
    };
    let (ta, tb) = (cuda_type(*a)?, cuda_type(*b)?);
    let to = cuda_type(ctx.dest_dtypes[0])?;
    let sig = format!("const {ta}* a, const {tb}* b");
    elementwise(ctx, expr, &["a", "b"], &sig, to)
}

/// Generate a one-input elementwise kernel, reading the input through its layout.
pub(crate) fn unary(ctx: &CodegenCtx, expr: &str) -> Result<Vec<KernelSource>> {
    let ta = cuda_type(ctx.operand_dtypes[0])?;
    let to = cuda_type(ctx.dest_dtypes[0])?;
    let sig = format!("const {ta}* a");
    elementwise(ctx, expr, &["a"], &sig, to)
}

/// Build a CUDA math-library call for the operands' dtype. F32 calls
/// `f32_name` (`sqrtf`), F64 calls its double-precision twin (`sqrt`), and
/// F16/BF16 explicitly widen each argument to F32 before calling `f32_name`.
/// A narrow result is explicitly converted back to the plan's destination
/// dtype, making the opmath boundary part of this physical implementation
/// rather than an implicit C++ overload conversion.
///
/// `inputs` counts the value operands; the destination-passing slot that
/// follows them carries the result dtype, which a truncating cast changes.
pub(crate) fn math_call(
    ctx: &CodegenCtx,
    inputs: usize,
    f32_name: &'static str,
    f64_name: &'static str,
    arguments: &[&str],
) -> Result<String> {
    ensure!(
        arguments.len() == inputs,
        "{f64_name} expects {inputs} codegen arguments, got {}",
        arguments.len()
    );
    let Some((&dtype, rest)) = ctx
        .operand_dtypes
        .get(..inputs)
        .and_then(|values| values.split_first())
    else {
        bail!(
            "{f64_name} expects {inputs} value operands, got {}",
            ctx.operand_dtypes.len()
        );
    };
    if let Some(other) = rest.iter().find(|other| **other != dtype) {
        bail!("{f64_name} operands disagree on dtype: {dtype:?} and {other:?}");
    }
    let (function, widen) = match dtype {
        PlanDtype::F32 => (f32_name, false),
        PlanDtype::F64 => (f64_name, false),
        PlanDtype::F16 | PlanDtype::Bf16 => (f32_name, true),
        other => bail!("cuda-lite {f64_name} has no {other:?} arm"),
    };
    let arguments = arguments
        .iter()
        .map(|argument| {
            if widen {
                format!("(float)({argument})")
            } else {
                (*argument).to_string()
            }
        })
        .collect::<Vec<_>>()
        .join(", ");
    let call = format!("{function}({arguments})");
    let dest = ctx.dest_dtypes[0];
    if widen || dest != dtype {
        Ok(format!("({})({call})", cuda_type(dest)?))
    } else {
        Ok(call)
    }
}

/// The signed and same-width unsigned CUDA types of a wrapping integer
/// dtype, or `None` when the dtype is already unsigned (and so already
/// wraps). Signed overflow is undefined behaviour in C++, so two's-complement
/// arithmetic runs in the unsigned type, which is defined to wrap modulo 2^w,
/// and converts back.
fn wrapping_types(dtype: PlanDtype) -> Result<Option<(&'static str, &'static str)>> {
    Ok(match dtype {
        PlanDtype::Int => Some(("int", "unsigned int")),
        PlanDtype::Int64 => Some(("long long", "unsigned long long")),
        PlanDtype::UInt64 => None,
        other => bail!("cuda-lite wrapping arithmetic has no {other:?} arm"),
    })
}

/// `a[i] {op} b[i]` in two's-complement arithmetic for the operands' dtype.
pub(crate) fn wrapping_binary_expr(ctx: &CodegenCtx, op: &str) -> Result<String> {
    let Some(&dtype) = ctx.operand_dtypes.first() else {
        bail!("wrapping arithmetic has no operand");
    };
    Ok(match wrapping_types(dtype)? {
        Some((signed, unsigned)) => format!("({signed})(({unsigned})a[i] {op} ({unsigned})b[i])"),
        None => format!("a[i] {op} b[i]"),
    })
}

/// A reduction fold `acc {op} v` in two's-complement arithmetic.
pub(crate) fn wrapping_fold(dtype: PlanDtype, op: &str) -> Result<String> {
    Ok(match wrapping_types(dtype)? {
        Some((signed, unsigned)) => format!("({signed})(({unsigned})acc {op} ({unsigned})v)"),
        None => format!("acc {op} v"),
    })
}

/// Generate a three-input elementwise kernel (`c ? a : b`), reading each input
/// through its layout. The condition is Bool8; the branches and destination
/// share one dtype. The expression copies a value verbatim, so no arithmetic
/// is generated and every storage dtype is supported.
pub(crate) fn ternary(ctx: &CodegenCtx, expr: &str) -> Result<Vec<KernelSource>> {
    let [c, a, b, _dest] = ctx.operand_dtypes.as_slice() else {
        bail!(
            "ternary op expects three operands + dest, got {}",
            ctx.operand_dtypes.len()
        );
    };
    let tc = cuda_type(*c)?;
    let (ta, tb) = (cuda_type(*a)?, cuda_type(*b)?);
    let to = cuda_type(ctx.dest_dtypes[0])?;
    let sig = format!("const {tc}* c, const {ta}* a, const {tb}* b");
    elementwise(ctx, expr, &["c", "a", "b"], &sig, to)
}

// BufferCopy copies whole buffers. Layout conversions use materialize kernels
// selected by egglog rules.

/// Generate one thread per output element, reading inputs and writing the
/// destination through their layouts.
/// The template must refer to each input as `name[i]`; these tokens are replaced
/// with the indices from [`layout_read_index`]. Omit coordinate calculations
/// when every read simplifies to `name[i]`.
///
/// Inputs must match the output shape. Egglog rules decide which destination
/// layouts each operation may implement.
pub(crate) fn elementwise(
    ctx: &CodegenCtx,
    expr: &str,
    names: &[&str],
    sig: &str,
    to: &str,
) -> Result<Vec<KernelSource>> {
    let out_dims = &ctx.dest_dims[0];
    let n = numel(out_dims);
    // Every input must match the output shape, regardless of its layout.
    // Destination layout requirements are enforced by egglog rules.
    for (k, name) in names.iter().enumerate() {
        if &ctx.operand_dims[k] != out_dims {
            bail!(
                "operand {name} value extents {:?} differ from dest extents {:?} — \
                 elementwise templates iterate the dest; refuse, never reinterpret",
                ctx.operand_dims[k],
                out_dims
            );
        }
    }
    let mut chains = String::new();
    let mut rendered = expr.to_string();
    for (k, name) in names.iter().enumerate() {
        // Replace each input read with its layout index. When the index
        // simplifies to `i`, the read stays unchanged.
        let layout = ctx.operand_layout(k);
        let (code, idx) =
            layout_read_index(name, layout, out_dims, Coords::FlatIndex { prefix: "c" })?;
        chains.push_str(&code);
        let flat = format!("{name}[i]");
        if !rendered.contains(&flat) {
            bail!("template expr `{expr}` has no `{flat}` token to rewrite for a composed operand");
        }
        rendered = rendered.replace(&flat, &format!("{name}[{idx}]"));
    }
    let (output_chain, output_idx) = layout_read_index(
        "out",
        ctx.dest_layout(0),
        out_dims,
        Coords::FlatIndex { prefix: "c" },
    )?;
    chains.push_str(&output_chain);
    if chains.is_empty() {
        // Every read and the write use `i`, so no coordinates are needed.
        let source = format!(
            r#"extern "C" __global__ void k({sig}, {to}* out, const long long* params) {{
    const unsigned long long n = {n};
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = {rendered};
}}"#
        );
        return Ok(vec![KernelSource::plain(source, n)]);
    }
    let prelude = coord_prelude(out_dims);
    let source = format!(
        r#"extern "C" __global__ void k({sig}, {to}* out, const long long* params) {{
    const unsigned long long n = {n};
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
{prelude}{chains}    out[{output_idx}] = {rendered};
}}"#
    );
    Ok(vec![KernelSource::plain(source, n)])
}

/// Generate a reduction over one axis. Axis 0 is the last input dimension.
///
/// Each output is folded in one of three ways:
/// - by one thread looping over the reduced axis;
/// - when the reduced axis is the innermost one, by a group of lanes in one
///   warp (see [`reduce_lanes`]). Each lane folds every `lanes`-th element
///   and the lanes then combine their partial values with warp shuffles;
/// - when the reduced axis is not innermost and there are few outputs, by
///   `slices` threads of one block (see [`reduce_slices`]). Each slice folds
///   every `slices`-th element and slice 0 then folds the other slices'
///   partial values from shared memory in slice order.
///
/// All forms apply the same `fold` and differ only in association order.
/// Lanes and slices are used only when `order` is [`FoldOrder::Any`].
pub(crate) fn reduce(
    ctx: &CodegenCtx,
    axis_from_end: usize,
    init: &str,
    fold: &str,
    order: FoldOrder,
) -> Result<Vec<KernelSource>> {
    let in_dims = &ctx.operand_dims[0];
    let ta = cuda_type(ctx.operand_dtypes[0])?;
    let to = cuda_type(ctx.dest_dtypes[0])?;
    if axis_from_end >= in_dims.len() {
        bail!("reduce axis {axis_from_end} out of rank {}", in_dims.len());
    }
    let axis = in_dims.len() - 1 - axis_from_end;
    let extent = in_dims[axis].clone();
    // Count the input elements before and after the reduced axis.
    let inner: Expr = in_dims[axis + 1..].iter().product();
    let outer: Expr = in_dims[..axis].iter().product();
    let n = outer * inner.clone();
    // Input coordinates combine the output position with the reduction
    // loop index. Use `Coords::Bound`: the input offset cannot simplify
    // to `i`, which indexes the smaller output shape.
    let layout = ctx.operand_layout(0);
    // Compute coordinates outside the reduced axis once before the loop.
    // The loop variable supplies `c{axis}`.
    let mut coords = String::from("    unsigned long long rem = inner;\n");
    for ax in ((axis + 1)..in_dims.len()).rev() {
        coords.push_str(&format!(
            "    long long c{ax} = (long long)(rem % {d}); rem /= {d};\n",
            d = in_dims[ax]
        ));
    }
    coords.push_str("    rem = outer;\n");
    for ax in (0..axis).rev() {
        coords.push_str(&format!(
            "    long long c{ax} = (long long)(rem % {d}); rem /= {d};\n",
            d = in_dims[ax]
        ));
    }
    let (chain, idx) = layout_read_index("a", layout, in_dims, Coords::Bound { prefix: "c" })?;
    let lanes = match order {
        FoldOrder::Any => reduce_lanes(&inner, &extent),
        FoldOrder::Sequential => None,
    };
    if let Some(lanes) = lanes {
        // Indent the coordinates and index code inside `if (i < n)` and the loop.
        let coords = coords.replace("    ", "        ");
        let chain = chain.replace("    ", "            ");
        let source = format!(
            r#"template <typename T>
__device__ __forceinline__ T lane_xor(T value, int mask) {{
    unsigned long long bits = 0;
    memcpy(&bits, &value, sizeof(T));
    bits = __shfl_xor_sync(0xffffffffu, bits, mask);
    memcpy(&value, &bits, sizeof(T));
    return value;
}}

extern "C" __global__ void k(const {ta}* a, {to}* out, const long long* params) {{
    const unsigned long long n = {n};
    const unsigned long long t = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long i = t / {lanes};
    const unsigned int lane = (unsigned int)(t % {lanes});
    {ta} acc = {init};
    if (i < n) {{
        unsigned long long outer = i / {inner};
        unsigned long long inner = i % {inner};
{coords}        for (unsigned long long r = lane; r < {extent}; r += {lanes}) {{
            long long c{axis} = (long long)r;
{chain}            {ta} v = a[{idx}];
            acc = {fold};
        }}
    }}
    // Every lane of the warp joins each exchange, including lanes whose
    // output is out of range, so the full-warp mask is always valid.
    // Masks below `{lanes}` stay inside one output's lanes.
    for (int mask = {lanes} / 2; mask > 0; mask >>= 1) {{
        {ta} v = lane_xor(acc, mask);
        acc = {fold};
    }}
    if (i < n && lane == 0) out[i] = acc;
}}"#
        );
        let mut kernel = KernelSource::plain(source, n.clone());
        kernel.launch = Some(KernelLaunch::linear(n * Expr::from(lanes), REDUCE_BLOCK));
        return Ok(vec![kernel]);
    }
    let slices = match order {
        FoldOrder::Any => reduce_slices(&inner, &n, &extent),
        FoldOrder::Sequential => None,
    };
    if let Some(slices) = slices {
        // A block holds `cols` neighbouring outputs, so each slice's threads
        // read neighbouring elements, as one thread per output does.
        let cols = REDUCE_BLOCK / slices;
        // Indent the coordinates and index code inside `if (i < n)` and the loop.
        let coords = coords.replace("    ", "        ");
        let chain = chain.replace("    ", "            ");
        let source = format!(
            r#"extern "C" __global__ void k(const {ta}* a, {to}* out, const long long* params) {{
    __shared__ {ta} part[{slices}][{cols}];
    const unsigned long long n = {n};
    const unsigned int col = threadIdx.x % {cols};
    const unsigned int slice = threadIdx.x / {cols};
    const unsigned long long i = (unsigned long long)blockIdx.x * {cols} + col;
    {ta} acc = {init};
    if (i < n) {{
        unsigned long long outer = i / {inner};
        unsigned long long inner = i % {inner};
{coords}        for (unsigned long long r = slice; r < {extent}; r += {slices}) {{
            long long c{axis} = (long long)r;
{chain}            {ta} v = a[{idx}];
            acc = {fold};
        }}
    }}
    part[slice][col] = acc;
    __syncthreads();
    if (i < n && slice == 0) {{
        for (unsigned int s = 1; s < {slices}; ++s) {{
            {ta} v = part[s][col];
            acc = {fold};
        }}
        out[i] = acc;
    }}
}}"#
        );
        let mut kernel = KernelSource::plain(source, n.clone());
        kernel.launch = Some(KernelLaunch::linear(n * Expr::from(slices), REDUCE_BLOCK));
        return Ok(vec![kernel]);
    }
    // Indent the generated index code inside the loop.
    let chain = chain.replace("    ", "        ");
    let source = format!(
        r#"extern "C" __global__ void k(const {ta}* a, {to}* out, const long long* params) {{
    const unsigned long long n = {n};
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned long long outer = i / {inner};
    unsigned long long inner = i % {inner};
{coords}    {ta} acc = {init};
    for (unsigned long long r = 0; r < {extent}; ++r) {{
        long long c{axis} = (long long)r;
{chain}        {ta} v = a[{idx}];
        acc = {fold};
    }}
    out[i] = acc;
}}"#
    );
    Ok(vec![KernelSource::plain(source, n)])
}

/// The order in which [`reduce`] may apply its fold.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FoldOrder {
    /// Any association: lanes or slices may fold partial values and then
    /// combine them.
    Any,
    /// In index order along the reduced axis, one thread per output.
    Sequential,
}

/// Threads per block for cooperative reductions.
const REDUCE_BLOCK: usize = 256;

/// The number of lanes that cooperate on one output of [`reduce`], or `None`
/// for one thread per output.
///
/// Lanes help only when the reduced axis is the innermost one (`inner == 1`).
/// Then neighbouring lanes read neighbouring elements of one output's
/// reduction, while one thread per output would make neighbouring threads
/// read `extent` elements apart. When `inner > 1`, one thread per output
/// already reads neighbouring elements across threads; [`reduce_slices`]
/// covers that case when there are too few outputs to occupy the device.
///
/// A known extent uses the next power of two up to a warp, so short
/// reductions do not leave most lanes idle. A symbolic extent uses a full
/// warp.
fn reduce_lanes(inner: &Expr, extent: &Expr) -> Option<usize> {
    if inner.literal() != Some(1) {
        return None;
    }
    match extent.literal() {
        Some(extent) if extent <= 1 => None,
        Some(extent) => Some(extent.next_power_of_two().min(32)),
        None => Some(32),
    }
}

/// About how many threads a reduction needs before one thread per output
/// stops being latency-bound. Measured on an RTX 4070 SUPER: from about
/// 4096 outputs up, one thread per output already reaches memory bandwidth.
const REDUCE_TARGET_THREADS: usize = 8192;

/// The number of threads that split one output's reduced axis in [`reduce`],
/// or `None` for one thread per output.
///
/// Slices apply when the reduced axis is not the innermost one (`inner > 1`,
/// which [`reduce_lanes`] leaves alone) and the output count is known. With
/// one thread per output, `n` outputs give only `n` threads, each walking
/// the whole extent, and a few thousand outputs cannot fill the device.
/// Slices bring the launch up to about [`REDUCE_TARGET_THREADS`] threads:
/// the largest power of two at most `REDUCE_TARGET_THREADS / n`, at most 32,
/// and no more than a known extent needs.
fn reduce_slices(inner: &Expr, n: &Expr, extent: &Expr) -> Option<usize> {
    if inner.literal() == Some(1) {
        return None;
    }
    let n = n.literal()?;
    if n == 0 || n > REDUCE_TARGET_THREADS / 2 {
        return None;
    }
    let mut slices = 1usize << (REDUCE_TARGET_THREADS / n).ilog2();
    slices = slices.min(32);
    if let Some(extent) = extent.literal() {
        slices = slices.min(extent.next_power_of_two());
    }
    (slices > 1).then_some(slices)
}

/// Inclusive scan along one axis: one thread per (outer, inner) pair folds
/// the whole extent in order and writes every prefix it passes. The
/// destination is right-major contiguous over the operand's dims, which the
/// matcher's write-capability premise guarantees.
pub(crate) fn scan(
    ctx: &CodegenCtx,
    axis_from_end: usize,
    init: &str,
    fold: &str,
) -> Result<Vec<KernelSource>> {
    let in_dims = &ctx.operand_dims[0];
    if ctx.dest_dims[0] != *in_dims {
        bail!(
            "scan dest extents {:?} differ from operand extents {:?}",
            ctx.dest_dims[0],
            in_dims
        );
    }
    let ta = cuda_type(ctx.operand_dtypes[0])?;
    let to = cuda_type(ctx.dest_dtypes[0])?;
    if axis_from_end >= in_dims.len() {
        bail!("scan axis {axis_from_end} out of rank {}", in_dims.len());
    }
    let axis = in_dims.len() - 1 - axis_from_end;
    let extent = in_dims[axis].clone();
    // Count the input elements before and after the scanned axis.
    let inner: Expr = in_dims[axis + 1..].iter().product();
    let outer: Expr = in_dims[..axis].iter().product();
    let n = outer * inner.clone();
    // Input coordinates combine the thread's position with the scan loop
    // index. Use `Coords::Bound`: the input offset cannot simplify to `i`,
    // which indexes only the axis-free positions.
    let layout = ctx.operand_layout(0);
    // Compute coordinates outside the scanned axis once before the loop.
    // The loop variable supplies `c{axis}`.
    let mut coords = String::from("    unsigned long long rem = inner_index;\n");
    for ax in ((axis + 1)..in_dims.len()).rev() {
        coords.push_str(&format!(
            "    long long c{ax} = (long long)(rem % {d}); rem /= {d};\n",
            d = in_dims[ax]
        ));
    }
    coords.push_str("    rem = outer_index;\n");
    for ax in (0..axis).rev() {
        coords.push_str(&format!(
            "    long long c{ax} = (long long)(rem % {d}); rem /= {d};\n",
            d = in_dims[ax]
        ));
    }
    let (chain, idx) = layout_read_index("a", layout, in_dims, Coords::Bound { prefix: "c" })?;
    // Indent the generated index code inside the loop.
    let chain = chain.replace("    ", "        ");
    let source = format!(
        r#"extern "C" __global__ void k(const {ta}* a, {to}* out, const long long* params) {{
    const unsigned long long n = {n};
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned long long outer_index = i / {inner};
    unsigned long long inner_index = i % {inner};
{coords}    {ta} acc = {init};
    for (unsigned long long r = 0; r < {extent}; ++r) {{
        long long c{axis} = (long long)r;
{chain}        {ta} v = a[{idx}];
        acc = {fold};
        out[outer_index * {extent} * {inner} + r * {inner} + inner_index] = acc;
    }}
}}"#
    );
    Ok(vec![KernelSource::plain(source, n)])
}

/// Convert an [`IotaExpr`] to C using `long long` and coordinates `c0..c{rank-1}`.
/// `Coord(axis_from_end)` reads `c{rank-1-axis_from_end}`.
pub(crate) fn lower_expr(expr: &IotaExpr, rank: usize) -> Result<String> {
    lower_expr_pref(expr, rank, "c")
}

/// Like [`lower_expr`], with a caller-supplied coordinate prefix.
/// `Coord(axis_from_end)` reads `{prefix}{rank-1-axis_from_end}`.
pub(crate) fn lower_expr_pref(expr: &IotaExpr, rank: usize, prefix: &str) -> Result<String> {
    let rec = |e: &IotaExpr| lower_expr_pref(e, rank, prefix);
    Ok(match expr {
        IotaExpr::Lit(v) => crate::symbolic::integer_literal(*v),
        IotaExpr::Var(name) => crate::symbolic::variable(name),
        IotaExpr::Coord(axis_from_end) => {
            if *axis_from_end >= rank {
                bail!("coordinate axis {axis_from_end} out of rank {rank}");
            }
            format!("{prefix}{}", rank - 1 - axis_from_end)
        }
        IotaExpr::Add(a, b) => format!("({} + {})", rec(a)?, rec(b)?),
        IotaExpr::Mul(a, b) => format!("({} * {})", rec(a)?, rec(b)?),
        IotaExpr::TruncDiv(a, b) => {
            format!("({} / {})", rec(a)?, rec(b)?)
        }
        IotaExpr::TruncRem(a, b) => {
            format!("({} % {})", rec(a)?, rec(b)?)
        }
        IotaExpr::CeilDiv(a, b) => format!("luminal_ceil_div({}, {})", rec(a)?, rec(b)?),
        IotaExpr::Min(a, b) => {
            let (a, b) = (rec(a)?, rec(b)?);
            format!("(({a}) < ({b}) ? ({a}) : ({b}))")
        }
        IotaExpr::Max(a, b) => {
            let (a, b) = (rec(a)?, rec(b)?);
            format!("(({a}) > ({b}) ? ({a}) : ({b}))")
        }
        IotaExpr::LessThanCast(a, b) => {
            format!("(({}) < ({}) ? 1LL : 0LL)", rec(a)?, rec(b)?)
        }
    })
}

/// Generate row-major coordinates `c0..c{rank-1}` from flat index `i`.
pub(crate) fn coord_prelude(dims: &[Expr]) -> String {
    let mut out = String::from("    unsigned long long rem = i;\n");
    for axis in (0..dims.len()).rev() {
        out.push_str(&format!(
            "    long long c{axis} = (long long)(rem % {}); rem /= {};\n",
            dims[axis], dims[axis]
        ));
    }
    out
}

/// Return row-major strides for `dims`.
fn literal_strides(dims: &[usize]) -> Vec<usize> {
    let mut strides = vec![1usize; dims.len()];
    for k in (0..dims.len().saturating_sub(1)).rev() {
        strides[k] = strides[k + 1] * dims[k + 1];
    }
    strides
}

pub(crate) fn strides_of(dims: &[Expr]) -> Vec<Expr> {
    let mut strides = vec![Expr::from(1usize); dims.len()];
    for k in (0..dims.len().saturating_sub(1)).rev() {
        strides[k] = strides[k + 1].clone() * dims[k + 1].clone();
    }
    strides
}

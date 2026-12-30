//! Tiled F32 simdgroup matmul, selected in egglog from `LogicalHelperMatrixMultiply`.

use luminal::buffer_tensor_ir::{BufferTensorIrOp, OpSlotNames};
use luminal::layout_ir::{
    AliasInfo, Bufferizable, ExtractionSite, LayoutIrOp, OpMatcher, Sharing, ToDps,
};
use luminal::layouts::IntExprTerm;

use crate::kernels::{
    CodegenCtx, Coords, KernelLaunch, KernelOp, KernelSource, layout_read_index, metal_type,
};
use crate::symbolic::Expr;
use anyhow::{Result, bail, ensure};

/// The kernel needs simdgroup matrices and 32-wide simdgroups, as on Apple7 and later GPUs.
pub fn simdgroup_matrix_supported() -> bool {
    #[cfg(target_os = "macos")]
    return metal::Device::system_default()
        .is_some_and(|device| device.supports_family(metal::MTLGPUFamily::Apple7));
    #[cfg(not(target_os = "macos"))]
    false
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Matmul {
    pub transpose_a: bool,
    pub transpose_b: bool,
}

impl OpSlotNames for Matmul {
    fn operand_name(&self, operand: usize) -> String {
        match operand {
            0 => "lhs".to_string(),
            1 => "rhs".to_string(),
            _ => format!("in{operand}"),
        }
    }
}

impl BufferTensorIrOp for Matmul {
    fn label(&self) -> &str {
        "MatmulSimdgroup"
    }
}

impl Bufferizable for Matmul {}

impl ToDps for Matmul {
    fn to_dps(&self) -> Option<Box<dyn LayoutIrOp>> {
        Some(Box::new(MatmulDps(*self)))
    }
}

impl LayoutIrOp for Matmul {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MatmulDps(pub Matmul);

impl OpSlotNames for MatmulDps {
    fn operand_name(&self, operand: usize) -> String {
        match operand {
            2 => "dest0".to_string(),
            _ => self.0.operand_name(operand),
        }
    }
}

impl BufferTensorIrOp for MatmulDps {
    fn runtime_interface(&self) -> Option<&dyn std::any::Any> {
        Some(crate::MetalOpInterface::kernel::<Self>())
    }

    fn label(&self) -> &str {
        "MatmulSimdgroup"
    }

    fn operand_reads_memory(&self, operand: usize) -> bool {
        operand < 2 // dest0 is write-only
    }
}

impl Bufferizable for MatmulDps {
    fn alias_info(&self) -> Vec<AliasInfo> {
        vec![AliasInfo {
            operand: 2,
            result: 0,
            sharing: Sharing::Must,
        }]
    }
}

impl ToDps for MatmulDps {
    fn to_dps(&self) -> Option<Box<dyn LayoutIrOp>> {
        None
    }
}

impl LayoutIrOp for MatmulDps {}

/// Offset and row/column steps of an operand, probed at (0, 0), (1, 0) and (0, 1).
/// Exact for the rule's affine layouts: a step past an extent of 1 only ever multiplies 0.
fn strides(ctx: &CodegenCtx, slot: usize, name: &str) -> Result<String> {
    let prefix = format!("{name}_c");
    let (code, idx) = layout_read_index(
        name,
        ctx.operand_layout(slot),
        &ctx.operand_dims[slot],
        Coords::Bound { prefix: &prefix },
    )?;
    let code = code.trim();
    let mut out = format!("    long {name}_p[3];\n");
    for (p, (row, col)) in [(0, 0), (1, 0), (0, 1)].into_iter().enumerate() {
        out += &format!(
            "    {{ long {name}_c0 = {row}; long {name}_c1 = {col}; {code} {name}_p[{p}] = {idx}; }}\n"
        );
    }
    out += &format!(
        "    const long {name}_off = {name}_p[0], {name}_rs = {name}_p[1] - {name}_off, {name}_cs = {name}_p[2] - {name}_off;\n"
    );
    Ok(out)
}

impl KernelOp for MatmulDps {
    fn codegen(&self, ctx: &CodegenCtx) -> Result<Vec<KernelSource>> {
        let ([m, k], [k_rhs, n]) = (
            ctx.operand_dims[0].as_slice(),
            ctx.operand_dims[1].as_slice(),
        ) else {
            bail!("matmul needs rank-2 operands, got {:?}", ctx.operand_dims);
        };
        ensure!(
            k == k_rhs && ctx.dest_dims == [vec![m.clone(), n.clone()]],
            "matmul extents disagree: {:?} -> {:?}",
            ctx.operand_dims,
            ctx.dest_dims
        );
        let t = metal_type(ctx.dest_dtypes[0])?;
        let prelude = strides(ctx, 0, "a")? + &strides(ctx, 1, "b")?;
        // Threads walk the unit-stride axis of each operand so loads coalesce.
        let (ta, tb) = (self.0.transpose_a, self.0.transpose_b);
        // Fragments are unrolled here: indexing them in an MSL loop spills them.
        let frags = |f: &dyn Fn(usize, usize) -> String| {
            (0..16).map(|i| f(i / 4, i % 4)).collect::<String>()
        };
        let init = frags(&|i, j| {
            format!(
                "simdgroup_matrix<{t}, 8, 8> c{i}{j} = make_filled_simdgroup_matrix<{t}, 8, 8>(({t})0);\n    "
            )
        });
        let loads = frags(&|i, j| match j {
            0 => format!(
                "simdgroup_load(a{i}, &As[row0 + {}][kk], 20);\n            ",
                8 * i
            ),
            1 => format!(
                "simdgroup_load(b{i}, &Bs[kk][col0 + {}], 68);\n            ",
                8 * i
            ),
            _ => String::new(),
        });
        let macs = frags(&|i, j| {
            format!("simdgroup_multiply_accumulate(c{i}{j}, a{i}, b{j}, c{i}{j});\n            ")
        });
        let direct = frags(&|i, j| {
            format!(
                "simdgroup_store(c{i}{j}, out + (m0 + row0 + {}) * N + n0 + col0 + {}, N);\n        ",
                8 * i,
                8 * j
            )
        });
        let staged = frags(&|i, j| {
            format!(
                "simdgroup_store(c{i}{j}, &Cs[row0 + {}][col0 + {}], 68);\n    ",
                8 * i,
                8 * j
            )
        });
        let source = format!(
            r#"kernel void k(device const {t}* a, device const {t}* b, device {t}* out,
              device const long* params,
              uint2 tg [[threadgroup_position_in_grid]],
              uint2 pos [[thread_position_in_threadgroup]],
              uint sg [[simdgroup_index_in_threadgroup]]) {{
    const long M = {m}, N = {n}, K = {k};
{prelude}    const long m0 = (long)tg.y * 64, n0 = (long)tg.x * 64;
    const uint tid = pos.x, row0 = (sg >> 1) * 32, col0 = (sg & 1) * 32;
    // Rows padded by 4 elements so simdgroup loads do not hit the same banks.
    threadgroup {t} As[64][20];
    threadgroup {t} Bs[16][68];
    threadgroup {t} Cs[64][68];
    {init}for (long k0 = 0; k0 < K; k0 += 16) {{
        for (uint t = 0, i = tid; t < 8; ++t, i += 128) {{
            uint r = {ta} ? i % 64 : i / 16, c = {ta} ? i / 64 : i % 16;
            long gm = m0 + r, gk = k0 + c;
            As[r][c] = gm < M && gk < K ? a[a_off + gm * a_rs + gk * a_cs] : ({t})0;
        }}
        for (uint t = 0, i = tid; t < 8; ++t, i += 128) {{
            uint r = {tb} ? i % 16 : i / 64, c = {tb} ? i / 16 : i % 64;
            long gk = k0 + r, gn = n0 + c;
            Bs[r][c] = gk < K && gn < N ? b[b_off + gk * b_rs + gn * b_cs] : ({t})0;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < 16; kk += 8) {{
            simdgroup_matrix<{t}, 8, 8> a0, a1, a2, a3, b0, b1, b2, b3;
            {loads}{macs}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
    if (m0 + 64 <= M && n0 + 64 <= N) {{
        {direct}return;
    }}
    // A clipped tile goes through threadgroup memory so nothing lands past [M, N).
    {staged}threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 64 * 64; i += 128) {{
        long gm = m0 + i / 64, gn = n0 + i % 64;
        if (gm < M && gn < N) out[gm * N + gn] = Cs[i / 64][i % 64];
    }}
}}"#
        );
        let tiles = |e: &Expr| {
            Expr(IntExprTerm::CeilDiv(
                Box::new(e.0.clone()),
                Box::new(Expr::from(64usize).0),
            ))
        };
        // n counts threadgroups: zero skips the launch, and it stays far below the uint limit.
        let grid = [tiles(n), tiles(m), 1usize.into()];
        Ok(vec![KernelSource {
            source,
            n: grid[0].clone() * grid[1].clone(),
            launch: Some(KernelLaunch {
                grid,
                block: [128usize.into(), 1usize.into(), 1usize.into()],
                shared_bytes: 0usize.into(),
            }),
        }])
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct MatmulMatcher;

impl OpMatcher for MatmulMatcher {
    fn egglog_constructor(&self) -> &'static str {
        "LayoutTensorOpMatmulSimdgroup"
    }

    fn snippets(&self) -> Vec<luminal::egglog_snippet::EgglogSnippet> {
        vec![
            luminal::egglog_snippet::EgglogSnippet {
                category: luminal::egglog_snippet::SpliceCategory::LayoutOpConstructors,
                text: include_str!("match_functional_constructor.egg"),
            },
            luminal::egglog_snippet::EgglogSnippet {
                category: luminal::egglog_snippet::SpliceCategory::Match,
                text: include_str!("match_functional.egg"),
            },
        ]
    }

    fn metadata_slots(&self) -> &'static [(&'static str, usize)] {
        &[("transpose_a", 2), ("transpose_b", 3), ("out_layout", 4)]
    }

    fn extract(&self, site: &ExtractionSite<'_>) -> Box<dyn LayoutIrOp> {
        Box::new(Matmul {
            transpose_a: site.child_i64(2) != 0,
            transpose_b: site.child_i64(3) != 0,
        })
    }
}

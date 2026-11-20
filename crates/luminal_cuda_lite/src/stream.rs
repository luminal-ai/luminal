//! Runs a lowered program by issuing each of its steps on a stream.
//!
//! This is the plain way to run a program. Every kernel launch, copy and
//! library call is queued on the caller's stream, in order, at the
//! addresses of this call. Nothing is captured, instantiated or kept
//! between calls, so a call costs the same whether or not memory has moved
//! since the last one, and it needs no stream of its own: the caller's
//! stream orders the program after the caller's earlier work and before its
//! later work.
//!
//! Queueing does not wait for the device ([`StreamExecutable::queue`]).
//! Nothing a program queues depends on host memory that outlives the call:
//! a kernel's arguments are copied when it is launched, the dimension block
//! is written with device fills, and a cuBLASLt call's descriptors are only
//! read while it is being issued. The one exception is a host operation
//! defined outside this crate, whose prepared state may be read by the
//! device later; a program that holds one waits for the device before
//! returning.
//!
//! The graph executor ([`crate::device::CudaExecutable`]) replays a captured
//! CUDA graph instead. That is cheaper when a program is run again and again
//! at the same addresses, and dearer when an address moves, because every
//! node that names it is updated and every library call is recorded again.

use std::sync::Arc;

use anyhow::{Context, Result, anyhow, bail, ensure};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaStream, LaunchConfig, PushKernelArg, result, sys as cu,
};
use cudarc::nvrtc::Ptx;
use luminal::{bufferize::BufferId, prelude::FxHashMap, shape::DynMap};

use crate::{
    CudaArena,
    device::{ExternalBuffers, ExternalPtr, Launch, prepare_host, range},
    host::CaptureCtx,
    lowered::{ArgRef, DEFAULT_BLOCK, HostCall, KernelCode, LaunchRecord, LoweredProgram, Step},
};

// A loaded program is handed between threads: a compiled graph may be
// called, and freed, on a thread other than the one that loaded it.
const _: () = {
    const fn movable<T: Send + Sync>() {}
    movable::<StreamExecutable>();
};

/// One lowered program, loaded on a device and ready to be run on any
/// stream of it.
///
/// It holds the program and its own copy of every kernel module the program
/// launches, and no other device memory. Nothing is shared with any other
/// executable: two executables of one program each load every module, and
/// an executable's modules are unloaded when it is dropped.
pub struct StreamExecutable {
    /// The device's primary context, which torch's work runs in too.
    ctx: Arc<CudaContext>,
    /// Shared, not copied: whoever built this executable may keep the
    /// program, and build another from it if this one fails to load.
    program: Arc<LoweredProgram>,
    /// Each kernel of the program's table, loaded from its PTX. A function
    /// keeps its module loaded.
    functions: Vec<CudaFunction>,
    /// The program buffer each caller-supplied buffer id names.
    boundary: Vec<(i64, BufferId)>,
}

impl Drop for StreamExecutable {
    /// Unload this executable's kernel modules.
    ///
    /// Unloading a module waits for its queued kernels to finish, so it is
    /// safe while a call this executable queued is still running. CUDA
    /// counts such a wait as an unsafe call during a graph capture: in
    /// torch's default capture mode (`global`), an unload on any thread
    /// while some stream captures would break that capture. torch relaxes
    /// the calling thread's capture mode around its own such calls
    /// (`CUDAStreamCaptureModeGuard`), and so does this. Waiting is safe
    /// here because no kernel of this executable is ever part of a capture:
    /// a call on a capturing stream is refused.
    fn drop(&mut self) {
        let _ = self.ctx.bind_to_thread();
        let mut mode = cu::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED;
        // SAFETY: `mode` is a valid place to read from and write to.
        let relaxed = unsafe { cu::cuThreadExchangeStreamCaptureMode(&mut mode) }
            .result()
            .is_ok();
        // A function holds its module; the last one dropped unloads it.
        self.functions.clear();
        if relaxed {
            // SAFETY: as above; this puts the thread's mode back.
            let _ = unsafe { cu::cuThreadExchangeStreamCaptureMode(&mut mode) };
        }
    }
}

impl StreamExecutable {
    /// Load a program's kernels on the device with this ordinal. Every
    /// kernel is already PTX, so loading compiles nothing.
    pub fn new(ordinal: usize, program: impl Into<Arc<LoweredProgram>>) -> Result<Self> {
        let program = program.into();
        let ctx = CudaContext::new(ordinal)?;
        let functions = program
            .kernels
            .iter()
            .enumerate()
            .map(|(index, code)| {
                let KernelCode::Ptx(ptx) = code else {
                    bail!(
                        "kernel {index} is CUDA source: a program's kernels are compiled before \
                         it is loaded"
                    );
                };
                let module = ctx
                    .load_module(Ptx::from_src(ptx.clone()))
                    .with_context(|| format!("load kernel {index}"))?;
                Ok(module.load_function("k")?)
            })
            .collect::<Result<Vec<_>>>()?;
        for step in &program.steps {
            let Step::Kernel(record) = step else {
                continue;
            };
            let function = functions.get(record.code).ok_or_else(|| {
                anyhow!(
                    "{}: the program holds no kernel {}",
                    record.label,
                    record.code
                )
            })?;
            // A function that may use more dynamic shared memory than a
            // function's default limit says so once, here.
            if let LaunchRecord::Custom {
                max_dynamic_shared: Some(bytes),
                ..
            } = &record.launch
            {
                function.set_attribute(
                    cu::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    *bytes,
                )?;
            }
        }
        let boundary = program
            .buffers
            .iter()
            .filter_map(|(id, record)| record.lit.map(|lit| (lit, id.clone())))
            .collect();
        Ok(Self {
            ctx,
            program,
            functions,
            boundary,
        })
    }

    /// A stream torch or another library owns, as a handle cudarc's calls
    /// take. It is not destroyed when the handle is dropped.
    fn borrowed(&self, raw_stream: u64) -> Arc<CudaStream> {
        // SAFETY: the owner keeps the stream alive while work is issued on
        // it through this handle, which lives only for that.
        unsafe {
            self.ctx
                .wrap_borrowed_stream(raw_stream as usize as cu::CUstream)
        }
    }

    /// Whether a stream of this device is recording a graph capture.
    pub fn is_capturing(&self, raw_stream: u64) -> Result<bool> {
        self.ctx.bind_to_thread()?;
        // SAFETY: the caller's stream is live.
        let status = unsafe { result::stream::is_capturing(raw_stream as usize as cu::CUstream) }?;
        Ok(status != cu::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE)
    }

    /// Copy host bytes to device memory on this executable's device, and
    /// wait for the copy.
    /// # Safety
    /// `device_ptr` must be a live allocation of at least `bytes.len()`
    /// bytes on this device.
    pub unsafe fn upload(&self, device_ptr: u64, bytes: &[u8]) -> Result<()> {
        self.ctx.bind_to_thread()?;
        if bytes.is_empty() {
            return Ok(());
        }
        // SAFETY: upheld by the caller.
        Ok(unsafe { result::memcpy_htod_sync(device_ptr, bytes) }?)
    }

    pub fn program(&self) -> &LoweredProgram {
        &self.program
    }

    /// Run the program once on a stream of this device, and wait for it.
    /// When this returns, the arena and every boundary buffer are the
    /// caller's again. See [`Self::queue`] for the arguments.
    pub fn run(
        &mut self,
        raw_stream: u64,
        arena: CudaArena<'_>,
        dims: &DynMap,
        external_ptrs: &FxHashMap<i64, ExternalPtr>,
    ) -> Result<()> {
        // SAFETY: the stream is synchronized before this returns, also when
        // queueing failed part of the way, so nothing queued outlives the
        // borrow of the arena.
        let queued = unsafe { self.queue(raw_stream, arena, dims, external_ptrs) };
        let completed = self.borrowed(raw_stream).synchronize();
        queued?;
        completed?;
        Ok(())
    }

    /// Queue the program once on a stream of this device, and return
    /// without waiting for the device.
    ///
    /// `raw_stream` is the stream's handle; the null handle is the device's
    /// default stream. `arena` is the program's scratch memory for this
    /// call. `external_ptrs` maps each boundary buffer's id to the caller's
    /// device memory; those buffers are read and written where they lie.
    /// Everything is queued in stream order, so the program runs after the
    /// work already queued on the stream and before work queued on it
    /// later.
    ///
    /// # Safety
    /// The arena and every boundary buffer must stay allocated until the
    /// queued work has run. Freeing them in stream order on this stream
    /// does that (memory from [`crate::device::CudaDevice::allocate_on`] is freed that way
    /// when dropped), as does synchronizing the stream first. This holds
    /// also when queueing fails part of the way: what was queued still
    /// runs.
    pub unsafe fn queue(
        &mut self,
        raw_stream: u64,
        arena: CudaArena<'_>,
        dims: &DynMap,
        external_ptrs: &FxHashMap<i64, ExternalPtr>,
    ) -> Result<()> {
        let stream = self.borrowed(raw_stream);
        let Self {
            ctx,
            program,
            functions,
            boundary,
        } = self;
        ctx.bind_to_thread()?;
        ensure!(
            arena.bytes >= program.arena_bytes,
            "arena has {} bytes, program needs {}",
            arena.bytes,
            program.arena_bytes
        );
        ensure!(
            arena.ptr != 0 && arena.ptr.is_multiple_of(crate::arena::ARENA_ALIGN as u64),
            "arena pointer must be non-null and 256-byte aligned"
        );
        for dim in &program.dims {
            let (symbol, lo, hi) = (dim.symbol, dim.min, dim.max);
            let value = *dims
                .get(&symbol)
                .ok_or_else(|| anyhow!("dimension `{symbol}` is unset"))?;
            ensure!(
                value >= lo && value <= hi,
                "dimension `{symbol}`={value} is outside [{lo}, {hi}]"
            );
        }
        let base = arena.ptr;
        let mut external = ExternalBuffers::default();
        for (lit, id) in boundary.iter() {
            if let Some(ptr) = external_ptrs.get(lit) {
                external.insert(id.clone(), *ptr);
            }
        }
        let raw = stream.cu_stream();
        let parameters = base + program.parameters.offset as u64;
        let issue = || -> Result<()> {
            ensure!(
                program.dims.len() * 8 <= program.parameters.bytes,
                "the parameter block holds {} bytes and the program has {} dimensions",
                program.parameters.bytes,
                program.dims.len()
            );
            // The call's dimensions, one 64-bit integer each in
            // parameter-block order, written with device fills: two 32-bit
            // words per dimension, low word first. No host memory is read
            // after this returns.
            for (index, dim) in program.dims.iter().enumerate() {
                let value = i64::try_from(dims[&dim.symbol])? as u64;
                let at = parameters + 8 * index as u64;
                for (word, bits) in [(0u64, value as u32), (4, (value >> 32) as u32)] {
                    // SAFETY: the block lies inside the arena, and holds
                    // eight bytes per dimension.
                    unsafe { cu::cuMemsetD32Async(at + word, bits, 1, raw).result() }?;
                }
            }
            for step in &program.steps {
                match step {
                    Step::Kernel(record) => {
                        let launch = match &record.launch {
                            LaunchRecord::Default { grid_x } => Launch {
                                grid: [*grid_x, 1, 1],
                                block: [DEFAULT_BLOCK, 1, 1],
                                shared: 0,
                            },
                            LaunchRecord::Custom { geometry, .. } => Launch::eval(geometry, dims)?,
                        };
                        // A launch with an empty grid has no work at these
                        // dimensions.
                        if !launch.enabled() {
                            continue;
                        }
                        let args = record
                            .args
                            .iter()
                            .map(|arg| {
                                Ok(match arg {
                                    ArgRef::Buffer(id) => {
                                        range(program, id, base, &external, dims)?.ptr
                                    }
                                    ArgRef::Params => parameters,
                                })
                            })
                            .collect::<Result<Vec<u64>>>()
                            .with_context(|| format!("launch {}", record.label))?;
                        let mut builder = stream.launch_builder(&functions[record.code]);
                        for arg in &args {
                            builder.arg(arg);
                        }
                        let config = LaunchConfig {
                            grid_dim: (launch.grid[0], launch.grid[1], launch.grid[2]),
                            block_dim: (launch.block[0], launch.block[1], launch.block[2]),
                            shared_mem_bytes: launch.shared,
                        };
                        // SAFETY: the function takes one device address per
                        // argument, each resolved above to memory the arena
                        // or the caller holds for this call.
                        unsafe { builder.launch(config) }
                            .with_context(|| format!("launch {}", record.label))?;
                    }
                    Step::Copy(record) => {
                        let bytes = record.size.eval(dims)?;
                        record.check.check(bytes, dims)?;
                        if bytes == 0 {
                            continue;
                        }
                        let from = range(program, &record.src, base, &external, dims)?;
                        let to = range(program, &record.dst, base, &external, dims)?;
                        // SAFETY: both ranges were resolved for this call
                        // and hold at least `bytes`.
                        unsafe { result::memcpy_dtod_async(to.ptr, from.ptr, bytes, raw) }?;
                    }
                    Step::Host(record) => {
                        let call = prepare_host(record, program, dims, base, &external, &stream)?;
                        // SAFETY: the call's ranges were resolved for this
                        // call. Outside a capture, recording the call runs
                        // it on the stream.
                        let issued = unsafe { call.record(&CaptureCtx { stream: &stream }) };
                        // A cuBLASLt call's descriptors are read while it
                        // is issued and not after. What an operation from
                        // outside this crate prepares may be read by the
                        // device later, so the device finishes before that
                        // state is dropped.
                        if matches!(record.call, HostCall::Op { .. }) {
                            stream.synchronize()?;
                        }
                        issued.with_context(|| format!("run {}", record.label))?;
                    }
                }
            }
            Ok(())
        };
        issue()
    }
}

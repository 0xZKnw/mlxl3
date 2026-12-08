//! Owned MLX arrays through a small C ABI. There is no Python runtime.
use crate::contracts;
use anyhow::{Context, Result, bail, ensure};
use std::{
    ffi::{CStr, CString, c_char, c_void},
    fs::File,
    marker::PhantomData,
    os::fd::AsRawFd,
    ptr::NonNull,
    rc::Rc,
    sync::OnceLock,
};

#[cfg(test)]
thread_local! {
    static HOST_READBACKS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum Dtype {
    Bool = 0,
    UInt8,
    UInt16,
    UInt32,
    UInt64,
    Int8,
    Int16,
    Int32,
    Int64,
    Float16,
    Float32,
    Float64,
    BFloat16,
    Complex64,
}
impl Dtype {
    pub fn item_size(self) -> usize {
        match self {
            Self::Bool | Self::UInt8 | Self::Int8 => 1,
            Self::UInt16 | Self::Int16 | Self::Float16 | Self::BFloat16 => 2,
            Self::UInt32 | Self::Int32 | Self::Float32 => 4,
            _ => 8,
        }
    }
    pub(crate) fn from_code(code: i32) -> Result<Self> {
        Ok(match code {
            0 => Self::Bool,
            1 => Self::UInt8,
            2 => Self::UInt16,
            3 => Self::UInt32,
            4 => Self::UInt64,
            5 => Self::Int8,
            6 => Self::Int16,
            7 => Self::Int32,
            8 => Self::Int64,
            9 => Self::Float16,
            10 => Self::Float32,
            11 => Self::Float64,
            12 => Self::BFloat16,
            13 => Self::Complex64,
            _ => bail!("unsupported MLX dtype {code}"),
        })
    }
}

unsafe extern "C" {
    fn mlxl3_metal_os_capabilities(out: *mut u32) -> i32;
    #[cfg(test)]
    fn mlxl3_readback_profile_enable(enabled: bool);
    #[cfg(test)]
    fn mlxl3_readback_profile_copy(output: *mut u64, count: usize) -> i32;
    #[cfg(test)]
    fn mlxl3_disk_profile_enable(enabled: bool);
    #[cfg(test)]
    fn mlxl3_disk_profile_dynamic() -> bool;
    #[cfg(test)]
    fn mlxl3_disk_profile_copy(output: *mut u64, capacity: usize) -> usize;
    fn mlxl3_start_capture(path: *const c_char) -> i32;
    fn mlxl3_stop_capture() -> i32;
    fn mlxl3_set_cache_limit(bytes: u64) -> i32;
    fn mlxl3_pack_embedding(p: *mut c_void, out: *mut *mut c_void) -> i32;
    fn mlxl3_backing(p: *mut c_void, key: *mut usize, bytes: *mut u64) -> i32;
    fn mlxl3_array_retained_bytes(p: *mut c_void, out: *mut u64) -> i32;
    fn mlxl3_flash_program_cache(out: *mut u64, count: usize, clear: bool) -> i32;
    fn mlxl3_flash_prepare128(
        input: *mut c_void,
        scales: *mut c_void,
        out: *mut *mut c_void,
    ) -> i32;
    fn mlxl3_array_compact_copy(p: *mut c_void, out: *mut *mut c_void) -> i32;
    fn mlxl3_array_affine4(
        x: *mut c_void,
        w: *mut c_void,
        scales: *mut c_void,
        biases: *mut c_void,
        indices: *mut c_void,
        out: *mut *mut c_void,
    ) -> i32;
    fn mlxl3_array_quantize4(
        input: *mut c_void,
        weight: *mut *mut c_void,
        scales: *mut *mut c_void,
        biases: *mut *mut c_void,
    ) -> i32;
    fn mlxl3_array_slice_update(
        input: *mut c_void,
        update: *mut c_void,
        start: *const i32,
        stop: *const i32,
        rank: usize,
        out: *mut *mut c_void,
    ) -> i32;
    fn mlxl3_mlx_error() -> *const c_char;
    fn mlxl3_mlx_init(metallib: *const c_char) -> i32;
    fn mlxl3_memory_stats(out: *mut u64, count: usize, reset_peak: bool) -> i32;
    fn mlxl3_synchronize() -> i32;
    fn mlxl3_clear_cache() -> i32;
    fn mlxl3_array_free(p: *mut c_void);
    fn mlxl3_array_clone(p: *mut c_void, out: *mut *mut c_void) -> i32;
    fn mlxl3_array_metadata(
        p: *mut c_void,
        rank: *mut usize,
        dims: *mut *const i32,
        dtype: *mut i32,
    ) -> i32;
    fn mlxl3_array_from_bytes(
        data: *const u8,
        count: usize,
        dims: *const i32,
        rank: usize,
        dtype: i32,
        out: *mut *mut c_void,
    ) -> i32;
    fn mlxl3_array_from_file(
        fd: i32,
        offset: u64,
        dims: *const i32,
        rank: usize,
        dtype: i32,
        out: *mut *mut c_void,
    ) -> i32;
    fn mlxl3_arrays_from_files(
        fds: *const i32,
        offsets: *const u64,
        dims: *const i32,
        ranks: *const usize,
        dtypes: *const i32,
        count: usize,
        workers: usize,
        out: *mut *mut c_void,
    ) -> i32;
    fn mlxl3_array_zeros(dims: *const i32, rank: usize, dtype: i32, out: *mut *mut c_void) -> i32;
    fn mlxl3_array_random_uniform(
        dims: *const i32,
        rank: usize,
        seed: u64,
        out: *mut *mut c_void,
    ) -> i32;
    fn mlxl3_array_gumbel_noise(
        dims: *const i32,
        rank: usize,
        seed: u64,
        out: *mut *mut c_void,
    ) -> i32;
    fn mlxl3_array_uninitialized(
        dims: *const i32,
        rank: usize,
        dtype: i32,
        out: *mut *mut c_void,
    ) -> i32;
    fn mlxl3_array_eval(p: *mut c_void) -> i32;
    fn mlxl3_array_is_available(p: *mut c_void, out: *mut i32) -> i32;
    fn mlxl3_array_async_eval(p: *mut c_void) -> i32;
    fn mlxl3_arrays_preadv(
        fds: *const i32,
        offsets: *const u64,
        records: usize,
        buffers: *const *mut c_void,
        buffer_count: usize,
        indices: *const usize,
        starts: *const usize,
        lengths: *const usize,
        segments: usize,
        workers: usize,
    ) -> i32;
    fn mlxl3_disk_batch_begin(
        fds: *const i32,
        offsets: *const u64,
        records: usize,
        buffers: *const *mut c_void,
        buffer_count: usize,
        indices: *const usize,
        starts: *const usize,
        lengths: *const usize,
        segments: usize,
        workers: usize,
        out: *mut *mut c_void,
    ) -> i32;
    fn mlxl3_disk_batch_wait_ready(
        handle: *mut c_void,
        minimum: usize,
        mask: *mut u8,
        count: usize,
    ) -> i32;
    fn mlxl3_disk_batch_finish(handle: *mut c_void) -> i32;
    fn mlxl3_disk_batch_free(handle: *mut c_void);
    #[cfg(test)]
    fn mlxl3_disk_batch_hold_job_for_test(job: usize);
    #[cfg(test)]
    fn mlxl3_disk_batch_ready(handle: *mut c_void, mask: *mut u8, count: usize) -> i32;
    fn mlxl3_disk_read_prepare(
        fd: i32,
        offset: u64,
        buffers: *const *mut c_void,
        buffer_count: usize,
        indices: *const usize,
        starts: *const usize,
        lengths: *const usize,
        segments: usize,
        out: *mut *mut c_void,
    ) -> i32;
    fn mlxl3_disk_read_run(handle: *mut c_void, bytes: *mut u64) -> i32;
    fn mlxl3_disk_read_free(handle: *mut c_void);
    #[cfg(test)]
    fn mlxl3_arrays_copy_record(
        bytes: *const u8,
        count: usize,
        buffers: *const *mut c_void,
        buffer_count: usize,
        indices: *const usize,
        starts: *const usize,
        lengths: *const usize,
        segments: usize,
    ) -> i32;
    fn mlxl3_arrays_async_eval(inputs: *const *mut c_void, count: usize) -> i32;
    fn mlxl3_array_copy_bytes(p: *mut c_void, out: *mut u8, count: usize) -> i32;
    fn mlxl3_array_unary(
        p: *mut c_void,
        operation: i32,
        args: *const i32,
        nargs: usize,
        scalar: f32,
        flag: i32,
        out: *mut *mut c_void,
    ) -> i32;
    fn mlxl3_array_binary(
        lhs: *mut c_void,
        rhs: *mut c_void,
        operation: i32,
        arg: i32,
        scalar: f32,
        out: *mut *mut c_void,
    ) -> i32;
    fn mlxl3_array_concatenate(
        inputs: *const *mut c_void,
        count: usize,
        axis: i32,
        out: *mut *mut c_void,
    ) -> i32;
    fn mlxl3_array_sdpa(
        q: *mut c_void,
        k: *mut c_void,
        v: *mut c_void,
        scale: f32,
        causal: i32,
        out: *mut *mut c_void,
    ) -> i32;
    fn mlxl3_array_sdpa_mask(
        q: *mut c_void,
        k: *mut c_void,
        v: *mut c_void,
        mask: *mut c_void,
        scale: f32,
        out: *mut *mut c_void,
    ) -> i32;
    fn mlxl3_array_rope_freqs(
        input: *mut c_void,
        freqs: *mut c_void,
        dims: i32,
        offset: i32,
        out: *mut *mut c_void,
    ) -> i32;
    fn mlxl3_array_eval_many(inputs: *const *mut c_void, count: usize) -> i32;
    fn mlxl3_graph_stats(
        inputs: *const *mut c_void,
        count: usize,
        out: *mut std::ffi::c_char,
        capacity: usize,
    ) -> i32;
    fn mlxl3_array_fused(
        operation: i32,
        inputs: *const *mut c_void,
        count: usize,
        scalar: f32,
        out: *mut *mut c_void,
    ) -> i32;
    fn mlxl3_array_quantize(
        w: *mut c_void,
        group: i32,
        bits: i32,
        out_w: *mut *mut c_void,
        out_scales: *mut *mut c_void,
        out_biases: *mut *mut c_void,
    ) -> i32;
    fn mlxl3_array_dequantize(
        w: *mut c_void,
        scales: *mut c_void,
        biases: *mut c_void,
        group: i32,
        bits: i32,
        out: *mut *mut c_void,
    ) -> i32;
    fn mlxl3_array_qmm(
        x: *mut c_void,
        w: *mut c_void,
        scales: *mut c_void,
        biases: *mut c_void,
        group: i32,
        bits: i32,
        out: *mut *mut c_void,
    ) -> i32;
    fn mlxl3_metal_kernel_prepare(
        name: *const c_char,
        input_names: *const *const c_char,
        ninputs: usize,
        output_names: *const *const c_char,
        noutputs: usize,
        header: *const c_char,
        source: *const c_char,
        out: *mut *mut c_void,
    ) -> i32;
    fn mlxl3_metal_kernel_run(
        kernel: *mut c_void,
        inputs: *const *mut c_void,
        ninputs: usize,
        output_dims: *const i32,
        output_ranks: *const usize,
        output_types: *const i32,
        noutputs: usize,
        grid: *const i32,
        threadgroup: *const i32,
        outputs: *mut *mut c_void,
    ) -> i32;
    fn mlxl3_metal_kernel_free(kernel: *mut c_void);
    fn mlxl3_metal_kernel(
        name: *const c_char,
        input_names: *const *const c_char,
        output_names: *const *const c_char,
        header: *const c_char,
        source: *const c_char,
        inputs: *const *mut c_void,
        ninputs: usize,
        output_dims: *const i32,
        output_ranks: *const usize,
        output_types: *const i32,
        noutputs: usize,
        grid: *const i32,
        threadgroup: *const i32,
        outputs: *mut *mut c_void,
        initialize_outputs: i32,
        initial_value: f32,
    ) -> i32;
}

#[cfg(test)]
pub(crate) fn readback_profile_enable(enabled: bool) {
    unsafe { mlxl3_readback_profile_enable(enabled) }
}
#[cfg(test)]
pub(crate) fn disk_profile_enable(enabled: bool) {
    unsafe { mlxl3_disk_profile_enable(enabled) };
}
#[cfg(test)]
pub(crate) fn disk_profile_schedule() -> &'static str {
    if unsafe { mlxl3_disk_profile_dynamic() } {
        "dynamic"
    } else {
        "static"
    }
}
#[cfg(test)]
pub(crate) fn disk_profile() -> Result<Vec<[u64; 6]>> {
    let mut values = [0u64; 512 * 6];
    let count = unsafe { mlxl3_disk_profile_copy(values.as_mut_ptr(), values.len()) };
    ensure!(
        count <= values.len() && count.is_multiple_of(6),
        "invalid disk profile length"
    );
    Ok(values[..count].as_chunks::<6>().0.to_vec())
}

fn checked(status: i32) -> Result<()> {
    if status == 0 {
        return Ok(());
    }
    // The C bridge owns this thread-local NUL-terminated buffer until its next call.
    let message = unsafe { CStr::from_ptr(mlxl3_mlx_error()) }.to_string_lossy();
    bail!("MLX: {message}")
}
fn initialize() -> Result<()> {
    thread_local! { static INITIALIZED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }
    if INITIALIZED.get() {
        return Ok(());
    }
    let root = std::env::var_os("MLXL3_MLX_ROOT").map(std::path::PathBuf::from);
    let bundled = std::env::current_exe()
        .ok()
        .and_then(|path| path.parent().map(|parent| parent.join("mlx.metallib")));
    let library = std::env::var_os("MLXL3_METALLIB_PATH")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            root.map(|root| root.join("lib/mlx.metallib"))
                .filter(|path| path.is_file())
                .or_else(|| bundled.filter(|path| path.is_file()))
                .unwrap_or_else(|| {
                    std::path::Path::new(env!("MLXL3_MLX_BUILD_ROOT")).join("lib/mlx.metallib")
                })
        });
    ensure!(
        library.is_file(),
        "MLX metallib missing: {}",
        library.display()
    );
    let path = CString::new(library.to_str().context("MLX path must be UTF-8")?)?;
    let cache_limit = match std::env::var("MLXL3_ALLOCATOR_CACHE_MIB") {
        Ok(value) => Some(
            value
                .parse::<usize>()
                .ok()
                .and_then(crate::memory_policy::mib_budget)
                .context("MLXL3_ALLOCATOR_CACHE_MIB must be an integer in 0..4096")?,
        ),
        Err(std::env::VarError::NotPresent) => None,
        Err(error) => return Err(error.into()),
    };
    checked(unsafe { mlxl3_mlx_init(path.as_ptr()) })?;
    if let Some(bytes) = cache_limit {
        checked(unsafe { mlxl3_set_cache_limit(bytes as u64) })?;
    }
    INITIALIZED.set(true);
    Ok(())
}
fn bytes_for(shape: &[i32], dtype: Dtype) -> Result<usize> {
    contracts::array_bytes(shape, dtype.item_size())
        .context("negative tensor dimension or tensor byte size overflow")
}

const MEMORY_STATS_VALUES: usize = 12;

pub use crate::runtime_stats::MemoryStats;

pub fn memory_stats(reset_peak: bool) -> Result<MemoryStats> {
    initialize()?;
    let mut values = [0u64; MEMORY_STATS_VALUES];
    checked(unsafe { mlxl3_memory_stats(values.as_mut_ptr(), values.len(), reset_peak) })?;
    Ok(MemoryStats::from_raw(values, std::process::id()))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub struct FlashProgramCache {
    pub hits: u64,
    pub creations: u64,
    pub evictions: u64,
    pub entries: u64,
    pub retained_host_object_bytes: u64,
    // The reusable primitive owns no step bindings or Metal buffers.
    pub cached_tensor_bytes: u64,
}

pub(crate) fn flash_program_cache(clear: bool) -> Result<FlashProgramCache> {
    let mut values = [0; 5];
    checked(unsafe { mlxl3_flash_program_cache(values.as_mut_ptr(), values.len(), clear) })?;
    let [
        hits,
        creations,
        evictions,
        entries,
        retained_host_object_bytes,
    ] = values;
    Ok(FlashProgramCache {
        hits,
        creations,
        evictions,
        entries,
        retained_host_object_bytes,
        cached_tensor_bytes: 0,
    })
}

/// Release unused allocator buffers; live arrays and their graphs are retained.
pub fn clear_cache() -> Result<()> {
    initialize()?;
    checked(unsafe { mlxl3_clear_cache() })
}

/// Select a model's default without overriding the explicit allocator setting.
pub fn set_default_cache_limit(bytes: u64) -> Result<()> {
    initialize()?;
    if std::env::var_os("MLXL3_ALLOCATOR_CACHE_MIB").is_none() {
        checked(unsafe { mlxl3_set_cache_limit(bytes) })?;
    }
    Ok(())
}

/// Finish submitted GPU work before reporting a settled load/unload state.
pub fn synchronize() -> Result<()> {
    initialize()?;
    checked(unsafe { mlxl3_synchronize() })
}

pub struct MetalCapture {
    active: bool,
}
impl MetalCapture {
    pub fn start(path: &std::path::Path) -> Result<Self> {
        ensure!(!path.exists(), "refusing to overwrite Metal capture");
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(std::path::Path::new("."));
        ensure!(
            parent.is_dir() && path.extension().is_some_and(|e| e == "gputrace"),
            "capture requires an existing parent and .gputrace path"
        );
        let path = CString::new(path.to_str().context("capture path must be UTF-8")?)?;
        initialize()?;
        checked(unsafe { mlxl3_start_capture(path.as_ptr()) })?;
        Ok(Self { active: true })
    }
    pub fn finish(mut self) -> Result<()> {
        let synced = synchronize();
        let stopped = checked(unsafe { mlxl3_stop_capture() });
        if stopped.is_ok() {
            self.active = false;
        }
        synced?;
        stopped
    }
}
impl Drop for MetalCapture {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        if let Err(error) = synchronize() {
            eprintln!("Metal capture synchronization failed: {error}");
        }
        if let Err(error) = checked(unsafe { mlxl3_stop_capture() }) {
            eprintln!("Metal capture cleanup failed: {error}");
        }
    }
}

/// One explicitly selected decode request per process, after user warmup.
pub fn capture_for_request(request: &str) -> Result<Option<MetalCapture>> {
    use std::sync::atomic::{AtomicBool, Ordering};
    static CAPTURED: AtomicBool = AtomicBool::new(false);
    let path = std::env::var_os("MLXL3_METAL_CAPTURE_PATH");
    let target = std::env::var("MLXL3_METAL_CAPTURE_REQUEST").ok();
    if path.is_none() && target.is_none() {
        return Ok(None);
    }
    let path = path.context("MLXL3_METAL_CAPTURE_PATH is required")?;
    let target = target
        .filter(|s| !s.is_empty())
        .context("MLXL3_METAL_CAPTURE_REQUEST must name a request")?;
    if !crate::memory_policy::capture_matches(
        target.as_bytes(),
        request.as_bytes(),
        CAPTURED.load(Ordering::Relaxed),
    ) {
        return Ok(None);
    }
    if CAPTURED
        .compare_exchange(false, true, Ordering::Relaxed, Ordering::Relaxed)
        .is_err()
    {
        return Ok(None);
    }
    match MetalCapture::start(std::path::Path::new(&path)) {
        Ok(capture) => Ok(Some(capture)),
        Err(error) => {
            CAPTURED.store(false, Ordering::Relaxed);
            Err(error)
        }
    }
}

/// Call only at a request boundary, after dropping unused model/session state.
/// Live weights and saved prompt snapshots retain their buffers.
pub fn release_idle_cache() -> Result<()> {
    release_idle_cache_with_policy(false)
}

/// Memory saving releases even small unused buffers, at the cost of reuse.
pub fn release_idle_cache_with_policy(memory_saver: bool) -> Result<()> {
    synchronize()?;
    if contracts::release_idle_cache(memory_stats(false)?.mlx_cache_bytes, memory_saver) {
        clear_cache()?;
    }
    Ok(())
}

pub fn is_m5_gpu() -> Result<bool> {
    initialize()?;
    // Allow testing the portable path, never force TensorOps on an older GPU.
    if std::env::var_os("MLXL3_DISABLE_TENSOR_OPS").is_some() {
        return Ok(false);
    }
    static IS_M5: OnceLock<bool> = OnceLock::new();
    if let Some(&is_m5) = IS_M5.get() {
        return Ok(is_m5);
    }
    // device_info is declared in MLX headers but not exported by its dylib.
    let device = metal::Device::system_default().context("no Metal device")?;
    let is_m5 = device.name() == "Apple M5" || device.name().starts_with("Apple M5 ");
    Ok(*IS_M5.get_or_init(|| is_m5))
}

#[cfg(test)]
thread_local! {
    static METAL_OS_TEST_OVERRIDE: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

fn metal_os_capabilities() -> Result<u32> {
    #[cfg(test)]
    if let Some(flags) = METAL_OS_TEST_OVERRIDE.get() {
        return Ok(flags);
    }
    static FLAGS: OnceLock<u32> = OnceLock::new();
    if let Some(&flags) = FLAGS.get() {
        return Ok(flags);
    }
    let mut flags = 0;
    checked(unsafe { mlxl3_metal_os_capabilities(&mut flags) })?;
    Ok(*FLAGS.get_or_init(|| flags))
}

/// EXL3 cooperative-input kernels require macOS 26.3 as well as the M5 policy.
/// A 26.2 runtime retains the existing QMV path, including on an M5.
pub(crate) fn supports_exl3_tensor_ops() -> Result<bool> {
    let flags = metal_os_capabilities()?;
    if !crate::metal_capabilities::exl3_tensor_ops(flags, true) {
        return Ok(false);
    }
    Ok(crate::metal_capabilities::exl3_tensor_ops(
        flags,
        is_m5_gpu()?,
    ))
}

/// Packed Splash Q4 uses native int4 tensors, available since macOS 26.4.
pub fn supports_packed_dflash_q4() -> Result<bool> {
    Ok(crate::metal_capabilities::native_q4(
        metal_os_capabilities()?
    ))
}

pub(crate) fn require_native_q4() -> Result<()> {
    ensure!(
        supports_packed_dflash_q4()?,
        "packed DFlash Q4 requires macOS 26.4 or newer (native Metal int4 tensors); use ordinary generation or MTP on this macOS version"
    );
    Ok(())
}

#[cfg(test)]
pub(crate) fn with_metal_os_for_test<T>(flags: u32, run: impl FnOnce() -> T) -> T {
    struct Restore(Option<u32>);
    impl Drop for Restore {
        fn drop(&mut self) {
            METAL_OS_TEST_OVERRIDE.set(self.0);
        }
    }
    let _restore = Restore(METAL_OS_TEST_OVERRIDE.replace(Some(flags)));
    run()
}

#[derive(Debug)]
pub struct Array {
    handle: NonNull<c_void>,
    shape: Vec<i32>,
    dtype: Dtype,
    // MLX graph handles stay on the creating thread; no unverified Send/Sync.
    _thread: PhantomData<Rc<()>>,
}

pub(crate) struct GraphReplay {
    handle: NonNull<c_void>,
    outputs: usize,
    _thread: PhantomData<Rc<()>>,
}

unsafe extern "C" {
    fn mlxl3_replay_capture(
        inputs: *const *mut c_void,
        count: usize,
        outputs: *const *mut c_void,
        output_count: usize,
        result: *mut *mut c_void,
    ) -> i32;
    fn mlxl3_replay_apply(
        replay: *mut c_void,
        inputs: *const *mut c_void,
        count: usize,
        outputs: *mut *mut c_void,
        output_count: usize,
    ) -> i32;
    fn mlxl3_replay_free(replay: *mut c_void);
}

#[cfg(test)]
thread_local! { static REPLAY_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) }; }
#[cfg(test)]
pub(crate) fn replay_calls_for_check() -> usize {
    REPLAY_CALLS.with(std::cell::Cell::get)
}

impl GraphReplay {
    pub(crate) fn capture(inputs: &[&Array], outputs: &[&Array]) -> Result<Self> {
        ensure!(
            (1..=4).contains(&inputs.len()) && (1..=4).contains(&outputs.len()),
            "invalid replay arity"
        );
        let inputs = inputs.iter().map(|a| a.handle.as_ptr()).collect::<Vec<_>>();
        let handles = outputs
            .iter()
            .map(|a| a.handle.as_ptr())
            .collect::<Vec<_>>();
        let mut result = std::ptr::null_mut();
        checked(unsafe {
            mlxl3_replay_capture(
                inputs.as_ptr(),
                inputs.len(),
                handles.as_ptr(),
                handles.len(),
                &mut result,
            )
        })?;
        Ok(Self {
            handle: NonNull::new(result).context("null replay plan")?,
            outputs: outputs.len(),
            _thread: PhantomData,
        })
    }
    pub(crate) fn apply(&self, inputs: &[&Array]) -> Result<Vec<Array>> {
        ensure!(
            (1..=4).contains(&inputs.len()),
            "invalid replay input arity"
        );
        let inputs = inputs.iter().map(|a| a.handle.as_ptr()).collect::<Vec<_>>();
        let mut outputs = vec![std::ptr::null_mut(); self.outputs];
        checked(unsafe {
            mlxl3_replay_apply(
                self.handle.as_ptr(),
                inputs.as_ptr(),
                inputs.len(),
                outputs.as_mut_ptr(),
                outputs.len(),
            )
        })?;
        let mut result = Vec::with_capacity(outputs.len());
        for (i, &handle) in outputs.iter().enumerate() {
            match Array::owned(handle) {
                Ok(array) => result.push(array),
                Err(error) => {
                    for &remaining in &outputs[i + 1..] {
                        unsafe { mlxl3_array_free(remaining) };
                    }
                    return Err(error);
                }
            }
        }
        #[cfg(test)]
        REPLAY_CALLS.with(|n| n.set(n.get() + 1));
        Ok(result)
    }
}
impl Drop for GraphReplay {
    fn drop(&mut self) {
        unsafe { mlxl3_replay_free(self.handle.as_ptr()) };
    }
}

#[cfg(test)]
mod graph_replay_checks {
    use super::*;
    #[test]
    #[ignore = "physical Apple GPU; replay original multi-output primitives"]
    fn graph_replay_rebinds_roots_siblings_and_rejects_bad_inputs() -> Result<()> {
        let make = |seed: f32| {
            Array::from_f16_bits(
                &(0..2048)
                    .map(|i| half::f16::from_f32((i as f32 * 0.01 + seed).sin()).to_bits())
                    .collect::<Vec<_>>(),
                &[1, 1, 2048],
            )
        };
        let x = make(1.)?;
        let y = make(2.)?;
        let weight = Array::from_f16_bits(&vec![half::f16::ONE.to_bits(); 2048], &[2048])?;
        let (sum, normalized) = x.add_rms_norm(&y, &weight, 1e-6)?;
        let plan = GraphReplay::capture(&[&x, &y], &[&sum, &normalized])?;
        let old = sum.to_f16_bits()?;
        for seed in [3., 7., -4.] {
            let a = make(seed)?;
            let b = make(seed + 0.7)?;
            let expected = a.add_rms_norm(&b, &weight, 1e-6)?;
            let actual = plan.apply(&[&a, &b])?;
            assert_eq!(actual.len(), 2);
            assert_ne!(old, expected.0.to_f16_bits()?);
            for (a, e) in actual.iter().zip([&expected.0, &expected.1]) {
                let a = a.to_f16_bits()?;
                assert_eq!(a.len(), 2048);
                assert!(a.iter().all(|&v| half::f16::from_bits(v).is_finite()));
                assert_eq!(a, e.to_f16_bits()?);
            }
        }
        assert!(plan.apply(&[&x]).is_err());
        assert!(plan.apply(&[&x.astype(Dtype::Float32)?, &y]).is_err());
        assert!(plan.apply(&[&x.reshape(&[2048])?, &y]).is_err());
        assert!(GraphReplay::capture(&[], &[&sum]).is_err());
        assert!(GraphReplay::capture(&[&x, &x], &[&sum]).is_err());
        let aliases = GraphReplay::capture(&[&x], &[&x, &weight])?.apply(&[&y])?;
        assert_eq!(aliases[0].to_f16_bits()?, y.to_f16_bits()?);
        assert_eq!(aliases[1].to_f16_bits()?, weight.to_f16_bits()?);
        assert_eq!(plan.apply(&[&x, &y])?[0].to_f16_bits()?, old);
        Ok(())
    }
}

/// Allocations and file stay on the inference thread until the worker is joined.
pub(crate) struct PreparedRead {
    handle: NonNull<c_void>,
    _file: File,
    _not_send: PhantomData<Rc<()>>,
}

/// The creating thread owns the files/MLX leases until every OS writer has joined.
pub(crate) struct ReadBatch {
    handle: NonNull<c_void>,
    records: usize,
    _files: Vec<File>,
    _not_send: PhantomData<Rc<()>>,
}
impl ReadBatch {
    pub(crate) fn wait_ready(&mut self, minimum: usize) -> Result<Vec<bool>> {
        ensure!(
            (1..=512).contains(&minimum),
            "invalid async disk readiness minimum"
        );
        let mut mask = vec![0u8; self.records];
        checked(unsafe {
            mlxl3_disk_batch_wait_ready(
                self.handle.as_ptr(),
                minimum,
                mask.as_mut_ptr(),
                mask.len(),
            )
        })?;
        ensure!(
            mask.iter().all(|&value| value <= 1),
            "invalid async disk readiness mask"
        );
        Ok(mask.into_iter().map(|value| value != 0).collect())
    }
    pub(crate) fn finish(&mut self) -> Result<()> {
        checked(unsafe { mlxl3_disk_batch_finish(self.handle.as_ptr()) })
    }
    #[cfg(test)]
    pub(crate) fn ready(&self) -> Result<Vec<bool>> {
        let mut mask = vec![0u8; self.records];
        checked(unsafe {
            mlxl3_disk_batch_ready(self.handle.as_ptr(), mask.as_mut_ptr(), mask.len())
        })?;
        ensure!(
            mask.iter().all(|&value| value <= 1),
            "invalid async disk readiness mask"
        );
        Ok(mask.into_iter().map(|value| value != 0).collect())
    }
}
impl Drop for ReadBatch {
    fn drop(&mut self) {
        // C++ joins before destroying bank owners; Rust files are dropped after this returns.
        unsafe { mlxl3_disk_batch_free(self.handle.as_ptr()) };
    }
}
#[cfg(test)]
pub(crate) fn hold_read_batch_job_for_test(job: Option<usize>) {
    unsafe { mlxl3_disk_batch_hold_job_for_test(job.unwrap_or(usize::MAX)) };
}
impl PreparedRead {
    pub(crate) fn token(&self) -> usize {
        self.handle.as_ptr() as usize
    }

    /// # Safety
    /// Keep the owning lease alive until return; run once with exclusive destinations.
    pub(crate) unsafe fn run(token: usize) -> (bool, u64) {
        let mut bytes = 0;
        let status = unsafe { mlxl3_disk_read_run(token as *mut c_void, &mut bytes) };
        (status == 0, bytes)
    }
}
impl Drop for PreparedRead {
    fn drop(&mut self) {
        unsafe { mlxl3_disk_read_free(self.handle.as_ptr()) };
    }
}
impl Drop for Array {
    fn drop(&mut self) {
        unsafe { mlxl3_array_free(self.handle.as_ptr()) }
    }
}
impl Clone for Array {
    fn clone(&self) -> Self {
        self.try_clone().expect("could not clone MLX array handle")
    }
}
impl Array {
    fn owned(ptr: *mut c_void) -> Result<Self> {
        let handle = NonNull::new(ptr).context("MLX returned a null array")?;
        let mut rank = 0;
        let mut dims = std::ptr::null();
        let mut code = 0;
        if let Err(error) =
            checked(unsafe { mlxl3_array_metadata(ptr, &mut rank, &mut dims, &mut code) })
        {
            unsafe { mlxl3_array_free(ptr) };
            return Err(error);
        }
        let dtype = match Dtype::from_code(code) {
            Ok(x) => x,
            Err(e) => {
                unsafe { mlxl3_array_free(ptr) };
                return Err(e);
            }
        };
        let shape = if rank == 0 {
            Vec::new()
        } else {
            unsafe { std::slice::from_raw_parts(dims, rank) }.to_vec()
        };
        Ok(Self {
            handle,
            shape,
            dtype,
            _thread: PhantomData,
        })
    }
    fn output(f: impl FnOnce(*mut *mut c_void) -> i32) -> Result<Self> {
        let mut out = std::ptr::null_mut();
        checked(f(&mut out))?;
        Self::owned(out)
    }
    pub fn from_bytes(data: &[u8], shape: &[i32], dtype: Dtype) -> Result<Self> {
        ensure!(
            bytes_for(shape, dtype)? == data.len(),
            "tensor byte count does not match shape and dtype"
        );
        if dtype == Dtype::Bool {
            ensure!(data.iter().all(|&x| x <= 1), "invalid boolean byte");
        }
        initialize()?;
        Self::output(|out| unsafe {
            mlxl3_array_from_bytes(
                data.as_ptr(),
                data.len(),
                shape.as_ptr(),
                shape.len(),
                dtype as i32,
                out,
            )
        })
    }
    pub fn from_file(file: &File, offset: u64, shape: &[i32], dtype: Dtype) -> Result<Self> {
        bytes_for(shape, dtype)?;
        initialize()?;
        Self::output(|out| unsafe {
            mlxl3_array_from_file(
                file.as_raw_fd(),
                offset,
                shape.as_ptr(),
                shape.len(),
                dtype as i32,
                out,
            )
        })
    }
    pub fn from_files(
        files: &[&File],
        offsets: &[u64],
        shapes: &[Vec<i32>],
        dtypes: &[Dtype],
        workers: usize,
    ) -> Result<Vec<Self>> {
        let count = files.len();
        ensure!(
            count == offsets.len() && count == shapes.len() && count == dtypes.len(),
            "batched tensor metadata length mismatch"
        );
        if count == 0 {
            return Ok(Vec::new());
        }
        let fds = files
            .iter()
            .map(|file| file.as_raw_fd())
            .collect::<Vec<_>>();
        let ranks = shapes.iter().map(Vec::len).collect::<Vec<_>>();
        let dims = shapes.iter().flatten().copied().collect::<Vec<_>>();
        let types = dtypes.iter().map(|&dtype| dtype as i32).collect::<Vec<_>>();
        for (shape, &dtype) in shapes.iter().zip(dtypes) {
            bytes_for(shape, dtype)?;
            ensure!(
                dtype != Dtype::Bool,
                "batched boolean tensors are unsupported"
            );
        }
        initialize()?;
        let mut pointers = vec![std::ptr::null_mut(); count];
        checked(unsafe {
            mlxl3_arrays_from_files(
                fds.as_ptr(),
                offsets.as_ptr(),
                dims.as_ptr(),
                ranks.as_ptr(),
                types.as_ptr(),
                count,
                workers,
                pointers.as_mut_ptr(),
            )
        })?;
        let mut arrays = Vec::with_capacity(count);
        for (index, pointer) in pointers.iter().copied().enumerate() {
            match Self::owned(pointer) {
                Ok(array) => arrays.push(array),
                Err(error) => {
                    for &remaining in &pointers[index + 1..] {
                        unsafe { mlxl3_array_free(remaining) };
                    }
                    return Err(error);
                }
            }
        }
        Ok(arrays)
    }
    pub fn from_f16_bits(data: &[u16], shape: &[i32]) -> Result<Self> {
        Self::from_words(data, shape, Dtype::Float16)
    }
    pub fn from_u16(data: &[u16], shape: &[i32]) -> Result<Self> {
        Self::from_words(data, shape, Dtype::UInt16)
    }
    pub fn from_u32(data: &[u32], shape: &[i32]) -> Result<Self> {
        let bytes = unsafe {
            std::slice::from_raw_parts(data.as_ptr().cast(), std::mem::size_of_val(data))
        };
        Self::from_bytes(bytes, shape, Dtype::UInt32)
    }
    fn from_words(data: &[u16], shape: &[i32], dtype: Dtype) -> Result<Self> {
        // u16 has no padding or invalid bit patterns; copying preserves FP16 payload bits.
        let bytes = unsafe {
            std::slice::from_raw_parts(data.as_ptr().cast(), std::mem::size_of_val(data))
        };
        Self::from_bytes(bytes, shape, dtype)
    }
    pub fn from_f32(data: &[f32], shape: &[i32]) -> Result<Self> {
        let bytes = unsafe {
            std::slice::from_raw_parts(data.as_ptr().cast(), std::mem::size_of_val(data))
        };
        Self::from_bytes(bytes, shape, Dtype::Float32)
    }
    pub fn from_i32(data: &[i32], shape: &[i32]) -> Result<Self> {
        let bytes = unsafe {
            std::slice::from_raw_parts(data.as_ptr().cast(), std::mem::size_of_val(data))
        };
        Self::from_bytes(bytes, shape, Dtype::Int32)
    }
    pub fn zeros(shape: &[i32]) -> Result<Self> {
        Self::zeros_dtype(shape, Dtype::Float32)
    }
    /// Float32 noise uniform on [0, 1), fully determined by `seed`.
    pub fn random_uniform(shape: &[i32], seed: u64) -> Result<Self> {
        bytes_for(shape, Dtype::Float32)?;
        initialize()?;
        Self::output(|out| unsafe {
            mlxl3_array_random_uniform(shape.as_ptr(), shape.len(), seed, out)
        })
    }
    /// Float32 standard Gumbel noise from 32 random bits per value, fully determined by `seed`: finite,
    /// within [-2.82, 22.88] (SPEED-INK2M-P14).
    pub fn gumbel_noise(shape: &[i32], seed: u64) -> Result<Self> {
        bytes_for(shape, Dtype::Float32)?;
        initialize()?;
        Self::output(|out| unsafe {
            mlxl3_array_gumbel_noise(shape.as_ptr(), shape.len(), seed, out)
        })
    }
    pub fn zeros_dtype(shape: &[i32], dtype: Dtype) -> Result<Self> {
        bytes_for(shape, dtype)?;
        initialize()?;
        Self::output(|out| unsafe {
            mlxl3_array_zeros(shape.as_ptr(), shape.len(), dtype as i32, out)
        })
    }
    /// # Safety
    /// Every region read by the CPU or GPU must first be completely initialized.
    pub(crate) unsafe fn uninitialized(shape: &[i32], dtype: Dtype) -> Result<Self> {
        bytes_for(shape, dtype)?;
        initialize()?;
        Self::output(|out| unsafe {
            mlxl3_array_uninitialized(shape.as_ptr(), shape.len(), dtype as i32, out)
        })
    }
    pub fn shape(&self) -> &[i32] {
        &self.shape
    }
    pub fn dtype(&self) -> Dtype {
        self.dtype
    }
    pub fn byte_len(&self) -> Result<usize> {
        bytes_for(&self.shape, self.dtype)
    }
    /// Full backing allocation, including storage outside a sliced view.
    /// Evaluates this array; only use at cache/request boundaries.
    pub fn retained_bytes(&self) -> Result<usize> {
        let mut bytes = 0;
        checked(unsafe { mlxl3_array_retained_bytes(self.handle.as_ptr(), &mut bytes) })?;
        usize::try_from(bytes).context("retained array size overflow")
    }
    pub(crate) fn backing(&self) -> Result<(usize, u64)> {
        let (mut key, mut bytes) = (0, 0);
        checked(unsafe { mlxl3_backing(self.handle.as_ptr(), &mut key, &mut bytes) })?;
        Ok((key, bytes))
    }
    /// Detach wasteful views only at a saved prefill checkpoint, never per token.
    pub fn compact_for_cache(&self) -> Result<Self> {
        if std::env::var("MLXL3_CACHE_COMPACTION").as_deref() == Ok("0")
            || !crate::memory_policy::compact_wasteful_view(
                self.byte_len()?,
                self.retained_bytes()?,
            )
        {
            return self.try_clone();
        }
        Self::output(|out| unsafe { mlxl3_array_compact_copy(self.handle.as_ptr(), out) })
    }
    /// `compact_for_cache` for a prompt-cache snapshot kept under a byte budget: any view that
    /// keeps 64 KiB or more beyond its own rows is copied (same values).
    pub fn compact_exact_for_cache(&self) -> Result<Self> {
        if std::env::var("MLXL3_CACHE_COMPACTION").as_deref() == Ok("0")
            || !crate::memory_policy::compact_slack_view(self.byte_len()?, self.retained_bytes()?)
        {
            return self.try_clone();
        }
        Self::output(|out| unsafe { mlxl3_array_compact_copy(self.handle.as_ptr(), out) })
    }
    pub(crate) fn pack_embedding(&self) -> Result<Vec<Self>> {
        let mut pointers = [std::ptr::null_mut(); 3];
        checked(unsafe { mlxl3_pack_embedding(self.handle.as_ptr(), pointers.as_mut_ptr()) })?;
        let converted: Vec<_> = pointers.into_iter().map(Self::owned).collect();
        converted.into_iter().collect()
    }
    pub fn eval(&self) -> Result<()> {
        #[cfg(test)]
        let profile = crate::flash_profile::span("host_eval_inclusive");
        #[cfg(test)]
        let ready = profile.as_ref().map(|_| self.is_available()).transpose()?;
        let result = checked(unsafe { mlxl3_array_eval(self.handle.as_ptr()) });
        #[cfg(test)]
        if let Some(profile) = profile {
            profile.data(
                serde_json::json!({"ready_before":ready,"shape":self.shape,"ok":result.is_ok()}),
            );
        }
        result
    }
    pub fn async_eval(&self) -> Result<()> {
        #[cfg(test)]
        let _profile = crate::flash_profile::span("host_async_submit");
        checked(unsafe { mlxl3_array_async_eval(self.handle.as_ptr()) })
    }

    /// Fill persistent storage after the caller has evaluated every GPU consumer
    /// of the replaced slots. Aliasing views must not escape that ownership.
    #[cfg(test)]
    pub(crate) fn read_record(
        file: &File,
        offset: u64,
        buffers: &mut [Self],
        destinations: &[(usize, usize, usize)],
    ) -> Result<()> {
        Self::read_records(&[(file, offset)], buffers, &[destinations], 1)
    }

    /// As above, with disjoint destinations and all readers joined before return.
    fn validate_read_records(
        sources: &[(&File, u64)],
        buffers: &[Self],
        destinations: &[&[(usize, usize, usize)]],
        workers: usize,
    ) -> Result<usize> {
        ensure!(
            (1..=512).contains(&sources.len())
                && sources.len() == destinations.len()
                && (1..=4).contains(&workers),
            "invalid disk reader batch"
        );
        let segments = destinations[0].len();
        ensure!((1..=64).contains(&segments), "invalid disk record");
        for (&(file, offset), ranges) in sources.iter().zip(destinations) {
            ensure!(
                ranges.len() == segments,
                "inconsistent disk record segments"
            );
            let mut total = 0u64;
            for &(index, start, length) in *ranges {
                let buffer = buffers.get(index).context("invalid disk buffer index")?;
                ensure!(
                    crate::flash_support::disk_destination_fits(start, length, buffer.byte_len()?),
                    "invalid disk destination range"
                );
                total = total
                    .checked_add(u64::try_from(length)?)
                    .context("disk record size overflow")?;
            }
            let file_len = file.metadata()?.len();
            ensure!(
                offset
                    .checked_add(total)
                    .is_some_and(|end| end <= i64::MAX as u64 && end <= file_len),
                "invalid disk source range"
            );
        }
        Ok(segments)
    }

    pub(crate) fn read_records(
        sources: &[(&File, u64)],
        buffers: &mut [Self],
        destinations: &[&[(usize, usize, usize)]],
        workers: usize,
    ) -> Result<()> {
        let segments = Self::validate_read_records(sources, buffers, destinations, workers)?;
        let ptrs = buffers
            .iter()
            .map(|a| a.handle.as_ptr())
            .collect::<Vec<_>>();
        let fds = sources.iter().map(|s| s.0.as_raw_fd()).collect::<Vec<_>>();
        let offsets = sources.iter().map(|s| s.1).collect::<Vec<_>>();
        let indices = destinations
            .iter()
            .flat_map(|r| r.iter().map(|d| d.0))
            .collect::<Vec<_>>();
        let starts = destinations
            .iter()
            .flat_map(|r| r.iter().map(|d| d.1))
            .collect::<Vec<_>>();
        let lengths = destinations
            .iter()
            .flat_map(|r| r.iter().map(|d| d.2))
            .collect::<Vec<_>>();
        checked(unsafe {
            mlxl3_arrays_preadv(
                fds.as_ptr(),
                offsets.as_ptr(),
                sources.len(),
                ptrs.as_ptr(),
                buffers.len(),
                indices.as_ptr(),
                starts.as_ptr(),
                lengths.as_ptr(),
                segments,
                workers,
            )
        })
    }

    /// Start writes into exclusive disjoint Cold slots while other slots may be read by the GPU.
    ///
    /// # Safety
    /// Drain earlier users of these destination slots first. Until finish/drop joins the batch,
    /// never read a Pending slot, submit another writer to it, or reuse its cache reservation.
    /// Keep every submitted GPU consumer fenced before invalidation/reuse, including on errors.
    pub(crate) unsafe fn begin_read_records(
        sources: &[(&File, u64)],
        buffers: &mut [Self],
        destinations: &[&[(usize, usize, usize)]],
        workers: usize,
    ) -> Result<ReadBatch> {
        let segments = Self::validate_read_records(sources, buffers, destinations, workers)?;
        let files = sources
            .iter()
            .map(|(file, _)| file.try_clone())
            .collect::<std::io::Result<Vec<_>>>()?;
        let fds = files.iter().map(AsRawFd::as_raw_fd).collect::<Vec<_>>();
        let offsets = sources.iter().map(|s| s.1).collect::<Vec<_>>();
        let ptrs = buffers
            .iter()
            .map(|a| a.handle.as_ptr())
            .collect::<Vec<_>>();
        let indices = destinations
            .iter()
            .flat_map(|r| r.iter().map(|d| d.0))
            .collect::<Vec<_>>();
        let starts = destinations
            .iter()
            .flat_map(|r| r.iter().map(|d| d.1))
            .collect::<Vec<_>>();
        let lengths = destinations
            .iter()
            .flat_map(|r| r.iter().map(|d| d.2))
            .collect::<Vec<_>>();
        let mut handle = std::ptr::null_mut();
        checked(unsafe {
            mlxl3_disk_batch_begin(
                fds.as_ptr(),
                offsets.as_ptr(),
                sources.len(),
                ptrs.as_ptr(),
                buffers.len(),
                indices.as_ptr(),
                starts.as_ptr(),
                lengths.as_ptr(),
                segments,
                workers,
                &mut handle,
            )
        })?;
        Ok(ReadBatch {
            handle: NonNull::new(handle).context("missing async disk batch")?,
            records: sources.len(),
            _files: files,
            _not_send: PhantomData,
        })
    }
    /// Caller drains prior consumers and excludes these slots until publication.
    pub(crate) fn prepare_read(
        file: &File,
        offset: u64,
        buffers: &mut [Self],
        destinations: &[(usize, usize, usize)],
    ) -> Result<PreparedRead> {
        ensure!(
            (1..=64).contains(&destinations.len()),
            "invalid persistent disk segments"
        );
        let mut total = 0u64;
        for &(index, start, length) in destinations {
            ensure!(
                crate::flash_support::disk_destination_fits(
                    start,
                    length,
                    buffers
                        .get(index)
                        .context("invalid persistent bank")?
                        .byte_len()?
                ),
                "invalid persistent disk destination"
            );
            total = total
                .checked_add(length as u64)
                .context("persistent record overflow")?;
        }
        let file = file.try_clone()?;
        let length = file.metadata()?.len();
        ensure!(
            offset
                .checked_add(total)
                .is_some_and(|end| end <= i64::MAX as u64 && end <= length),
            "invalid persistent disk source"
        );
        let pointers = buffers
            .iter()
            .map(|a| a.handle.as_ptr())
            .collect::<Vec<_>>();
        let indices = destinations.iter().map(|d| d.0).collect::<Vec<_>>();
        let starts = destinations.iter().map(|d| d.1).collect::<Vec<_>>();
        let lengths = destinations.iter().map(|d| d.2).collect::<Vec<_>>();
        let mut handle = std::ptr::null_mut();
        checked(unsafe {
            mlxl3_disk_read_prepare(
                file.as_raw_fd(),
                offset,
                pointers.as_ptr(),
                pointers.len(),
                indices.as_ptr(),
                starts.as_ptr(),
                lengths.as_ptr(),
                destinations.len(),
                &mut handle,
            )
        })?;
        Ok(PreparedRead {
            handle: NonNull::new(handle).context("missing persistent disk read")?,
            _file: file,
            _not_send: PhantomData,
        })
    }

    /// Copy a completed CPU record into disjoint cold slots; the caller drains consumers first.
    #[cfg(test)]
    pub(crate) fn write_record(
        bytes: &[u8],
        buffers: &mut [Self],
        destinations: &[(usize, usize, usize)],
    ) -> Result<()> {
        ensure!(
            (1..=64).contains(&destinations.len()),
            "invalid staged record segments"
        );
        let mut total = 0usize;
        for &(index, start, length) in destinations {
            ensure!(
                crate::flash_support::disk_destination_fits(
                    start,
                    length,
                    buffers
                        .get(index)
                        .context("invalid staging bank")?
                        .byte_len()?
                ),
                "invalid staged destination"
            );
            total = total
                .checked_add(length)
                .context("staged record overflow")?;
        }
        ensure!(
            total == bytes.len() && total > 0,
            "invalid staged record size"
        );
        let pointers = buffers
            .iter()
            .map(|a| a.handle.as_ptr())
            .collect::<Vec<_>>();
        let indices = destinations.iter().map(|d| d.0).collect::<Vec<_>>();
        let starts = destinations.iter().map(|d| d.1).collect::<Vec<_>>();
        let lengths = destinations.iter().map(|d| d.2).collect::<Vec<_>>();
        checked(unsafe {
            mlxl3_arrays_copy_record(
                bytes.as_ptr(),
                bytes.len(),
                pointers.as_ptr(),
                pointers.len(),
                indices.as_ptr(),
                starts.as_ptr(),
                lengths.as_ptr(),
                destinations.len(),
            )
        })
    }
    /// Submit graphs together; reading an output still waits for completion.
    pub fn async_eval_all(inputs: &[&Self]) -> Result<()> {
        #[cfg(test)]
        let _profile = crate::flash_profile::span("host_async_submit_all");
        let pointers: Vec<_> = inputs.iter().map(|value| value.handle.as_ptr()).collect();
        checked(unsafe { mlxl3_arrays_async_eval(pointers.as_ptr(), pointers.len()) })
    }
    pub fn try_clone(&self) -> Result<Self> {
        Self::output(|out| unsafe { mlxl3_array_clone(self.handle.as_ptr(), out) })
    }
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        #[cfg(test)]
        let profile = crate::flash_profile::span("host_readback");
        let mut bytes = vec![0; bytes_for(&self.shape, self.dtype)?];
        #[cfg(test)]
        HOST_READBACKS.set(HOST_READBACKS.get().saturating_add(1));
        checked(unsafe {
            mlxl3_array_copy_bytes(self.handle.as_ptr(), bytes.as_mut_ptr(), bytes.len())
        })?;
        #[cfg(test)]
        if let Some(profile) = profile {
            let mut sample = [0; 8];
            checked(unsafe { mlxl3_readback_profile_copy(sample.as_mut_ptr(), sample.len()) })?;
            let sample = crate::flash_profile::validate_readback_sample(sample, bytes.len())
                .context("invalid readback telemetry")?;
            profile.data(serde_json::json!({"sample":sample,"shape":self.shape,"dtype":format!("{:?}",self.dtype)}));
        }
        Ok(bytes)
    }
    #[cfg(test)]
    pub(crate) fn host_readbacks_for_test() -> u64 {
        HOST_READBACKS.get()
    }
    pub(crate) fn is_available(&self) -> Result<bool> {
        let mut ready = 0;
        checked(unsafe { mlxl3_array_is_available(self.handle.as_ptr(), &mut ready) })?;
        Ok(ready != 0)
    }
    pub fn to_f32(&self) -> Result<Vec<f32>> {
        let bytes = if self.dtype == Dtype::Float32 {
            self.to_bytes()?
        } else {
            self.astype(Dtype::Float32)?.to_bytes()?
        };
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|x| f32::from_ne_bytes(*x))
            .collect())
    }
    pub fn to_u32(&self) -> Result<Vec<u32>> {
        ensure!(self.dtype == Dtype::UInt32, "tensor is not UInt32");
        Ok(self
            .to_bytes()?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|x| u32::from_ne_bytes(*x))
            .collect())
    }
    pub fn to_f16_bits(&self) -> Result<Vec<u16>> {
        let bytes = if self.dtype == Dtype::Float16 {
            self.to_bytes()?
        } else {
            self.astype(Dtype::Float16)?.to_bytes()?
        };
        Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|x| u16::from_ne_bytes(*x))
            .collect())
    }
    // ---- Inkling 2 Mini
    pub fn sqrt(&self) -> Result<Self> {
        self.unary(40, &[], 0., 0)
    }
    pub fn log(&self) -> Result<Self> {
        self.unary(41, &[], 0., 0)
    }
    pub fn scalar_add(&self, scalar: f32) -> Result<Self> {
        self.unary(42, &[], scalar, 0)
    }
    /// `min(x, scalar)`
    pub fn clamp_max(&self, scalar: f32) -> Result<Self> {
        self.unary(43, &[], scalar, 0)
    }
    /// `max(x, scalar)`
    pub fn clamp_min(&self, scalar: f32) -> Result<Self> {
        self.unary(44, &[], scalar, 0)
    }
    pub fn sub(&self, other: &Self) -> Result<Self> {
        self.binary(other, 40, 0, 0.)
    }
    pub fn maximum(&self, other: &Self) -> Result<Self> {
        self.binary(other, 41, 0, 0.)
    }
    pub fn minimum(&self, other: &Self) -> Result<Self> {
        self.binary(other, 42, 0, 0.)
    }
    fn fused(operation: i32, inputs: &[&Self], scalar: f32) -> Result<Self> {
        let pointers: Vec<_> = inputs.iter().map(|a| a.handle.as_ptr()).collect();
        Self::output(|out| unsafe {
            mlxl3_array_fused(operation, pointers.as_ptr(), pointers.len(), scalar, out)
        })
    }
    /// SPEED-2026-12-07-QWEN4-VISION-EXACT: `lfm3::rotate_with` (half-split rotation in F32,
    /// back to the input dtype) as one compiled graph.
    pub(crate) fn compiled_rotation(&self, cos: &Self, sin: &Self) -> Result<Self> {
        Self::fused(4, &[self, cos, sin], 0.)
    }
    /// `x * min(t / (|x * scale| + 1e-6), 1)` over the last axis, in FP32 (one compiled kernel graph).
    pub fn l2_clip_scaled(&self, scale: &Self, threshold: f32) -> Result<Self> {
        ensure!(
            threshold.is_finite() && threshold > 0.,
            "invalid L2 clip threshold"
        );
        Self::fused(0, &[self, scale], threshold)
    }
    /// `x * min(t / (|x| + 1e-6), 1)` over the last axis, in FP32.
    pub fn l2_clip(&self, threshold: f32) -> Result<Self> {
        ensure!(
            threshold.is_finite() && threshold > 0.,
            "invalid L2 clip threshold"
        );
        Self::fused(1, &[self], threshold)
    }
    /// `(self + other) * scale`.
    pub fn add_scaled(&self, other: &Self, scale: f32) -> Result<Self> {
        ensure!(scale.is_finite(), "array scalar must be finite");
        Self::fused(2, &[self, other], scale)
    }
    /// `(h - tanh(s @ forget) * h) + tanh(s @ gain) * m` (Inkling loop message gate).
    pub fn message_gate(
        states: &Self,
        forget: &Self,
        gain: &Self,
        hidden: &Self,
        message: &Self,
    ) -> Result<Self> {
        Self::fused(3, &[states, forget, gain, hidden, message], 0.)
    }
    /// MLX affine quantization of a `[out, in]` weight: `(packed, scales, biases)`.
    pub fn quantize_affine(&self, group: i32, bits: i32) -> Result<(Self, Self, Self)> {
        ensure!(
            matches!(bits, 2 | 3 | 4 | 5 | 6 | 8) && matches!(group, 32 | 64 | 128),
            "unsupported affine quantization"
        );
        let (mut w, mut s, mut b) = (
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        );
        checked(unsafe {
            mlxl3_array_quantize(self.handle.as_ptr(), group, bits, &mut w, &mut s, &mut b)
        })?;
        Ok((Self::owned(w)?, Self::owned(s)?, Self::owned(b)?))
    }
    /// Inverse of `quantize_affine`: the `[out, in]` weight in the dtype of `scales`.
    pub fn dequantize_affine(
        w: &Self,
        scales: &Self,
        biases: &Self,
        group: i32,
        bits: i32,
    ) -> Result<Self> {
        ensure!(
            matches!(bits, 2 | 3 | 4 | 5 | 6 | 8) && matches!(group, 32 | 64 | 128),
            "unsupported affine dequantization"
        );
        Self::output(|out| unsafe {
            mlxl3_array_dequantize(
                w.handle.as_ptr(),
                scales.handle.as_ptr(),
                biases.handle.as_ptr(),
                group,
                bits,
                out,
            )
        })
    }
    /// `x @ dequantize(w).T` for a weight produced by `quantize_affine`.
    pub fn quantized_matmul(
        &self,
        w: &Self,
        scales: &Self,
        biases: &Self,
        group: i32,
        bits: i32,
    ) -> Result<Self> {
        Self::output(|out| unsafe {
            mlxl3_array_qmm(
                self.handle.as_ptr(),
                w.handle.as_ptr(),
                scales.handle.as_ptr(),
                biases.handle.as_ptr(),
                group,
                bits,
                out,
            )
        })
    }
    /// Diagnostic histogram of the unevaluated MLX primitives behind `arrays` ("Name count" lines, then
    /// "total N"). Evaluates nothing.
    pub fn graph_stats(arrays: &[&Self]) -> Result<String> {
        let pointers: Vec<_> = arrays.iter().map(|a| a.handle.as_ptr()).collect();
        let mut buffer = vec![0u8; 1 << 16];
        checked(unsafe {
            mlxl3_graph_stats(
                pointers.as_ptr(),
                pointers.len(),
                buffer.as_mut_ptr().cast(),
                buffer.len(),
            )
        })?;
        let end = buffer.iter().position(|&b| b == 0).unwrap_or(buffer.len());
        Ok(String::from_utf8_lossy(&buffer[..end]).into_owned())
    }
    /// Evaluates every array in one MLX call (one synchronization).
    pub fn eval_many(arrays: &[&Self]) -> Result<()> {
        let pointers: Vec<_> = arrays.iter().map(|a| a.handle.as_ptr()).collect();
        checked(unsafe { mlxl3_array_eval_many(pointers.as_ptr(), pointers.len()) })
    }

    fn unary(&self, op: i32, args: &[i32], scalar: f32, flag: i32) -> Result<Self> {
        Self::output(|out| unsafe {
            mlxl3_array_unary(
                self.handle.as_ptr(),
                op,
                args.as_ptr(),
                args.len(),
                scalar,
                flag,
                out,
            )
        })
    }
    fn binary(&self, other: &Self, op: i32, arg: i32, scalar: f32) -> Result<Self> {
        Self::output(|out| unsafe {
            mlxl3_array_binary(
                self.handle.as_ptr(),
                other.handle.as_ptr(),
                op,
                arg,
                scalar,
                out,
            )
        })
    }
    pub fn reshape(&self, shape: &[i32]) -> Result<Self> {
        self.unary(0, shape, 0., 0)
    }
    pub fn transpose(&self, axes: &[i32]) -> Result<Self> {
        self.unary(1, axes, 0., 0)
    }
    pub fn slice(&self, axis: i32, start: i32, end: i32) -> Result<Self> {
        self.unary(2, &[axis, start, end], 0., 0)
    }
    pub fn astype(&self, dtype: Dtype) -> Result<Self> {
        self.unary(3, &[], 0., dtype as i32)
    }
    pub fn astype_f16(&self) -> Result<Self> {
        self.astype(Dtype::Float16)
    }
    pub fn hadamard_transform(&self, scale: Option<f32>) -> Result<Self> {
        self.unary(4, &[], scale.unwrap_or(0.), i32::from(scale.is_some()))
    }
    pub fn gelu(&self) -> Result<Self> {
        self.unary(27, &[], 0., 0)
    }
    pub fn layer_norm_without_weight(&self, eps: f32) -> Result<Self> {
        ensure!(eps.is_finite() && eps > 0., "invalid layer norm epsilon");
        self.unary(28, &[], eps, 0)
    }
    /// NHWC convolution with a 3x3 kernel, stride 2 and padding 1; `weight` is
    /// `[out, 3, 3, in / groups]`. Output side `ceil(side / 2)`.
    pub fn conv2d_stride2(&self, weight: &Self, groups: i32) -> Result<Self> {
        ensure!(
            self.shape().len() == 4
                && weight.shape().len() == 4
                && groups > 0
                && self.shape()[3] % groups == 0
                && weight.shape()[0] % groups == 0
                && weight.shape()[1] == 3
                && weight.shape()[2] == 3
                && weight.shape()[3] * groups == self.shape()[3],
            "invalid stride-2 convolution shape"
        );
        self.binary(weight, 15, groups, 0.)
    }
    /// NHWC convolution, stride 1, "same" padding (kernel / 2), one group; `weight` is `[out, kh, kw, in]` with odd
    /// kernel sides.
    pub fn conv2d_same(&self, weight: &Self) -> Result<Self> {
        ensure!(
            self.shape().len() == 4
                && weight.shape().len() == 4
                && weight.shape()[3] == self.shape()[3]
                && weight.shape()[1] % 2 == 1
                && weight.shape()[2] % 2 == 1,
            "invalid same-padding convolution shape"
        );
        self.binary(weight, 14, 1, 0.)
    }
    pub fn conv2d_depthwise(&self, weight: &Self) -> Result<Self> {
        ensure!(
            self.shape().len() == 4
                && weight.shape().len() == 4
                && self.shape()[3] > 0
                && weight.shape()[0] == self.shape()[3]
                && weight.shape()[3] == 1
                && weight.shape()[1] > 0
                && weight.shape()[1] % 2 == 1
                && weight.shape()[2] > 0
                && weight.shape()[2] % 2 == 1,
            "invalid depthwise convolution shape"
        );
        self.binary(weight, 14, self.shape()[3], 0.)
    }
    pub fn sigmoid(&self) -> Result<Self> {
        self.unary(5, &[], 0., 0)
    }
    pub fn sum(&self, axis: i32, keepdims: bool) -> Result<Self> {
        self.unary(6, &[axis], 0., i32::from(keepdims))
    }
    pub fn view(&self, dtype: Dtype) -> Result<Self> {
        self.unary(7, &[], 0., dtype as i32)
    }
    pub fn rope(&self, dims: i32, base: f32, offset: i32) -> Result<Self> {
        self.unary(8, &[dims, offset], base, 0)
    }
    pub fn rope_with_freqs(&self, dims: i32, offset: i32, freqs: &Self) -> Result<Self> {
        ensure!(
            dims > 0 && dims % 2 == 0 && freqs.shape() == [dims / 2],
            "invalid RoPE frequency dimensions"
        );
        Self::output(|out| unsafe {
            mlxl3_array_rope_freqs(
                self.handle.as_ptr(),
                freqs.handle.as_ptr(),
                dims,
                offset,
                out,
            )
        })
    }
    pub(crate) fn quantize4(&self) -> Result<(Self, Self, Self)> {
        ensure!(
            matches!(self.dtype(), Dtype::BFloat16 | Dtype::Float16)
                && self.shape().len() == 2
                && self.shape().iter().all(|&n| n > 0)
                && self.shape()[1] % 64 == 0,
            "invalid Q4 source"
        );
        let (mut w, mut s, mut b) = (
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        );
        checked(unsafe { mlxl3_array_quantize4(self.handle.as_ptr(), &mut w, &mut s, &mut b) })?;
        let (w, s, b) = (Self::owned(w), Self::owned(s), Self::owned(b));
        Ok((w?, s?, b?))
    }
    pub(crate) fn slice_update(&self, update: &Self, start: &[i32]) -> Result<Self> {
        let shape = self.shape();
        ensure!(
            start.len() == shape.len()
                && update.shape().len() == shape.len()
                && self.dtype() == update.dtype(),
            "invalid slice update rank/type"
        );
        let stop = start
            .iter()
            .zip(update.shape())
            .zip(shape)
            .map(|((&a, &n), &limit)| {
                a.checked_add(n)
                    .filter(|&end| a >= 0 && end <= limit)
                    .context("slice update outside destination")
            })
            .collect::<Result<Vec<_>>>()?;
        Self::output(|out| unsafe {
            mlxl3_array_slice_update(
                self.handle.as_ptr(),
                update.handle.as_ptr(),
                start.as_ptr(),
                stop.as_ptr(),
                start.len(),
                out,
            )
        })
    }
    pub fn log_probs(&self) -> Result<Self> {
        self.unary(9, &[], 0., 0)
    }
    /// The chat bridge's greedy contract: normalize before argmax so BF16/FP16
    /// rounding and tie-breaking match ordinary generation and DFlash verify.
    pub fn chat_greedy_ids(&self) -> Result<Vec<u32>> {
        self.log_probs()?.argmax()?.to_u32()
    }
    pub fn softmax_precise(&self) -> Result<Self> {
        self.unary(10, &[], 0., 0)
    }
    pub fn softmax(&self) -> Result<Self> {
        self.unary(17, &[], 0., 0)
    }
    pub fn negative(&self) -> Result<Self> {
        self.unary(11, &[], 0., 0)
    }
    pub fn exp(&self) -> Result<Self> {
        self.unary(12, &[], 0., 0)
    }
    pub fn rsqrt(&self) -> Result<Self> {
        self.unary(22, &[], 0., 0)
    }
    pub fn rms_norm_without_weight(&self, eps: f32) -> Result<Self> {
        self.unary(13, &[], eps, 0)
    }
    pub fn silu(&self) -> Result<Self> {
        self.unary(14, &[], 0., 0)
    }
    pub fn tanh(&self) -> Result<Self> {
        self.unary(15, &[], 0., 0)
    }
    pub fn scalar_mul(&self, scalar: f32) -> Result<Self> {
        ensure!(scalar.is_finite(), "array scalar must be finite");
        self.unary(16, &[], scalar, 0)
    }
    pub fn softcap(&self, scalar: f32) -> Result<Self> {
        ensure!(scalar.is_finite() && scalar > 0.0, "invalid softcap");
        self.unary(18, &[], scalar, 0)
    }
    pub fn argmax(&self) -> Result<Self> {
        self.unary(19, &[], 0., 0)
    }
    pub fn broadcast_to(&self, shape: &[i32]) -> Result<Self> {
        ensure!(shape.iter().all(|&x| x >= 0), "invalid broadcast shape");
        self.unary(20, shape, 0., 0)
    }
    pub fn argsort(&self) -> Result<Self> {
        self.unary(21, &[], 0., 0)
    }
    pub fn add(&self, other: &Self) -> Result<Self> {
        self.binary(other, 0, 0, 0.)
    }
    pub fn mul(&self, other: &Self) -> Result<Self> {
        self.binary(other, 1, 0, 0.)
    }
    pub fn matmul(&self, other: &Self) -> Result<Self> {
        self.binary(other, 2, 0, 0.)
    }

    pub(crate) fn affine4(
        &self,
        weight: &Self,
        scales: &Self,
        biases: &Self,
        indices: Option<&Self>,
    ) -> Result<Self> {
        Self::output(|out| unsafe {
            mlxl3_array_affine4(
                self.handle.as_ptr(),
                weight.handle.as_ptr(),
                scales.handle.as_ptr(),
                biases.handle.as_ptr(),
                indices.map_or(std::ptr::null_mut(), |a| a.handle.as_ptr()),
                out,
            )
        })
    }
    pub fn take(&self, indices: &Self, axis: i32) -> Result<Self> {
        self.binary(indices, 3, axis, 0.)
    }
    pub fn rms_norm(&self, weight: &Self, eps: f32) -> Result<Self> {
        self.binary(weight, 4, 0, eps)
    }
    pub(crate) fn qwen4_rms_norm(&self, raw_weight: &Self, eps: f32) -> Result<Self> {
        self.binary(raw_weight, 11, 0, eps)
    }
    pub(crate) fn qwen4_hc_activate(&self) -> Result<Self> {
        self.unary(23, &[], 0., 0)
    }
    pub(crate) fn qwen4_hc_gate(&self) -> Result<Self> {
        self.unary(24, &[], 0., 0)
    }
    pub(crate) fn qwen4_hc_mix(&self, normalized: &Self) -> Result<Self> {
        self.binary(normalized, 12, 0, 0.)
    }
    pub(crate) fn qwen4_ple_gate(&self) -> Result<Self> {
        self.unary(25, &[], 0., 0)
    }
    pub(crate) fn compiled_silu(&self) -> Result<Self> {
        self.unary(26, &[], 0., 0)
    }
    /// SPEED-2026-12-07-QWEN4-VISION-EXACT: `0.5 * x * (1 + tanh(x * (x * x * 0.044715 + 1) *
    /// root))` in one compiled kernel, the operations in that order (`root`: sqrt(2 / pi)).
    pub(crate) fn compiled_gelu_tanh(&self, root: f32) -> Result<Self> {
        ensure!(root.is_finite(), "array scalar must be finite");
        self.unary(29, &[], root, 0)
    }
    pub fn conv1d(&self, weight: &Self, groups: i32) -> Result<Self> {
        self.binary(weight, 5, groups, 0.)
    }
    pub(crate) fn add_rms_norm(
        &self,
        residual: &Self,
        weight: &Self,
        eps: f32,
    ) -> Result<(Self, Self)> {
        let fallback = || {
            let h = self.add(residual)?;
            let normalized = h.rms_norm(weight, eps)?;
            Ok((h, normalized))
        };
        let Some((&width, leading)) = self.shape().split_last() else {
            return fallback();
        };
        let rows = leading.iter().try_fold(1i32, |n, &dim| n.checked_mul(dim));
        let Some((threads, grid)) =
            rows.and_then(|rows| contracts::mtp_add_norm_launch(rows, width))
        else {
            return fallback();
        };
        if self.shape() != residual.shape()
            || weight.shape() != [width]
            || self.dtype() != Dtype::Float16
            || residual.dtype() != Dtype::Float16
            || weight.dtype() != Dtype::Float16
            || !eps.is_finite()
            || eps <= 0.
        {
            return fallback();
        }
        let epsilon = Array::from_f32(&[eps], &[1])?;
        let mut result = metal_kernel(
            &format!("mlxl3_mtp_add_norm_{width}"),
            &["x", "residual", "weight", "eps"],
            &["h", "normed"],
            &format!("using namespace metal;\n#define AXIS {width}u\n#define THREADS {threads}u\n"),
            include_str!("../shaders/mtp_add_rms.metal"),
            &[self, residual, weight, &epsilon],
            &[self.shape().to_vec(), self.shape().to_vec()],
            &[Dtype::Float16, Dtype::Float16],
            [grid, 1, 1],
            [threads, 1, 1],
        )?;
        let normed = result.pop().context("missing fused RMSNorm output")?;
        Ok((
            result.pop().context("missing fused residual output")?,
            normed,
        ))
    }

    pub(crate) fn flash_prepare128(&self, scales: &Self) -> Result<Self> {
        Self::output(|out| unsafe {
            mlxl3_flash_prepare128(self.handle.as_ptr(), scales.handle.as_ptr(), out)
        })
    }
    pub fn swiglu(&self, up: &Self) -> Result<Self> {
        self.binary(up, 6, 0, 0.)
    }
    pub fn logaddexp(&self, other: &Self) -> Result<Self> {
        self.binary(other, 7, 0, 0.)
    }
    pub fn precise_swiglu(&self, value: &Self) -> Result<Self> {
        self.binary(value, 8, 0, 0.)
    }
    pub fn div(&self, other: &Self) -> Result<Self> {
        self.binary(other, 9, 0, 0.)
    }
    pub(crate) fn pow(&self, exponent: &Self) -> Result<Self> {
        self.binary(exponent, 13, 0, 0.)
    }
    pub fn geglu(&self, up: &Self) -> Result<Self> {
        self.binary(up, 10, 0, 0.)
    }
    pub fn concatenate(inputs: &[&Self], axis: i32) -> Result<Self> {
        ensure!(!inputs.is_empty(), "concatenate requires an input");
        let pointers: Vec<_> = inputs.iter().map(|x| x.handle.as_ptr()).collect();
        Self::output(|out| unsafe {
            mlxl3_array_concatenate(pointers.as_ptr(), pointers.len(), axis, out)
        })
    }
    pub fn sdpa(q: &Self, k: &Self, v: &Self, scale: f32, causal: bool) -> Result<Self> {
        Self::output(|out| unsafe {
            mlxl3_array_sdpa(
                q.handle.as_ptr(),
                k.handle.as_ptr(),
                v.handle.as_ptr(),
                scale,
                i32::from(causal),
                out,
            )
        })
    }
    pub fn sdpa_mask(q: &Self, k: &Self, v: &Self, scale: f32, mask: &Self) -> Result<Self> {
        Self::output(|out| unsafe {
            mlxl3_array_sdpa_mask(
                q.handle.as_ptr(),
                k.handle.as_ptr(),
                v.handle.as_ptr(),
                mask.handle.as_ptr(),
                scale,
                out,
            )
        })
    }
}

#[cfg(kani)]
mod splash_verification {
    use super::*;
    #[kani::proof]
    #[kani::unwind(10)]
    fn actual_flash_q4_and_slice_update_validate_mlx_shapes() {
        let rows: i32 = kani::any();
        kani::assume((1..=8).contains(&rows));
        let input = Array::zeros_dtype(&[rows, 64], Dtype::BFloat16).unwrap();
        let (w, s, b) = input.quantize4().unwrap();
        assert_eq!(w.shape(), &[rows, 8]);
        assert_eq!(s.shape(), &[rows, 1]);
        assert_eq!(b.shape(), &[rows, 1]);
        assert!(input.slice_update(&input, &[-1, 0]).is_err());
        assert!(input.slice_update(&input, &[0, 0]).is_ok());
        kani::cover!(rows == 8);
    }
}
#[cfg(test)]
mod compact_quantization_tests {
    use super::*;

    #[test]
    #[ignore = "requires physical Apple GPU"]
    fn q4_supports_f16_and_preserves_bf16_with_invalid_input_recovery() -> Result<()> {
        let values = (0..128)
            .map(|i| (i % 64) as f32 / 16. - 2.)
            .collect::<Vec<_>>();
        let input = Array::from_f32(&values, &[2, 64])?;
        assert!(input.quantize4().is_err());
        let mut expected = None;
        for dtype in [Dtype::Float16, Dtype::BFloat16] {
            let (w, s, b) = input.astype(dtype)?.quantize4()?;
            assert_eq!(w.shape(), &[2, 8]);
            assert_eq!(s.shape(), &[2, 1]);
            assert_eq!(b.shape(), &[2, 1]);
            let actual = (
                w.to_u32()?,
                s.astype(Dtype::Float32)?.to_f32()?,
                b.astype(Dtype::Float32)?.to_f32()?,
            );
            assert!(actual.1.iter().chain(&actual.2).all(|x| x.is_finite()));
            if let Some(expected) = &expected {
                assert_eq!(&actual, expected);
            }
            expected = Some(actual);
        }
        assert!(
            Array::zeros_dtype(&[1, 63], Dtype::Float16)?
                .quantize4()
                .is_err()
        );
        assert!(
            Array::from_f16_bits(&[0x7c00; 64], &[1, 64])?
                .quantize4()
                .is_err()
        );
        assert!(input.astype(Dtype::Float16)?.quantize4().is_ok());
        Ok(())
    }
}
pub fn concatenate(inputs: &[&Array], axis: i32) -> Result<Array> {
    Array::concatenate(inputs, axis)
}

#[allow(clippy::too_many_arguments)]
pub fn metal_kernel(
    name: &str,
    input_names: &[&str],
    output_names: &[&str],
    header: &str,
    source: &str,
    inputs: &[&Array],
    output_shapes: &[Vec<i32>],
    output_dtypes: &[Dtype],
    grid: [i32; 3],
    threadgroup: [i32; 3],
) -> Result<Vec<Array>> {
    metal_kernel_initialized(
        name,
        input_names,
        output_names,
        header,
        source,
        inputs,
        output_shapes,
        output_dtypes,
        grid,
        threadgroup,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn metal_kernel_initialized(
    name: &str,
    input_names: &[&str],
    output_names: &[&str],
    header: &str,
    source: &str,
    inputs: &[&Array],
    output_shapes: &[Vec<i32>],
    output_dtypes: &[Dtype],
    grid: [i32; 3],
    threadgroup: [i32; 3],
    initial_value: Option<f32>,
) -> Result<Vec<Array>> {
    ensure!(
        initial_value.is_none_or(f32::is_finite),
        "invalid Metal output initializer"
    );
    ensure!(
        input_names.len() == inputs.len(),
        "kernel input name count mismatch"
    );
    ensure!(
        !output_names.is_empty()
            && output_names.len() == output_shapes.len()
            && output_names.len() == output_dtypes.len(),
        "kernel output metadata count mismatch"
    );
    ensure!(
        grid.into_iter().chain(threadgroup).all(|x| x > 0),
        "kernel launch dimensions must be positive"
    );
    for (s, dt) in output_shapes.iter().zip(output_dtypes) {
        bytes_for(s, *dt)?;
    }
    let name = CString::new(name)?;
    let header = CString::new(header)?;
    let source = CString::new(source)?;
    let input_strings = input_names
        .iter()
        .map(|x| CString::new(*x))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let output_strings = output_names
        .iter()
        .map(|x| CString::new(*x))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let in_names: Vec<_> = input_strings.iter().map(|x| x.as_ptr()).collect();
    let out_names: Vec<_> = output_strings.iter().map(|x| x.as_ptr()).collect();
    let in_ptrs: Vec<_> = inputs.iter().map(|x| x.handle.as_ptr()).collect();
    let dims: Vec<i32> = output_shapes.iter().flatten().copied().collect();
    let ranks: Vec<usize> = output_shapes.iter().map(Vec::len).collect();
    let dtypes: Vec<i32> = output_dtypes.iter().map(|x| *x as i32).collect();
    let mut pointers = vec![std::ptr::null_mut(); output_shapes.len()];
    initialize()?;
    checked(unsafe {
        mlxl3_metal_kernel(
            name.as_ptr(),
            in_names.as_ptr(),
            out_names.as_ptr(),
            header.as_ptr(),
            source.as_ptr(),
            in_ptrs.as_ptr(),
            in_ptrs.len(),
            dims.as_ptr(),
            ranks.as_ptr(),
            dtypes.as_ptr(),
            pointers.len(),
            grid.as_ptr(),
            threadgroup.as_ptr(),
            pointers.as_mut_ptr(),
            i32::from(initial_value.is_some()),
            initial_value.unwrap_or(0.0),
        )
    })?;
    // Take ownership of every returned handle even if one metadata read fails.
    let converted: Vec<_> = pointers.into_iter().map(Array::owned).collect();
    converted.into_iter().collect()
}

/// A custom Metal kernel built once (`metal_kernel` formats, copies and looks its source up on every call).
/// Same kernel, same outputs; only the per-call CPU work goes away.
pub struct PreparedKernel {
    /// None with `MLXL3_KERNEL_CACHE=0`: every run then goes through `metal_kernel` with `legacy`.
    handle: Option<NonNull<c_void>>,
    legacy: Option<LegacyKernel>,
    inputs: usize,
    outputs: usize,
}

struct LegacyKernel {
    name: String,
    input_names: Vec<String>,
    output_names: Vec<String>,
    header: String,
    source: String,
}

fn kernel_cache_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("MLXL3_KERNEL_CACHE").map_or(true, |v| v != "0"))
}

impl PreparedKernel {
    pub fn new(
        name: &str,
        input_names: &[&str],
        output_names: &[&str],
        header: &str,
        source: &str,
    ) -> Result<Self> {
        ensure!(
            !input_names.is_empty() && !output_names.is_empty(),
            "kernel needs inputs and outputs"
        );
        if !kernel_cache_enabled() {
            return Ok(Self {
                handle: None,
                legacy: Some(LegacyKernel {
                    name: name.to_string(),
                    input_names: input_names.iter().map(|s| s.to_string()).collect(),
                    output_names: output_names.iter().map(|s| s.to_string()).collect(),
                    header: header.to_string(),
                    source: source.to_string(),
                }),
                inputs: input_names.len(),
                outputs: output_names.len(),
            });
        }
        let name = CString::new(name)?;
        let header = CString::new(header)?;
        let source = CString::new(source)?;
        let strings = |names: &[&str]| {
            names
                .iter()
                .map(|x| CString::new(*x))
                .collect::<std::result::Result<Vec<_>, _>>()
        };
        let (input_strings, output_strings) = (strings(input_names)?, strings(output_names)?);
        let in_names: Vec<_> = input_strings.iter().map(|x| x.as_ptr()).collect();
        let out_names: Vec<_> = output_strings.iter().map(|x| x.as_ptr()).collect();
        let mut handle = std::ptr::null_mut();
        initialize()?;
        checked(unsafe {
            mlxl3_metal_kernel_prepare(
                name.as_ptr(),
                in_names.as_ptr(),
                in_names.len(),
                out_names.as_ptr(),
                out_names.len(),
                header.as_ptr(),
                source.as_ptr(),
                &mut handle,
            )
        })?;
        Ok(Self {
            handle: Some(NonNull::new(handle).context("null prepared kernel")?),
            legacy: None,
            inputs: input_names.len(),
            outputs: output_names.len(),
        })
    }

    /// Same contract as `metal_kernel` for the launch arguments.
    pub fn run(
        &self,
        inputs: &[&Array],
        output_shapes: &[&[i32]],
        output_dtypes: &[Dtype],
        grid: [i32; 3],
        threadgroup: [i32; 3],
    ) -> Result<Vec<Array>> {
        ensure!(
            inputs.len() == self.inputs
                && output_shapes.len() == self.outputs
                && output_dtypes.len() == self.outputs,
            "prepared kernel argument count mismatch"
        );
        ensure!(
            grid.into_iter().chain(threadgroup).all(|x| x > 0),
            "kernel launch dimensions must be positive"
        );
        for (s, dt) in output_shapes.iter().zip(output_dtypes) {
            bytes_for(s, *dt)?;
        }
        let handle = match (&self.handle, &self.legacy) {
            (Some(handle), _) => handle,
            (None, Some(legacy)) => {
                let input_names: Vec<&str> =
                    legacy.input_names.iter().map(String::as_str).collect();
                let output_names: Vec<&str> =
                    legacy.output_names.iter().map(String::as_str).collect();
                return metal_kernel(
                    &legacy.name,
                    &input_names,
                    &output_names,
                    &legacy.header,
                    &legacy.source,
                    inputs,
                    &output_shapes.iter().map(|s| s.to_vec()).collect::<Vec<_>>(),
                    output_dtypes,
                    grid,
                    threadgroup,
                );
            }
            (None, None) => bail!("prepared kernel without a handle"),
        };
        let in_ptrs: Vec<_> = inputs.iter().map(|x| x.handle.as_ptr()).collect();
        let dims: Vec<i32> = output_shapes
            .iter()
            .flat_map(|s| s.iter().copied())
            .collect();
        let ranks: Vec<usize> = output_shapes.iter().map(|s| s.len()).collect();
        let dtypes: Vec<i32> = output_dtypes.iter().map(|x| *x as i32).collect();
        let mut pointers = vec![std::ptr::null_mut(); self.outputs];
        checked(unsafe {
            mlxl3_metal_kernel_run(
                handle.as_ptr(),
                in_ptrs.as_ptr(),
                in_ptrs.len(),
                dims.as_ptr(),
                ranks.as_ptr(),
                dtypes.as_ptr(),
                pointers.len(),
                grid.as_ptr(),
                threadgroup.as_ptr(),
                pointers.as_mut_ptr(),
            )
        })?;
        // Take ownership of every returned handle even if one metadata read fails.
        let converted: Vec<_> = pointers.into_iter().map(Array::owned).collect();
        converted.into_iter().collect()
    }
}

impl Drop for PreparedKernel {
    fn drop(&mut self) {
        if let Some(handle) = self.handle {
            unsafe { mlxl3_metal_kernel_free(handle.as_ptr()) }
        }
    }
}

/// Parameters that select one generated kernel at a call site (unused entries stay 0).
pub type KernelKey = [i64; 16];

/// The prepared kernel of `(site, key)` on this thread, built by `build` the first time. `key` must hold every
/// value the generated name, header and source depend on. `MLXL3_KERNEL_CACHE=0` rebuilds on every call (the
/// previous behaviour, for A/B checks).
pub fn prepared_kernel(
    site: &'static str,
    key: KernelKey,
    build: impl FnOnce() -> Result<PreparedKernel>,
) -> Result<Rc<PreparedKernel>> {
    thread_local! {
        static KERNELS: std::cell::RefCell<std::collections::HashMap<(&'static str, KernelKey), Rc<PreparedKernel>>> =
            std::cell::RefCell::new(std::collections::HashMap::new());
    }
    if !kernel_cache_enabled() {
        // the previous behaviour: format the source and go through `metal_kernel` on every call
        return Ok(Rc::new(build()?));
    }
    if let Some(found) = KERNELS.with(|k| k.borrow().get(&(site, key)).cloned()) {
        return Ok(found);
    }
    let built = Rc::new(build()?);
    KERNELS.with(|k| {
        let mut kernels = k.borrow_mut();
        // bounded: shapes that vary with the batch size would otherwise grow the map without limit
        if kernels.len() >= 512 {
            kernels.clear();
        }
        kernels.insert((site, key), built.clone());
    });
    Ok(built)
}

/// `values` padded to a `KernelKey`.
pub fn kernel_key(values: &[i64]) -> Result<KernelKey> {
    ensure!(values.len() <= 16, "kernel key has more than 16 values");
    let mut key = [0i64; 16];
    key[..values.len()].copy_from_slice(values);
    Ok(key)
}

#[cfg(test)]
mod tests {
    #[test]
    fn metal_initializer_rejects_invalid_values_before_gpu_dispatch() {
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(
                metal_kernel_initialized(
                    "unused",
                    &[],
                    &["out"],
                    "",
                    "",
                    &[],
                    &[vec![16]],
                    &[Dtype::UInt32],
                    [1, 1, 1],
                    [1, 1, 1],
                    Some(value),
                )
                .is_err()
            );
        }
        for (enabled, value) in [(2, 0.0), (-1, 0.0), (1, f32::INFINITY)] {
            let status = unsafe {
                mlxl3_metal_kernel(
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    enabled,
                    value,
                )
            };
            assert!(
                checked(status)
                    .unwrap_err()
                    .to_string()
                    .contains("initializer")
            );
        }
    }

    #[test]
    #[ignore = "physical Apple GPU; initialize private mutable outputs and evaluate pending graphs"]
    fn metal_initialized_outputs_are_private_and_reset_on_every_call() -> Result<()> {
        let mut pending = Vec::new();
        for seed in 0..32u32 {
            let initial = if seed % 2 == 0 { 0u32 } else { 7 };
            let input = Array::from_u32(&[seed; 8], &[8])?;
            let output = metal_kernel_initialized(
                "mlxl3_test_initialized_state",
                &["input"],
                &["state"],
                "",
                "state[0] = input[0]; state[1] += 1u;",
                &[&input],
                &[vec![64]],
                &[Dtype::UInt32],
                [1, 1, 1],
                [1, 1, 1],
                Some(initial as f32),
            )?
            .remove(0);
            pending.push((seed, initial, output));
        }
        for (seed, initial, output) in pending.into_iter().rev() {
            let mut expected = vec![initial; 64];
            expected[0] = seed;
            expected[1] += 1;
            assert_eq!(output.to_u32()?, expected);
            assert_eq!(output.to_u32()?, expected, "evaluated output ran twice");
        }
        println!("INITIALIZED_OUTPUTS calls=32 values=2048 pending_reverse=true status=exact");
        Ok(())
    }

    #[test]
    #[ignore = "Apple MLX owned storage; isolated process with an invalid reader option"]
    fn disk_schedule_invalid_option_is_rejected_by_ffi_without_writes() -> Result<()> {
        use std::io::Write;
        ensure!(std::env::var("MLXL3_SSD_DYNAMIC_READERS")? == "invalid");
        let mut file = tempfile::tempfile()?;
        file.write_all(&[1, 2, 3, 4, 5, 6, 7, 8])?;
        let mut banks = (0..5)
            .map(|_| Array::from_bytes(&[0xa5; 8], &[8], Dtype::UInt8))
            .collect::<Result<Vec<_>>>()?;
        let ranges = (0..5).map(|i| vec![(i, 0, 8)]).collect::<Vec<_>>();
        let views = ranges.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let error = Array::read_records(&[(&file, 0); 5], &mut banks, &views, 4)
            .expect_err("invalid option accepted by real FFI");
        ensure!(
            error
                .to_string()
                .contains("MLXL3_SSD_DYNAMIC_READERS must be 0 or 1")
        );
        let error = unsafe { Array::begin_read_records(&[(&file, 0); 5], &mut banks, &views, 4) }
            .err()
            .context("invalid option accepted by async FFI")?;
        ensure!(
            error
                .to_string()
                .contains("MLXL3_SSD_DYNAMIC_READERS must be 0 or 1")
        );
        for bank in banks {
            ensure!(bank.to_bytes()? == [0xa5; 8]);
        }
        println!("T18A_INVALID_OPTION rejected_by_ffi=true records=5 unchanged_bytes=40");
        Ok(())
    }

    #[test]
    #[ignore = "physical Apple MLX owned storage and real GCD I/O; run alone per option process"]
    fn disk_schedule_profile_matches_real_batch_assignment() -> Result<()> {
        use std::io::Write;
        let dynamic_requested = match std::env::var("MLXL3_SSD_DYNAMIC_READERS").as_deref() {
            Ok("1") | Err(std::env::VarError::NotPresent) => true,
            Ok("0") => false,
            _ => anyhow::bail!("test requires the production 0/1 option"),
        };
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                disk_profile_enable(false);
            }
        }
        let _reset = Reset;
        let source = (0..512 * 32)
            .map(|i| ((i * 31 + i / 251) % 256) as u8)
            .collect::<Vec<_>>();
        let mut file = tempfile::tempfile()?;
        file.write_all(&source)?;
        let (mut cases, mut dynamic_batches, mut records, mut bytes) = (0, 0, 0, 0);
        for workers in [1, 2, 4] {
            for count in [1usize, 4, 5, 9, 17, 512] {
                for asynchronous in [false, true] {
                    let mut banks = (0..count)
                        .map(|_| Array::from_bytes(&[0xa5; 64], &[64], Dtype::UInt8))
                        .collect::<Result<Vec<_>>>()?;
                    let sources = (0..count)
                        .map(|i| (&file, (i * 32) as u64))
                        .collect::<Vec<_>>();
                    let ranges = (0..count)
                        .map(|i| vec![(i, 4, 16), (i, 40, 16)])
                        .collect::<Vec<_>>();
                    let views = ranges.iter().map(Vec::as_slice).collect::<Vec<_>>();
                    disk_profile_enable(true);
                    ensure!(disk_profile_schedule() == "static" && disk_profile()?.is_empty());
                    if asynchronous {
                        let mut batch = unsafe {
                            Array::begin_read_records(&sources, &mut banks, &views, workers)?
                        };
                        let ready = batch.wait_ready(2)?;
                        ensure!(ready.iter().filter(|&&done| done).count() >= count.min(2));
                        batch.finish()?;
                    } else {
                        Array::read_records(&sources, &mut banks, &views, workers)?;
                    }
                    let dynamic = dynamic_requested && workers > 1 && count > workers;
                    ensure!(disk_profile_schedule() == if dynamic { "dynamic" } else { "static" });
                    let timings = disk_profile()?;
                    ensure!(timings.len() == count);
                    let mut worker_end = [0u64; 4];
                    let mut per_worker = [0usize; 4];
                    for (job, &[index, worker, begin, end, read_bytes, failed]) in
                        timings.iter().enumerate()
                    {
                        ensure!(
                            index == job as u64
                                && worker < count.min(workers) as u64
                                && end >= begin
                                && read_bytes == 32
                                && failed == 0
                        );
                        if !dynamic {
                            ensure!(worker as usize == job % count.min(workers));
                        }
                        ensure!(begin >= worker_end[worker as usize]);
                        worker_end[worker as usize] = end;
                        per_worker[worker as usize] += 1;
                    }
                    ensure!(per_worker.iter().sum::<usize>() == count);
                    for (i, bank) in banks.iter().enumerate() {
                        let mut expected = [0xa5; 64];
                        expected[4..20].copy_from_slice(&source[i * 32..i * 32 + 16]);
                        expected[40..56].copy_from_slice(&source[i * 32 + 16..i * 32 + 32]);
                        ensure!(
                            bank.shape() == [64]
                                && bank.dtype() == Dtype::UInt8
                                && bank.to_bytes()? == expected
                        );
                    }
                    cases += 1;
                    dynamic_batches += usize::from(dynamic);
                    records += count;
                    bytes += count * 32;
                }
            }
        }
        ensure!(
            cases == 36
                && records == 3288
                && bytes == 105216
                && dynamic_batches == if dynamic_requested { 18 } else { 0 }
        );
        println!(
            "T18A_STORAGE cases={cases} records={records} payload_bytes={bytes} dynamic_batches={dynamic_batches} static_batches={}",
            cases - dynamic_batches
        );
        Ok(())
    }

    #[test]
    fn metal_os_capability_query_and_rejections_need_no_gpu_work() -> Result<()> {
        assert!(checked(unsafe { mlxl3_metal_os_capabilities(std::ptr::null_mut()) }).is_err());
        let flags = metal_os_capabilities()?;
        // Compare the native availability predicates against an independent OS
        // version source; this test neither initializes MLX nor queries a GPU.
        let version = std::process::Command::new("/usr/bin/sw_vers")
            .arg("-productVersion")
            .output()?;
        ensure!(version.status.success(), "sw_vers failed");
        let version = String::from_utf8(version.stdout)?;
        let mut parts = version.trim().split('.');
        let major: u32 = parts.next().context("missing macOS major")?.parse()?;
        let minor: u32 = parts.next().unwrap_or("0").parse()?;
        assert_eq!(flags & 1 != 0, (major, minor) >= (26, 3));
        assert_eq!(flags & 2 != 0, (major, minor) >= (26, 4));
        assert_eq!(flags & !3, 0);
        with_metal_os_for_test(0, || {
            assert!(!supports_exl3_tensor_ops().unwrap());
            assert!(!supports_packed_dflash_q4().unwrap());
            assert!(
                require_native_q4()
                    .unwrap_err()
                    .to_string()
                    .contains("26.4")
            );
            with_metal_os_for_test(1, || {
                assert!(!supports_packed_dflash_q4().unwrap());
                assert!(require_native_q4().is_err());
            });
            assert!(!supports_exl3_tensor_ops().unwrap());
        });
        with_metal_os_for_test(3, || {
            assert!(supports_packed_dflash_q4().unwrap());
            assert!(require_native_q4().is_ok());
        });
        assert_eq!(metal_os_capabilities()?, flags);
        Ok(())
    }

    #[test]
    fn memory_stats_decode_keeps_zero_valid_and_preserves_all_fields() {
        for fill in [0, u64::MAX] {
            for mask in 0..16u64 {
                let mut values = [fill; MEMORY_STATS_VALUES];
                values[11] = mask;
                let stats = MemoryStats::from_raw(values, u32::MAX);
                assert_eq!(stats.process_id, u32::MAX);
                assert_eq!(
                    (
                        stats.mlx_active_bytes,
                        stats.mlx_cache_bytes,
                        stats.mlx_peak_bytes
                    ),
                    (fill, fill, fill)
                );
                for (field, bit) in [
                    (stats.process_footprint_bytes, 1),
                    (stats.process_lifetime_peak_bytes, 1),
                    (stats.process_start_abstime, 1),
                    (stats.process_compressed_logical_bytes, 2),
                    (stats.process_compressed_peak_logical_bytes, 2),
                    (stats.process_compressed_lifetime_logical_bytes, 2),
                    (stats.process_decompressions, 4),
                    (stats.process_ledger_swapins_logical_bytes, 8),
                ] {
                    assert_eq!(field, (mask & bit != 0).then_some(fill));
                }
                let json = serde_json::to_value(stats).unwrap();
                assert_eq!(
                    json["process_compressed_logical_bytes"].is_null(),
                    mask & 2 == 0
                );
                assert_eq!(
                    json["process_ledger_swapins_logical_bytes"].is_null(),
                    mask & 8 == 0
                );
            }
        }
        let stats = MemoryStats::from_raw([10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 15], 21);
        assert_eq!(stats.process_footprint_bytes, Some(13));
        assert_eq!(stats.process_lifetime_peak_bytes, Some(14));
        assert_eq!(stats.process_compressed_logical_bytes, Some(15));
        assert_eq!(stats.process_compressed_peak_logical_bytes, Some(16));
        assert_eq!(stats.process_compressed_lifetime_logical_bytes, Some(17));
        assert_eq!(stats.process_decompressions, Some(18));
        assert_eq!(stats.process_ledger_swapins_logical_bytes, Some(19));
        assert_eq!(stats.process_start_abstime, Some(20));
    }

    #[test]
    fn memory_stats_ffi_rejects_short_and_null_outputs_before_gpu_work() {
        let mut output = [0xabad1dea; MEMORY_STATS_VALUES + 1];
        for count in [0, 5, MEMORY_STATS_VALUES - 1] {
            assert_ne!(
                unsafe { mlxl3_memory_stats(output.as_mut_ptr(), count, true) },
                0
            );
            assert_eq!(output, [0xabad1dea; MEMORY_STATS_VALUES + 1]);
        }
        assert_ne!(
            unsafe { mlxl3_memory_stats(std::ptr::null_mut(), MEMORY_STATS_VALUES, true) },
            0
        );
    }

    #[test]
    #[ignore = "requires Apple MLX runtime; run explicitly outside concurrent builds"]
    fn native_process_memory_stats_are_available_and_monotone() -> Result<()> {
        let first = memory_stats(false)?;
        ensure!(first.process_id == std::process::id());
        ensure!(first.process_start_abstime.is_some());
        ensure!(first.process_compressed_logical_bytes.is_some());
        ensure!(first.process_compressed_peak_logical_bytes.is_some());
        ensure!(first.process_compressed_lifetime_logical_bytes.is_some());
        ensure!(first.process_decompressions.is_some());
        ensure!(first.process_ledger_swapins_logical_bytes.is_some());
        let mut previous = first;
        for reset_peak in [false, true, false, true, false, true, false, true] {
            let current = memory_stats(reset_peak)?;
            ensure!(current.process_id == first.process_id);
            ensure!(current.process_start_abstime == first.process_start_abstime);
            ensure!(
                current.process_compressed_peak_logical_bytes
                    >= current.process_compressed_logical_bytes
            );
            ensure!(
                current.process_compressed_peak_logical_bytes
                    >= previous.process_compressed_peak_logical_bytes
            );
            ensure!(
                current.process_compressed_lifetime_logical_bytes
                    >= previous.process_compressed_lifetime_logical_bytes
            );
            ensure!(current.process_decompressions >= previous.process_decompressions);
            ensure!(
                current.process_ledger_swapins_logical_bytes
                    >= previous.process_ledger_swapins_logical_bytes
            );
            previous = current;
        }
        eprintln!(
            "77T process memory first={} final={}",
            serde_json::to_string(&first)?,
            serde_json::to_string(&previous)?
        );
        Ok(())
    }
    #[test]
    #[ignore = "physical Apple GPU; isolated allocation and direct-read diagnostic"]
    fn uninitialized_storage_is_ready_and_reads_only_filled_ranges() -> Result<()> {
        use std::io::Write;
        for raw in [true, false, false, true] {
            synchronize()?;
            clear_cache()?;
            let before = memory_stats(false)?;
            let bank = if raw {
                // No element of this diagnostic buffer is ever read.
                unsafe { Array::uninitialized(&[32 * 1024 * 1024], Dtype::UInt16)? }
            } else {
                Array::zeros_dtype(&[32 * 1024 * 1024], Dtype::UInt16)?
            };
            if raw {
                ensure!(bank.is_available()?, "allocation submitted a GPU fill");
            }
            bank.eval()?;
            synchronize()?;
            println!(
                "FLASH_EMPTY_BANK {}",
                serde_json::json!({
                    "raw":raw,"before":before,"after":memory_stats(false)?,
                    "logical_bytes":bank.byte_len()?,"retained_bytes":bank.retained_bytes()?
                })
            );
            drop(bank);
        }
        let mut file = tempfile::tempfile()?;
        let expected = (0..128u8).collect::<Vec<_>>();
        file.write_all(&expected)?;
        // Only the two fully initialized views below are exposed to a reader.
        let mut banks = [unsafe { Array::uninitialized(&[64], Dtype::UInt16)? }];
        Array::read_record(&file, 9, &mut banks, &[(0, 16, 32), (0, 80, 16)])?;
        ensure!(banks[0].slice(0, 8, 24)?.to_bytes()? == expected[9..41]);
        ensure!(banks[0].slice(0, 40, 48)?.to_bytes()? == expected[41..57]);
        ensure!(Array::read_record(&file, u64::MAX, &mut banks, &[(0, 0, 8)]).is_err());
        Array::read_record(&file, 0, &mut banks, &[(0, 0, 128)])?;
        ensure!(banks[0].to_bytes()? == expected);
        ensure!(unsafe { Array::uninitialized(&[-1], Dtype::UInt16) }.is_err());
        ensure!(unsafe { Array::uninitialized(&[i32::MAX; 4], Dtype::Float32) }.is_err());
        let shape = [1];
        ensure!(
            checked(unsafe {
                mlxl3_array_uninitialized(shape.as_ptr(), 1, 2, std::ptr::null_mut())
            })
            .is_err()
        );
        Ok(())
    }

    #[test]
    #[ignore = "physical Apple GPU; readback must wait only for the scheduled source event"]
    fn scheduled_route_readback_does_not_wait_for_later_gpu_work() -> anyhow::Result<()> {
        use super::*;
        let expected = [0, 511, 7, u32::MAX];
        let ids = metal_kernel(
            "mlxl3_test_scheduled_route_ids",
            &["ids"],
            &["out"],
            "",
            "uint i=thread_position_in_grid.x; out[i]=ids[i];",
            &[&Array::from_u32(&expected, &[4])?],
            &[vec![4]],
            &[Dtype::UInt32],
            [4, 1, 1],
            [32, 1, 1],
        )?
        .remove(0);
        ids.async_eval()?;
        let slow = metal_kernel(
            "mlxl3_test_later_gpu_work", &["seed"], &["out"], "",
            "uint i=thread_position_in_grid.x; uint v=seed[0]+i+1u; for(uint j=0;j<4000000u;++j) { v^=v<<13; v^=v>>17; v^=v<<5; } out[i]=v;",
            &[&Array::from_u32(&[19],&[1])?], &[vec![512]], &[Dtype::UInt32],
            [512,1,1], [128,1,1],
        )?.remove(0);
        slow.async_eval()?;
        let actual = ids.to_u32()?;
        let pending = !slow.is_available()?;
        slow.eval()?;
        assert_eq!(actual, expected);
        assert!(pending, "contiguous readback waited for later GPU work");
        println!("MLX_SCHEDULED_READBACK later_gpu_pending=true ids=4 parity=byte_exact");
        Ok(())
    }

    #[test]
    #[ignore = "physical Apple GPU; raw readback layouts, bits, empty buffers and errors"]
    fn scheduled_and_strided_readbacks_preserve_raw_bytes_and_validate_ranges() -> anyhow::Result<()>
    {
        use super::*;
        let mut checked_cases = 0;
        for dtype in [
            Dtype::UInt8,
            Dtype::Bool,
            Dtype::Int8,
            Dtype::Int16,
            Dtype::UInt16,
            Dtype::Int32,
            Dtype::UInt32,
            Dtype::UInt64,
            Dtype::Int64,
            Dtype::Float16,
            Dtype::BFloat16,
            Dtype::Float32,
            Dtype::Complex64,
        ] {
            let width = bytes_for(&[1], dtype)?;
            for n in [0usize, 1, 6] {
                let bytes = (0..n * width)
                    .map(|i| {
                        if dtype == Dtype::Bool {
                            (i % 2) as u8
                        } else {
                            (i * 37 + 129) as u8
                        }
                    })
                    .collect::<Vec<_>>();
                let array = Array::from_bytes(&bytes, &[n as i32], dtype)?;
                assert_eq!(array.to_bytes()?, bytes);
                if n == 1 {
                    assert_eq!(Array::from_bytes(&bytes, &[], dtype)?.to_bytes()?, bytes);
                }
                let copied = array.take(
                    &Array::from_u32(&(0..n as u32).collect::<Vec<_>>(), &[n as i32])?,
                    0,
                )?;
                copied.async_eval()?;
                assert_eq!(copied.to_bytes()?, bytes);
                if n > 0 {
                    if n == 6 {
                        let transposed = array.reshape(&[2, 3])?.transpose(&[1, 0])?;
                        transposed.async_eval()?;
                        let oracle = [0usize, 3, 1, 4, 2, 5]
                            .iter()
                            .flat_map(|&i| bytes[i * width..(i + 1) * width].iter().copied())
                            .collect::<Vec<_>>();
                        assert_eq!(transposed.to_bytes()?, oracle);
                    }
                    let offset = array.slice(0, n as i32 - 1, n as i32)?;
                    offset.async_eval()?;
                    assert_eq!(offset.to_bytes()?, bytes[(n - 1) * width..]);
                    assert!(
                        checked(unsafe {
                            mlxl3_array_copy_bytes(
                                array.handle.as_ptr(),
                                std::ptr::null_mut(),
                                bytes.len(),
                            )
                        })
                        .is_err()
                    );
                }
                let mut out = vec![0u8; bytes.len() + 1];
                assert!(
                    checked(unsafe {
                        mlxl3_array_copy_bytes(array.handle.as_ptr(), out.as_mut_ptr(), out.len())
                    })
                    .is_err()
                );
                checked_cases += 1;
            }
        }
        assert_eq!(checked_cases, 39);
        // Float64 has no Metal execution path; its already available raw buffers are supported.
        for n in [0usize, 1, 6] {
            let bytes = (0..n * 8).map(|i| (i * 19 + 128) as u8).collect::<Vec<_>>();
            assert_eq!(
                Array::from_bytes(&bytes, &[n as i32], Dtype::Float64)?.to_bytes()?,
                bytes
            );
        }
        println!(
            "MLX_READBACK_BITS cases={checked_cases} gpu_dtypes=13 cpu_float64_cases=3 strided=true offset=true errors=true parity=byte_exact"
        );
        Ok(())
    }

    #[cfg(kani)]
    #[kani::proof]
    fn actual_scheduled_raw_readback_preserves_bytes_and_source_event() {
        scheduled_and_strided_readbacks_preserve_raw_bytes_and_validate_ranges().unwrap();
        scheduled_route_readback_does_not_wait_for_later_gpu_work().unwrap();
    }

    #[test]
    #[ignore = "physical Apple GPU; telemetry must preserve raw bytes and the source-only wait"]
    fn readback_profiling_preserves_layouts_errors_and_overlap() -> anyhow::Result<()> {
        crate::flash_profile::start(false)?;
        scheduled_route_readback_does_not_wait_for_later_gpu_work()?;
        scheduled_and_strided_readbacks_preserve_raw_bytes_and_validate_ranges()?;
        let mut invalid_destination = [0u64; 8];
        assert!(
            checked(unsafe { mlxl3_readback_profile_copy(invalid_destination.as_mut_ptr(), 7) })
                .is_err()
        );
        assert!(checked(unsafe { mlxl3_readback_profile_copy(std::ptr::null_mut(), 8) }).is_err());
        let events = serde_json::to_value(crate::flash_profile::finish()?)?;
        let reads = events
            .as_array()
            .unwrap()
            .iter()
            .filter(|event| event["name"] == "host_readback")
            .collect::<Vec<_>>();
        assert!(reads.len() > 39);
        assert_eq!(reads[0]["data"]["sample"]["bytes"], 16);
        assert_eq!(reads[0]["data"]["sample"]["direct"], true);
        for direct in [false, true] {
            assert!(
                reads
                    .iter()
                    .any(|event| event["data"]["sample"]["direct"] == direct)
            );
        }
        println!(
            "ULTRA_READBACK telemetry_reads={} raw_gpu_cases=39 cpu_float64_cases=3 delayed_overlap=true errors=true parity=byte_exact",
            reads.len()
        );
        Ok(())
    }

    #[cfg(kani)]
    #[kani::proof]
    fn actual_profiled_readback_path_preserves_metadata_and_overlap() {
        readback_profiling_preserves_layouts_errors_and_overlap().unwrap();
    }

    #[test]
    #[ignore = "physical Apple GPU; nonblocking availability probe and host readback accounting"]
    fn availability_probe_does_not_submit_a_host_readback() -> anyhow::Result<()> {
        use super::*;
        let array = Array::from_u32(&[7], &[1])?;
        let before = Array::host_readbacks_for_test();
        assert!(array.is_available()?);
        assert!(
            checked(unsafe {
                mlxl3_array_is_available(array.handle.as_ptr(), std::ptr::null_mut())
            })
            .is_err()
        );
        assert_eq!(Array::host_readbacks_for_test(), before);
        assert_eq!(array.to_u32()?, [7]);
        assert_eq!(Array::host_readbacks_for_test(), before + 1);
        Ok(())
    }

    use super::*;
    #[test]
    #[ignore = "physical Apple GPU; exact staged copies and atomic invalid inputs"]
    fn staged_records_copy_exact_disjoint_bytes_and_reject_invalid_ranges() -> Result<()> {
        let mut banks = [Array::from_bytes(&[0xa5; 32], &[32], Dtype::UInt8)?];
        let data = [1, 2, 3, 4, 5, 6, 7, 8];
        Array::write_record(&data, &mut banks, &[(0, 2, 3), (0, 17, 5)])?;
        let mut expected = vec![0xa5; 32];
        expected[2..5].copy_from_slice(&data[..3]);
        expected[17..22].copy_from_slice(&data[3..]);
        ensure!(banks[0].to_bytes()? == expected);
        for ranges in [
            vec![],
            vec![(1, 0, 8)],
            vec![(0, 0, 0)],
            vec![(0, 31, 8)],
            vec![(0, usize::MAX, 8)],
            vec![(0, 0, 7)],
            vec![(0, 0, 5), (0, 4, 3)],
        ] {
            ensure!(Array::write_record(&data, &mut banks, &ranges).is_err());
            ensure!(
                banks[0].to_bytes()? == expected,
                "invalid copy changed bank"
            );
        }
        Ok(())
    }
    #[test]
    #[ignore = "physical Apple GPU; run alone, compaction enabled"]
    fn compact_cache_views_preserve_all_bits_and_release_parent_storage() -> Result<()> {
        for dtype in [
            Dtype::Float16,
            Dtype::BFloat16,
            Dtype::Float32,
            Dtype::UInt32,
        ] {
            let pattern = (0..65_536u32)
                .flat_map(|v| {
                    if dtype.item_size() == 2 {
                        (v as u16).to_ne_bytes().to_vec()
                    } else {
                        (v.rotate_left(13) ^ 0xdead_beef).to_ne_bytes().to_vec()
                    }
                })
                .collect::<Vec<_>>();
            for strided in [false, true] {
                let view = if strided {
                    let mut bytes = Vec::with_capacity(pattern.len() * 32);
                    for element in pattern.chunks_exact(dtype.item_size()) {
                        for _ in 0..32 {
                            bytes.extend_from_slice(element);
                        }
                    }
                    Array::from_bytes(&bytes, &[65_536, 32], dtype)?.slice(1, 31, 32)?
                } else {
                    Array::from_bytes(&pattern.repeat(32), &[32, 65_536], dtype)?
                        .slice(0, 19, 20)?
                };
                let before = view.retained_bytes()?;
                let compact = view.compact_for_cache()?;
                assert_eq!(compact.dtype(), dtype);
                assert_eq!(compact.shape(), view.shape());
                assert_eq!(
                    compact.to_bytes()?,
                    pattern,
                    "dtype={dtype:?}, strided={strided}"
                );
                assert!(compact.retained_bytes()? <= view.byte_len()? * 2);
                assert!(compact.retained_bytes()? < before);
                drop(view);
                assert_eq!(compact.to_bytes()?, pattern);
            }
        }
        let dense = Array::from_f32(&[0., -0., 1., -1.], &[4])?;
        let duplicate = dense.compact_for_cache()?;
        assert_eq!(dense.to_bytes()?, duplicate.to_bytes()?);
        assert_eq!(dense.retained_bytes()?, duplicate.retained_bytes()?);
        let mut out = std::ptr::null_mut();
        assert!(
            checked(unsafe { mlxl3_array_compact_copy(std::ptr::null_mut(), &mut out) }).is_err()
        );
        assert!(
            checked(unsafe {
                mlxl3_array_compact_copy(dense.handle.as_ptr(), std::ptr::null_mut())
            })
            .is_err()
        );
        Ok(())
    }
    #[test]
    #[ignore = "physical Apple GPU; run alone with MTL_CAPTURE_ENABLED=1"]
    fn capture_guard_closes_success_and_drop_without_overwriting() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let input = Array::from_f32(&[1., 7., -3., 2.], &[4])?;
        input.add(&input)?.eval()?;
        input.mul(&input)?.eval()?;
        for index in 0..3 {
            let path = directory.path().join(format!("capture-{index}.gputrace"));
            let capture = MetalCapture::start(&path)?;
            assert_eq!(input.add(&input)?.to_f32()?, [2., 14., -6., 4.]);
            if index == 1 {
                drop(capture);
            } else {
                capture.finish()?;
            }
            assert!(
                path.is_dir() && std::fs::read_dir(&path)?.next().is_some(),
                "empty capture artifact"
            );
            assert!(MetalCapture::start(&path).is_err());
        }
        assert!(MetalCapture::start(&directory.path().join("wrong.txt")).is_err());
        assert!(MetalCapture::start(&directory.path().join("missing/trace.gputrace")).is_err());
        assert!(checked(unsafe { mlxl3_start_capture(std::ptr::null()) }).is_err());
        Ok(())
    }
    #[test]
    #[ignore = "physical Apple GPU; run alone with MLXL3_ALLOCATOR_CACHE_MIB=0 or 1"]
    fn allocator_cache_limit_preserves_live_arrays() -> Result<()> {
        let limit = std::env::var("MLXL3_ALLOCATOR_CACHE_MIB")?.parse::<usize>()?;
        ensure!(limit <= 1, "run this check with cache limit0 or1");
        set_default_cache_limit(512 << 20)?;
        let input = Array::from_f16_bits(&vec![0x3c00; 512 * 512], &[512, 512])?;
        let live = input.try_clone()?;
        for _ in 0..3 {
            input.add(&input)?.eval()?;
        }
        synchronize()?;
        assert!(memory_stats(false)?.mlx_cache_bytes <= (limit * 1_048_576) as u64);
        assert!(live.to_f16_bits()?.iter().all(|&word| word == 0x3c00));
        Ok(())
    }
    #[test]
    #[ignore = "physical Apple GPU; run alone without MLXL3_ALLOCATOR_CACHE_MIB"]
    fn model_default_cache_limit_releases_unused_buffers_and_preserves_live_arrays() -> Result<()> {
        ensure!(
            std::env::var_os("MLXL3_ALLOCATOR_CACHE_MIB").is_none(),
            "run without allocator override"
        );
        set_default_cache_limit(1 << 20)?;
        let live = Array::from_f32(&[1.25, -3.5, 0.0], &[3])?;
        live.eval()?;
        {
            let temporary = Array::from_f32(&vec![3.25; 8 * 1024 * 1024], &[8 * 1024 * 1024])?;
            temporary.eval()?;
        }
        // MLX reclaims excess cached buffers on the next allocation, not free().
        let next = live.add(&live)?;
        next.eval()?;
        synchronize()?;
        assert!(memory_stats(false)?.mlx_cache_bytes <= 1 << 20);
        assert_eq!(next.to_f32()?, [2.5, -7.0, 0.0]);
        assert_eq!(live.to_f32()?, [1.25, -3.5, 0.0]);
        Ok(())
    }
    #[test]
    #[ignore = "physical Apple GPU; run alone"]
    fn retained_bytes_include_storage_outside_view() -> Result<()> {
        let view = {
            let parent = Array::from_f16_bits(&vec![0x3c00; 512 * 512], &[512, 512])?;
            parent.slice(0, 511, 512)?.slice(1, 0, 1)?
        };
        assert_eq!(view.byte_len()?, 2);
        assert!(view.retained_bytes()? >= 512 * 512 * 2);
        assert_eq!(view.to_f16_bits()?, [0x3c00]);
        Ok(())
    }

    #[test]
    fn metal_cache_rejects_null_key_metadata_before_gpu_dispatch() {
        let valid = c"valid".as_ptr();
        let names = [valid];
        let null_names = [std::ptr::null()];
        for (name, inputs, outputs, header, source, ni, no) in [
            (
                std::ptr::null(),
                names.as_ptr(),
                names.as_ptr(),
                valid,
                valid,
                1,
                1,
            ),
            (
                valid,
                names.as_ptr(),
                names.as_ptr(),
                std::ptr::null(),
                valid,
                1,
                1,
            ),
            (
                valid,
                names.as_ptr(),
                names.as_ptr(),
                valid,
                std::ptr::null(),
                1,
                1,
            ),
            (valid, std::ptr::null(), names.as_ptr(), valid, valid, 1, 1),
            (valid, names.as_ptr(), std::ptr::null(), valid, valid, 1, 1),
            (
                valid,
                null_names.as_ptr(),
                names.as_ptr(),
                valid,
                valid,
                1,
                1,
            ),
            (
                valid,
                names.as_ptr(),
                null_names.as_ptr(),
                valid,
                valid,
                1,
                1,
            ),
        ] {
            let status = unsafe {
                mlxl3_metal_kernel(
                    name,
                    inputs,
                    outputs,
                    header,
                    source,
                    std::ptr::null(),
                    ni,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    no,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                    0.0,
                )
            };
            assert!(checked(status).is_err());
        }
    }

    #[test]
    #[ignore = "requires physical Apple GPU; cache collision and eviction regression, run alone"]
    fn metal_cache_full_key_and_eviction_preserve_outputs() -> Result<()> {
        let input = Array::from_f32(&[0., 1.25, -2., 8.], &[4])?;
        let run = |index, multiply| -> Result<()> {
            let header = format!("#define CACHE_SHIFT {index}.0f\n");
            let source = if multiply {
                "output[thread_position_in_grid.x] = input[thread_position_in_grid.x] * 2.0f + CACHE_SHIFT;"
            } else {
                "output[thread_position_in_grid.x] = input[thread_position_in_grid.x] + CACHE_SHIFT;"
            };
            let outputs = metal_kernel(
                "mlxl3_rs_expert_cache_collision_slots1",
                &["input"],
                &["output"],
                &header,
                source,
                &[&input],
                &[vec![4]],
                &[Dtype::Float32],
                [4, 1, 1],
                [4, 1, 1],
            )?;
            assert_eq!(outputs.len(), 1);
            assert_eq!(outputs[0].shape(), [4]);
            let actual = outputs[0].to_f32()?;
            assert_eq!(actual.len(), 4);
            assert!(actual.iter().all(|v| v.is_finite()));
            let expected = [0., 1.25, -2., 8.]
                .map(|value| value * if multiply { 2. } else { 1. } + index as f32);
            assert_eq!(actual, expected);
            Ok(())
        };
        for index in 0..160 {
            run(index, false)?;
            run(index, true)?;
        }
        for index in [159, 0, 79, 1, 159] {
            run(index, true)?;
            run(index, false)?;
        }
        eprintln!("METAL_CACHE_QUALITY keys=320 requests=330 finite_values=1320 exact=true");
        Ok(())
    }

    #[test]
    #[ignore = "requires physical Apple GPU; run alone"]
    fn async_group_retains_parents_and_rejects_null() -> Result<()> {
        let (first, second) = {
            let input = Array::from_u32(&[1, 7, 19, u32::MAX], &[2, 2])?;
            let first = input.transpose(&[1, 0])?;
            let second = input.reshape(&[4])?;
            Array::async_eval_all(&[&first, &second])?;
            (first, second)
        };
        assert_eq!(first.shape(), &[2, 2]);
        assert_eq!(first.to_u32()?, [1, 19, 7, u32::MAX]);
        assert_eq!(second.shape(), &[4]);
        assert_eq!(second.to_u32()?, [1, 7, 19, u32::MAX]);
        Array::async_eval_all(&[])?;
        let empty = Array::from_u32(&[], &[0])?;
        Array::async_eval_all(&[&empty])?;
        assert!(empty.to_u32()?.is_empty());
        assert!(checked(unsafe { mlxl3_arrays_async_eval(std::ptr::null(), 1) }).is_err());
        let invalid = [first.handle.as_ptr(), std::ptr::null_mut()];
        assert!(checked(unsafe { mlxl3_arrays_async_eval(invalid.as_ptr(), 2) }).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "physical Apple GPU; run alone, optional MLXL3_NORM_BENCH=1 after parity"]
    fn fused_mtp_norm_matches_stock_outputs_and_fallbacks() -> Result<()> {
        use half::f16;
        let evaluate = |pair: (Array, Array)| -> Result<()> {
            pair.1.eval()?;
            pair.0.eval()
        };
        let mut checked = 0usize;
        for width in [64, 2048, 5120] {
            for rows in [1, 2, 3, 4, 5, 24] {
                for seed in [0, 1, 17, 123] {
                    let x = (0..rows * width)
                        .map(|i| {
                            if seed == 0 {
                                0
                            } else {
                                let bits = (i as u32).wrapping_mul(1777).wrapping_add(seed) as u16;
                                // Finite FP16 extremes, subnormals, both signs;
                                // keep the addition finite too, with the sign/mantissa.
                                (bits & 0x83ff) | (bits & 0x7400)
                            }
                        })
                        .collect::<Vec<_>>();
                    let residual = x
                        .iter()
                        .enumerate()
                        .map(|(i, &bits)| {
                            if seed == 17 {
                                bits ^ 0x8000
                            } else {
                                f16::from_f32(((i % 251) as f32 - 125.) / 128.).to_bits()
                            }
                        })
                        .collect::<Vec<_>>();
                    let weight = (0..width)
                        .map(|i| f16::from_f32(0.5 + (i % 17) as f32 / 16.).to_bits())
                        .collect::<Vec<_>>();
                    let x = Array::from_f16_bits(&x, &[1, rows, width])?;
                    let residual = Array::from_f16_bits(&residual, &[1, rows, width])?;
                    let weight = Array::from_f16_bits(&weight, &[width])?;
                    let expected = x.add(&residual)?;
                    let normalized = expected.rms_norm(&weight, 1e-6)?;
                    let (actual, actual_norm) = x.add_rms_norm(&residual, &weight, 1e-6)?;
                    for (a, b) in [(&actual, &expected), (&actual_norm, &normalized)] {
                        let a = a.to_f16_bits()?;
                        let b = b.to_f16_bits()?;
                        assert_eq!(a.len(), (rows * width) as usize);
                        assert!(a.iter().chain(&b).all(|&x| f16::from_bits(x).is_finite()));
                        let differences = a.iter().zip(&b).filter(|(a, b)| a != b).count();
                        assert_eq!(
                            differences, 0,
                            "fused norm rows={rows} width={width} seed={seed}"
                        );
                        checked += a.len();
                    }
                    // Unsupported FP32 follows the original MLX expression.
                    let x32 = x.astype(Dtype::Float32)?;
                    let r32 = residual.astype(Dtype::Float32)?;
                    let w32 = weight.astype(Dtype::Float32)?;
                    let (h32, n32) = x32.add_rms_norm(&r32, &w32, 1e-6)?;
                    let expected32 = x32.add(&r32)?;
                    assert_eq!(h32.to_bytes()?, expected32.to_bytes()?);
                    assert_eq!(
                        n32.to_bytes()?,
                        expected32.rms_norm(&w32, 1e-6)?.to_bytes()?
                    );
                }
            }
        }
        eprintln!(
            "Fused norm: {checked} finite FP16 output words exact, FP32/unsupported shape fallbacks exact"
        );
        if std::env::var("MLXL3_NORM_BENCH").as_deref() == Ok("1") {
            for width in [2048, 5120] {
                for rows in 1..=4 {
                    let x = Array::from_f32(
                        &(0..rows * width)
                            .map(|i| ((i % 251) as f32 - 125.) / 128.)
                            .collect::<Vec<_>>(),
                        &[1, rows, width],
                    )?
                    .astype(Dtype::Float16)?;
                    let residual = x.scalar_mul(0.75)?;
                    let weight = Array::from_f32(&vec![1.; width as usize], &[width])?
                        .astype(Dtype::Float16)?;
                    let operation = |fused| -> Result<(Array, Array)> {
                        if fused {
                            x.add_rms_norm(&residual, &weight, 1e-6)
                        } else {
                            let h = x.add(&residual)?;
                            let n = h.rms_norm(&weight, 1e-6)?;
                            Ok((h, n))
                        }
                    };
                    for _ in 0..10 {
                        evaluate(operation(false)?)?;
                        evaluate(operation(true)?)?;
                    }
                    let mut timings = [Vec::new(), Vec::new()];
                    for repeat in 0..60 {
                        for fused in if repeat % 2 == 0 {
                            [false, true]
                        } else {
                            [true, false]
                        } {
                            let start = std::time::Instant::now();
                            evaluate(operation(fused)?)?;
                            timings[usize::from(fused)].push(start.elapsed().as_secs_f64() * 1000.);
                        }
                    }
                    for series in &mut timings {
                        series.sort_by(f64::total_cmp);
                    }
                    eprintln!(
                        "Fused norm width={width} rows={rows}: stock_ms={} fused_ms={} stock_samples={:?} fused_samples={:?}",
                        timings[0][30], timings[1][30], timings[0], timings[1]
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires physical Apple GPU; run alone (global allocator cache)"]
    fn clear_cache_preserves_live_arrays_and_releases_unused_buffers() -> Result<()> {
        let live = Array::from_f32(&[1.0, 2.0, 3.0], &[3])?;
        live.eval()?;
        {
            // zeros() can remain a scalar broadcast without a 32 MiB buffer.
            let temporary = Array::from_f32(&vec![3.25; 8 * 1024 * 1024], &[8 * 1024 * 1024])?;
            temporary.eval()?;
        }
        let before = memory_stats(false)?;
        assert!(before.mlx_cache_bytes >= 32 * 1024 * 1024);
        release_idle_cache_with_policy(true)?;
        let after = memory_stats(false)?;
        assert_eq!(after.mlx_active_bytes, before.mlx_active_bytes);
        assert_eq!(after.mlx_cache_bytes, 0);
        assert_eq!(live.to_f32()?, [1.0, 2.0, 3.0]);
        Ok(())
    }

    #[test]
    #[ignore = "requires Apple GPU and a temporary 2 GiB allocation"]
    fn checkpoint_reads_larger_than_darwin_syscall_limit() -> Result<()> {
        use std::os::unix::fs::FileExt;

        let file = tempfile::tempfile()?;
        let elements = i32::MAX / 4 + 2;
        let offset = 3u64;
        file.set_len(offset + elements as u64 * 4)?;
        let markers = [
            0,
            64 * 1024 * 1024 / 4 - 1,
            64 * 1024 * 1024 / 4,
            elements - 1,
        ];
        for (number, &index) in markers.iter().enumerate() {
            file.write_all_at(
                &(number as u32 + 1).to_ne_bytes(),
                offset + index as u64 * 4,
            )?;
        }
        for batched in [false, true] {
            let array = if batched {
                Array::from_files(&[&file], &[offset], &[vec![elements]], &[Dtype::UInt32], 1)?
                    .remove(0)
            } else {
                Array::from_file(&file, offset, &[elements], Dtype::UInt32)?
            };
            for (number, &index) in markers.iter().enumerate() {
                assert_eq!(
                    array.slice(0, index, index + 1)?.to_u32()?,
                    vec![number as u32 + 1]
                );
            }
            assert_eq!(array.slice(0, 1, 2)?.to_u32()?, vec![0]);
        }
        assert!(Array::from_file(&file, u64::MAX, &[1], Dtype::UInt32).is_err());
        assert!(
            Array::from_file(&file, offset + elements as u64 * 4 - 1, &[1], Dtype::UInt32).is_err()
        );
        Ok(())
    }

    #[test]
    fn validates_before_entering_mlx() {
        assert!(Array::from_bytes(&[0], &[1], Dtype::Float32).is_err());
        assert!(Array::from_bytes(&[], &[-1], Dtype::Float32).is_err());
        assert!(Array::from_bytes(&[2], &[1], Dtype::Bool).is_err());
        assert!(bytes_for(&[i32::MAX; 4], Dtype::Float64).is_err());
        assert!(Array::concatenate(&[], 0).is_err());
    }
    #[test]
    #[ignore = "requires Apple GPU; run explicitly outside sandbox"]
    fn native_array_and_kernel_smoke() -> Result<()> {
        use std::io::Write;

        let mut file = tempfile::tempfile()?;
        file.write_all(&[9, 9, 1, 0, 0, 0, 2, 0, 0, 0])?;
        assert_eq!(
            Array::from_file(&file, 2, &[2], Dtype::UInt32)?.to_u32()?,
            vec![1, 2]
        );
        let arrays = Array::from_files(
            &[&file, &file],
            &[2, 6],
            &[vec![1], vec![1]],
            &[Dtype::UInt32, Dtype::UInt32],
            2,
        )?;
        assert_eq!(arrays[0].to_u32()?, vec![1]);
        assert_eq!(arrays[1].to_u32()?, vec![2]);
        let a = Array::from_f32(&[1., 2., 3., 4.], &[2, 2])?;
        let b = a.transpose(&[1, 0])?;
        assert_eq!(b.to_f32()?, vec![1., 3., 2., 4.]);
        assert_eq!(a.matmul(&b)?.to_f32()?, vec![5., 11., 11., 25.]);
        let gate = Array::from_f32(&[0., 1.], &[2])?;
        let value = Array::from_f32(&[2., 3.], &[2])?;
        let geglu = gate.geglu(&value)?.to_f32()?;
        assert_eq!(geglu[0], 0.);
        assert!((geglu[1] - 2.5236).abs() < 0.001);
        assert!((gate.scalar_mul(2.)?.tanh()?.to_f32()?[1] - 0.964).abs() < 0.001);
        assert_eq!(a.argmax()?.to_u32()?, vec![1, 1]);
        assert_eq!(a.chat_greedy_ids()?, vec![1, 1]);
        let tied = Array::from_f32(&[4., 4., -1., -2., 1., 1.], &[2, 3])?;
        for dtype in [Dtype::Float16, Dtype::BFloat16, Dtype::Float32] {
            assert_eq!(tied.astype(dtype)?.chat_greedy_ids()?, vec![0, 1]);
        }
        let memory = memory_stats(true)?;
        assert!(memory.mlx_peak_bytes >= memory.mlx_active_bytes);
        assert!(memory.process_footprint_bytes.unwrap_or(0) > 0);
        assert!(memory.process_lifetime_peak_bytes >= memory.process_footprint_bytes);
        assert_eq!(
            Array::from_u32(&[2, 0, 1], &[3])?.argsort()?.to_u32()?,
            vec![1, 2, 0]
        );
        assert_eq!(
            Array::from_f32(&[1., 2.], &[1, 2])?
                .broadcast_to(&[2, 2])?
                .to_f32()?,
            vec![1., 2., 1., 2.]
        );
        let rope_input = Array::from_f32(&[1., 2., 3., 4.], &[1, 1, 1, 4])?;
        let frequencies = Array::from_f32(&[1., 100.], &[2])?;
        let regular = rope_input.rope(4, 10_000., 3)?.to_f32()?;
        let explicit = rope_input.rope_with_freqs(4, 3, &frequencies)?.to_f32()?;
        assert!(
            regular
                .iter()
                .zip(explicit)
                .all(|(left, right)| (left - right).abs() < 1e-6)
        );
        let half = Array::from_f16_bits(&[0x3c00, 0x8000, 0x7e01, 0x7c00], &[4])?;
        assert_eq!(
            half.clone().to_f16_bits()?,
            vec![0x3c00, 0x8000, 0x7e01, 0x7c00]
        );
        let result = metal_kernel(
            "mlxl3_smoke",
            &["inp"],
            &["out"],
            "",
            "uint i = thread_position_in_grid.x; out[i] = inp[i] * 2.0f;",
            &[&a],
            &[vec![2, 2]],
            &[Dtype::Float32],
            [4, 1, 1],
            [4, 1, 1],
        )?;
        assert_eq!(result[0].to_f32()?, vec![2., 4., 6., 8.]);
        assert!(a.reshape(&[3]).is_err());
        assert_eq!(a.to_f32()?, vec![1., 2., 3., 4.]);
        Ok(())
    }
}

#[cfg(kani)]
mod verification {
    use super::*;
    #[kani::proof]
    #[kani::unwind(25)]
    fn actual_dynamic_disk_batch_reads_real_owned_storage() {
        use std::io::Write;
        let values: [u8; 5] = kani::any();
        let mut file = tempfile::tempfile().unwrap();
        file.write_all(&values).unwrap();
        let mut banks = (0..5)
            .map(|_| Array::from_bytes(&[0xa5], &[1], Dtype::UInt8).unwrap())
            .collect::<Vec<_>>();
        let sources = (0..5).map(|i| (&file, i as u64)).collect::<Vec<_>>();
        let destinations = (0..5).map(|i| vec![(i, 0, 1)]).collect::<Vec<_>>();
        let views = destinations.iter().map(Vec::as_slice).collect::<Vec<_>>();
        Array::read_records(&sources, &mut banks, &views, 4).unwrap();
        for (bank, expected) in banks.iter().zip(values) {
            assert_eq!(bank.to_bytes().unwrap(), [expected]);
        }
        kani::cover!(values[0] == 0 && values[4] == 255);
    }

    #[kani::proof]
    fn disk_batch_reads_real_owned_storage() {
        use std::io::Write;
        let value: u8 = kani::any();
        let mut file = tempfile::tempfile().unwrap();
        file.write_all(&[value]).unwrap();
        let mut banks = [Array::zeros_dtype(&[1], Dtype::UInt8).unwrap()];
        Array::read_records(&[(&file, 0)], &mut banks, &[&[(0, 0, 1)]], 1).unwrap();
        assert_eq!(banks[0].to_bytes().unwrap(), [value]);
    }
    #[kani::proof]
    fn async_group_preserves_values() {
        let values: [u32; 2] = kani::any();
        let input = Array::from_u32(&values, &[2]).unwrap();
        let other = input.reshape(&[1, 2]).unwrap();
        Array::async_eval_all(&[&input, &other]).unwrap();
        assert_eq!(input.to_u32().unwrap(), values);
        assert_eq!(other.to_u32().unwrap(), values);
    }
}

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(13)]
fn memory_stats_decoder_preserves_validity_and_values() {
    let values: [u64; MEMORY_STATS_VALUES] = kani::any();
    let process_id: u32 = kani::any();
    let stats = MemoryStats::from_raw(values, process_id);
    assert_eq!(stats.process_id, process_id);
    assert_eq!(stats.mlx_active_bytes, values[0]);
    assert_eq!(stats.mlx_cache_bytes, values[1]);
    assert_eq!(stats.mlx_peak_bytes, values[2]);
    assert_eq!(
        stats.process_footprint_bytes,
        if values[11] & 1 != 0 {
            Some(values[3])
        } else {
            None
        }
    );
    assert_eq!(
        stats.process_lifetime_peak_bytes,
        if values[11] & 1 != 0 {
            Some(values[4])
        } else {
            None
        }
    );
    assert_eq!(
        stats.process_start_abstime,
        if values[11] & 1 != 0 {
            Some(values[10])
        } else {
            None
        }
    );
    assert_eq!(
        stats.process_compressed_logical_bytes,
        if values[11] & 2 != 0 {
            Some(values[5])
        } else {
            None
        }
    );
    assert_eq!(
        stats.process_compressed_peak_logical_bytes,
        if values[11] & 2 != 0 {
            Some(values[6])
        } else {
            None
        }
    );
    assert_eq!(
        stats.process_compressed_lifetime_logical_bytes,
        if values[11] & 2 != 0 {
            Some(values[7])
        } else {
            None
        }
    );
    assert_eq!(
        stats.process_decompressions,
        if values[11] & 4 != 0 {
            Some(values[8])
        } else {
            None
        }
    );
    assert_eq!(
        stats.process_ledger_swapins_logical_bytes,
        if values[11] & 8 != 0 {
            Some(values[9])
        } else {
            None
        }
    );
    kani::cover!(values[11] == 0);
    kani::cover!(values[11] == 15 && values[5] == 0 && values[9] == 0);
    kani::cover!(values[11] == 15 && values[5] == u64::MAX);
}

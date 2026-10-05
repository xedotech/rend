//! Experimental GGUF row-window matvec for the pinned Qwen quant formats.
//! This bounds owned tensor buffers, not the process, page cache, or a decoder.
use crate::budget::{BudgetTracker, Lease, Material};
use crate::gguf_index::{self, Index, TensorInfo};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

#[cfg(target_arch = "x86_64")]
mod simd;

// From ggml's pinned b11160 ggml-common.h / ggml-quants.c. These are decoded
// scalar values, not quantization or a substitute for GGML's optimized kernels.
const IQ4_NL_VALUES: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];
pub struct LeasedVector<'a> {
    pub values: Vec<f32>,
    _lease: Lease<'a>,
}

pub type WindowOutput<'a> = LeasedVector<'a>;

impl<'a> LeasedVector<'a> {
    pub fn zeros(
        budget: &'a BudgetTracker,
        material: Material,
        elements: usize,
    ) -> Result<Self, String> {
        let bytes = elements.checked_mul(4).ok_or("vector size overflow")?;
        let lease = budget
            .try_admit(material, bytes as u64)
            .map_err(|e| format!("vector admission rejected: {e:?}"))?;
        Ok(Self {
            values: vec![0_f32; elements],
            _lease: lease,
        })
    }
}

/// Keeps a validated directory and one file handle for repeated tensor calls.
/// Sliding IO window for encoded tensor bytes. Rows are consumed in order,
/// so one large read serves many rows instead of a syscall per row.
/// Per-reader sliding window. Rows are read sequentially, so a small window
/// costs only extra refills; keeping it small preserves a low total floor
/// when several row-parallel readers are active.
const SCRATCH_CAP: usize = 64 * 1024;

/// Sliding IO window for encoded tensor bytes; each worker thread opens its
/// own handle so rows can be read in parallel without shared cursors.
struct WindowReader {
    file: File,
    file_bytes: u64,
    scratch: Vec<u8>,
    scratch_start: u64,
    scratch_len: usize,
}

impl WindowReader {
    fn new(path: &Path, file_bytes: u64) -> Result<Self, String> {
        Ok(Self {
            file: File::open(path).map_err(|e| format!("GGUF open failed: {e}"))?,
            file_bytes,
            scratch: Vec::new(),
            scratch_start: 0,
            scratch_len: 0,
        })
    }

    /// Returns the `len` encoded bytes at `offset`, refilling the sliding
    /// scratch window when the range is not already resident.
    fn bytes_at(&mut self, offset: u64, len: usize) -> Result<&[u8], String> {
        if len > SCRATCH_CAP {
            return Err("tensor row exceeds scratch window".into());
        }
        if offset < self.scratch_start
            || offset + len as u64 > self.scratch_start + self.scratch_len as u64
        {
            let want = (self.file_bytes - offset).min(SCRATCH_CAP as u64) as usize;
            self.file
                .seek(SeekFrom::Start(offset))
                .map_err(|e| format!("GGUF window seek failed: {e}"))?;
            self.scratch.resize(want, 0);
            self.file
                .read_exact(&mut self.scratch)
                .map_err(|e| format!("GGUF window read failed: {e}"))?;
            self.scratch_start = offset;
            self.scratch_len = want;
        }
        let base = (offset - self.scratch_start) as usize;
        Ok(&self.scratch[base..base + len])
    }
}

/// Maximum row-parallel workers; outputs are per-row independent, so thread
/// count cannot change results — only latency.
const MATVEC_MAX_THREADS: usize = 4;

/// Raw pointer wrapper that is `Send + Sync` for scoped worker access.
/// SAFETY contract: the referent must stay alive for the whole job
/// (guaranteed because `RowPool::run` joins workers before returning) and,
/// for mutable targets, every access must touch disjoint elements.
#[derive(Clone, Copy)]
struct SendPtr<T>(*const T);
unsafe impl<T> Send for SendPtr<T> {}
unsafe impl<T> Sync for SendPtr<T> {}

/// One tensor's slice of a grouped row job. Outputs stay per-tensor.
struct TensorRows {
    tensor: TensorInfo,
    row_bytes: usize,
    rows: usize,
    /// *mut f32 output slice base; each worker writes disjoint rows.
    /// SAFETY: caller guarantees the buffer outlives the job (see SendPtr).
    out: SendPtr<f32>,
}

/// Everything one parallel matvec (or same-input matvec group) needs, in
/// fully owned/shared form so the persistent pool can hold it between
/// wakeups.
struct RowJob {
    /// Mapped file bytes; when absent, workers read via their own window.
    map: Option<std::sync::Arc<crate::mmap::MappedFile>>,
    path: PathBuf,
    file_bytes: u64,
    /// Tensors sharing this job's activation/input, in call order.
    tensors: Vec<TensorRows>,
    /// Cumulative row starts, same length as `tensors`.
    row_starts: Vec<usize>,
    /// Reference-quantized activations, one per position. Empty when the
    /// non-reference scalar dot is in use.
    acts: Vec<std::sync::Arc<ActData>>,
    /// F32 inputs, one per position — present only for the scalar dot path.
    inputs: Vec<std::sync::Arc<Vec<f32>>>,
    /// *const AtomicBool cancellation flag shared with the caller.
    cancel: SendPtr<AtomicBool>,
    flat_rows: usize,
    chunk_rows: usize,
    total_chunks: usize,
    next_chunk: std::sync::atomic::AtomicUsize,
    /// First worker error wins; checked by the caller after the join.
    error: std::sync::Mutex<Option<String>>,
}

/// A persistent pool of row workers: one `Condvar` job slot, work-stealing
/// chunks via `next_chunk`, and the calling thread participates. This
/// removes per-matvec thread spawn and (when mapped) per-matvec file opens.
struct RowPool {
    shared: std::sync::Arc<PoolShared>,
    workers: usize,
    _handles: Vec<std::thread::JoinHandle<()>>,
}

struct PoolShared {
    state: std::sync::Mutex<PoolState>,
    job_cv: std::sync::Condvar,
    done_cv: std::sync::Condvar,
}

#[derive(Default)]
struct PoolState {
    generation: u64,
    job: Option<std::sync::Arc<RowJob>>,
    finished_workers: usize,
    expected_workers: usize,
    shutdown: bool,
}

impl RowPool {
    /// Spawns `workers` background threads. Fewer than one worker means no
    /// pool benefit; callers then use the serial path.
    fn spawn(workers: usize) -> Self {
        let shared = std::sync::Arc::new(PoolShared {
            state: std::sync::Mutex::new(PoolState::default()),
            job_cv: std::sync::Condvar::new(),
            done_cv: std::sync::Condvar::new(),
        });
        let mut handles = Vec::new();
        for _ in 0..workers {
            let shared = shared.clone();
            if let Ok(h) = std::thread::Builder::new().spawn(move || worker_loop(shared)) {
                handles.push(h);
            }
        }
        let workers = handles.len();
        Self {
            shared,
            workers,
            _handles: handles,
        }
    }

    fn workers(&self) -> usize {
        self.workers
    }

    /// Publishes `job`, works on it from the calling thread too, then waits
    /// until every pool worker has drained the chunk list. Returns the first
    /// worker error, if any.
    fn run(&self, job: RowJob) -> Result<(), String> {
        let job = std::sync::Arc::new(job);
        {
            let mut st = self.shared.state.lock().map_err(|_| "pool poisoned")?;
            st.finished_workers = 0;
            st.expected_workers = self.workers;
            st.job = Some(job.clone());
            st.generation += 1;
        }
        self.shared.job_cv.notify_all();
        // The calling thread pulls chunks too: worker count + 1 in effect.
        let mut main_reader: Option<WindowReader> = None;
        job.run_chunks(&mut main_reader);
        {
            let mut st = self.shared.state.lock().map_err(|_| "pool poisoned")?;
            while st.finished_workers < st.expected_workers {
                st = self.shared.done_cv.wait(st).map_err(|_| "pool poisoned")?;
            }
            st.job = None;
        }
        let err = job.error.lock().map_err(|_| "pool error poisoned")?.take();
        match err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }
}

impl Drop for RowPool {
    fn drop(&mut self) {
        if let Ok(mut st) = self.shared.state.lock() {
            st.shutdown = true;
        }
        self.shared.job_cv.notify_all();
        // Handles are joined lazily; detached threads exit on their own.
    }
}

impl RowJob {
    /// Fetch-add chunk loop shared by pool workers and the calling thread.
    /// SAFETY: `out`/`cancel` pointers are valid for the job duration
    /// (enforced by `RowPool::run`'s join) and each row index is written by
    /// exactly one chunk.
    fn run_chunks(&self, reader: &mut Option<WindowReader>) {
        let mut failed = false;
        loop {
            let chunk = self.next_chunk.fetch_add(1, Ordering::Relaxed);
            if chunk >= self.total_chunks || failed {
                break;
            }
            let start = chunk * self.chunk_rows;
            let end = (start + self.chunk_rows).min(self.flat_rows);
            let mut row = start;
            while row < end {
                // SAFETY: cancel pointer is alive for the job (join).
                if unsafe { &*self.cancel.0 }.load(Ordering::Relaxed) {
                    failed = true;
                    self.record_error("cancelled during tensor calculation");
                    break;
                }
                // Four rows per pass when the fast kernel applies.
                if row + 4 <= end {
                    match self.compute_rows4(row) {
                        Some(Ok(())) => {
                            row += 4;
                            continue;
                        }
                        Some(Err(e)) => {
                            failed = true;
                            self.record_error(&e);
                            break;
                        }
                        None => {}
                    }
                }
                if let Err(e) = self.compute_row(row, reader) {
                    failed = true;
                    self.record_error(&e);
                    break;
                }
                row += 1;
            }
        }
    }

    fn record_error(&self, e: &str) {
        if let Ok(mut slot) = self.error.lock() {
            if slot.is_none() {
                *slot = Some(e.to_string());
            }
        }
    }

    /// Lazily opens this worker's persistent reader on the file path.
    fn ensure_reader<'a>(
        &self,
        reader: &'a mut Option<WindowReader>,
    ) -> Result<&'a mut WindowReader, String> {
        if reader.is_none() {
            *reader = Some(WindowReader::new(&self.path, self.file_bytes)?);
        }
        reader
            .as_mut()
            .ok_or_else(|| "row worker missing file reader".to_string())
    }

    /// Maps a flat row index to (tensor, local row). Cumulative bounds are
    /// tiny (<= 4 tensors), so a linear scan is fastest.
    fn locate(&self, flat: usize) -> (usize, usize) {
        let mut t = 0;
        while t + 1 < self.row_starts.len() && flat >= self.row_starts[t + 1] {
            t += 1;
        }
        (t, flat - self.row_starts[t])
    }

    /// Rows `flat..flat + 4` through the four-row kernel on a mapped file,
    /// for every position of the job (decode has one, prompt prefill several;
    /// the four rows stay hot in cache across positions). `None` means "not
    /// applicable here", never an error.
    fn compute_rows4(&self, flat: usize) -> Option<Result<(), String>> {
        #[cfg(target_arch = "x86_64")]
        {
            let map = self.map.as_ref()?;
            if self.acts.is_empty() || !simd::available() {
                return None;
            }
            let act = self.acts[0].as_ref();
            let qs_len = match act {
                ActData::Q8 { qs, .. } | ActData::Q8K { qs, .. } => qs.len(),
            };
            let (t, row) = self.locate(flat);
            let tr = &self.tensors[t];
            if row + 4 > tr.rows {
                return None;
            }
            let ggml_type = tr.tensor.ggml_type;
            let (block_elements, block_bytes) = block_format(ggml_type).ok()?;
            if !tr.row_bytes.is_multiple_of(block_bytes)
                || tr.row_bytes / block_bytes * block_elements != qs_len
            {
                return None;
            }
            let slice = |r: usize| -> Result<&[u8], String> {
                map_slice(
                    map.as_slice(),
                    tensor_row_offset(&tr.tensor, row + r, tr.row_bytes)?,
                    tr.row_bytes,
                )
            };
            let rows = match (slice(0), slice(1), slice(2), slice(3)) {
                (Ok(a), Ok(b), Ok(c), Ok(d)) => [a, b, c, d],
                (Err(e), ..) | (_, Err(e), ..) | (_, _, Err(e), _) | (.., Err(e)) => {
                    return Some(Err(e))
                }
            };
            for (position, act) in self.acts.iter().enumerate() {
                // SAFETY: features checked; every row is the same validated
                // width, and the activation family matches the weight type.
                let result = match (ggml_type, act.as_ref()) {
                    (2 | 6 | 7 | 8 | 20, ActData::Q8 { qs, d8, sums }) => unsafe {
                        simd::dot_q8_rows4(rows, ggml_type, qs, d8, sums)
                    },
                    (11..=14, ActData::Q8K { qs, d8, bsums }) => unsafe {
                        simd::dot_q8k_rows4(rows, ggml_type, qs, d8, bsums)
                    },
                    _ => None,
                };
                // A type without a four-row kernel says so at position 0,
                // before anything is written, so the caller falls back cleanly.
                let values = match result? {
                    Ok(values) => values,
                    Err(e) => return Some(Err(e)),
                };
                for (r, value) in values.into_iter().enumerate() {
                    // SAFETY: (row, position) pairs are unique across chunks;
                    // the layout is position-major: out[position * rows + row].
                    unsafe { *(tr.out.0 as *mut f32).add(position * tr.rows + row + r) = value };
                }
            }
            Some(Ok(()))
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = flat;
            None
        }
    }

    fn compute_row(&self, flat: usize, reader: &mut Option<WindowReader>) -> Result<(), String> {
        let (t, row) = self.locate(flat);
        let tr = &self.tensors[t];
        let row_offset = tensor_row_offset(&tr.tensor, row, tr.row_bytes)?;
        let encoded: &[u8] = match &self.map {
            Some(m) => map_slice(m.as_slice(), row_offset, tr.row_bytes)?,
            None => self
                .ensure_reader(reader)?
                .bytes_at(row_offset, tr.row_bytes)?,
        };
        if !self.acts.is_empty() {
            // A batch: the encoded row bytes are touched once and reused for
            // every position while they are hot in cache.
            for (position, act) in self.acts.iter().enumerate() {
                let value = dot_row_reference(encoded, tr.tensor.ggml_type, act)?;
                // SAFETY: (tensor, row, position) triples are unique across
                // chunks; buffers are alive for the job. Output layout is
                // position-major: out[position * rows + row].
                unsafe {
                    *(tr.out.0 as *mut f32).add(position * tr.rows + row) = value;
                }
            }
            return Ok(());
        }
        for (position, input) in self.inputs.iter().enumerate() {
            let value = dot_row(encoded, tr.tensor.ggml_type, input)?;
            // SAFETY: same disjointness and layout as the activation path.
            unsafe {
                *(tr.out.0 as *mut f32).add(position * tr.rows + row) = value;
            }
        }
        Ok(())
    }
}

fn worker_loop(shared: std::sync::Arc<PoolShared>) {
    let mut seen = 0_u64;
    // Persistent per-worker reader reused across jobs (file source only).
    let mut reader: Option<WindowReader> = None;
    loop {
        let job = {
            let mut st = match shared.state.lock() {
                Ok(st) => st,
                Err(_) => return,
            };
            loop {
                if st.shutdown {
                    return;
                }
                if let Some(job) = &st.job {
                    if st.generation != seen {
                        seen = st.generation;
                        break job.clone();
                    }
                }
                st = match shared.job_cv.wait(st) {
                    Ok(st) => st,
                    Err(_) => return,
                };
            }
        };
        // A panicking row path must never deadlock the caller: catch it,
        // record an error, and still count this worker as finished.
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            job.run_chunks(&mut reader);
        }))
        .map_err(|_| job.record_error("matvec worker panicked"));
        if let Ok(mut st) = shared.state.lock() {
            st.finished_workers += 1;
            if st.finished_workers >= st.expected_workers {
                shared.done_cv.notify_all();
            }
        }
    }
}

/// Cumulative wall time inside [`WindowModel::matvec`], for diagnostics.
static MATVEC_NANOS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static MATVEC_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Of `MATVEC_NANOS`: time inside the row kernels (the rest is setup).
static MATVEC_RUN_NANOS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Setup stage timers: [lookup+checks, activation quantization, outputs, prefetch hint].
pub static SETUP_STAGE_NANOS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Nanoseconds spent running row kernels (excluding per-call setup).
pub fn matvec_run_nanos() -> u64 {
    MATVEC_RUN_NANOS.swap(0, Ordering::Relaxed)
}

/// Total nanoseconds spent inside matvec calls so far, plus call count.
/// Process-global diagnostic; not part of the budget contract.
pub fn matvec_stats() -> (u64, u64) {
    (
        MATVEC_NANOS.load(Ordering::Relaxed),
        MATVEC_CALLS.load(Ordering::Relaxed),
    )
}

/// Resets the diagnostic counters; used by tests and benchmark runs.
pub fn reset_matvec_stats() {
    MATVEC_NANOS.store(0, Ordering::Relaxed);
    MATVEC_CALLS.store(0, Ordering::Relaxed);
}

fn matvec_threads(rows: usize, columns: usize) -> usize {
    if rows.saturating_mul(columns) < 262_144 {
        return 1;
    }
    if let Ok(v) = std::env::var("REND_MATVEC_THREADS") {
        if let Ok(n) = v.parse::<usize>() {
            return n.clamp(1, MATVEC_MAX_THREADS).min(rows);
        }
    }
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(MATVEC_MAX_THREADS)
        .min(rows)
}

/// Directory/allocator memory is still outside `BudgetTracker` leases.
/// The optional file mapping is page-cache, likewise outside the lease
/// scope; it only replaces how encoded bytes are reached.
pub struct WindowModel {
    path: PathBuf,
    reader: WindowReader,
    map: Option<std::sync::Arc<crate::mmap::MappedFile>>,
    pool: RowPool,
    index: Index,
    reference_activation_rounding: bool,
    ram: RamPlan,
    /// File offset up to which streamed weights have been asked for ahead
    /// of compute (see `read_ahead`).
    read_ahead_until: u64,
    read_ahead_window: u64,
}

/// Whether the weights are being held in RAM or streamed from disk, decided
/// once at open from the memory the OS has free. Shown in Proof and the app
/// so speed differences are explained, not hidden.
#[derive(Clone, Debug)]
pub struct RamPlan {
    pub file_bytes: u64,
    /// Free physical memory when the model opened, if readable.
    pub available_at_open: Option<u64>,
    /// Bytes from the start of the file held in RAM: all of it when the
    /// model fits, a pinned front slice for an oversized model, else 0.
    /// The rest streams from disk with read-ahead.
    pub held_bytes: u64,
    /// Progress of reading the held bytes in; `None` = nothing held.
    pub warmup: Option<std::sync::Arc<crate::mmap::Warmup>>,
}

/// Free RAM left untouched for the OS and other apps when deciding to hold
/// a model in memory.
pub const RAM_HEADROOM: u64 = 768 << 20;

/// How far past the weights in use a streamed model is read ahead. Off by
/// default: on Qwen3-8B Q4_K_M (4.8 GB) with ~1.8 GB free on an 8 GB PC,
/// 256 MiB of read-ahead cut decode from 0.23 to 0.07 tok/s and raised
/// page faults from 3.0M to 8.0M — with RAM that short, pages read early
/// evict pages the current layer still needs. `REND_READ_AHEAD_MIB` turns
/// it on for machines with more slack.
const READ_AHEAD: u64 = 0;

impl RamPlan {
    /// The whole model is held in RAM.
    pub fn resident(&self) -> bool {
        self.warmup.is_some() && self.held_bytes >= self.file_bytes
    }

    /// Bytes of the model read into RAM so far.
    pub fn warmed_bytes(&self) -> u64 {
        self.warmup
            .as_ref()
            .map_or(0, |w| w.bytes.load(Ordering::Relaxed))
    }

    pub fn locked(&self) -> bool {
        self.warmup
            .as_ref()
            .is_some_and(|w| w.locked.load(Ordering::Relaxed))
    }
}

impl WindowModel {
    pub fn open(path: &Path) -> Result<Self, String> {
        let mut file = File::open(path).map_err(|e| format!("GGUF open failed: {e}"))?;
        let index = gguf_index::read_from(std::io::BufReader::with_capacity(
            gguf_index::READ_BUFFER,
            &mut file,
        ))?;
        let file_bytes = index.file_bytes;
        // Read-only whole-file map: encoded rows then cost zero syscalls and
        // zero copies. `REND_NO_MMAP` forces the read-window path (fallback
        // also applies automatically wherever mapping is unsupported).
        let map = if std::env::var_os("REND_NO_MMAP").is_some() {
            None
        } else {
            crate::mmap::MappedFile::open(path)
                .ok()
                .map(std::sync::Arc::new)
        };
        // Hold the weights in RAM when they fit with headroom to spare:
        // one sequential read now instead of scattered page faults on every
        // token. Larger models stay streamed (per-call read-ahead below).
        // `REND_RAM=stream|hold|lock` overrides the automatic choice.
        let available_at_open = crate::mmap::available_ram();
        let fits =
            available_at_open.is_some_and(|free| free >= file_bytes.saturating_add(RAM_HEADROOM));
        // `pin` (oversized models) locks the largest front slice that free
        // RAM allows, `pin:<MiB>` a set size. Experimental, never automatic:
        // on Qwen3-8B (4.8 GB, 8 GB PC) a 1 GiB pin decoded at 0.05-0.08
        // tok/s vs 0.07-0.11 streamed — the OS cache serves the unpinned
        // rest better than a fixed slice plus a smaller cache does.
        let mode = std::env::var("REND_RAM").unwrap_or_default();
        let spare = available_at_open.map_or(0, |free| free.saturating_sub(RAM_HEADROOM));
        let (held_bytes, lock) = match mode.as_str() {
            "stream" => (0, false),
            "hold" => (file_bytes, false),
            "lock" => (file_bytes, true),
            "pin" => (spare.min(file_bytes), true),
            m if m.starts_with("pin:") => (
                m[4..]
                    .parse::<u64>()
                    .map_or(0, |mib| (mib << 20).min(file_bytes)),
                true,
            ),
            _ if fits => (file_bytes, false),
            _ => (0, false),
        };
        let (held_bytes, warmup) = match &map {
            Some(m) if held_bytes > 0 => (held_bytes, Some(m.warm_in_background(held_bytes, lock))),
            _ => (0, None),
        };
        let ram = RamPlan {
            file_bytes,
            available_at_open,
            held_bytes,
            warmup,
        };
        // One worker per additional logical CPU beyond the caller, bounded
        // by MATVEC_MAX_THREADS. A zero-worker pool falls back to serial.
        // `REND_THREADS` sets the total compute threads (caller included).
        let workers = match std::env::var("REND_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
        {
            Some(total) => total.clamp(1, MATVEC_MAX_THREADS) - 1,
            None => std::thread::available_parallelism()
                .map(|n| n.get().saturating_sub(1))
                .unwrap_or(0)
                .min(MATVEC_MAX_THREADS - 1),
        };
        Ok(Self {
            path: path.to_path_buf(),
            reader: WindowReader {
                file,
                file_bytes,
                scratch: Vec::new(),
                scratch_start: 0,
                scratch_len: 0,
            },
            map,
            pool: RowPool::spawn(workers),
            index,
            reference_activation_rounding: false,
            ram,
            read_ahead_until: 0,
            read_ahead_window: std::env::var("REND_READ_AHEAD_MIB")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .map_or(READ_AHEAD, |mib| mib << 20),
        })
    }

    /// How the weights are held: in RAM or streamed from disk.
    pub fn ram_plan(&self) -> &RamPlan {
        &self.ram
    }

    /// For weights not held in RAM: asks for the file range just past this
    /// call's tensors, so the next layers stream in while this one computes.
    /// GGUF stores layers in the order a token visits them, so "further in
    /// the file" is "needed soon". Each byte is requested once per pass; a
    /// call earlier in the file than the last request starts a new pass.
    fn read_ahead(&mut self, tensors: &[TensorRows]) {
        let Some(map) = &self.map else { return };
        if self.ram.resident() {
            return;
        }
        let Some(end) = tensors
            .iter()
            .map(|t| t.tensor.offset + (t.rows * t.row_bytes) as u64)
            .max()
        else {
            return;
        };
        let start = tensors.iter().map(|t| t.tensor.offset).min().unwrap_or(end);
        if start + READ_AHEAD < self.read_ahead_until {
            self.read_ahead_until = 0;
        }
        let window = self.read_ahead_window;
        let from = end.max(self.read_ahead_until).max(self.ram.held_bytes);
        let to = (end + window).min(self.ram.file_bytes);
        if to > from {
            map.prefetch_async(from, (to - from) as usize);
            self.read_ahead_until = to;
        }
    }

    /// Returns the `len` encoded bytes at `offset` through the mapping when
    /// present, else the sliding read window.
    fn bytes_at(&mut self, offset: u64, len: usize) -> Result<&[u8], String> {
        if let Some(map) = &self.map {
            return map_slice(map.as_slice(), offset, len);
        }
        self.reader.bytes_at(offset, len)
    }

    /// Diagnostic: emulate the pinned ggml b11160 quantized kernels —
    /// Q8 activation quantization plus integer dot accumulation with the
    /// AVX2 lane ordering — instead of Rend's scalar F32 dot.
    pub fn set_reference_activation_rounding(&mut self, enabled: bool) {
        self.reference_activation_rounding = enabled;
    }

    pub fn index(&self) -> &Index {
        &self.index
    }

    /// Caller retains an input lease. Returned vector retains its output lease.
    pub fn matvec<'a>(
        &mut self,
        name: &str,
        input: &[f32],
        budget: &'a BudgetTracker,
        cancel: &AtomicBool,
    ) -> Result<WindowOutput<'a>, String> {
        Ok(self
            .matvec_multi(&[name], input, budget, cancel)?
            .into_iter()
            .next()
            .ok_or("matvec produced no output")?)
    }

    /// Several matvecs sharing one input vector: the activation is
    /// quantized once for all tensors in the same kernel family and rows
    /// are distributed over one flat job, so small tensors (e.g. K/V
    /// projections) ride along with large ones instead of running serial.
    /// Per-row math is unchanged, so results are bit-identical to calling
    /// [`WindowModel::matvec`] for each name.
    pub fn matvec_multi<'a>(
        &mut self,
        names: &[&str],
        input: &[f32],
        budget: &'a BudgetTracker,
        cancel: &AtomicBool,
    ) -> Result<Vec<WindowOutput<'a>>, String> {
        self.matvec_multi_batch(names, &[input], budget, cancel)
    }

    /// Batched variant of [`WindowModel::matvec_multi`]: `inputs` holds one
    /// activation vector per position and every returned `LeasedVector` is
    /// position-major `positions * rows` (`out[position * rows + row]`).
    /// Each weight row is fetched once per job regardless of the position
    /// count, so grouped positions amortize weight IO instead of repeating
    /// it. Each (row, position) dot uses the same kernel and quantized
    /// activation as a single-position call — results are bit-identical.
    pub fn matvec_multi_batch<'a>(
        &mut self,
        names: &[&str],
        inputs: &[&[f32]],
        budget: &'a BudgetTracker,
        cancel: &AtomicBool,
    ) -> Result<Vec<WindowOutput<'a>>, String> {
        if names.is_empty() {
            return Err("matvec group needs at least one tensor".into());
        }
        if inputs.is_empty() {
            return Err("batched matvec needs at least one position".into());
        }
        if cancel.load(Ordering::Relaxed) {
            return Err("cancelled before tensor calculation".into());
        }
        let _matvec_timer = Instant::now();
        MATVEC_CALLS.fetch_add(names.len() as u64, Ordering::Relaxed);
        let positions = inputs.len();
        let stage = Instant::now();
        let mut tensors = Vec::with_capacity(names.len());
        let mut types = Vec::with_capacity(names.len());
        for name in names {
            let tensor = self.tensor(name)?.clone();
            let (columns, _rows, _row_bytes) = shape(&tensor)?;
            for input in inputs {
                check_input(input, columns, name)?;
            }
            types.push(tensor.ggml_type);
            tensors.push(tensor);
        }
        // Mixed activation families can't share one quantization; run the
        // members individually instead (identical math, just slower).
        if self.reference_activation_rounding
            && !(types.iter().all(|t| matches!(t, 2 | 6 | 7 | 8 | 20))
                || types.iter().all(|t| matches!(t, 11..=14)))
            && names.len() > 1
        {
            let mut grouped = Vec::with_capacity(names.len());
            for name in names {
                grouped.push(
                    self.matvec_multi_batch(&[name], inputs, budget, cancel)?
                        .into_iter()
                        .next()
                        .ok_or("matvec produced no output")?,
                );
            }
            return Ok(grouped);
        }
        SETUP_STAGE_NANOS[0].fetch_add(stage.elapsed().as_nanos() as u64, Ordering::Relaxed);
        let stage = Instant::now();
        let mut acts = Vec::with_capacity(positions);
        let mut act_leases = Vec::with_capacity(positions);
        if self.reference_activation_rounding && types.iter().all(|&t| t != 0) {
            for input in inputs {
                let (data, lease) = quantize_activation_union(input, &types, budget)?;
                acts.push(std::sync::Arc::new(data));
                act_leases.push(lease);
            }
        }
        let mut owned_inputs = Vec::new();
        if acts.is_empty() {
            for input in inputs {
                owned_inputs.push(std::sync::Arc::new(input.to_vec()));
            }
        }
        SETUP_STAGE_NANOS[1].fetch_add(stage.elapsed().as_nanos() as u64, Ordering::Relaxed);
        let stage = Instant::now();
        let mut tensor_rows = Vec::with_capacity(tensors.len());
        let mut row_starts = Vec::with_capacity(tensors.len());
        let mut outputs = Vec::with_capacity(tensors.len());
        let mut leases = Vec::with_capacity(tensors.len());
        let mut flat_rows = 0_usize;
        let mut columns = 0_usize;
        for tensor in &tensors {
            let (cols, rows, row_bytes) = shape(tensor)?;
            columns = cols;
            let output_bytes = rows
                .checked_mul(positions)
                .and_then(|elements| elements.checked_mul(4))
                .ok_or("output size overflow")?;
            let lease = budget
                .try_admit(Material::Activations, output_bytes as u64)
                .map_err(|e| format!("output admission rejected: {e:?}"))?;
            let mut out = vec![0_f32; rows * positions];
            tensor_rows.push(TensorRows {
                tensor: tensor.clone(),
                row_bytes,
                rows,
                out: SendPtr(out.as_mut_ptr()),
            });
            row_starts.push(flat_rows);
            flat_rows += rows;
            outputs.push(out);
            leases.push(lease);
        }
        SETUP_STAGE_NANOS[2].fetch_add(stage.elapsed().as_nanos() as u64, Ordering::Relaxed);
        let stage = Instant::now();
        // Off-thread read-ahead of every row this call will touch: cold or
        // evicted pages start arriving now, and compute never waits on the
        // hint itself.
        if let Some(m) = &self.map {
            for tr in &tensor_rows {
                m.prefetch_async(tr.tensor.offset, tr.rows * tr.row_bytes);
            }
        }
        self.read_ahead(&tensor_rows);
        SETUP_STAGE_NANOS[3].fetch_add(stage.elapsed().as_nanos() as u64, Ordering::Relaxed);
        let threads = matvec_threads(flat_rows, columns);
        let map = self.map.as_deref().map(crate::mmap::MappedFile::as_slice);
        // Owned scratch bytes are only needed when there is no mapping;
        // the lease always reflects the real allocation.
        let _scratch_lease = if map.is_none() {
            Some(
                budget
                    .try_admit(Material::Weights, (SCRATCH_CAP * threads) as u64)
                    .map_err(|e| format!("scratch admission rejected: {e:?}"))?,
            )
        } else {
            None
        };
        let run_timer = Instant::now();
        if threads > 1 && self.pool.workers() > 0 {
            // Row outputs are independent, so parallel chunks are
            // bit-for-bit identical to the serial order.
            let participants = self.pool.workers() + 1;
            // Many small chunks, taken first-come: a thread that wakes late
            // simply takes fewer, instead of leaving the others idle while
            // it finishes a fixed quarter. Multiples of 4 keep the four-row
            // kernel in play.
            let chunk_rows = (flat_rows.div_ceil(participants * 8).max(32) + 3) & !3;
            let job = RowJob {
                map: self.map.clone(),
                path: self.path.clone(),
                file_bytes: self.index.file_bytes,
                tensors: tensor_rows,
                row_starts,
                acts,
                inputs: owned_inputs,
                cancel: SendPtr(cancel as *const AtomicBool),
                flat_rows,
                chunk_rows,
                total_chunks: flat_rows.div_ceil(chunk_rows),
                next_chunk: std::sync::atomic::AtomicUsize::new(0),
                error: std::sync::Mutex::new(None),
            };
            self.pool.run(job)?;
        } else if self.map.is_some() {
            // Same row job on the calling thread alone, so small matvecs get
            // the four-row kernel too (the per-row loop below has none).
            let job = RowJob {
                map: self.map.clone(),
                path: self.path.clone(),
                file_bytes: self.index.file_bytes,
                tensors: tensor_rows,
                row_starts,
                acts,
                inputs: owned_inputs,
                cancel: SendPtr(cancel as *const AtomicBool),
                flat_rows,
                chunk_rows: flat_rows.max(1),
                total_chunks: 1,
                next_chunk: std::sync::atomic::AtomicUsize::new(0),
                error: std::sync::Mutex::new(None),
            };
            job.run_chunks(&mut None);
            let failure = job
                .error
                .lock()
                .map_err(|_| "matvec error poisoned")?
                .take();
            if let Some(e) = failure {
                return Err(e);
            }
        } else {
            for tr in &tensor_rows {
                for row in 0..tr.rows {
                    if cancel.load(Ordering::Relaxed) {
                        return Err("cancelled during tensor calculation".into());
                    }
                    let row_offset = tensor_row_offset(&tr.tensor, row, tr.row_bytes)?;
                    let encoded = match map {
                        Some(m) => map_slice(m, row_offset, tr.row_bytes)?,
                        None => self.reader.bytes_at(row_offset, tr.row_bytes)?,
                    };
                    for (position, act) in acts.iter().enumerate() {
                        // SAFETY: outputs were allocated above and stay
                        // alive; each (row, position) index is unique.
                        unsafe {
                            *(tr.out.0 as *mut f32).add(position * tr.rows + row) =
                                dot_row_reference(encoded, tr.tensor.ggml_type, act)?;
                        }
                    }
                    for (position, input) in owned_inputs.iter().enumerate() {
                        // SAFETY: same disjointness as the activation path.
                        unsafe {
                            *(tr.out.0 as *mut f32).add(position * tr.rows + row) =
                                dot_row(encoded, tr.tensor.ggml_type, input)?;
                        }
                    }
                }
            }
        }
        MATVEC_RUN_NANOS.fetch_add(run_timer.elapsed().as_nanos() as u64, Ordering::Relaxed);
        MATVEC_NANOS.fetch_add(_matvec_timer.elapsed().as_nanos() as u64, Ordering::Relaxed);
        drop(act_leases);
        Ok(outputs
            .into_iter()
            .zip(leases)
            .map(|(values, _lease)| LeasedVector { values, _lease })
            .collect())
    }

    /// Reads one tensor row into an admitted activation vector. The encoded
    /// row is separately admitted as Weights while it is being decoded.
    pub fn read_row<'a>(
        &mut self,
        name: &str,
        row: usize,
        budget: &'a BudgetTracker,
        cancel: &AtomicBool,
    ) -> Result<LeasedVector<'a>, String> {
        if cancel.load(Ordering::Relaxed) {
            return Err("cancelled before tensor row".into());
        }
        let tensor = self.tensor(name)?.clone();
        let (columns, rows, row_bytes) = shape(&tensor)?;
        if row >= rows {
            return Err(format!("{name}: row {row} outside {rows} rows"));
        }
        let _scratch_lease = if self.map.is_none() {
            Some(
                budget
                    .try_admit(Material::Weights, SCRATCH_CAP as u64)
                    .map_err(|e| format!("scratch admission rejected: {e:?}"))?,
            )
        } else {
            None
        };
        let mut output = LeasedVector::zeros(budget, Material::Activations, columns)?;
        let row_offset = tensor_row_offset(&tensor, row, row_bytes)?;
        let encoded = self.bytes_at(row_offset, row_bytes)?.to_vec();
        decode_row(&encoded, tensor.ggml_type, &mut output.values)?;
        Ok(output)
    }

    /// Reads a one-dimensional F32 bias or normalization vector under Weights.
    pub fn read_f32_vector<'a>(
        &mut self,
        name: &str,
        budget: &'a BudgetTracker,
        cancel: &AtomicBool,
    ) -> Result<LeasedVector<'a>, String> {
        let tensor = self.tensor(name)?.clone();
        if tensor.ggml_type != 0 || tensor.dimensions.len() != 1 {
            return Err(format!("{name}: expected one-dimensional F32 tensor"));
        }
        let elements = usize::try_from(tensor.dimensions[0]).map_err(|_| "vector too large")?;
        let mut output = LeasedVector::zeros(budget, Material::Weights, elements)?;
        for (index, value) in output.values.iter_mut().enumerate() {
            if cancel.load(Ordering::Relaxed) {
                return Err("cancelled during F32 vector read".into());
            }
            let bytes = self.bytes_at(tensor.offset + index as u64 * 4, 4)?;
            *value = f32::from_le_bytes(bytes.try_into().unwrap());
            if !value.is_finite() {
                return Err("non-finite F32 vector element".into());
            }
        }
        Ok(output)
    }

    /// Computes one matrix row without allocating all output rows.
    pub fn row_dot(
        &mut self,
        name: &str,
        row: usize,
        input: &[f32],
        budget: &BudgetTracker,
        cancel: &AtomicBool,
    ) -> Result<f32, String> {
        if cancel.load(Ordering::Relaxed) {
            return Err("cancelled before tensor row".into());
        }
        let tensor = self.tensor(name)?.clone();
        let (columns, rows, row_bytes) = shape(&tensor)?;
        check_input(input, columns, name)?;
        if row >= rows {
            return Err(format!("{name}: row {row} outside {rows} rows"));
        }
        let _scratch_lease = if self.map.is_none() {
            Some(
                budget
                    .try_admit(Material::Weights, SCRATCH_CAP as u64)
                    .map_err(|e| format!("scratch admission rejected: {e:?}"))?,
            )
        } else {
            None
        };
        let _output_lease = budget
            .try_admit(Material::Activations, 4)
            .map_err(|e| format!("row output admission rejected: {e:?}"))?;
        let row_offset = tensor_row_offset(&tensor, row, row_bytes)?;
        let encoded = self.bytes_at(row_offset, row_bytes)?.to_vec();
        if self.reference_activation_rounding && tensor.ggml_type != 0 {
            let (act, _lease) = quantize_activation(input, tensor.ggml_type, budget)?;
            dot_row_reference(&encoded, tensor.ggml_type, &act)
        } else {
            dot_row(&encoded, tensor.ggml_type, input)
        }
    }

    fn tensor(&self, name: &str) -> Result<&TensorInfo, String> {
        self.index
            .tensors
            .get(name)
            .ok_or_else(|| format!("tensor {name} not found"))
    }
}

/// Slice `len` bytes at `offset` out of a mapped file, with the same
/// bounds contract as `WindowReader::bytes_at`.
fn map_slice(map: &[u8], offset: u64, len: usize) -> Result<&[u8], String> {
    let start = usize::try_from(offset).map_err(|_| "tensor offset too large")?;
    let end = start
        .checked_add(len)
        .ok_or_else(|| "tensor row offset overflow".to_string())?;
    map.get(start..end)
        .ok_or_else(|| "tensor row outside mapped file".to_string())
}

fn tensor_row_offset(tensor: &TensorInfo, row: usize, row_bytes: usize) -> Result<u64, String> {
    (row as u64)
        .checked_mul(row_bytes as u64)
        .and_then(|bytes| tensor.offset.checked_add(bytes))
        .ok_or_else(|| "row offset overflow".into())
}

/// The caller owns and accounts for `input` as Heap or Activations for its
/// entire lifetime. The returned values retain their Activations lease.
pub fn matvec<'a>(
    path: &Path,
    name: &str,
    input: &[f32],
    budget: &'a BudgetTracker,
    cancel: &AtomicBool,
) -> Result<WindowOutput<'a>, String> {
    let mut model = WindowModel::open(path)?;
    model.matvec(name, input, budget, cancel)
}

fn check_input(input: &[f32], columns: usize, name: &str) -> Result<(), String> {
    if input.len() != columns {
        return Err(format!("{name}: expected {columns} input values"));
    }
    if !input.iter().all(|value| value.is_finite()) {
        return Err("non-finite input activation".into());
    }
    Ok(())
}

fn shape(tensor: &TensorInfo) -> Result<(usize, usize, usize), String> {
    if tensor.dimensions.len() != 2 {
        return Err("row-window compute supports only 2D tensors".into());
    }
    let (block_elements, block_bytes) = block_format(tensor.ggml_type)?;
    let columns = usize::try_from(tensor.dimensions[0]).map_err(|_| "columns too large")?;
    let rows = usize::try_from(tensor.dimensions[1]).map_err(|_| "rows too large")?;
    if !columns.is_multiple_of(block_elements) || columns == 0 || rows == 0 {
        return Err("row-window compute requires complete quantization blocks".into());
    }
    let row_bytes = columns
        .checked_div(block_elements)
        .and_then(|blocks| blocks.checked_mul(block_bytes))
        .ok_or("row size overflow")?;
    let encoded_bytes = usize::try_from(tensor.encoded_bytes).map_err(|_| "tensor too large")?;
    if rows.checked_mul(row_bytes) != Some(encoded_bytes) {
        return Err("tensor encoded size does not match row layout".into());
    }
    Ok((columns, rows, row_bytes))
}

fn block_format(ggml_type: u32) -> Result<(usize, usize), String> {
    match ggml_type {
        0 => Ok((1, 4)),        // F32
        2 | 20 => Ok((32, 18)), // Q4_0, IQ4_NL
        6 => Ok((32, 22)),      // Q5_0
        7 => Ok((32, 24)),      // Q5_1
        8 => Ok((32, 34)),      // Q8_0
        11 => Ok((256, 110)),   // Q3_K
        12 => Ok((256, 144)),   // Q4_K
        13 => Ok((256, 176)),   // Q5_K
        14 => Ok((256, 210)),   // Q6_K
        _ => Err(format!(
            "GGML type {ggml_type} has no row-window compute kernel"
        )),
    }
}

// Diagnostic emulation of the pinned ggml b11160 AVX2 integer kernels.
// Quantized ggml matmuls first quantize each F32 activation row to Q8_0,
// Q8_1 or Q8_K, then accumulate integer dot products and apply the f32
// block scales through an eight-lane accumulator. The integer sums are
// exact; the only remaining approximation is f32 lane ordering.
/// Owned activation quantization data; the admission lease is returned to
/// the caller separately so this stays plain `Send` data a worker pool can
/// share across matvec jobs.
enum ActData {
    /// Q8_0 blocks of 32; `sums` holds the Q8_1 block sums only when the
    /// weight type is Q5_1 (GGML type 7).
    Q8 {
        qs: Vec<i8>,
        d8: Vec<f32>,
        sums: Vec<f32>,
    },
    /// Q8_K super-blocks of 256 with per-16 int sums.
    Q8K {
        qs: Vec<i8>,
        d8: Vec<f32>,
        bsums: Vec<i32>,
    },
}

fn quantize_activation<'a>(
    input: &[f32],
    weight_type: u32,
    budget: &'a BudgetTracker,
) -> Result<(ActData, Lease<'a>), String> {
    quantize_activation_union(input, &[weight_type], budget)
}

/// Quantizes one input for a group of weight types sharing the same
/// activation family. `with_sums` is on when any member needs the Q8_1
/// block sums (GGML type 7); extra sums are inert for other members.
fn quantize_activation_union<'a>(
    input: &[f32],
    weight_types: &[u32],
    budget: &'a BudgetTracker,
) -> Result<(ActData, Lease<'a>), String> {
    let all_q8 = weight_types.iter().all(|t| matches!(t, 2 | 6 | 7 | 8 | 20));
    let all_q8k = weight_types.iter().all(|t| matches!(t, 11..=14));
    let weight_type = weight_types[0];
    match (all_q8, all_q8k) {
        (true, _) => {
            if !input.len().is_multiple_of(32) {
                return Err("activation width is not a complete Q8 block".into());
            }
            let blocks = input.len() / 32;
            let with_sums = weight_types.contains(&7);
            let mut qs = vec![0_i8; input.len()];
            let mut d8 = vec![0_f32; blocks];
            let mut sums = vec![0_f32; if with_sums { blocks } else { 0 }];
            #[cfg(target_arch = "x86_64")]
            if is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 (which implies SSE4.1) was just detected.
                unsafe { q8_blocks_avx2(input, &mut qs, &mut d8, &mut sums) };
            } else {
                q8_blocks(input, &mut qs, &mut d8, &mut sums);
            }
            #[cfg(not(target_arch = "x86_64"))]
            q8_blocks(input, &mut qs, &mut d8, &mut sums);
            let bytes = qs.len() + 4 * (d8.len() + sums.len());
            let lease = budget
                .try_admit(Material::Activations, bytes as u64)
                .map_err(|e| format!("Q8 activation admission rejected: {e:?}"))?;
            Ok((ActData::Q8 { qs, d8, sums }, lease))
        }
        (_, true) => {
            if !input.len().is_multiple_of(256) {
                return Err("activation width is not a complete Q8_K block".into());
            }
            let blocks = input.len() / 256;
            let mut qs = vec![0_i8; input.len()];
            let mut d8 = vec![0_f32; blocks];
            let mut bsums = vec![0_i32; blocks * 16];
            #[cfg(target_arch = "x86_64")]
            if is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 (which implies SSE4.1) was just detected.
                unsafe { q8k_blocks_avx2(input, &mut qs, &mut d8, &mut bsums) };
            } else {
                q8k_blocks(input, &mut qs, &mut d8, &mut bsums);
            }
            #[cfg(not(target_arch = "x86_64"))]
            q8k_blocks(input, &mut qs, &mut d8, &mut bsums);
            let bytes = qs.len() + 4 * (d8.len() + bsums.len());
            let lease = budget
                .try_admit(Material::Activations, bytes as u64)
                .map_err(|e| format!("Q8_K activation admission rejected: {e:?}"))?;
            Ok((ActData::Q8K { qs, d8, bsums }, lease))
        }
        _ => Err(format!(
            "GGML type {weight_type} has no reference activation kernel"
        )),
    }
}

/// Q8_0 activation blocks (plus Q8_1 sums when `sums` is non-empty).
/// Compiled twice: plain, and with AVX2 enabled so `round_ties_even`
/// becomes one rounding instruction instead of a library call per value
/// (the default x86_64 target has no SSE4.1). Same results either way.
#[inline(always)]
fn q8_blocks(input: &[f32], qs: &mut [i8], d8: &mut [f32], sums: &mut [f32]) {
    let with_sums = !sums.is_empty();
    for (b, source) in input.as_chunks::<32>().0.iter().enumerate() {
        let amax = source.iter().fold(0_f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        let id = if amax != 0.0 { 127.0 / amax } else { 0.0 };
        let target = &mut qs[b * 32..b * 32 + 32];
        let mut sum = 0_i32;
        for (t, &v) in target.iter_mut().zip(source) {
            *t = (v * id).round_ties_even() as i8;
            sum += *t as i32;
        }
        d8[b] = f16_to_f32(f32_to_f16_bits(d));
        if with_sums {
            sums[b] = f16_to_f32(f32_to_f16_bits(d * sum as f32));
        }
    }
}

/// [`q8_blocks`] compiled for AVX2.
///
/// SAFETY: the CPU must support AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn q8_blocks_avx2(input: &[f32], qs: &mut [i8], d8: &mut [f32], sums: &mut [f32]) {
    q8_blocks(input, qs, d8, sums);
}

/// Q8_K activation super-blocks; compiled twice like [`q8_blocks`].
#[inline(always)]
fn q8k_blocks(input: &[f32], qs: &mut [i8], d8: &mut [f32], bsums: &mut [i32]) {
    for (b, source) in input.as_chunks::<256>().0.iter().enumerate() {
        let (mut amax, mut max) = (0_f32, 0_f32);
        for &v in source {
            if v.abs() > amax {
                amax = v.abs();
                max = v;
            }
        }
        if amax == 0.0 {
            continue;
        }
        let iscale = -127.0 / max;
        let target = &mut qs[b * 256..b * 256 + 256];
        for (t, &v) in target.iter_mut().zip(source) {
            *t = ((iscale * v).round_ties_even() as i32).min(127) as i8;
        }
        for m in 0..16 {
            bsums[b * 16 + m] = target[m * 16..m * 16 + 16].iter().map(|&v| v as i32).sum();
        }
        d8[b] = 1.0 / iscale;
    }
}

/// [`q8k_blocks`] compiled for AVX2.
///
/// SAFETY: the CPU must support AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn q8k_blocks_avx2(input: &[f32], qs: &mut [i8], d8: &mut [f32], bsums: &mut [i32]) {
    q8k_blocks(input, qs, d8, bsums);
}

// IEEE binary32 -> binary16 with round-half-even, matching the pinned
// engine's GGML_FP32_TO_FP16 conversion on the reference PC.
pub(crate) fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32;
    let mantissa = bits & 0x007f_ffff;
    if exponent == 255 {
        return sign | if mantissa == 0 { 0x7c00 } else { 0x7e00 };
    }
    let half_exp = exponent - 127 + 15;
    if half_exp >= 31 {
        return sign | 0x7c00;
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign;
        }
        let mant = mantissa | 0x0080_0000;
        let shift = 14 - half_exp;
        let mut m = mant >> shift;
        let remainder = mant & ((1 << shift) - 1);
        let halfway = 1 << (shift - 1);
        if remainder > halfway || (remainder == halfway && m & 1 == 1) {
            m += 1;
        }
        return sign | (m as u16);
    }
    let mut m = mantissa >> 13;
    let remainder = mantissa & 0x1fff;
    if remainder > 0x1000 || (remainder == 0x1000 && m & 1 == 1) {
        m += 1;
    }
    sign | (((half_exp as u32) << 10) + m) as u16
}

// AVX2 hsum_float_8 order: ((a0+a4)+(a2+a6)) + ((a1+a5)+(a3+a7)).
fn hsum8(acc: [f32; 8]) -> f32 {
    let r = [
        acc[0] + acc[4],
        acc[1] + acc[5],
        acc[2] + acc[6],
        acc[3] + acc[7],
    ];
    (r[0] + r[2]) + (r[1] + r[3])
}

fn dot_row_reference(encoded: &[u8], ggml_type: u32, act: &ActData) -> Result<f32, String> {
    match (ggml_type, act) {
        (2 | 6 | 7 | 8 | 20, ActData::Q8 { qs, d8, sums }) => {
            dot_q8_row(encoded, ggml_type, qs, d8, sums)
        }
        (11..=14, ActData::Q8K { qs, d8, bsums }) => dot_q8k_row(encoded, ggml_type, qs, d8, bsums),
        _ => Err("weight and activation kernel formats disagree".into()),
    }
}

// Integer row dots matching the pinned b11160 AVX2 kernels: each 32-element
// weight block contributes eight int lane partials scaled by d_w * d8 and
// fused into the f32 lane accumulator.
fn dot_q8_row(
    encoded: &[u8],
    ggml_type: u32,
    qs: &[i8],
    d8: &[f32],
    sums: &[f32],
) -> Result<f32, String> {
    let (_, block_bytes) = block_format(ggml_type)?;
    if !encoded.len().is_multiple_of(block_bytes) || encoded.len() / block_bytes * 32 != qs.len() {
        return Err("encoded row and Q8 activation dimensions disagree".into());
    }
    #[cfg(target_arch = "x86_64")]
    if simd::available() {
        // SAFETY: feature check is the function contract; lengths were
        // validated above.
        return unsafe { simd::dot_q8_row(encoded, ggml_type, qs, d8, sums) };
    }
    dot_q8_row_scalar(encoded, ggml_type, qs, d8, sums)
}

// Scalar form of the Q8-activation row dot, kept as the portable fallback
// and as the reference oracle for the AVX2 kernel tests.
fn dot_q8_row_scalar(
    encoded: &[u8],
    ggml_type: u32,
    qs: &[i8],
    d8: &[f32],
    sums: &[f32],
) -> Result<f32, String> {
    let (_, block_bytes) = block_format(ggml_type)?;
    let mut acc = [0_f32; 8];
    let mut acc_odd = [0_f32; 8];
    let mut summs = 0_f32;
    for (b, block) in encoded.chunks_exact(block_bytes).enumerate() {
        let d_w = finite_half(&block[0..2])?;
        let q8 = &qs[b * 32..b * 32 + 32];
        let mut lanes = [0_i32; 8];
        match ggml_type {
            // Nibble layouts: vector positions 0..16 read low nibbles of
            // qs[0..16], positions 16..32 read high nibbles.
            2 | 6 | 7 | 20 => {
                let (qs_off, qh_off) = match ggml_type {
                    2 | 20 => (2, usize::MAX),
                    6 => (6, 2),
                    _ => (8, 4),
                };
                let high_bits = if qh_off == usize::MAX {
                    0
                } else {
                    u32::from_le_bytes(
                        block[qh_off..qh_off + 4]
                            .try_into()
                            .map_err(|_| "bad Q5 high bits")?,
                    )
                };
                for e in 0..32 {
                    let nib_index = if e < 16 { e } else { e - 16 };
                    let packed = block[qs_off + nib_index];
                    let nib = (if e < 16 { packed & 0x0f } else { packed >> 4 }) as i32;
                    let w = match ggml_type {
                        2 => nib - 8,
                        6 => (nib | (((high_bits >> e) & 1) as i32) << 4) - 16,
                        7 => nib | (((high_bits >> e) & 1) as i32) << 4,
                        _ => IQ4_NL_VALUES[nib as usize] as i32,
                    };
                    lanes[e / 4] += w * q8[e] as i32;
                }
            }
            8 => {
                for e in 0..32 {
                    lanes[e / 4] += (block[2 + e] as i8 as i32) * q8[e] as i32;
                }
            }
            _ => return Err("unsupported row-quant kernel".into()),
        }
        let d = d_w * d8[b];
        if ggml_type == 20 {
            // iq4_nl AVX2 keeps two accumulators alternating blocks.
            let target = if b % 2 == 0 { &mut acc } else { &mut acc_odd };
            for (t, &lane) in target.iter_mut().zip(&lanes) {
                *t = d.mul_add(lane as f32, *t);
            }
        } else {
            for (t, &lane) in acc.iter_mut().zip(&lanes) {
                *t = d.mul_add(lane as f32, *t);
            }
        }
        if ggml_type == 7 {
            let m = finite_half(&block[2..4])?;
            summs += m * sums[b];
        }
    }
    let total = if ggml_type == 20 {
        let mut merged = [0_f32; 8];
        for (m, (a, o)) in merged.iter_mut().zip(acc.iter().zip(&acc_odd)) {
            *m = a + o;
        }
        hsum8(merged)
    } else {
        hsum8(acc)
    };
    Ok(if ggml_type == 7 { total + summs } else { total })
}

// K-quant super-block dots: per-subblock scale times int pair sums in
// int32, plus the min/offset term from paired Q8_K bsums where the format
// has one. Q3_K (11) has no offset term; Q4_K (12) carries dmin; Q5_K (13)
// folds min into a single float; Q6_K (14) subtracts its -32 offset via
// the bsums trick.
fn dot_q8k_row(
    encoded: &[u8],
    ggml_type: u32,
    qs: &[i8],
    d8: &[f32],
    bsums: &[i32],
) -> Result<f32, String> {
    let block_bytes = match ggml_type {
        11 => 110,
        12 => 144,
        13 => 176,
        14 => 210,
        _ => return Err(format!("GGML type {ggml_type} has no Q8_K row kernel")),
    };
    if !encoded.len().is_multiple_of(block_bytes) || encoded.len() / block_bytes * 256 != qs.len() {
        return Err("encoded row and Q8_K activation dimensions disagree".into());
    }
    #[cfg(target_arch = "x86_64")]
    if simd::available() {
        // SAFETY: feature check is the function contract; lengths were
        // validated above.
        return unsafe { simd::dot_q8k_row(encoded, ggml_type, qs, d8, bsums) };
    }
    dot_q8k_row_scalar(encoded, ggml_type, qs, d8, bsums)
}

// Scalar form of the Q8_K-activation row dot (portable fallback and test
// oracle for the AVX2 kernel).
fn dot_q8k_row_scalar(
    encoded: &[u8],
    ggml_type: u32,
    qs: &[i8],
    d8: &[f32],
    bsums: &[i32],
) -> Result<f32, String> {
    match ggml_type {
        11 => dot_q3k_row_scalar(encoded, qs, d8),
        14 => dot_q6k_row_scalar(encoded, qs, d8, bsums),
        _ => dot_q45k_row_scalar(encoded, ggml_type, qs, d8, bsums),
    }
}

fn dot_q45k_row_scalar(
    encoded: &[u8],
    ggml_type: u32,
    qs: &[i8],
    d8: &[f32],
    bsums: &[i32],
) -> Result<f32, String> {
    let block_bytes = if ggml_type == 12 { 144 } else { 176 };
    let mut acc = [0_f32; 8];
    let mut acc_m = [0_f32; 4];
    let mut summs = 0_f32;
    for (b, block) in encoded.chunks_exact(block_bytes).enumerate() {
        let d = d8[b] * finite_half(&block[0..2])?;
        let dmin = -d8[b] * finite_half(&block[2..4])?;
        let scales = &block[4..16];
        let (high_bits, quants) = if ggml_type == 13 {
            (Some(&block[16..48]), &block[48..176])
        } else {
            (None, &block[16..144])
        };
        let mut sumi = [0_i32; 8];
        for group in 0..4 {
            let (sc_lo, _) = scale_min_k4(scales, group * 2);
            let (sc_hi, _) = scale_min_k4(scales, group * 2 + 1);
            for (lane, item) in sumi.iter_mut().enumerate() {
                let (mut s_lo, mut s_hi) = (0_i32, 0_i32);
                for i in lane * 4..lane * 4 + 4 {
                    let packed = quants[group * 32 + i];
                    let lo = (packed & 0x0f) as i32
                        + i32::from(
                            high_bits.is_some_and(|bits| bits[i] & (1 << (2 * group)) != 0),
                        ) * 16;
                    let hi = (packed >> 4) as i32
                        + i32::from(
                            high_bits.is_some_and(|bits| bits[i] & (2 << (2 * group)) != 0),
                        ) * 16;
                    s_lo += lo * qs[b * 256 + group * 64 + i] as i32;
                    s_hi += hi * qs[b * 256 + group * 64 + 32 + i] as i32;
                }
                *item += sc_lo as i32 * s_lo + sc_hi as i32 * s_hi;
            }
        }
        for (t, &lane) in acc.iter_mut().zip(&sumi) {
            *t = d.mul_add(lane as f32, *t);
        }
        // Paired bsums give each 32-wide sub-block's Q8 sum.
        let mut prod = [0_i32; 4];
        for (k, item) in prod.iter_mut().enumerate() {
            for half in 0..2 {
                let sb = 2 * k + half;
                let (_, min) = scale_min_k4(scales, sb);
                *item += min as i32 * (bsums[b * 16 + 2 * sb] + bsums[b * 16 + 2 * sb + 1]);
            }
        }
        if ggml_type == 12 {
            for (t, &p) in acc_m.iter_mut().zip(&prod) {
                *t = dmin.mul_add(p as f32, *t);
            }
        } else {
            summs += dmin * ((prod[0] + prod[1]) + (prod[2] + prod[3])) as f32;
        }
    }
    Ok(if ggml_type == 12 {
        hsum8(acc) + ((acc_m[0] + acc_m[2]) + (acc_m[1] + acc_m[3]))
    } else {
        hsum8(acc) + summs
    })
}

/// Unpacks Q3_K's 12 packed 6-bit scales into 16 signed i32 scales
/// (ggml's kmask1/kmask2 swizzle, then -32).
fn q3k_scales(packed: &[u8]) -> [i32; 16] {
    let a0 = u32::from_le_bytes(packed[0..4].try_into().unwrap());
    let a1 = u32::from_le_bytes(packed[4..8].try_into().unwrap());
    let a2 = u32::from_le_bytes(packed[8..12].try_into().unwrap());
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0f0f_0f0f;
    let out = [
        (a0 & KMASK2) | ((a2 & KMASK1) << 4),
        (a1 & KMASK2) | (((a2 >> 2) & KMASK1) << 4),
        ((a0 >> 4) & KMASK2) | (((a2 >> 4) & KMASK1) << 4),
        ((a1 >> 4) & KMASK2) | (((a2 >> 6) & KMASK1) << 4),
    ];
    let mut scales = [0_i32; 16];
    for (slot, &word) in scales.as_chunks_mut::<4>().0.iter_mut().zip(&out) {
        for (slot, byte) in slot.iter_mut().zip(word.to_le_bytes()) {
            *slot = i32::from(byte) - 32;
        }
    }
    scales
}

// Q3_K block: hmask[0..32], qs[32..96], scales[96..108], d[108..110].
// Eight int32 accumulator lanes in the pinned AVX2 order: group g of 32
// consecutive elements uses sub-scales 2g (elements 0..16) and 2g+1
// (elements 16..32); lane l folds the 4 products at group offset 4*(l%4).
// Weights are 3-bit: low 2 bits from qs, sign bit from hmask (unset = -4).
fn dot_q3k_row_scalar(encoded: &[u8], qs: &[i8], d8: &[f32]) -> Result<f32, String> {
    let mut acc = [0_f32; 8];
    for (b, block) in encoded.as_chunks::<110>().0.iter().enumerate() {
        let d = d8[b] * finite_half(&block[108..110])?;
        let hmask = &block[0..32];
        let quants = &block[32..96];
        let scales = q3k_scales(&block[96..108]);
        let mut sumi = [0_i32; 8];
        for (g, sc) in scales.as_chunks::<2>().0.iter().enumerate() {
            for (lane, item) in sumi.iter_mut().enumerate() {
                let mut s = 0_i32;
                for l in lane * 4..lane * 4 + 4 {
                    let lo = (quants[(g / 4) * 32 + l] >> ((g % 4) * 2)) & 3;
                    let w = i32::from(lo) - if hmask[l] & (1 << g) == 0 { 4 } else { 0 };
                    s += w * i32::from(qs[b * 256 + g * 32 + l]);
                }
                *item += sc[lane / 4] * s;
            }
        }
        for (t, &lane) in acc.iter_mut().zip(&sumi) {
            *t = d.mul_add(lane as f32, *t);
        }
    }
    Ok(hsum8(acc))
}

// Q6_K block: ql[0..128], qh[128..192], scales[192..208], d[208..210].
// Same 8-lane int structure as Q3_K; the unsigned 6-bit weight gets its
// -32 offset back through the bsums trick: lane l drops
// 32*(sc[2l]*bs[2l] + sc[2l+1]*bs[2l+1]).
fn dot_q6k_row_scalar(encoded: &[u8], qs: &[i8], d8: &[f32], bsums: &[i32]) -> Result<f32, String> {
    let mut acc = [0_f32; 8];
    for (b, block) in encoded.as_chunks::<210>().0.iter().enumerate() {
        let d = d8[b] * finite_half(&block[208..210])?;
        let ql = &block[0..128];
        let qh = &block[128..192];
        let scales = &block[192..208];
        let mut sumi = [0_i32; 8];
        for (g, sc) in scales.as_chunks::<2>().0.iter().enumerate() {
            let (j, k) = (g / 4, g % 4);
            for (lane, item) in sumi.iter_mut().enumerate() {
                let mut s = 0_i32;
                for l in lane * 4..lane * 4 + 4 {
                    let byte = ql[j * 64 + (k % 2) * 32 + l];
                    let lo = if k < 2 { byte & 15 } else { byte >> 4 };
                    let hi = (qh[j * 32 + l] >> (2 * k)) & 3;
                    let w = i32::from(lo | (hi << 4));
                    s += w * i32::from(qs[b * 256 + g * 32 + l]);
                }
                *item += i32::from(sc[lane / 4] as i8) * s;
            }
        }
        for (lane, item) in sumi.iter_mut().enumerate() {
            *item -= 32
                * (i32::from(scales[2 * lane] as i8) * bsums[b * 16 + 2 * lane]
                    + i32::from(scales[2 * lane + 1] as i8) * bsums[b * 16 + 2 * lane + 1]);
        }
        for (t, &lane) in acc.iter_mut().zip(&sumi) {
            *t = d.mul_add(lane as f32, *t);
        }
    }
    Ok(hsum8(acc))
}

fn dot_row(encoded: &[u8], ggml_type: u32, input: &[f32]) -> Result<f32, String> {
    let (block_elements, block_bytes) = block_format(ggml_type)?;
    if !encoded.len().is_multiple_of(block_bytes)
        || encoded.len() / block_bytes * block_elements != input.len()
    {
        return Err("encoded row and input dimensions disagree".into());
    }
    let mut sum = 0_f32;
    for (block_index, block) in encoded.chunks_exact(block_bytes).enumerate() {
        let base = block_index * block_elements;
        sum += dot_block(block, ggml_type, &input[base..base + block_elements])?;
    }
    if !sum.is_finite() {
        return Err("non-finite tensor result".into());
    }
    Ok(sum)
}

fn decode_row(encoded: &[u8], ggml_type: u32, output: &mut [f32]) -> Result<(), String> {
    let (block_elements, block_bytes) = block_format(ggml_type)?;
    if !encoded.len().is_multiple_of(block_bytes)
        || encoded.len() / block_bytes * block_elements != output.len()
    {
        return Err("encoded row and output dimensions disagree".into());
    }
    let mut one_hot = [0_f32; 256];
    for (block_number, block) in encoded.chunks_exact(block_bytes).enumerate() {
        for element in 0..block_elements {
            one_hot[element] = 1.0;
            output[block_number * block_elements + element] =
                dot_block(block, ggml_type, &one_hot[..block_elements])?;
            one_hot[element] = 0.0;
        }
    }
    Ok(())
}

fn dot_block(block: &[u8], ggml_type: u32, input: &[f32]) -> Result<f32, String> {
    let mut sum = 0_f32;
    match ggml_type {
        0 => {
            let value = f32::from_le_bytes(block.try_into().map_err(|_| "bad F32 block")?);
            if !value.is_finite() {
                return Err("non-finite F32 weight".into());
            }
            sum = value * input[0];
        }
        2 | 20 => {
            let scale = finite_half(&block[0..2])?;
            for (j, packed) in block[2..18].iter().enumerate() {
                let low = (packed & 0x0f) as usize;
                let high = (packed >> 4) as usize;
                let (low, high) = if ggml_type == 20 {
                    (IQ4_NL_VALUES[low] as f32, IQ4_NL_VALUES[high] as f32)
                } else {
                    ((low as i32 - 8) as f32, (high as i32 - 8) as f32)
                };
                sum += scale * low * input[j];
                sum += scale * high * input[j + 16];
            }
        }
        6 | 7 => {
            let scale = finite_half(&block[0..2])?;
            let (minimum, high_bits_offset, quants_offset) = if ggml_type == 7 {
                (finite_half(&block[2..4])?, 4, 8)
            } else {
                (0_f32, 2, 6)
            };
            let high_bits = u32::from_le_bytes(
                block[high_bits_offset..high_bits_offset + 4]
                    .try_into()
                    .map_err(|_| "bad Q5 high bits")?,
            );
            for (j, packed) in block[quants_offset..quants_offset + 16].iter().enumerate() {
                let low = ((packed & 0x0f) as i32) | (((high_bits >> j) & 1) as i32) << 4;
                let high = ((packed >> 4) as i32) | (((high_bits >> (j + 16)) & 1) as i32) << 4;
                let zero = if ggml_type == 6 { 16 } else { 0 };
                sum += (scale * (low - zero) as f32 + minimum) * input[j];
                sum += (scale * (high - zero) as f32 + minimum) * input[j + 16];
            }
        }
        8 => {
            let scale = finite_half(&block[0..2])?;
            for (j, quant) in block[2..34].iter().enumerate() {
                sum += scale * (*quant as i8 as f32) * input[j];
            }
        }
        12 | 13 => {
            let scale = finite_half(&block[0..2])?;
            let minimum = finite_half(&block[2..4])?;
            let scales = &block[4..16];
            let (high_bits, quants) = if ggml_type == 13 {
                (Some(&block[16..48]), &block[48..176])
            } else {
                (None, &block[16..144])
            };
            for group in 0..4 {
                let (low_scale, low_min) = scale_min_k4(scales, group * 2);
                let (high_scale, high_min) = scale_min_k4(scales, group * 2 + 1);
                for j in 0..32 {
                    let packed = quants[group * 32 + j];
                    let low_high_bit =
                        high_bits.is_some_and(|bits| bits[j] & (1 << (2 * group)) != 0);
                    let high_high_bit =
                        high_bits.is_some_and(|bits| bits[j] & (2 << (2 * group)) != 0);
                    let low = (packed & 0x0f) as u32 + u32::from(low_high_bit) * 16;
                    let high = (packed >> 4) as u32 + u32::from(high_high_bit) * 16;
                    let base = group * 64 + j;
                    sum += (scale * low_scale as f32 * low as f32 - minimum * low_min as f32)
                        * input[base];
                    sum += (scale * high_scale as f32 * high as f32 - minimum * high_min as f32)
                        * input[base + 32];
                }
            }
        }
        11 => {
            let hmask = &block[0..32];
            let quants = &block[32..96];
            let scales = q3k_scales(&block[96..108]);
            let scale = finite_half(&block[108..110])?;
            for (element, &x) in input.iter().enumerate() {
                let (g, l) = (element / 32, element % 32);
                let lo = (quants[(g / 4) * 32 + l] >> ((g % 4) * 2)) & 3;
                let w = i32::from(lo) - if hmask[l] & (1 << g) == 0 { 4 } else { 0 };
                sum += scale * scales[2 * g + l / 16] as f32 * w as f32 * x;
            }
        }
        14 => {
            let ql = &block[0..128];
            let qh = &block[128..192];
            let scales = &block[192..208];
            let scale = finite_half(&block[208..210])?;
            for (element, &x) in input.iter().enumerate() {
                let (g, l) = (element / 32, element % 32);
                let (j, k) = (g / 4, g % 4);
                let byte = ql[j * 64 + (k % 2) * 32 + l];
                let lo = if k < 2 { byte & 15 } else { byte >> 4 };
                let hi = (qh[j * 32 + l] >> (2 * k)) & 3;
                let w = i32::from(lo | (hi << 4)) - 32;
                sum += scale * i32::from(scales[g * 2 + l / 16] as i8) as f32 * w as f32 * x;
            }
        }
        _ => {
            return Err(format!(
                "GGML type {ggml_type} has no row-window compute kernel"
            ))
        }
    }
    if !sum.is_finite() {
        return Err("non-finite quantized block result".into());
    }
    Ok(sum)
}

fn scale_min_k4(scales: &[u8], group: usize) -> (u8, u8) {
    if group < 4 {
        (scales[group] & 63, scales[group + 4] & 63)
    } else {
        (
            (scales[group + 4] & 0x0f) | ((scales[group - 4] >> 6) << 4),
            (scales[group + 4] >> 4) | ((scales[group] >> 6) << 4),
        )
    }
}

fn finite_half(bytes: &[u8]) -> Result<f32, String> {
    let scale = f16_to_f32(u16::from_le_bytes([bytes[0], bytes[1]]));
    if !scale.is_finite() {
        return Err("non-finite quantization scale".into());
    }
    Ok(scale)
}

pub(crate) fn f16_to_f32(value: u16) -> f32 {
    let sign = ((value & 0x8000) as u32) << 16;
    let exponent = ((value >> 10) & 0x1f) as i32;
    let fraction = (value & 0x03ff) as u32;
    let bits = if exponent == 0 {
        if fraction == 0 {
            sign
        } else {
            let mut mantissa = fraction;
            let mut exp = -14_i32;
            while mantissa & 0x400 == 0 {
                mantissa <<= 1;
                exp -= 1;
            }
            sign | (((exp + 127) as u32) << 23) | ((mantissa & 0x3ff) << 13)
        }
    } else if exponent == 31 {
        sign | 0x7f80_0000 | (fraction << 13)
    } else {
        sign | (((exponent - 15 + 127) as u32) << 23) | (fraction << 13)
    };
    f32::from_bits(bits)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_converts_finite_subnormal_and_infinity() {
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xbc00), -1.0);
        assert_eq!(f16_to_f32(0x0001), 2_f32.powi(-24));
        assert!(f16_to_f32(0x7c00).is_infinite());
    }

    #[test]
    fn q4_and_iq4_use_different_codebooks_and_nibble_positions() {
        let mut block = [0_u8; 18];
        block[..2].copy_from_slice(&0x3c00_u16.to_le_bytes());
        block[2] = 0xf0;
        let mut input = [0_f32; 32];
        input[0] = 1.0;
        assert_eq!(dot_row(&block, 2, &input).unwrap(), -8.0);
        assert_eq!(dot_row(&block, 20, &input).unwrap(), -127.0);
        input[0] = 0.0;
        input[16] = 1.0;
        assert_eq!(dot_row(&block, 2, &input).unwrap(), 7.0);
        assert_eq!(dot_row(&block, 20, &input).unwrap(), 113.0);
    }

    #[test]
    fn q5_q8_and_f32_decode_signed_values() {
        let mut input = [0_f32; 32];
        input[0] = 1.0;
        let mut q5_0 = [0_u8; 22];
        q5_0[..2].copy_from_slice(&0x3c00_u16.to_le_bytes());
        q5_0[2] = 1;
        assert_eq!(dot_row(&q5_0, 6, &input).unwrap(), 0.0);
        q5_0[2] = 0;
        assert_eq!(dot_row(&q5_0, 6, &input).unwrap(), -16.0);

        let mut q5_1 = [0_u8; 24];
        q5_1[..2].copy_from_slice(&0x3c00_u16.to_le_bytes());
        q5_1[2..4].copy_from_slice(&0x3800_u16.to_le_bytes());
        q5_1[4] = 1;
        assert_eq!(dot_row(&q5_1, 7, &input).unwrap(), 16.5);

        let mut q8_0 = [0_u8; 34];
        q8_0[..2].copy_from_slice(&0x3c00_u16.to_le_bytes());
        q8_0[2] = (-3_i8) as u8;
        assert_eq!(dot_row(&q8_0, 8, &input).unwrap(), -3.0);
        assert_eq!(dot_row(&2.5_f32.to_le_bytes(), 0, &[1.0]).unwrap(), 2.5);
    }

    #[test]
    fn k_block_scales_mins_and_high_bits_decode() {
        let mut input = [0_f32; 256];
        input[0] = 1.0;
        let mut q4_k = [0_u8; 144];
        q4_k[..2].copy_from_slice(&0x3c00_u16.to_le_bytes());
        q4_k[2..4].copy_from_slice(&0x3800_u16.to_le_bytes());
        q4_k[4] = 2; // first subblock scale
        q4_k[8] = 2; // first subblock minimum
        q4_k[16] = 0x01;
        assert_eq!(dot_row(&q4_k, 12, &input).unwrap(), 1.0);

        let mut q5_k = [0_u8; 176];
        q5_k[..16].copy_from_slice(&q4_k[..16]);
        q5_k[16] = 1; // first low-nibble high bit
        assert_eq!(dot_row(&q5_k, 13, &input).unwrap(), 31.0);
    }

    #[test]
    fn decoded_row_matches_one_hot_dot_positions() {
        let mut block = [0_u8; 18];
        block[..2].copy_from_slice(&0x3c00_u16.to_le_bytes());
        block[2] = 0xf0;
        let mut output = [0_f32; 32];
        decode_row(&block, 20, &mut output).unwrap();
        assert_eq!(output[0], -127.0);
        assert_eq!(output[16], 113.0);
    }

    fn test_budget() -> BudgetTracker {
        BudgetTracker::new(crate::budget::MemoryPlane::Dram, 1 << 20).unwrap()
    }

    #[test]
    fn q8_activation_uses_half_even_rounding_and_fp16_scale() {
        let budget = test_budget();
        // amax = 127 makes id = 1.0, so ties land exactly on .5.
        let input = [
            127.0, 0.5, 1.5, 2.5, -0.5, -1.5, -2.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ];
        let (ActData::Q8 { qs, d8, sums }, _lease) =
            quantize_activation(&input, 8, &budget).unwrap()
        else {
            panic!("expected Q8 activation");
        };
        assert_eq!(&qs[..7], &[127, 0, 2, 2, 0, -2, -2]);
        assert_eq!(d8[0], 1.0);
        assert!(sums.is_empty());
    }

    #[test]
    fn q8k_activation_uses_signed_max_and_group_bsums() {
        let budget = test_budget();
        let mut input = [0_f32; 256];
        input[0] = -256.0;
        input[16] = 8.0;
        let (ActData::Q8K { qs, d8, bsums }, _lease) =
            quantize_activation(&input, 12, &budget).unwrap()
        else {
            panic!("expected Q8_K activation");
        };
        assert_eq!(qs[0], -127);
        assert_eq!(qs[16], 4); // iscale = -127/max is positive when max < 0
        assert_eq!(bsums[0], -127);
        assert_eq!(bsums[1], 4);
        assert!((d8[0] - (256.0 / 127.0)).abs() < 1e-6);
    }

    #[test]
    fn integer_dot_matches_scalar_dot_when_quantization_is_lossless() {
        let budget = test_budget();
        // amax = 127 gives d8 = 1.0 and integer q8 values, so the integer
        // kernel must agree exactly with the scalar dequantized dot.
        let mut input = [0_f32; 32];
        input[0] = 1.0;
        input[1] = 127.0;
        input[16] = 2.0;
        let mut q4 = [0_u8; 18];
        q4[..2].copy_from_slice(&0x3c00_u16.to_le_bytes()); // d = 1.0
        q4[2] = 0x10; // element 0 = -8, element 16 = -7
        let (act, _lease) = quantize_activation(&input, 2, &budget).unwrap();
        assert_eq!(
            dot_row_reference(&q4, 2, &act).unwrap(),
            dot_row(&q4, 2, &input).unwrap()
        );

        let mut q8w = [0_u8; 34];
        q8w[..2].copy_from_slice(&0x3c00_u16.to_le_bytes());
        q8w[2] = 3;
        q8w[3] = (-2_i8) as u8;
        q8w[18] = 5;
        let (act, _lease) = quantize_activation(&input, 8, &budget).unwrap();
        assert_eq!(
            dot_row_reference(&q8w, 8, &act).unwrap(),
            dot_row(&q8w, 8, &input).unwrap()
        );
    }

    #[test]
    fn q5_1_min_term_uses_fp16_activation_sum() {
        let budget = test_budget();
        let mut input = [0_f32; 32];
        input[0] = 127.0;
        // Q5_1 block: d = 1.0, m = 1.0, all quants zero -> dot is m * s
        // where s = fp16(d_act * sum(q8)) = 1.0 * 127.
        let mut q5_1 = [0_u8; 24];
        q5_1[..2].copy_from_slice(&0x3c00_u16.to_le_bytes());
        q5_1[2..4].copy_from_slice(&0x3c00_u16.to_le_bytes());
        let (act, _lease) = quantize_activation(&input, 7, &budget).unwrap();
        assert_eq!(dot_row_reference(&q5_1, 7, &act).unwrap(), 127.0);
    }

    #[test]
    fn q4_k_min_term_uses_paired_bsums() {
        let budget = test_budget();
        let mut input = [0_f32; 256];
        input[0] = 127.0; // Q8_K: iscale = -1, qs[0] = -127
        let mut q4_k = [0_u8; 144];
        q4_k[..2].copy_from_slice(&0x3c00_u16.to_le_bytes()); // d = 1.0
        q4_k[2..4].copy_from_slice(&0x3c00_u16.to_le_bytes()); // dmin = 1.0
        q4_k[8] = 2; // first subblock minimum, all scales zero
        let (act, _lease) = quantize_activation(&input, 12, &budget).unwrap();
        // -d8 * dmin * (min0 * (bsums[0] + bsums[1])) = 1 * (2 * -127)
        assert_eq!(dot_row_reference(&q4_k, 12, &act).unwrap(), -254.0);
    }

    #[test]
    fn unsupported_activation_weight_pairs_fail() {
        let budget = test_budget();
        let input = [1.0_f32; 32];
        assert!(quantize_activation(&input, 12, &budget).is_err());
        assert!(quantize_activation(&input, 0, &budget).is_err());
    }

    /// Deterministic synthetic row: `blocks` encoded blocks with valid f16
    /// scales and pseudo-random quant payloads, plus a matching activation.
    fn synthetic_row(
        ggml_type: u32,
        blocks: usize,
        seed: u64,
        budget: &BudgetTracker,
    ) -> (Vec<u8>, Vec<f32>, ActData) {
        let (elements, block_bytes) = block_format(ggml_type).unwrap();
        let mut rng = seed;
        let mut next = move || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let mut row = vec![0_u8; blocks * block_bytes];
        for block in row.chunks_exact_mut(block_bytes) {
            for v in block.iter_mut() {
                *v = next() as u8;
            }
            // Finite f16 scale(s): d = 1.0, secondary (min) = 0.5. The
            // super-block scale sits at the front for Q4_K/Q5_K and at the
            // end for Q3_K/Q6_K; every other byte may be arbitrary.
            match ggml_type {
                11 => block[108..110].copy_from_slice(&0x3c00_u16.to_le_bytes()),
                14 => block[208..210].copy_from_slice(&0x3c00_u16.to_le_bytes()),
                _ => {
                    block[0..2].copy_from_slice(&0x3c00_u16.to_le_bytes());
                    if block_bytes > 4 {
                        block[2..4].copy_from_slice(&0x3800_u16.to_le_bytes());
                    }
                }
            }
        }
        let input: Vec<f32> = (0..blocks * elements)
            .map(|_| (next() % 4000) as f32 / 997.0 - 2.0)
            .collect();
        let (act, _lease) = quantize_activation(&input, ggml_type, budget).unwrap();
        (row, input, act)
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn avx2_q8_kernels_bit_match_scalar() {
        if !simd::available() {
            return;
        }
        let budget = test_budget();
        for ggml_type in [2_u32, 6, 7, 8, 20] {
            for (blocks, seed) in [(1, 0x1234_u64), (7, 0xdead_beef), (28, 0xc0ff_ee11)] {
                let (row, _input, act) = synthetic_row(ggml_type, blocks, seed, &budget);
                let ActData::Q8 { qs, d8, sums } = &act else {
                    panic!("type {ggml_type} must use Q8 activation");
                };
                let scalar = dot_q8_row_scalar(&row, ggml_type, qs, d8, sums).unwrap();
                // SAFETY: availability checked above; lengths validated by
                // the synthetic row shape.
                let vector = unsafe { simd::dot_q8_row(&row, ggml_type, qs, d8, sums) }.unwrap();
                assert_eq!(
                    scalar.to_bits(),
                    vector.to_bits(),
                    "type {ggml_type} blocks {blocks}"
                );
            }
        }
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn unpacked_scales_match_reference() {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        for _ in 0..100_000 {
            let mut scales = [0_u8; 12];
            for byte in &mut scales {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                *byte = state as u8;
            }
            let (sc, mn) = simd::unpack_scales_mins(&scales);
            for j in 0..8 {
                assert_eq!(
                    (sc[j], mn[j]),
                    scale_min_k4(&scales, j),
                    "{scales:?} group {j}"
                );
            }
        }
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn four_row_k_kernel_matches_single_rows() {
        if !simd::available() {
            return;
        }
        let budget = test_budget();
        for ggml_type in [11_u32, 12, 13, 14] {
            for blocks in [1_usize, 3, 19] {
                let (_, _, act) = synthetic_row(ggml_type, blocks, 0xbeef, &budget);
                let ActData::Q8K { qs, d8, bsums } = &act else {
                    panic!()
                };
                let rows: Vec<Vec<u8>> = (0..4_u64)
                    .map(|i| synthetic_row(ggml_type, blocks, 0x51 + i * 7, &budget).0)
                    .collect();
                // SAFETY: availability checked; equal widths by construction.
                let four = unsafe {
                    simd::dot_q8k_rows4(
                        [&rows[0], &rows[1], &rows[2], &rows[3]],
                        ggml_type,
                        qs,
                        d8,
                        bsums,
                    )
                }
                .unwrap()
                .unwrap();
                for (r, row) in rows.iter().enumerate() {
                    let single = dot_q8k_row(row, ggml_type, qs, d8, bsums).unwrap();
                    assert_eq!(
                        single.to_bits(),
                        four[r].to_bits(),
                        "type {ggml_type} blocks {blocks} row {r}"
                    );
                }
            }
        }
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn four_row_kernel_matches_single_rows() {
        if !simd::available() {
            return;
        }
        let budget = test_budget();
        for ggml_type in [2_u32, 6, 8, 20] {
            for blocks in [1_usize, 7, 28] {
                let (_, _, act) = synthetic_row(ggml_type, blocks, 0xa11ce, &budget);
                let ActData::Q8 { qs, d8, sums } = &act else {
                    panic!()
                };
                let rows: Vec<Vec<u8>> = (0..4_u64)
                    .map(|i| synthetic_row(ggml_type, blocks, 0x77 + i * 31, &budget).0)
                    .collect();
                // SAFETY: availability checked; equal widths by construction.
                let four = unsafe {
                    simd::dot_q8_rows4(
                        [&rows[0], &rows[1], &rows[2], &rows[3]],
                        ggml_type,
                        qs,
                        d8,
                        sums,
                    )
                }
                .unwrap()
                .unwrap();
                for (r, row) in rows.iter().enumerate() {
                    let single = dot_q8_row(row, ggml_type, qs, d8, sums).unwrap();
                    assert_eq!(
                        single.to_bits(),
                        four[r].to_bits(),
                        "type {ggml_type} blocks {blocks} row {r}"
                    );
                }
            }
        }
    }

    #[test]
    #[ignore]
    #[cfg(target_arch = "x86_64")]
    fn kernel_speed_rows4() {
        let budget = test_budget();
        for ggml_type in [8_u32, 20, 6] {
            for blocks in [28_usize, 152] {
                let (_, _, act) = synthetic_row(ggml_type, blocks, 0x5eed, &budget);
                let ActData::Q8 { qs, d8, sums } = &act else {
                    panic!()
                };
                let rows: Vec<Vec<u8>> = (0..4_u64)
                    .map(|i| synthetic_row(ggml_type, blocks, 9 + i, &budget).0)
                    .collect();
                let reps = 100_000;
                let t0 = std::time::Instant::now();
                let mut acc = 0.0_f32;
                for _ in 0..reps {
                    // SAFETY: availability is required by the kernel; widths match.
                    let v = unsafe {
                        simd::dot_q8_rows4(
                            std::hint::black_box([
                                &rows[0][..],
                                &rows[1][..],
                                &rows[2][..],
                                &rows[3][..],
                            ]),
                            ggml_type,
                            qs,
                            d8,
                            sums,
                        )
                    }
                    .unwrap()
                    .unwrap();
                    acc += v[0];
                }
                let s = t0.elapsed().as_secs_f64();
                let total_blocks = (reps * 4 * blocks) as f64;
                println!(
                    "rows4 type {ggml_type} x{blocks}: {:.1} ns/block, {:.2} GB/s (acc {acc})",
                    s / total_blocks * 1e9,
                    (rows[0].len() * 4 * reps) as f64 / s / 1e9
                );
            }
        }
    }

    /// Kernel throughput, one thread, data hot in cache. Run with
    /// `cargo test --release -p rend-core kernel_speed -- --ignored --nocapture`.
    #[test]
    #[ignore]
    #[cfg(target_arch = "x86_64")]
    fn kernel_speed() {
        let budget = test_budget();
        for ggml_type in [8_u32, 20, 6] {
            for blocks in [28_usize, 152] {
                let (row, _input, act) = synthetic_row(ggml_type, blocks, 0x5eed, &budget);
                let ActData::Q8 { qs, d8, sums } = &act else {
                    panic!()
                };
                let reps = 200_000;
                let t0 = std::time::Instant::now();
                let mut acc = 0.0_f32;
                for _ in 0..reps {
                    acc += std::hint::black_box(
                        dot_q8_row(std::hint::black_box(&row), ggml_type, qs, d8, sums).unwrap(),
                    );
                }
                let s = t0.elapsed().as_secs_f64();
                let total_blocks = reps as f64 * blocks as f64;
                println!(
                    "type {ggml_type} x{blocks}: {:.1} ns/block, {:.2} GB/s of weights (acc {acc})",
                    s / total_blocks * 1e9,
                    (row.len() * reps) as f64 / s / 1e9
                );
            }
        }
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn avx2_q8k_kernels_bit_match_scalar() {
        if !simd::available() {
            return;
        }
        let budget = test_budget();
        for ggml_type in [11_u32, 12, 13, 14] {
            for (blocks, seed) in [(1, 0x99_u64), (5, 0xf00d_d00d)] {
                let (row, _input, act) = synthetic_row(ggml_type, blocks, seed, &budget);
                let ActData::Q8K { qs, d8, bsums } = &act else {
                    panic!("type {ggml_type} must use Q8_K activation");
                };
                let scalar = dot_q8k_row_scalar(&row, ggml_type, qs, d8, bsums).unwrap();
                // SAFETY: availability checked above; lengths validated by
                // the synthetic row shape.
                let vector = unsafe { simd::dot_q8k_row(&row, ggml_type, qs, d8, bsums) }.unwrap();
                assert_eq!(
                    scalar.to_bits(),
                    vector.to_bits(),
                    "type {ggml_type} blocks {blocks}"
                );
            }
        }
    }
}

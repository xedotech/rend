//! Experimental GGUF row-window matvec for the pinned Qwen quant formats.
//! This bounds owned tensor buffers, not the process, page cache, or a decoder.
use crate::budget::{BudgetTracker, Lease, Material};
use crate::gguf_index::{self, Index, TensorInfo};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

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
pub struct WindowModel {
    path: PathBuf,
    reader: WindowReader,
    index: Arc<Index>,
    reference_activation_rounding: bool,
}

impl WindowModel {
    pub fn open(path: &Path) -> Result<Self, String> {
        let mut file = File::open(path).map_err(|e| format!("GGUF open failed: {e}"))?;
        let index = Arc::new(gguf_index::read_from(&mut file)?);
        Self::with_file(path, file, index)
    }

    /// Opens another handle on an already indexed model, so concurrent
    /// sessions share one parsed directory instead of re-reading it.
    pub fn open_shared(path: &Path, index: Arc<Index>) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| format!("GGUF open failed: {e}"))?;
        let len = file
            .metadata()
            .map_err(|e| format!("GGUF metadata failed: {e}"))?
            .len();
        if len != index.file_bytes {
            return Err("GGUF file changed since it was indexed".into());
        }
        Self::with_file(path, file, index)
    }

    /// The parsed directory, for sharing with `open_shared`.
    pub fn shared_index(&self) -> Arc<Index> {
        Arc::clone(&self.index)
    }

    fn with_file(path: &Path, file: File, index: Arc<Index>) -> Result<Self, String> {
        let file_bytes = index.file_bytes;
        Ok(Self {
            path: path.to_path_buf(),
            reader: WindowReader {
                file,
                file_bytes,
                scratch: Vec::new(),
                scratch_start: 0,
                scratch_len: 0,
            },
            index,
            reference_activation_rounding: false,
        })
    }

    /// Returns the `len` encoded bytes at `offset` through the sliding window.
    fn bytes_at(&mut self, offset: u64, len: usize) -> Result<&[u8], String> {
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
        if cancel.load(Ordering::Relaxed) {
            return Err("cancelled before tensor calculation".into());
        }
        let tensor = self.tensor(name)?.clone();
        let (columns, rows, row_bytes) = shape(&tensor)?;
        check_input(input, columns, name)?;
        let act = if self.reference_activation_rounding && tensor.ggml_type != 0 {
            Some(quantize_activation(input, tensor.ggml_type, budget)?)
        } else {
            None
        };
        let output_bytes = rows.checked_mul(4).ok_or("output size overflow")?;
        let threads = matvec_threads(rows, columns);
        let _scratch_lease = budget
            .try_admit(Material::Weights, (SCRATCH_CAP * threads) as u64)
            .map_err(|e| format!("scratch admission rejected: {e:?}"))?;
        let output_lease = budget
            .try_admit(Material::Activations, output_bytes as u64)
            .map_err(|e| format!("output admission rejected: {e:?}"))?;
        let mut output = vec![0_f32; rows];
        if threads <= 1 {
            for (row, value) in output.iter_mut().enumerate() {
                if cancel.load(Ordering::Relaxed) {
                    return Err("cancelled during tensor calculation".into());
                }
                let row_offset = tensor_row_offset(&tensor, row, row_bytes)?;
                let encoded = self.bytes_at(row_offset, row_bytes)?;
                *value = match &act {
                    Some(act) => dot_row_reference(encoded, tensor.ggml_type, act)?,
                    None => dot_row(encoded, tensor.ggml_type, input)?,
                };
            }
        } else {
            // Row outputs are independent, so parallel chunks are
            // bit-for-bit identical to the serial order.
            let chunk = rows.div_ceil(threads);
            let path = self.path.clone();
            let file_bytes = self.index.file_bytes;
            let act_ref = act.as_ref();
            std::thread::scope(|s| {
                let mut handles = Vec::new();
                for (i, out_chunk) in output.chunks_mut(chunk).enumerate() {
                    let base = i * chunk;
                    let path = path.clone();
                    let tensor = tensor.clone();
                    handles.push(s.spawn(move || -> Result<(), String> {
                        let mut reader = WindowReader::new(&path, file_bytes)?;
                        for (j, value) in out_chunk.iter_mut().enumerate() {
                            if cancel.load(Ordering::Relaxed) {
                                return Err("cancelled during tensor calculation".into());
                            }
                            let row_offset = tensor_row_offset(&tensor, base + j, row_bytes)?;
                            let encoded = reader.bytes_at(row_offset, row_bytes)?;
                            *value = match act_ref {
                                Some(act) => dot_row_reference(encoded, tensor.ggml_type, act)?,
                                None => dot_row(encoded, tensor.ggml_type, input)?,
                            };
                        }
                        Ok(())
                    }));
                }
                for handle in handles {
                    handle
                        .join()
                        .map_err(|_| "matvec worker panicked".to_string())??;
                }
                Ok::<(), String>(())
            })?;
        }
        Ok(LeasedVector {
            values: output,
            _lease: output_lease,
        })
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
        let _scratch_lease = budget
            .try_admit(Material::Weights, SCRATCH_CAP as u64)
            .map_err(|e| format!("scratch admission rejected: {e:?}"))?;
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
        let _scratch_lease = budget
            .try_admit(Material::Weights, SCRATCH_CAP as u64)
            .map_err(|e| format!("scratch admission rejected: {e:?}"))?;
        let _output_lease = budget
            .try_admit(Material::Activations, 4)
            .map_err(|e| format!("row output admission rejected: {e:?}"))?;
        let row_offset = tensor_row_offset(&tensor, row, row_bytes)?;
        let encoded = self.bytes_at(row_offset, row_bytes)?.to_vec();
        if self.reference_activation_rounding && tensor.ggml_type != 0 {
            let act = quantize_activation(input, tensor.ggml_type, budget)?;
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
        12 => Ok((256, 144)),   // Q4_K
        13 => Ok((256, 176)),   // Q5_K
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
enum ActQuant<'a> {
    /// Q8_0 blocks of 32; `sums` holds the Q8_1 block sums only when the
    /// weight type is Q5_1 (GGML type 7).
    Q8 {
        qs: Vec<i8>,
        d8: Vec<f32>,
        sums: Vec<f32>,
        _lease: Lease<'a>,
    },
    /// Q8_K super-blocks of 256 with per-16 int sums.
    Q8K {
        qs: Vec<i8>,
        d8: Vec<f32>,
        bsums: Vec<i32>,
        _lease: Lease<'a>,
    },
}

fn quantize_activation<'a>(
    input: &[f32],
    weight_type: u32,
    budget: &'a BudgetTracker,
) -> Result<ActQuant<'a>, String> {
    match weight_type {
        2 | 6 | 7 | 8 | 20 => {
            if !input.len().is_multiple_of(32) {
                return Err("activation width is not a complete Q8 block".into());
            }
            let blocks = input.len() / 32;
            let with_sums = weight_type == 7;
            let mut qs = vec![0_i8; input.len()];
            let mut d8 = vec![0_f32; blocks];
            let mut sums = vec![0_f32; if with_sums { blocks } else { 0 }];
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
            let bytes = qs.len() + 4 * (d8.len() + sums.len());
            let lease = budget
                .try_admit(Material::Activations, bytes as u64)
                .map_err(|e| format!("Q8 activation admission rejected: {e:?}"))?;
            Ok(ActQuant::Q8 {
                qs,
                d8,
                sums,
                _lease: lease,
            })
        }
        12 | 13 => {
            if !input.len().is_multiple_of(256) {
                return Err("activation width is not a complete Q8_K block".into());
            }
            let blocks = input.len() / 256;
            let mut qs = vec![0_i8; input.len()];
            let mut d8 = vec![0_f32; blocks];
            let mut bsums = vec![0_i32; blocks * 16];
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
            let bytes = qs.len() + 4 * (d8.len() + bsums.len());
            let lease = budget
                .try_admit(Material::Activations, bytes as u64)
                .map_err(|e| format!("Q8_K activation admission rejected: {e:?}"))?;
            Ok(ActQuant::Q8K {
                qs,
                d8,
                bsums,
                _lease: lease,
            })
        }
        _ => Err(format!(
            "GGML type {weight_type} has no reference activation kernel"
        )),
    }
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

fn dot_row_reference(encoded: &[u8], ggml_type: u32, act: &ActQuant) -> Result<f32, String> {
    match (ggml_type, act) {
        (2 | 6 | 7 | 8 | 20, ActQuant::Q8 { qs, d8, sums, .. }) => {
            dot_q8_row(encoded, ggml_type, qs, d8, sums)
        }
        (12 | 13, ActQuant::Q8K { qs, d8, bsums, .. }) => {
            dot_q8k_row(encoded, ggml_type, qs, d8, bsums)
        }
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

// Q4_K/Q5_K super-block dots: per-subblock scale times int pair sums in int32,
// plus the min term from paired Q8_K bsums.
fn dot_q8k_row(
    encoded: &[u8],
    ggml_type: u32,
    qs: &[i8],
    d8: &[f32],
    bsums: &[i32],
) -> Result<f32, String> {
    let block_bytes = if ggml_type == 12 { 144 } else { 176 };
    if !encoded.len().is_multiple_of(block_bytes) || encoded.len() / block_bytes * 256 != qs.len() {
        return Err("encoded row and Q8_K activation dimensions disagree".into());
    }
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
        let ActQuant::Q8 { qs, d8, sums, .. } = quantize_activation(&input, 8, &budget).unwrap()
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
        let ActQuant::Q8K { qs, d8, bsums, .. } = quantize_activation(&input, 12, &budget).unwrap()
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
        let act = quantize_activation(&input, 2, &budget).unwrap();
        assert_eq!(
            dot_row_reference(&q4, 2, &act).unwrap(),
            dot_row(&q4, 2, &input).unwrap()
        );

        let mut q8w = [0_u8; 34];
        q8w[..2].copy_from_slice(&0x3c00_u16.to_le_bytes());
        q8w[2] = 3;
        q8w[3] = (-2_i8) as u8;
        q8w[18] = 5;
        let act = quantize_activation(&input, 8, &budget).unwrap();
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
        let act = quantize_activation(&input, 7, &budget).unwrap();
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
        let act = quantize_activation(&input, 12, &budget).unwrap();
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
}

//! Experimental GGUF row-window matvec for the pinned Qwen quant formats.
//! This bounds owned tensor buffers, not the process, page cache, or a decoder.
use crate::budget::{BudgetTracker, Lease, Material};
use crate::gguf_index::{self, Index, TensorInfo};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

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
/// Directory/allocator memory is still outside `BudgetTracker` leases.
pub struct WindowModel {
    file: File,
    index: Index,
    reference_activation_rounding: bool,
}

impl WindowModel {
    pub fn open(path: &Path) -> Result<Self, String> {
        let mut file = File::open(path).map_err(|e| format!("GGUF open failed: {e}"))?;
        let index = gguf_index::read_from(&mut file)?;
        Ok(Self {
            file,
            index,
            reference_activation_rounding: false,
        })
    }

    /// Diagnostic: emulate the Q8 activation rounding used by ggml's
    /// quantized matrix kernels, then use Rend's scalar F32 dot. This is not
    /// bitwise equivalence to ggml's integer dot kernels.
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
        let rounded_input = if self.reference_activation_rounding && tensor.ggml_type != 0 {
            let mut rounded = LeasedVector::zeros(budget, Material::Activations, columns)?;
            round_activation(input, tensor.ggml_type, &mut rounded.values)?;
            Some(rounded)
        } else {
            None
        };
        let input = rounded_input
            .as_ref()
            .map_or(input, |rounded| rounded.values.as_slice());
        let output_bytes = rows.checked_mul(4).ok_or("output size overflow")?;
        let _row_lease = budget
            .try_admit(Material::Weights, row_bytes as u64)
            .map_err(|e| format!("row admission rejected: {e:?}"))?;
        let output_lease = budget
            .try_admit(Material::Activations, output_bytes as u64)
            .map_err(|e| format!("output admission rejected: {e:?}"))?;
        let mut row_buffer = vec![0_u8; row_bytes];
        let mut output = vec![0_f32; rows];
        self.file
            .seek(SeekFrom::Start(tensor.offset))
            .map_err(|e| format!("GGUF tensor seek failed: {e}"))?;
        for value in &mut output {
            if cancel.load(Ordering::Relaxed) {
                return Err("cancelled during tensor calculation".into());
            }
            self.file
                .read_exact(&mut row_buffer)
                .map_err(|e| format!("GGUF tensor read failed: {e}"))?;
            *value = dot_row(&row_buffer, tensor.ggml_type, input)?;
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
        let _row_lease = budget
            .try_admit(Material::Weights, row_bytes as u64)
            .map_err(|e| format!("row admission rejected: {e:?}"))?;
        let mut output = LeasedVector::zeros(budget, Material::Activations, columns)?;
        let mut encoded = vec![0_u8; row_bytes];
        let row_offset = tensor_row_offset(&tensor, row, row_bytes)?;
        self.file
            .seek(SeekFrom::Start(row_offset))
            .map_err(|e| format!("GGUF row seek failed: {e}"))?;
        self.file
            .read_exact(&mut encoded)
            .map_err(|e| format!("GGUF row read failed: {e}"))?;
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
        self.file
            .seek(SeekFrom::Start(tensor.offset))
            .map_err(|e| format!("GGUF vector seek failed: {e}"))?;
        for value in &mut output.values {
            if cancel.load(Ordering::Relaxed) {
                return Err("cancelled during F32 vector read".into());
            }
            let mut bytes = [0_u8; 4];
            self.file
                .read_exact(&mut bytes)
                .map_err(|e| format!("GGUF F32 vector read failed: {e}"))?;
            *value = f32::from_le_bytes(bytes);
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
        let _row_lease = budget
            .try_admit(Material::Weights, row_bytes as u64)
            .map_err(|e| format!("row admission rejected: {e:?}"))?;
        let _output_lease = budget
            .try_admit(Material::Activations, 4)
            .map_err(|e| format!("row output admission rejected: {e:?}"))?;
        let mut encoded = vec![0_u8; row_bytes];
        let row_offset = tensor_row_offset(&tensor, row, row_bytes)?;
        self.file
            .seek(SeekFrom::Start(row_offset))
            .map_err(|e| format!("GGUF row seek failed: {e}"))?;
        self.file
            .read_exact(&mut encoded)
            .map_err(|e| format!("GGUF row read failed: {e}"))?;
        dot_row(&encoded, tensor.ggml_type, input)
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

// Diagnostic approximation of ggml's Q8_0/Q8_1 and Q8_K activation path.
// Quantized ggml matmuls first round each F32 input block to one of these
// formats. Their integer dot accumulation is deliberately not modeled here.
fn round_activation(input: &[f32], weight_type: u32, output: &mut [f32]) -> Result<(), String> {
    if input.len() != output.len() {
        return Err("activation rounding width mismatch".into());
    }
    let block_size = match weight_type {
        0 => {
            output.copy_from_slice(input);
            return Ok(());
        }
        2 | 6 | 7 | 8 | 20 => 32,
        12 | 13 => 256,
        _ => return Err("unsupported activation rounding format".into()),
    };
    if !input.len().is_multiple_of(block_size) {
        return Err("activation width is not a complete Q8 block".into());
    }
    for (source, target) in input
        .chunks_exact(block_size)
        .zip(output.chunks_exact_mut(block_size))
    {
        if block_size == 32 {
            let maximum = source.iter().map(|value| value.abs()).fold(0_f32, f32::max);
            let scale = maximum / 127.0;
            let inverse = if scale == 0.0 { 0.0 } else { scale.recip() };
            for (&value, rounded) in source.iter().zip(target) {
                *rounded = (value * inverse).round().clamp(-127.0, 127.0) * scale;
            }
        } else {
            let signed_maximum = source
                .iter()
                .copied()
                .max_by(|left, right| left.abs().total_cmp(&right.abs()))
                .unwrap_or(0.0);
            let inverse = if signed_maximum == 0.0 {
                0.0
            } else {
                -127.0 / signed_maximum
            };
            let scale = if inverse == 0.0 { 0.0 } else { inverse.recip() };
            for (&value, rounded) in source.iter().zip(target) {
                *rounded = (value * inverse).round().clamp(-127.0, 127.0) * scale;
            }
        }
    }
    Ok(())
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

fn f16_to_f32(value: u16) -> f32 {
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

    #[test]
    fn diagnostic_q8_rounding_preserves_block_extrema_and_changes_midpoints() {
        let mut small = [0_f32; 32];
        small[0] = 1.0;
        small[1] = 0.5;
        let mut rounded = [0_f32; 32];
        round_activation(&small, 20, &mut rounded).unwrap();
        assert_eq!(rounded[0], 1.0);
        assert!((rounded[1] - 64.0 / 127.0).abs() < 1e-6);

        let mut large = [0_f32; 256];
        large[0] = -2.0;
        large[1] = 1.0;
        let mut rounded_large = [0_f32; 256];
        round_activation(&large, 12, &mut rounded_large).unwrap();
        assert_eq!(rounded_large[0], -2.0);
        assert!((rounded_large[1] - 128.0 / 127.0).abs() < 1e-6);
    }
}

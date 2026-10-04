//! AVX2+FMA integer dot kernels for the row-window matvec.
//!
//! Each kernel reproduces the pinned ggml b11160 AVX2 lane accounting
//! exactly: per 32-element block, eight i32 lane sums (`lanes[e/4]`), each
//! fused into an f32 lane accumulator via `d.mul_add(lane, acc)`. Integer
//! sums are exact in any order, and every f32 operation keeps the scalar
//! order and rounding, so results are bit-identical to the scalar path.
#![cfg(target_arch = "x86_64")]
use super::{f16_to_f32, scale_min_k4, IQ4_NL_VALUES};
use std::arch::x86_64::*;

/// AVX2 for the integer work, FMA so `d.mul_add` lowers to one instruction
/// with the same single-rounding as the scalar `f32::mul_add`.
#[inline]
pub fn available() -> bool {
    is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
}

/// Eight i32 lane sums matching scalar `lanes[e / 4] += w[e] * x[e]`.
///
/// `vpmaddubsw` multiplies unsigned `a` by signed `b` into i16 pairs, so
/// `|w|` (u8, `abs(-128)` = 128 still exact) times `x·sign(w)` (i8) yields
/// `w·x` exactly; `x` is always a Q8 activation clamped to -127..127, so
/// |pair| <= 2·128·127 = 32512, safely below i16 saturation.
/// `vpmaddwd` with ones folds adjacent i16 pairs into i32 lanes of four,
/// already in `L0..L7` order — integer-exact, so bit-identical.
///
/// SAFETY: caller must have verified AVX2 support (via [`available`]).
/// `w`/`x` hold 32 signed bytes in element order.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn dot32(w: __m256i, x: __m256i) -> __m256i {
    let abs_w = _mm256_abs_epi8(w);
    let signed_x = _mm256_sign_epi8(x, w);
    let pairs = _mm256_maddubs_epi16(abs_w, signed_x);
    _mm256_madd_epi16(pairs, _mm256_set1_epi16(1))
}

/// `acc[l] = d * lanes[l] + acc[l]` in one rounding, identical to the
/// scalar `d.mul_add(lane as f32, acc[l])` per lane.
///
/// SAFETY: requires AVX2+FMA (via [`available`]).
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn fma_lanes(acc: __m256, d: f32, lanes: __m256i) -> __m256 {
    _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(lanes), acc)
}

/// Nibble layout shared by Q4_0/Q5_0/Q5_1/IQ4_NL: `packed` is 16 bytes,
/// low nibbles are elements 0..16, high nibbles elements 16..32.
/// Returns the 32 values as i8 in element order after applying `f` to
/// each nibble vector half.
///
/// SAFETY: requires AVX2 (via [`available`]).
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn nibbles(packed: __m128i) -> (__m128i, __m128i) {
    let m = _mm_set1_epi8(0x0f);
    let lo = _mm_and_si128(packed, m);
    let hi = _mm_and_si128(_mm_srli_epi16(packed, 4), m);
    (lo, hi)
}

/// Expands the 32 high bits of a Q5_0/Q5_1 block to bytes of 0 or 16 in
/// element order.
///
/// SAFETY: requires AVX2 (via [`available`]).
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn high_bits_32(bits: u32) -> __m256i {
    let spread = _mm256_set1_epi32(bits as i32);
    // Per 128-bit lane the source repeats every 4 bytes; pick the byte
    // that carries this position's bit.
    let pick = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, //
        2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
    );
    let mask = _mm256_setr_epi8(
        1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128, //
        1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128,
    );
    let picked = _mm256_and_si256(_mm256_shuffle_epi8(spread, pick), mask);
    let hit = _mm256_cmpeq_epi8(picked, mask);
    _mm256_and_si256(hit, _mm256_set1_epi8(16))
}

/// Byte `j` becomes 16 when bit `bit` of `bits[j]` is set, else 0.
/// Used for the Q5_K per-subblock high bits.
///
/// SAFETY: requires AVX2 (via [`available`]); `bits` must point to 32
/// readable bytes.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn high_bits_per_byte(bits: *const u8, bit: u8) -> __m256i {
    let h = _mm256_loadu_si256(bits as *const __m256i);
    let m = _mm256_set1_epi8(1_i8 << bit);
    let hit = _mm256_cmpeq_epi8(_mm256_and_si256(h, m), m);
    _mm256_and_si256(hit, _mm256_set1_epi8(16))
}

/// Decodes one 32-element weight block to i8 values in element order for
/// the Q8 activation kernels. Mirrors the scalar `w` reconstruction.
///
/// SAFETY: requires AVX2 (via [`available`]); `block` must be a full
/// block for `ggml_type` (already validated by the caller).
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn decode32(block: &[u8], ggml_type: u32) -> __m256i {
    match ggml_type {
        // Q4_0 / IQ4_NL: d(f16) + 16 packed nibbles.
        2 | 20 => {
            let packed = _mm_loadu_si128(block.as_ptr().add(2) as *const __m128i);
            let (lo, hi) = nibbles(packed);
            if ggml_type == 2 {
                let off = _mm_set1_epi8(8);
                _mm256_set_m128i(_mm_sub_epi8(hi, off), _mm_sub_epi8(lo, off))
            } else {
                let lut = _mm_loadu_si128(IQ4_NL_VALUES.as_ptr() as *const __m128i);
                _mm256_set_m128i(_mm_shuffle_epi8(lut, hi), _mm_shuffle_epi8(lut, lo))
            }
        }
        // Q5_0: d(f16) + qh(u32) + 16 packed; w = (nib | h*16) - 16.
        6 => {
            let qh = u32::from_le_bytes(block[2..6].try_into().unwrap());
            let packed = _mm_loadu_si128(block.as_ptr().add(6) as *const __m128i);
            let (lo, hi) = nibbles(packed);
            let nib = _mm256_set_m128i(hi, lo);
            let v = _mm256_or_si256(nib, high_bits_32(qh));
            _mm256_sub_epi8(v, _mm256_set1_epi8(16))
        }
        // Q5_1: d(f16) + m(f16) + qh(u32) + 16 packed; w = nib | h*16.
        7 => {
            let qh = u32::from_le_bytes(block[4..8].try_into().unwrap());
            let packed = _mm_loadu_si128(block.as_ptr().add(8) as *const __m128i);
            let (lo, hi) = nibbles(packed);
            let nib = _mm256_set_m128i(hi, lo);
            _mm256_or_si256(nib, high_bits_32(qh))
        }
        // Q8_0: d(f16) + 32 i8.
        8 => _mm256_loadu_si256(block.as_ptr().add(2) as *const __m256i),
        _ => unreachable!("unsupported row-quant kernel"),
    }
}

#[inline]
fn finite_half_simd(bytes: &[u8]) -> Result<f32, String> {
    let scale = f16_to_f32(u16::from_le_bytes([bytes[0], bytes[1]]));
    if !scale.is_finite() {
        return Err("non-finite quantization scale".into());
    }
    Ok(scale)
}

/// AVX2+FMA row dot for the 32-element block types (Q4_0, Q5_0, Q5_1,
/// Q8_0, IQ4_NL). Bit-identical to `dot_q8_row`'s scalar loop.
///
/// SAFETY: requires AVX2+FMA (via [`available`]). Lengths were already
/// validated by the caller.
#[target_feature(enable = "avx2", enable = "fma")]
pub(super) unsafe fn dot_q8_row(
    encoded: &[u8],
    ggml_type: u32,
    qs: &[i8],
    d8: &[f32],
    sums: &[f32],
) -> Result<f32, String> {
    let block_bytes = super::block_format(ggml_type)?.1;
    let mut acc = _mm256_setzero_ps();
    let mut acc_odd = _mm256_setzero_ps();
    let mut summs = 0_f32;
    for (b, block) in encoded.chunks_exact(block_bytes).enumerate() {
        let d_w = finite_half_simd(&block[0..2])?;
        let w = decode32(block, ggml_type);
        let x = _mm256_loadu_si256(qs.as_ptr().add(b * 32) as *const __m256i);
        let lanes = dot32(w, x);
        let d = d_w * d8[b];
        if ggml_type == 20 {
            // iq4_nl keeps two alternating accumulators, like the scalar path.
            if b % 2 == 0 {
                acc = fma_lanes(acc, d, lanes);
            } else {
                acc_odd = fma_lanes(acc_odd, d, lanes);
            }
        } else {
            acc = fma_lanes(acc, d, lanes);
        }
        if ggml_type == 7 {
            summs += finite_half_simd(&block[2..4])? * sums[b];
        }
    }
    let mut acc_lanes = [0_f32; 8];
    let mut odd_lanes = [0_f32; 8];
    _mm256_storeu_ps(acc_lanes.as_mut_ptr(), acc);
    _mm256_storeu_ps(odd_lanes.as_mut_ptr(), acc_odd);
    let total = if ggml_type == 20 {
        let mut merged = [0_f32; 8];
        for (m, (a, o)) in merged.iter_mut().zip(acc_lanes.iter().zip(&odd_lanes)) {
            *m = a + o;
        }
        super::hsum8(merged)
    } else {
        super::hsum8(acc_lanes)
    };
    Ok(if ggml_type == 7 { total + summs } else { total })
}

/// AVX2+FMA row dot for the Q4_K/Q5_K super-block types.
/// Bit-identical to `dot_q8k_row`'s scalar loop.
///
/// SAFETY: requires AVX2+FMA (via [`available`]). Lengths were already
/// validated by the caller.
#[target_feature(enable = "avx2", enable = "fma")]
pub(super) unsafe fn dot_q8k_row(
    encoded: &[u8],
    ggml_type: u32,
    qs: &[i8],
    d8: &[f32],
    bsums: &[i32],
) -> Result<f32, String> {
    match ggml_type {
        11 => return dot_q3k_row(encoded, qs, d8),
        14 => return dot_q6k_row(encoded, qs, d8, bsums),
        _ => {}
    }
    let block_bytes = if ggml_type == 12 { 144 } else { 176 };
    let mut acc = _mm256_setzero_ps();
    let mut acc_m = [0_f32; 4];
    let mut summs = 0_f32;
    for (b, block) in encoded.chunks_exact(block_bytes).enumerate() {
        let d = d8[b] * finite_half_simd(&block[0..2])?;
        let dmin = -d8[b] * finite_half_simd(&block[2..4])?;
        let scales = &block[4..16];
        let (high_bits, quants) = if ggml_type == 13 {
            (Some(&block[16..48]), &block[48..176])
        } else {
            (None, &block[16..144])
        };
        let m0f = _mm256_set1_epi8(0x0f);
        let mut sumi = _mm256_setzero_si256();
        for group in 0..4 {
            let (sc_lo, _) = scale_min_k4(scales, group * 2);
            let (sc_hi, _) = scale_min_k4(scales, group * 2 + 1);
            let packed = _mm256_loadu_si256(quants.as_ptr().add(group * 32) as *const __m256i);
            let lo = _mm256_and_si256(packed, m0f);
            let hi = _mm256_and_si256(_mm256_srli_epi16(packed, 4), m0f);
            let (w_lo, w_hi) = if let Some(bits) = high_bits {
                let hb_lo = high_bits_per_byte(bits.as_ptr(), 2 * group as u8);
                let hb_hi = high_bits_per_byte(bits.as_ptr(), 2 * group as u8 + 1);
                (_mm256_or_si256(lo, hb_lo), _mm256_or_si256(hi, hb_hi))
            } else {
                (lo, hi)
            };
            let x_lo = _mm256_loadu_si256(qs.as_ptr().add(b * 256 + group * 64) as *const __m256i);
            let x_hi =
                _mm256_loadu_si256(qs.as_ptr().add(b * 256 + group * 64 + 32) as *const __m256i);
            let s_lo = dot32(w_lo, x_lo);
            let s_hi = dot32(w_hi, x_hi);
            // Exact i32: products are bounded (|s| <= 4*31*127, sc <= 63).
            let term = _mm256_add_epi32(
                _mm256_mullo_epi32(_mm256_set1_epi32(sc_lo as i32), s_lo),
                _mm256_mullo_epi32(_mm256_set1_epi32(sc_hi as i32), s_hi),
            );
            sumi = _mm256_add_epi32(sumi, term);
        }
        acc = fma_lanes(acc, d, sumi);
        // Paired bsums give each 32-wide sub-block's Q8 sum (scalar, exact).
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
    let mut acc_lanes = [0_f32; 8];
    _mm256_storeu_ps(acc_lanes.as_mut_ptr(), acc);
    Ok(if ggml_type == 12 {
        super::hsum8(acc_lanes) + ((acc_m[0] + acc_m[2]) + (acc_m[1] + acc_m[3]))
    } else {
        super::hsum8(acc_lanes) + summs
    })
}

/// One 32-element Q3_K group, mirroring ggml's AVX2 kernel: the 2 low
/// bits from `qs` and the sign bit from `hmask` (unset → -4) are dotted
/// with Q8 in separate `maddubs` passes and subtracted, then `madd` folds
/// pairs into i32 lanes scaled by the group's two 16-wide sub-scales.
///
/// SAFETY: caller guarantees AVX2+FMA; `quants`/`hbits`/`x` are the block's
/// slices; `sc` holds `[sc0, sc1]` for the group's two sub-blocks.
#[target_feature(enable = "avx2")]
unsafe fn q3k_group<const G: i32, const SHIFT: i32>(
    hbits: __m256i,
    quants: &[u8],
    x: __m256i,
    sc: [i16; 2],
    sumi: __m256i,
) -> __m256i {
    let m3 = _mm256_set1_epi8(3);
    let q3bits = _mm256_loadu_si256(quants.as_ptr().add((G / 4) as usize * 32) as *const __m256i);
    let q3l = _mm256_and_si256(_mm256_srli_epi16::<SHIFT>(q3bits), m3);
    let masked = _mm256_andnot_si256(hbits, _mm256_slli_epi16::<G>(_mm256_set1_epi8(1)));
    let q3h = _mm256_slli_epi16::<2>(_mm256_srli_epi16::<G>(masked));
    let q8s = _mm256_maddubs_epi16(q3h, x);
    let mut p16 = _mm256_maddubs_epi16(q3l, x);
    p16 = _mm256_sub_epi16(p16, q8s);
    let sg = _mm256_set_epi16(
        sc[1], sc[1], sc[1], sc[1], sc[1], sc[1], sc[1], sc[1], sc[0], sc[0], sc[0], sc[0], sc[0],
        sc[0], sc[0], sc[0],
    );
    _mm256_add_epi32(sumi, _mm256_madd_epi16(sg, p16))
}

/// AVX2+FMA row dot for Q3_K super-blocks — same i32 lane partition as
/// the scalar `dot_q3k_row_scalar`.
///
/// SAFETY: requires AVX2+FMA (via [`available`]). Lengths were validated.
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_q3k_row(encoded: &[u8], qs: &[i8], d8: &[f32]) -> Result<f32, String> {
    let mut acc = _mm256_setzero_ps();
    for (b, block) in encoded.as_chunks::<110>().0.iter().enumerate() {
        let d = d8[b] * finite_half_simd(&block[108..110])?;
        let hbits = _mm256_loadu_si256(block.as_ptr() as *const __m256i);
        let quants = &block[32..96];
        let scales = super::q3k_scales(&block[96..108]);
        let mut sumi = _mm256_setzero_si256();
        macro_rules! group {
            ($g:literal, $shift:literal) => {{
                let x = _mm256_loadu_si256(qs.as_ptr().add(b * 256 + $g * 32) as *const __m256i);
                let sc = [scales[2 * $g] as i16, scales[2 * $g + 1] as i16];
                sumi = q3k_group::<$g, $shift>(hbits, quants, x, sc, sumi);
            }};
        }
        group!(0, 0);
        group!(1, 2);
        group!(2, 4);
        group!(3, 6);
        group!(4, 0);
        group!(5, 2);
        group!(6, 4);
        group!(7, 6);
        acc = fma_lanes(acc, d, sumi);
    }
    let mut acc_lanes = [0_f32; 8];
    _mm256_storeu_ps(acc_lanes.as_mut_ptr(), acc);
    Ok(super::hsum8(acc_lanes))
}

/// One 32-element Q6_K group: the unsigned 6-bit weight (low nibble or
/// high nibble of `ql`, plus 2 bits of `qh`) dots Q8 via `maddubs` — the
/// -32 offset is not applied here but once per block through bsums.
///
/// SAFETY: caller guarantees AVX2+FMA and valid block slices.
#[target_feature(enable = "avx2")]
unsafe fn q6k_group<const J: usize, const K: i32>(
    ql: &[u8],
    qh: &[u8],
    x: __m256i,
    sc: [i16; 2],
    sumi: __m256i,
) -> __m256i {
    let m3 = _mm256_set1_epi8(3);
    let m15 = _mm256_set1_epi8(15);
    let qhbits = _mm256_loadu_si256(qh.as_ptr().add(J * 32) as *const __m256i);
    let q4bits =
        _mm256_loadu_si256(ql.as_ptr().add(J * 64 + (K % 2) as usize * 32) as *const __m256i);
    let lo = if K < 2 {
        _mm256_and_si256(q4bits, m15)
    } else {
        _mm256_and_si256(_mm256_srli_epi16::<4>(q4bits), m15)
    };
    let hi = match K {
        0 => _mm256_slli_epi16::<4>(_mm256_and_si256(qhbits, m3)),
        1 => _mm256_slli_epi16::<2>(_mm256_and_si256(qhbits, _mm256_set1_epi8(12))),
        2 => _mm256_and_si256(qhbits, _mm256_set1_epi8(48)),
        _ => _mm256_srli_epi16::<2>(_mm256_and_si256(qhbits, _mm256_set1_epi8(-64))),
    };
    let w = _mm256_or_si256(lo, hi);
    let sg = _mm256_set_epi16(
        sc[1], sc[1], sc[1], sc[1], sc[1], sc[1], sc[1], sc[1], sc[0], sc[0], sc[0], sc[0], sc[0],
        sc[0], sc[0], sc[0],
    );
    _mm256_add_epi32(sumi, _mm256_madd_epi16(sg, _mm256_maddubs_epi16(w, x)))
}

/// AVX2+FMA row dot for Q6_K super-blocks — same i32 lane partition and
/// per-block bsums offset correction as `dot_q6k_row_scalar`.
///
/// SAFETY: requires AVX2+FMA (via [`available`]). Lengths were validated.
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_q6k_row(encoded: &[u8], qs: &[i8], d8: &[f32], bsums: &[i32]) -> Result<f32, String> {
    let mut acc = _mm256_setzero_ps();
    for (b, block) in encoded.as_chunks::<210>().0.iter().enumerate() {
        let d = d8[b] * finite_half_simd(&block[208..210])?;
        let ql = &block[0..128];
        let qh = &block[128..192];
        let scales = &block[192..208];
        // The -32 offset is returned through bsums (block_q8_K layout:
        // i16 sums per 16-wide sub-block), exactly like the C kernel.
        let mut bs16 = [0_i16; 16];
        for (t, &v) in bs16.iter_mut().zip(&bsums[b * 16..b * 16 + 16]) {
            *t = v as i16;
        }
        let q8sums = _mm256_loadu_si256(bs16.as_ptr() as *const __m256i);
        let sc16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(scales.as_ptr() as *const __m128i));
        let q8sclsub = _mm256_slli_epi32::<5>(_mm256_madd_epi16(q8sums, sc16));
        let mut sumi = _mm256_setzero_si256();
        macro_rules! group {
            ($g:literal, $j:literal, $k:literal) => {{
                let x = _mm256_loadu_si256(qs.as_ptr().add(b * 256 + $g * 32) as *const __m256i);
                let sc = [
                    i16::from(scales[2 * $g] as i8),
                    i16::from(scales[2 * $g + 1] as i8),
                ];
                sumi = q6k_group::<$j, $k>(ql, qh, x, sc, sumi);
            }};
        }
        group!(0, 0, 0);
        group!(1, 0, 1);
        group!(2, 0, 2);
        group!(3, 0, 3);
        group!(4, 1, 0);
        group!(5, 1, 1);
        group!(6, 1, 2);
        group!(7, 1, 3);
        sumi = _mm256_sub_epi32(sumi, q8sclsub);
        acc = fma_lanes(acc, d, sumi);
    }
    let mut acc_lanes = [0_f32; 8];
    _mm256_storeu_ps(acc_lanes.as_mut_ptr(), acc);
    Ok(super::hsum8(acc_lanes))
}

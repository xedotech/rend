//! AVX2+FMA integer dot kernels for the row-window matvec.
//!
//! Each kernel reproduces the pinned ggml b11160 AVX2 lane accounting
//! exactly: per 32-element block, eight i32 lane sums (`lanes[e/4]`), each
//! fused into an f32 lane accumulator via `d.mul_add(lane, acc)`. Integer
//! sums are exact in any order, and every f32 operation keeps the scalar
//! order and rounding, so results are bit-identical to the scalar path.
#![cfg(target_arch = "x86_64")]
use super::{scale_min_k4, IQ4_NL_VALUES};
use std::arch::x86_64::*;

/// AVX2 for the integer work, FMA so `d.mul_add` lowers to one instruction
/// with the same single-rounding as the scalar `f32::mul_add`.
#[inline]
pub fn available() -> bool {
    is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
        && is_x86_feature_detected!("f16c")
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
    // One specialised loop per type: no per-block type dispatch.
    let total = match ggml_type {
        2 => dot_q8_row_typed::<2, 18>(encoded, qs, d8, sums),
        6 => dot_q8_row_typed::<6, 22>(encoded, qs, d8, sums),
        7 => dot_q8_row_typed::<7, 24>(encoded, qs, d8, sums),
        8 => dot_q8_row_typed::<8, 34>(encoded, qs, d8, sums),
        20 => dot_q8_row_typed::<20, 18>(encoded, qs, d8, sums),
        other => return Err(format!("unsupported row-quant kernel {other}")),
    };
    // A non-finite block scale always makes the row total non-finite (an
    // infinite scale times a zero lane is NaN), so one check per row
    // replaces the per-block check without missing a corrupt scale.
    if total.is_finite() {
        Ok(total)
    } else {
        Err("non-finite quantization scale".into())
    }
}

/// Four rows of the same tensor against one Q8 activation in one pass.
/// Each row's blocks are visited in order with its own accumulators, so
/// every row's result is bit-identical to [`dot_q8_row`]; sharing the
/// activation loads and running four independent FMA chains is the speed.
/// Returns `None` for types without a multi-row kernel (callers then use
/// the single-row path).
///
/// SAFETY: requires AVX2+FMA+F16C (via [`available`]); every row holds the
/// same whole number of blocks matching `qs`/`d8`/`sums`.
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
pub(super) unsafe fn dot_q8_rows4(
    rows: [&[u8]; 4],
    ggml_type: u32,
    qs: &[i8],
    d8: &[f32],
    sums: &[f32],
) -> Option<Result<[f32; 4], String>> {
    let totals = match ggml_type {
        2 => dot_q8_rows4_typed::<2, 18>(rows, qs, d8),
        6 => dot_q8_rows4_typed::<6, 22>(rows, qs, d8),
        8 => dot_q8_rows4_typed::<8, 34>(rows, qs, d8),
        20 => dot_q8_rows4_typed::<20, 18>(rows, qs, d8),
        _ => return None,
    };
    let _ = sums;
    Some(if totals.iter().all(|t| t.is_finite()) {
        Ok(totals)
    } else {
        Err("non-finite quantization scale".into())
    })
}

/// SAFETY: see [`dot_q8_rows4`]; not used for Q5_1 (its min term).
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
#[inline]
unsafe fn dot_q8_rows4_typed<const T: u32, const BB: usize>(
    rows: [&[u8]; 4],
    qs: &[i8],
    d8: &[f32],
) -> [f32; 4] {
    let blocks = rows[0].len() / BB;
    let mut acc = [_mm256_setzero_ps(); 4];
    let mut acc_odd = [_mm256_setzero_ps(); 4];
    if T == 20 {
        // IQ4_NL: table loaded once; blocks taken in pairs so the even/odd
        // accumulators (the scalar path's order) need no per-block branch.
        // The table in both 128-bit halves, so one 256-bit shuffle decodes
        // all 32 nibbles (low nibbles -> elements 0..16, high -> 16..32).
        let lut =
            _mm256_broadcastsi128_si256(_mm_loadu_si128(IQ4_NL_VALUES.as_ptr() as *const __m128i));
        let m0f = _mm256_set1_epi8(0x0f);
        let iq4 = |block: *const u8| -> __m256i {
            let packed = _mm_loadu_si128(block.add(2) as *const __m128i);
            let both = _mm256_set_m128i(_mm_srli_epi16(packed, 4), packed);
            _mm256_shuffle_epi8(lut, _mm256_and_si256(both, m0f))
        };
        // The f16 scale goes straight from memory into the vector unit.
        let scale = |block: *const u8| _mm_cvtss_f32(_mm_cvtph_ps(_mm_loadu_si16(block)));
        let mut b = 0;
        while b + 1 < blocks {
            let x0 = _mm256_loadu_si256(qs.as_ptr().add(b * 32) as *const __m256i);
            let x1 = _mm256_loadu_si256(qs.as_ptr().add(b * 32 + 32) as *const __m256i);
            let (dx0, dx1) = (*d8.get_unchecked(b), *d8.get_unchecked(b + 1));
            for r in 0..4 {
                let p0 = rows[r].as_ptr().add(b * BB);
                let p1 = p0.add(BB);
                acc[r] = fma_lanes(acc[r], scale(p0) * dx0, dot32(iq4(p0), x0));
                acc_odd[r] = fma_lanes(acc_odd[r], scale(p1) * dx1, dot32(iq4(p1), x1));
            }
            b += 2;
        }
        if b < blocks {
            let x0 = _mm256_loadu_si256(qs.as_ptr().add(b * 32) as *const __m256i);
            let dx0 = *d8.get_unchecked(b);
            for r in 0..4 {
                let p0 = rows[r].as_ptr().add(b * BB);
                acc[r] = fma_lanes(acc[r], scale(p0) * dx0, dot32(iq4(p0), x0));
            }
        }
    } else {
        for b in 0..blocks {
            let x = _mm256_loadu_si256(qs.as_ptr().add(b * 32) as *const __m256i);
            let dx = *d8.get_unchecked(b);
            for r in 0..4 {
                let block = std::slice::from_raw_parts(rows[r].as_ptr().add(b * BB), BB);
                let d = half(u16::from_le_bytes([block[0], block[1]])) * dx;
                acc[r] = fma_lanes(acc[r], d, dot32(decode32(block, T), x));
            }
        }
    }
    let mut out = [0_f32; 4];
    for r in 0..4 {
        let mut lanes = [0_f32; 8];
        _mm256_storeu_ps(lanes.as_mut_ptr(), acc[r]);
        out[r] = if T == 20 {
            let mut odd = [0_f32; 8];
            _mm256_storeu_ps(odd.as_mut_ptr(), acc_odd[r]);
            for (a, o) in lanes.iter_mut().zip(&odd) {
                *a += o;
            }
            super::hsum8(lanes)
        } else {
            super::hsum8(lanes)
        };
    }
    out
}

/// All eight 6-bit scales and mins of a Q4_K/Q5_K super-block at once
/// (ggml's mask trick), identical to calling `scale_min_k4` for 0..8.
#[inline]
pub(super) fn unpack_scales_mins(scales: &[u8]) -> ([u8; 8], [u8; 8]) {
    const KMASK1: u32 = 0x3f3f_3f3f;
    const KMASK2: u32 = 0x0f0f_0f0f;
    const KMASK3: u32 = 0x0303_0303;
    let word =
        |i: usize| u32::from_le_bytes([scales[i], scales[i + 1], scales[i + 2], scales[i + 3]]);
    let (u0, u1, u2) = (word(0), word(4), word(8));
    let sc_lo = u0 & KMASK1;
    let sc_hi = (u2 & KMASK2) | (((u0 >> 6) & KMASK3) << 4);
    let mn_lo = u1 & KMASK1;
    let mn_hi = ((u2 >> 4) & KMASK2) | (((u1 >> 6) & KMASK3) << 4);
    let mut sc = [0_u8; 8];
    let mut mn = [0_u8; 8];
    sc[..4].copy_from_slice(&sc_lo.to_le_bytes());
    sc[4..].copy_from_slice(&sc_hi.to_le_bytes());
    mn[..4].copy_from_slice(&mn_lo.to_le_bytes());
    mn[4..].copy_from_slice(&mn_hi.to_le_bytes());
    (sc, mn)
}

/// Four Q4_K (`Q5 = false`) or Q5_K (`Q5 = true`) rows against one Q8_K
/// activation. Per row, the same exact i32 lane sums and the same f32
/// operation order as [`dot_q45k_row`], so results are bit-identical;
/// the activation loads and the per-block activation pair sums are shared.
///
/// SAFETY: requires AVX2+FMA+F16C; every row holds the same whole number
/// of `BB`-byte blocks matching `qs`/`d8`/`bsums`.
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_q45k_rows4<const Q5: bool, const BB: usize>(
    rows: [&[u8]; 4],
    qs: &[i8],
    d8: &[f32],
    bsums: &[i32],
) -> [f32; 4] {
    let blocks = rows[0].len() / BB;
    let m0f = _mm256_set1_epi8(0x0f);
    let mut acc = [_mm256_setzero_ps(); 4];
    let mut acc_m = [[0_f32; 4]; 4];
    let mut summs = [0_f32; 4];
    for b in 0..blocks {
        let db = *d8.get_unchecked(b);
        let bs = bsums.get_unchecked(b * 16..b * 16 + 16);
        let mut pair = [0_i32; 8];
        for (sb, p) in pair.iter_mut().enumerate() {
            *p = bs[2 * sb] + bs[2 * sb + 1];
        }
        let mut sc = [[0_i16; 8]; 4];
        let mut d = [0_f32; 4];
        for r in 0..4 {
            let block = rows[r].as_ptr().add(b * BB);
            d[r] = db * half(u16::from_le_bytes([*block, *block.add(1)]));
            let dmin = -db * half(u16::from_le_bytes([*block.add(2), *block.add(3)]));
            let (s, mins) = unpack_scales_mins(std::slice::from_raw_parts(block.add(4), 12));
            for (t, &v) in sc[r].iter_mut().zip(&s) {
                *t = i16::from(v);
            }
            // Paired bsums give each 32-wide sub-block's Q8 sum (exact).
            let mut prod = [0_i32; 4];
            for (k, item) in prod.iter_mut().enumerate() {
                *item += i32::from(mins[2 * k]) * pair[2 * k];
                *item += i32::from(mins[2 * k + 1]) * pair[2 * k + 1];
            }
            if Q5 {
                summs[r] += dmin * ((prod[0] + prod[1]) + (prod[2] + prod[3])) as f32;
            } else {
                for (t, &p) in acc_m[r].iter_mut().zip(&prod) {
                    *t = dmin.mul_add(p as f32, *t);
                }
            }
        }
        let mut sumi = [_mm256_setzero_si256(); 4];
        for group in 0..4 {
            let x = qs.as_ptr().add(b * 256 + group * 64);
            let x_lo = _mm256_loadu_si256(x as *const __m256i);
            let x_hi = _mm256_loadu_si256(x.add(32) as *const __m256i);
            for r in 0..4 {
                let block = rows[r].as_ptr().add(b * BB);
                let quants = block.add(if Q5 { 48 } else { 16 });
                let packed = _mm256_loadu_si256(quants.add(group * 32) as *const __m256i);
                let mut lo = _mm256_and_si256(packed, m0f);
                let mut hi = _mm256_and_si256(_mm256_srli_epi16(packed, 4), m0f);
                if Q5 {
                    let bits = block.add(16);
                    lo = _mm256_or_si256(lo, high_bits_per_byte(bits, 2 * group as u8));
                    hi = _mm256_or_si256(hi, high_bits_per_byte(bits, 2 * group as u8 + 1));
                }
                let p_lo = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(lo, x_lo),
                    _mm256_set1_epi16(sc[r][2 * group]),
                );
                let p_hi = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(hi, x_hi),
                    _mm256_set1_epi16(sc[r][2 * group + 1]),
                );
                sumi[r] = _mm256_add_epi32(sumi[r], _mm256_add_epi32(p_lo, p_hi));
            }
        }
        for r in 0..4 {
            acc[r] = fma_lanes(acc[r], d[r], sumi[r]);
        }
    }
    let mut out = [0_f32; 4];
    for r in 0..4 {
        let mut lanes = [0_f32; 8];
        _mm256_storeu_ps(lanes.as_mut_ptr(), acc[r]);
        out[r] = if Q5 {
            super::hsum8(lanes) + summs[r]
        } else {
            super::hsum8(lanes) + ((acc_m[r][0] + acc_m[r][2]) + (acc_m[r][1] + acc_m[r][3]))
        };
    }
    out
}

/// Four rows against one Q8_K activation; `None` for types without a
/// multi-row kernel.
///
/// SAFETY: as [`dot_q45k_rows4`].
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
pub(super) unsafe fn dot_q8k_rows4(
    rows: [&[u8]; 4],
    ggml_type: u32,
    qs: &[i8],
    d8: &[f32],
    bsums: &[i32],
) -> Option<Result<[f32; 4], String>> {
    let totals = match ggml_type {
        11 => dot_q3k_rows4(rows, qs, d8),
        12 => dot_q45k_rows4::<false, 144>(rows, qs, d8, bsums),
        13 => dot_q45k_rows4::<true, 176>(rows, qs, d8, bsums),
        14 => dot_q6k_rows4(rows, qs, d8, bsums),
        _ => return None,
    };
    Some(if totals.iter().all(|t| t.is_finite()) {
        Ok(totals)
    } else {
        Err("non-finite quantization scale".into())
    })
}

/// f16 -> f32 with the F16C instruction; exact for every finite half,
/// identical to the software `f16_to_f32`.
///
/// SAFETY: requires F16C (via [`available`]).
#[target_feature(enable = "f16c")]
#[inline]
unsafe fn half(bits: u16) -> f32 {
    _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(bits))))
}

/// The per-type body of [`dot_q8_row`]: same lane order and roundings as
/// the scalar loop, so results stay bit-identical.
///
/// SAFETY: requires AVX2+FMA+F16C; `encoded` holds whole `BB`-byte blocks
/// matching `qs`/`d8`/`sums` (validated by the caller).
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
#[inline]
unsafe fn dot_q8_row_typed<const T: u32, const BB: usize>(
    encoded: &[u8],
    qs: &[i8],
    d8: &[f32],
    sums: &[f32],
) -> f32 {
    let blocks = encoded.len() / BB;
    let base = encoded.as_ptr();
    let mut acc = _mm256_setzero_ps();
    let mut acc_odd = _mm256_setzero_ps();
    let mut summs = 0_f32;
    // One block's scale and eight i32 lane sums.
    // SAFETY (closure body): callers pass b < blocks.
    let term = |b: usize| -> (f32, __m256i) {
        let block = std::slice::from_raw_parts(base.add(b * BB), BB);
        let d_w = half(u16::from_le_bytes([block[0], block[1]]));
        let w = decode32(block, T);
        let x = _mm256_loadu_si256(qs.as_ptr().add(b * 32) as *const __m256i);
        (d_w * *d8.get_unchecked(b), dot32(w, x))
    };
    if T == 20 {
        // iq4_nl keeps two alternating accumulators, like the scalar path;
        // stepping in pairs drops the per-block branch and lets the two
        // independent FMA chains overlap.
        let mut b = 0;
        while b + 1 < blocks {
            let (d0, l0) = term(b);
            let (d1, l1) = term(b + 1);
            acc = fma_lanes(acc, d0, l0);
            acc_odd = fma_lanes(acc_odd, d1, l1);
            b += 2;
        }
        if b < blocks {
            let (d0, l0) = term(b);
            acc = fma_lanes(acc, d0, l0);
        }
    } else {
        for b in 0..blocks {
            let (d, lanes) = term(b);
            acc = fma_lanes(acc, d, lanes);
            if T == 7 {
                let block = base.add(b * BB);
                summs += half(u16::from_le_bytes([*block.add(2), *block.add(3)]))
                    * *sums.get_unchecked(b);
            }
        }
    }
    let mut acc_lanes = [0_f32; 8];
    let mut odd_lanes = [0_f32; 8];
    _mm256_storeu_ps(acc_lanes.as_mut_ptr(), acc);
    _mm256_storeu_ps(odd_lanes.as_mut_ptr(), acc_odd);
    let total = if T == 20 {
        let mut merged = [0_f32; 8];
        for (m, (a, o)) in merged.iter_mut().zip(acc_lanes.iter().zip(&odd_lanes)) {
            *m = a + o;
        }
        super::hsum8(merged)
    } else {
        super::hsum8(acc_lanes)
    };
    if T == 7 {
        total + summs
    } else {
        total
    }
}

/// AVX2+FMA row dot for the Q4_K/Q5_K super-block types.
/// Bit-identical to `dot_q8k_row`'s scalar loop.
///
/// SAFETY: requires AVX2+FMA (via [`available`]). Lengths were already
/// validated by the caller.
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
pub(super) unsafe fn dot_q8k_row(
    encoded: &[u8],
    ggml_type: u32,
    qs: &[i8],
    d8: &[f32],
    bsums: &[i32],
) -> Result<f32, String> {
    let total = match ggml_type {
        11 => dot_q3k_row(encoded, qs, d8),
        12 => dot_q45k_row::<false, 144>(encoded, qs, d8, bsums),
        13 => dot_q45k_row::<true, 176>(encoded, qs, d8, bsums),
        14 => dot_q6k_row(encoded, qs, d8, bsums),
        other => return Err(format!("unsupported super-block kernel {other}")),
    };
    // See `dot_q8_row`: one check per row catches any non-finite scale.
    if total.is_finite() {
        Ok(total)
    } else {
        Err("non-finite quantization scale".into())
    }
}

/// Q4_K (`Q5 = false`) and Q5_K (`Q5 = true`) super-blocks. The weights
/// are unsigned (0..15 or 0..31), so `maddubs` takes them directly and the
/// group scale folds in through `madd_epi16`, as in ggml's kernel. Each i32
/// lane is the same exact sum `sc * (w0x0 + w1x1 + w2x2 + w3x3)` the
/// scalar loop forms, so results stay bit-identical.
///
/// SAFETY: requires AVX2+FMA+F16C; `encoded` holds whole `BB`-byte blocks.
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
#[inline]
unsafe fn dot_q45k_row<const Q5: bool, const BB: usize>(
    encoded: &[u8],
    qs: &[i8],
    d8: &[f32],
    bsums: &[i32],
) -> f32 {
    let mut acc = _mm256_setzero_ps();
    let mut acc_m = [0_f32; 4];
    let mut summs = 0_f32;
    let m0f = _mm256_set1_epi8(0x0f);
    let blocks = encoded.len() / BB;
    for b in 0..blocks {
        // SAFETY: b < blocks.
        let block = std::slice::from_raw_parts(encoded.as_ptr().add(b * BB), BB);
        let db = *d8.get_unchecked(b);
        let d = db * half(u16::from_le_bytes([block[0], block[1]]));
        let dmin = -db * half(u16::from_le_bytes([block[2], block[3]]));
        let scales = &block[4..16];
        let quants = if Q5 { &block[48..176] } else { &block[16..144] };
        let mut sc = [0_i16; 8];
        let mut mins = [0_i32; 8];
        for (j, (s, m)) in sc.iter_mut().zip(mins.iter_mut()).enumerate() {
            let (scale, min) = scale_min_k4(scales, j);
            *s = scale as i16;
            *m = min as i32;
        }
        let mut sumi = _mm256_setzero_si256();
        for group in 0..4 {
            let packed = _mm256_loadu_si256(quants.as_ptr().add(group * 32) as *const __m256i);
            let mut lo = _mm256_and_si256(packed, m0f);
            let mut hi = _mm256_and_si256(_mm256_srli_epi16(packed, 4), m0f);
            if Q5 {
                let bits = block.as_ptr().add(16);
                lo = _mm256_or_si256(lo, high_bits_per_byte(bits, 2 * group as u8));
                hi = _mm256_or_si256(hi, high_bits_per_byte(bits, 2 * group as u8 + 1));
            }
            let x = qs.as_ptr().add(b * 256 + group * 64);
            let x_lo = _mm256_loadu_si256(x as *const __m256i);
            let x_hi = _mm256_loadu_si256(x.add(32) as *const __m256i);
            // |pair| <= 2*31*127, inside i16; times sc <= 63 fits i32.
            let p_lo = _mm256_madd_epi16(
                _mm256_maddubs_epi16(lo, x_lo),
                _mm256_set1_epi16(sc[2 * group]),
            );
            let p_hi = _mm256_madd_epi16(
                _mm256_maddubs_epi16(hi, x_hi),
                _mm256_set1_epi16(sc[2 * group + 1]),
            );
            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p_lo, p_hi));
        }
        acc = fma_lanes(acc, d, sumi);
        // Paired bsums give each 32-wide sub-block's Q8 sum (scalar, exact).
        let bs = bsums.get_unchecked(b * 16..b * 16 + 16);
        let mut prod = [0_i32; 4];
        for (k, item) in prod.iter_mut().enumerate() {
            for half in 0..2 {
                let sb = 2 * k + half;
                *item += mins[sb] * (bs[2 * sb] + bs[2 * sb + 1]);
            }
        }
        if Q5 {
            summs += dmin * ((prod[0] + prod[1]) + (prod[2] + prod[3])) as f32;
        } else {
            for (t, &p) in acc_m.iter_mut().zip(&prod) {
                *t = dmin.mul_add(p as f32, *t);
            }
        }
    }
    let mut acc_lanes = [0_f32; 8];
    _mm256_storeu_ps(acc_lanes.as_mut_ptr(), acc);
    if Q5 {
        super::hsum8(acc_lanes) + summs
    } else {
        super::hsum8(acc_lanes) + ((acc_m[0] + acc_m[2]) + (acc_m[1] + acc_m[3]))
    }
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
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_q3k_row(encoded: &[u8], qs: &[i8], d8: &[f32]) -> f32 {
    let mut acc = _mm256_setzero_ps();
    for (b, block) in encoded.as_chunks::<110>().0.iter().enumerate() {
        let d = d8[b] * half(u16::from_le_bytes([block[108], block[109]]));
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
    super::hsum8(acc_lanes)
}

/// Four Q3_K rows against one Q8_K activation: each row runs exactly the
/// [`dot_q3k_row`] sequence; the eight activation group loads are shared.
///
/// SAFETY: as [`dot_q3k_row`], for four rows of equal validated width.
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_q3k_rows4(rows: [&[u8]; 4], qs: &[i8], d8: &[f32]) -> [f32; 4] {
    let blocks = rows[0].len() / 110;
    let mut acc = [_mm256_setzero_ps(); 4];
    for (b, &db) in d8.iter().enumerate().take(blocks) {
        let blk = |r: usize| std::slice::from_raw_parts(rows[r].as_ptr().add(b * 110), 110);
        let blks = [blk(0), blk(1), blk(2), blk(3)];
        let mut hbits = [_mm256_setzero_si256(); 4];
        let mut scales = [[0_i32; 16]; 4];
        let mut d = [0_f32; 4];
        for r in 0..4 {
            d[r] = db * half(u16::from_le_bytes([blks[r][108], blks[r][109]]));
            hbits[r] = _mm256_loadu_si256(blks[r].as_ptr() as *const __m256i);
            scales[r] = super::q3k_scales(&blks[r][96..108]);
        }
        let mut sumi = [_mm256_setzero_si256(); 4];
        macro_rules! group {
            ($g:literal, $shift:literal) => {{
                let x = _mm256_loadu_si256(qs.as_ptr().add(b * 256 + $g * 32) as *const __m256i);
                for r in 0..4 {
                    let sc = [scales[r][2 * $g] as i16, scales[r][2 * $g + 1] as i16];
                    sumi[r] = q3k_group::<$g, $shift>(hbits[r], &blks[r][32..96], x, sc, sumi[r]);
                }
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
        for r in 0..4 {
            acc[r] = fma_lanes(acc[r], d[r], sumi[r]);
        }
    }
    let mut out = [0_f32; 4];
    for r in 0..4 {
        let mut lanes = [0_f32; 8];
        _mm256_storeu_ps(lanes.as_mut_ptr(), acc[r]);
        out[r] = super::hsum8(lanes);
    }
    out
}

/// Four Q6_K rows against one Q8_K activation: each row runs exactly the
/// [`dot_q6k_row`] sequence; activation loads and block sums are shared.
///
/// SAFETY: as [`dot_q6k_row`], for four rows of equal validated width.
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_q6k_rows4(rows: [&[u8]; 4], qs: &[i8], d8: &[f32], bsums: &[i32]) -> [f32; 4] {
    let blocks = rows[0].len() / 210;
    let mut acc = [_mm256_setzero_ps(); 4];
    for (b, &db) in d8.iter().enumerate().take(blocks) {
        let blk = |r: usize| std::slice::from_raw_parts(rows[r].as_ptr().add(b * 210), 210);
        let blks = [blk(0), blk(1), blk(2), blk(3)];
        let mut bs16 = [0_i16; 16];
        for (t, &v) in bs16.iter_mut().zip(&bsums[b * 16..b * 16 + 16]) {
            *t = v as i16;
        }
        let q8sums = _mm256_loadu_si256(bs16.as_ptr() as *const __m256i);
        let mut d = [0_f32; 4];
        let mut sub = [_mm256_setzero_si256(); 4];
        for r in 0..4 {
            d[r] = db * half(u16::from_le_bytes([blks[r][208], blks[r][209]]));
            let sc16 =
                _mm256_cvtepi8_epi16(_mm_loadu_si128(blks[r][192..208].as_ptr() as *const __m128i));
            sub[r] = _mm256_slli_epi32::<5>(_mm256_madd_epi16(q8sums, sc16));
        }
        let mut sumi = [_mm256_setzero_si256(); 4];
        macro_rules! group {
            ($g:literal, $j:literal, $k:literal) => {{
                let x = _mm256_loadu_si256(qs.as_ptr().add(b * 256 + $g * 32) as *const __m256i);
                for r in 0..4 {
                    let scales = &blks[r][192..208];
                    let sc = [
                        i16::from(scales[2 * $g] as i8),
                        i16::from(scales[2 * $g + 1] as i8),
                    ];
                    sumi[r] =
                        q6k_group::<$j, $k>(&blks[r][0..128], &blks[r][128..192], x, sc, sumi[r]);
                }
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
        for r in 0..4 {
            acc[r] = fma_lanes(acc[r], d[r], _mm256_sub_epi32(sumi[r], sub[r]));
        }
    }
    let mut out = [0_f32; 4];
    for r in 0..4 {
        let mut lanes = [0_f32; 8];
        _mm256_storeu_ps(lanes.as_mut_ptr(), acc[r]);
        out[r] = super::hsum8(lanes);
    }
    out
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
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_q6k_row(encoded: &[u8], qs: &[i8], d8: &[f32], bsums: &[i32]) -> f32 {
    let mut acc = _mm256_setzero_ps();
    for (b, block) in encoded.as_chunks::<210>().0.iter().enumerate() {
        let d = d8[b] * half(u16::from_le_bytes([block[208], block[209]]));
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
    super::hsum8(acc_lanes)
}

//! SIMD vocabulary of the 16-bit back end (raster_fixed.rs, ssao_fixed.rs): the
//! handful of int16 operations every target has to provide. Everything is built on
//! the rounding Q15 multiply (vpmulhrsw / sqrdmulh / q15mulr_sat) and saturating adds.

use crate::draw::F32x4;

pub use arch::*;

/// One int16 vector: 8 pixels of one row (NEON, wasm) or of two rows (AVX2), so a
/// block is always 8 columns wide whatever the lane count. Also carries packed
/// pixels and bytes; the operation names say how the bits are read. Lane masks are
/// 0 / -1.
#[derive(Clone, Copy)]
pub struct V(Raw);

pub const LANES: usize = size_of::<V>() / 2;
pub const BLOCK_W: usize = 8;
pub const BLOCK_H: usize = 8;
pub const VEC_ROWS: usize = LANES / BLOCK_W;

/// Two-operand operations that map straight onto one intrinsic.
macro_rules! binary {
    ($($name:ident = $intrinsic:ident;)*) => { $(
        #[inline(always)]
        #[allow(unused_unsafe)]
        pub fn $name(a: V, b: V) -> V {
            // SAFETY: the target feature is enabled for the whole build (cfg on `arch`).
            unsafe { V($intrinsic(a.0, b.0)) }
        }
    )* };
}

#[cfg(not(any(target_feature = "avx2", target_arch = "aarch64", target_feature = "simd128")))]
compile_error!("the int16 back end needs AVX2, NEON or wasm simd128");

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
mod arch {
    use super::{F32x4, V};
    use std::arch::x86_64::*;

    pub type Raw = __m256i;

    binary! {
        add = _mm256_add_epi16;
        sub = _mm256_sub_epi16;
        mul = _mm256_mullo_epi16;
        adds = _mm256_adds_epi16;
        subs = _mm256_subs_epi16;
        adds_u8 = _mm256_adds_epu8;
        mulq15 = _mm256_mulhrs_epi16;
        mulhi_u16 = _mm256_mulhi_epu16;
        min = _mm256_min_epi16;
        max = _mm256_max_epi16;
        min_u16 = _mm256_min_epu16;
        and = _mm256_and_si256;
        or = _mm256_or_si256;
        xor = _mm256_xor_si256;
        andnot = _mm256_andnot_si256;
        eq = _mm256_cmpeq_epi16;
        gt = _mm256_cmpgt_epi16;
    }
    /// Unsigned a <= b: saturating a - b is zero.
    #[inline(always)]
    pub fn le_u16(a: V, b: V) -> V {
        unsafe { V(_mm256_cmpeq_epi16(_mm256_subs_epu16(a.0, b.0), _mm256_setzero_si256())) }
    }
    #[inline(always)]
    pub fn set16(v: i32) -> V {
        unsafe { V(_mm256_set1_epi16(v as i16)) }
    }
    #[inline(always)]
    pub fn set32(v: u32) -> V {
        unsafe { V(_mm256_set1_epi32(v as i32)) }
    }
    #[inline(always)]
    pub fn abs(a: V) -> V {
        unsafe { V(_mm256_abs_epi16(a.0)) }
    }
    #[inline(always)]
    pub fn shl<const N: i32>(a: V) -> V {
        unsafe { V(_mm256_slli_epi16::<N>(a.0)) }
    }
    #[inline(always)]
    pub fn shr<const N: i32>(a: V) -> V {
        unsafe { V(_mm256_srai_epi16::<N>(a.0)) }
    }
    #[inline(always)]
    pub fn shr_u16<const N: i32>(a: V) -> V {
        unsafe { V(_mm256_srli_epi16::<N>(a.0)) }
    }
    #[inline(always)]
    pub fn select(mask: V, yes: V, no: V) -> V {
        unsafe { V(_mm256_blendv_epi8(no.0, yes.0, mask.0)) }
    }
    /// One bit per lane of a mask.
    #[inline(always)]
    pub fn lane_bits(mask: V) -> u32 {
        unsafe {
            let bytes = _mm_packs_epi16(_mm256_castsi256_si128(mask.0), _mm256_extracti128_si256::<1>(mask.0));
            _mm_movemask_epi8(bytes) as u32
        }
    }
    /// Even / odd 32- or 16-bit elements of `lo` then `hi`.
    #[inline(always)]
    pub fn even32(lo: V, hi: V) -> V {
        unsafe {
            let s = _mm256_shuffle_ps::<0x88>(_mm256_castsi256_ps(lo.0), _mm256_castsi256_ps(hi.0));
            V(_mm256_permute4x64_epi64::<0xd8>(_mm256_castps_si256(s)))
        }
    }
    #[inline(always)]
    pub fn odd32(lo: V, hi: V) -> V {
        unsafe {
            let s = _mm256_shuffle_ps::<0xdd>(_mm256_castsi256_ps(lo.0), _mm256_castsi256_ps(hi.0));
            V(_mm256_permute4x64_epi64::<0xd8>(_mm256_castps_si256(s)))
        }
    }
    #[inline(always)]
    pub fn even16(lo: V, hi: V) -> V {
        unsafe {
            let low = _mm256_set1_epi32(0xffff);
            let p = _mm256_packus_epi32(_mm256_and_si256(lo.0, low), _mm256_and_si256(hi.0, low));
            V(_mm256_permute4x64_epi64::<0xd8>(p))
        }
    }
    #[inline(always)]
    pub fn odd16(lo: V, hi: V) -> V {
        unsafe {
            let p = _mm256_packus_epi32(_mm256_srli_epi32::<16>(lo.0), _mm256_srli_epi32::<16>(hi.0));
            V(_mm256_permute4x64_epi64::<0xd8>(p))
        }
    }
    /// Interleave the lower / upper halves of `a` and `b`.
    #[inline(always)]
    pub fn zip_lo16(a: V, b: V) -> V {
        unsafe {
            V(_mm256_permute2x128_si256::<0x20>(_mm256_unpacklo_epi16(a.0, b.0), _mm256_unpackhi_epi16(a.0, b.0)))
        }
    }
    #[inline(always)]
    pub fn zip_hi16(a: V, b: V) -> V {
        unsafe {
            V(_mm256_permute2x128_si256::<0x31>(_mm256_unpacklo_epi16(a.0, b.0), _mm256_unpackhi_epi16(a.0, b.0)))
        }
    }
    #[inline(always)]
    pub unsafe fn load(p: *const i16) -> V {
        unsafe { V(_mm256_loadu_si256(p.cast())) }
    }
    #[inline(always)]
    pub unsafe fn store(v: V, p: *mut i16) {
        unsafe { _mm256_storeu_si256(p.cast(), v.0) }
    }
    /// A vector's 8-pixel rows.
    #[inline(always)]
    pub unsafe fn load_rows(row0: *const i16, row1: *const i16) -> V {
        unsafe { V(_mm256_loadu2_m128i(row1.cast(), row0.cast())) }
    }
    #[inline(always)]
    pub unsafe fn store_rows(v: V, row0: *mut i16, row1: *mut i16, both: bool) {
        unsafe {
            _mm_storeu_si128(row0.cast(), _mm256_castsi256_si128(v.0));
            if both {
                _mm_storeu_si128(row1.cast(), _mm256_extracti128_si256::<1>(v.0));
            }
        }
    }
    /// Round to nearest and saturate to int16.
    #[inline(always)]
    pub fn demote(a: F32x4, b: F32x4) -> [[i16; 4]; 2] {
        let mut out = [[0; 4]; 2];
        unsafe {
            let v = _mm_packs_epi32(_mm_cvtps_epi32(a.0), _mm_cvtps_epi32(b.0));
            _mm_storeu_si128(out.as_mut_ptr().cast(), v);
        }
        out
    }
}

#[cfg(target_arch = "aarch64")]
mod arch {
    use super::{F32x4, V};
    use std::arch::aarch64::*;

    pub type Raw = int16x8_t;

    binary! {
        add = vaddq_s16;
        sub = vsubq_s16;
        mul = vmulq_s16;
        adds = vqaddq_s16;
        subs = vqsubq_s16;
        mulq15 = vqrdmulhq_s16;
        min = vminq_s16;
        max = vmaxq_s16;
        and = vandq_s16;
        or = vorrq_s16;
        xor = veorq_s16;
        even16 = vuzp1q_s16;
        odd16 = vuzp2q_s16;
        zip_lo16 = vzip1q_s16;
        zip_hi16 = vzip2q_s16;
    }
    #[inline(always)]
    pub fn andnot(a: V, b: V) -> V {
        unsafe { V(vbicq_s16(b.0, a.0)) }
    }
    #[inline(always)]
    pub fn eq(a: V, b: V) -> V {
        unsafe { V(vreinterpretq_s16_u16(vceqq_s16(a.0, b.0))) }
    }
    #[inline(always)]
    pub fn gt(a: V, b: V) -> V {
        unsafe { V(vreinterpretq_s16_u16(vcgtq_s16(a.0, b.0))) }
    }
    #[inline(always)]
    pub fn le_u16(a: V, b: V) -> V {
        unsafe { V(vreinterpretq_s16_u16(vcleq_u16(vreinterpretq_u16_s16(a.0), vreinterpretq_u16_s16(b.0)))) }
    }
    #[inline(always)]
    pub fn min_u16(a: V, b: V) -> V {
        unsafe { V(vreinterpretq_s16_u16(vminq_u16(vreinterpretq_u16_s16(a.0), vreinterpretq_u16_s16(b.0)))) }
    }
    #[inline(always)]
    pub fn mulhi_u16(a: V, b: V) -> V {
        unsafe {
            let (a, b) = (vreinterpretq_u16_s16(a.0), vreinterpretq_u16_s16(b.0));
            let (lo, hi) = (vmull_u16(vget_low_u16(a), vget_low_u16(b)), vmull_high_u16(a, b));
            V(vuzp2q_s16(vreinterpretq_s16_u32(lo), vreinterpretq_s16_u32(hi)))
        }
    }
    #[inline(always)]
    pub fn adds_u8(a: V, b: V) -> V {
        unsafe { V(vreinterpretq_s16_u8(vqaddq_u8(vreinterpretq_u8_s16(a.0), vreinterpretq_u8_s16(b.0)))) }
    }
    #[inline(always)]
    pub fn set16(v: i32) -> V {
        unsafe { V(vdupq_n_s16(v as i16)) }
    }
    #[inline(always)]
    pub fn set32(v: u32) -> V {
        unsafe { V(vreinterpretq_s16_u32(vdupq_n_u32(v))) }
    }
    #[inline(always)]
    pub fn abs(a: V) -> V {
        unsafe { V(vabsq_s16(a.0)) }
    }
    #[inline(always)]
    pub fn shl<const N: i32>(a: V) -> V {
        unsafe { V(vshlq_n_s16::<N>(a.0)) }
    }
    #[inline(always)]
    pub fn shr<const N: i32>(a: V) -> V {
        unsafe { V(vshrq_n_s16::<N>(a.0)) }
    }
    #[inline(always)]
    pub fn shr_u16<const N: i32>(a: V) -> V {
        unsafe { V(vreinterpretq_s16_u16(vshrq_n_u16::<N>(vreinterpretq_u16_s16(a.0)))) }
    }
    #[inline(always)]
    pub fn select(mask: V, yes: V, no: V) -> V {
        unsafe { V(vbslq_s16(vreinterpretq_u16_s16(mask.0), yes.0, no.0)) }
    }
    /// One bit per lane of a mask.
    #[inline(always)]
    pub fn lane_bits(mask: V) -> u32 {
        const BIT: [i16; 8] = [1, 2, 4, 8, 16, 32, 64, 128];
        unsafe { vaddvq_s16(vandq_s16(mask.0, vld1q_s16(BIT.as_ptr()))) as u32 }
    }
    /// Even / odd 32-bit elements of `lo` then `hi`.
    #[inline(always)]
    pub fn even32(lo: V, hi: V) -> V {
        unsafe { V(vreinterpretq_s16_s32(vuzp1q_s32(vreinterpretq_s32_s16(lo.0), vreinterpretq_s32_s16(hi.0)))) }
    }
    #[inline(always)]
    pub fn odd32(lo: V, hi: V) -> V {
        unsafe { V(vreinterpretq_s16_s32(vuzp2q_s32(vreinterpretq_s32_s16(lo.0), vreinterpretq_s32_s16(hi.0)))) }
    }
    #[inline(always)]
    pub unsafe fn load(p: *const i16) -> V {
        unsafe { V(vld1q_s16(p)) }
    }
    #[inline(always)]
    pub unsafe fn store(v: V, p: *mut i16) {
        unsafe { vst1q_s16(p, v.0) }
    }
    /// A vector's 8-pixel rows: just the first here.
    #[inline(always)]
    pub unsafe fn load_rows(row0: *const i16, _row1: *const i16) -> V {
        unsafe { load(row0) }
    }
    #[inline(always)]
    pub unsafe fn store_rows(v: V, row0: *mut i16, _row1: *mut i16, _both: bool) {
        unsafe { store(v, row0) }
    }
    /// Round to nearest and saturate to int16.
    #[inline(always)]
    pub fn demote(a: F32x4, b: F32x4) -> [[i16; 4]; 2] {
        let mut out = [[0; 4]; 2];
        unsafe {
            let v = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(a.0)), vqmovn_s32(vcvtnq_s32_f32(b.0)));
            vst1q_s16(out.as_mut_ptr().cast(), v);
        }
        out
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod arch {
    use super::{F32x4, V};
    use std::arch::wasm32::*;

    pub type Raw = v128;

    binary! {
        add = i16x8_add;
        sub = i16x8_sub;
        mul = i16x8_mul;
        adds = i16x8_add_sat;
        subs = i16x8_sub_sat;
        adds_u8 = u8x16_add_sat;
        mulq15 = i16x8_q15mulr_sat;
        min = i16x8_min;
        max = i16x8_max;
        min_u16 = u16x8_min;
        and = v128_and;
        or = v128_or;
        xor = v128_xor;
        eq = i16x8_eq;
        gt = i16x8_gt;
        le_u16 = u16x8_le;
    }
    #[inline(always)]
    pub fn andnot(a: V, b: V) -> V {
        V(v128_andnot(b.0, a.0))
    }
    #[inline(always)]
    pub fn mulhi_u16(a: V, b: V) -> V {
        odd16(V(u32x4_extmul_low_u16x8(a.0, b.0)), V(u32x4_extmul_high_u16x8(a.0, b.0)))
    }
    #[inline(always)]
    pub fn set16(v: i32) -> V {
        V(i16x8_splat(v as i16))
    }
    #[inline(always)]
    pub fn set32(v: u32) -> V {
        V(u32x4_splat(v))
    }
    #[inline(always)]
    pub fn abs(a: V) -> V {
        V(i16x8_abs(a.0))
    }
    #[inline(always)]
    pub fn shl<const N: i32>(a: V) -> V {
        V(i16x8_shl(a.0, N as u32))
    }
    #[inline(always)]
    pub fn shr<const N: i32>(a: V) -> V {
        V(i16x8_shr(a.0, N as u32))
    }
    #[inline(always)]
    pub fn shr_u16<const N: i32>(a: V) -> V {
        V(u16x8_shr(a.0, N as u32))
    }
    #[inline(always)]
    pub fn select(mask: V, yes: V, no: V) -> V {
        V(v128_bitselect(yes.0, no.0, mask.0))
    }
    /// One bit per lane of a mask.
    #[inline(always)]
    pub fn lane_bits(mask: V) -> u32 {
        i16x8_bitmask(mask.0) as u32
    }
    /// Even / odd 32- or 16-bit elements of `lo` then `hi`.
    #[inline(always)]
    pub fn even32(lo: V, hi: V) -> V {
        V(i32x4_shuffle::<0, 2, 4, 6>(lo.0, hi.0))
    }
    #[inline(always)]
    pub fn odd32(lo: V, hi: V) -> V {
        V(i32x4_shuffle::<1, 3, 5, 7>(lo.0, hi.0))
    }
    #[inline(always)]
    pub fn even16(lo: V, hi: V) -> V {
        V(i16x8_shuffle::<0, 2, 4, 6, 8, 10, 12, 14>(lo.0, hi.0))
    }
    #[inline(always)]
    pub fn odd16(lo: V, hi: V) -> V {
        V(i16x8_shuffle::<1, 3, 5, 7, 9, 11, 13, 15>(lo.0, hi.0))
    }
    /// Interleave the lower / upper halves of `a` and `b`.
    #[inline(always)]
    pub fn zip_lo16(a: V, b: V) -> V {
        V(i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(a.0, b.0))
    }
    #[inline(always)]
    pub fn zip_hi16(a: V, b: V) -> V {
        V(i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(a.0, b.0))
    }
    #[inline(always)]
    pub unsafe fn load(p: *const i16) -> V {
        unsafe { V(v128_load(p.cast())) }
    }
    #[inline(always)]
    pub unsafe fn store(v: V, p: *mut i16) {
        unsafe { v128_store(p.cast(), v.0) }
    }
    /// A vector's 8-pixel rows: just the first here.
    #[inline(always)]
    pub unsafe fn load_rows(row0: *const i16, _row1: *const i16) -> V {
        unsafe { load(row0) }
    }
    #[inline(always)]
    pub unsafe fn store_rows(v: V, row0: *mut i16, _row1: *mut i16, _both: bool) {
        unsafe { store(v, row0) }
    }
    /// Round to nearest and saturate to int16.
    #[inline(always)]
    pub fn demote(a: F32x4, b: F32x4) -> [[i16; 4]; 2] {
        let round = |v: F32x4| i32x4_trunc_sat_f32x4(f32x4_nearest(v.0));
        let mut out = [[0; 4]; 2];
        unsafe { v128_store(out.as_mut_ptr().cast(), i16x8_narrow_i32x4(round(a), round(b))) };
        out
    }
}

macro_rules! operators {
    ($($trait:ident::$method:ident = $function:ident;)*) => { $(
        impl std::ops::$trait for V {
            type Output = V;
            #[inline(always)]
            fn $method(self, rhs: V) -> V {
                $function(self, rhs)
            }
        }
    )* };
}
operators! {
    Add::add = add;
    Sub::sub = sub;
    BitAnd::bitand = and;
    BitOr::bitor = or;
    BitXor::bitxor = xor;
}

impl Default for V {
    #[inline(always)]
    fn default() -> V {
        zero()
    }
}

#[inline(always)]
pub fn zero() -> V {
    set16(0)
}
/// 0 / -1 from the sign bit.
#[inline(always)]
pub fn sign(a: V) -> V {
    shr::<15>(a)
}
#[inline(always)]
pub const fn round_int(f: f32) -> i32 {
    (f + if f < 0.0 { -0.5 } else { 0.5 }) as i32
}

/// Pointers to the two halves of a vector of 32-bit pixels: the next row (two-row
/// vectors) or columns 4..7 of the same row.
#[inline(always)]
pub unsafe fn halves(row0: *mut u32, row1: *mut u32) -> [*mut u32; 2] {
    unsafe { if VEC_ROWS == 2 { [row0, row1] } else { [row0, row0.add(4)] } }
}
#[inline(always)]
pub unsafe fn blend_rows(mask: V, v: V, row0: *mut i16, row1: *mut i16, both: bool) {
    unsafe { store_rows(select(mask, v, load_rows(row0, row1)), row0, row1, both) }
}

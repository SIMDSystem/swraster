// fixed_simd.odin — SIMD vocabulary of the 16-bit back end (raster_fixed.odin,
// ssao_fixed.odin): a handful of int16 operations built on the rounding Q15
// multiply and saturating adds.

package main

import "base:intrinsics"
import "core:simd"

// ---- Vector shapes ----
// One int16 vector holds 8 pixels of two rows (AVX2) or 8 pixels of one row
// (NEON, wasm), so a block is always 8 columns wide whatever the lane count.
@(private="file")
HAS_AVX2 :: ODIN_ARCH == .amd64 && intrinsics.has_target_feature("avx2")

LANES    :: 16 when HAS_AVX2 else 8
BLOCK_W  :: 8
BLOCK_H  :: 8
VEC_ROWS :: LANES / BLOCK_W

V   :: #simd[LANES]i16
VU  :: #simd[LANES]u16
V32 :: #simd[LANES / 2]u32
F4  :: simd.f32x4

// (a * b + 2^14) >> 15 in one instruction. LLVM does not recognise the widening
// form of it, so each target's intrinsic is named directly.
when HAS_AVX2 {
	@(default_calling_convention="none")
	foreign _ {
		@(link_name="llvm.x86.avx2.pmul.hr.sw")
		mulq15 :: proc(a, b: V) -> V --- // vpmulhrsw
	}
} else when ODIN_ARCH == .amd64 {
	@(default_calling_convention="none")
	foreign _ {
		@(link_name="llvm.x86.ssse3.pmul.hr.sw.128")
		mulq15 :: proc(a, b: V) -> V --- // pmulhrsw
	}
} else when ODIN_ARCH == .arm64 {
	@(default_calling_convention="none")
	foreign _ {
		@(link_name="llvm.aarch64.neon.sqrdmulh.v8i16")
		mulq15 :: proc(a, b: V) -> V --- // sqrdmulh
	}
} else {
	@(default_calling_convention="none")
	foreign _ {
		@(link_name="llvm.wasm.q15mulr.sat.signed")
		mulq15 :: proc(a, b: V) -> V --- // i16x8.q15mulr_sat_s
	}
}

@(fast_math=FAST_MATH)
round_int :: #force_inline proc(f: f32) -> i32 { return i32(f + (f < 0.0 ? -0.5 : 0.5)) }
set16     :: #force_inline proc(v: i32) -> V { return V(i16(v)) }
shl16     :: #force_inline proc(v: V, $n: u16) -> V { return simd.shl_masked(v, VU(n)) }
shr16     :: #force_inline proc(v: V, $n: u16) -> V { return simd.shr_masked(v, VU(n)) }
adds      :: #force_inline proc(a, b: V) -> V { return simd.saturating_add(a, b) }
subs      :: #force_inline proc(a, b: V) -> V { return simd.saturating_sub(a, b) }
clamp16   :: #force_inline proc(v, lo, hi: V) -> V { return simd.min(simd.max(v, lo), hi) }

// Lane masks are int16 vectors of 0 / -1.
gt        :: #force_inline proc(a, b: V) -> V { return transmute(V)simd.lanes_gt(a, b) }
le_u16    :: #force_inline proc(a, b: V) -> V { return transmute(V)simd.lanes_le(transmute(VU)a, transmute(VU)b) }
sign_mask :: #force_inline proc(v: V) -> V { return shr16(v, 15) }
lane_bits :: #force_inline proc(mask: V) -> u32 {
	when LANES == 16 {
		return u32(transmute(u16)simd.extract_msbs(mask))
	} else {
		return u32(transmute(u8)simd.extract_msbs(mask))
	}
}

lane_index   :: #force_inline proc() -> V { return simd.indices(V) }
lane_col     :: #force_inline proc() -> V { return simd.indices(V) & V(7) }        // 0..7 per row
lane_odd_row :: #force_inline proc() -> V { return gt(simd.indices(V), V(7)) }     // -1 on a vector's second row

// ---- Shuffles ----
// Even / odd lanes of `lo` then `hi`; interleave_lo/hi give the first / second
// half of a0 b0 a1 b1 ...
when LANES == 16 {
	even16 :: #force_inline proc(lo, hi: V) -> V { return simd.shuffle(lo, hi, 0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30) }
	odd16  :: #force_inline proc(lo, hi: V) -> V { return simd.shuffle(lo, hi, 1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31) }
	even32 :: #force_inline proc(lo, hi: V32) -> V32 { return simd.shuffle(lo, hi, 0, 2, 4, 6, 8, 10, 12, 14) }
	odd32  :: #force_inline proc(lo, hi: V32) -> V32 { return simd.shuffle(lo, hi, 1, 3, 5, 7, 9, 11, 13, 15) }
	interleave_lo :: #force_inline proc(a, b: V) -> V { return simd.shuffle(a, b, 0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23) }
	interleave_hi :: #force_inline proc(a, b: V) -> V { return simd.shuffle(a, b, 8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31) }
} else {
	even16 :: #force_inline proc(lo, hi: V) -> V { return simd.shuffle(lo, hi, 0, 2, 4, 6, 8, 10, 12, 14) }
	odd16  :: #force_inline proc(lo, hi: V) -> V { return simd.shuffle(lo, hi, 1, 3, 5, 7, 9, 11, 13, 15) }
	even32 :: #force_inline proc(lo, hi: V32) -> V32 { return simd.shuffle(lo, hi, 0, 2, 4, 6) }
	odd32  :: #force_inline proc(lo, hi: V32) -> V32 { return simd.shuffle(lo, hi, 1, 3, 5, 7) }
	interleave_lo :: #force_inline proc(a, b: V) -> V { return simd.shuffle(a, b, 0, 8, 1, 9, 2, 10, 3, 11) }
	interleave_hi :: #force_inline proc(a, b: V) -> V { return simd.shuffle(a, b, 4, 12, 5, 13, 6, 14, 7, 15) }
}

// ---- Memory ----
vload  :: #force_inline proc($T: typeid, p: rawptr) -> T { return intrinsics.unaligned_load((^T)(p)) }
vstore :: #force_inline proc(p: rawptr, v: $T) { intrinsics.unaligned_store((^T)(p), v) }

// The second half of a pixel vector: the next row (two-row vectors) or columns
// 4..7 of the same row.
second_half :: #force_inline proc(row0, row1: [^]u32) -> [^]u32 {
	when VEC_ROWS == 2 { return row1 } else { return row0[4:] }
}
// One int16 vector from / to its one or two 8-pixel rows; `both` is false where
// the second row is past the tile.
load16 :: #force_inline proc(row0, row1: [^]i16) -> V {
	when VEC_ROWS == 2 {
		return simd.shuffle(vload(simd.i16x8, row0), vload(simd.i16x8, row1), 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)
	} else {
		return vload(V, row0)
	}
}
store16 :: #force_inline proc(v: V, row0, row1: [^]i16, both: bool) {
	when VEC_ROWS == 2 {
		vstore(row0, simd.shuffle(v, v, 0, 1, 2, 3, 4, 5, 6, 7))
		if both do vstore(row1, simd.shuffle(v, v, 8, 9, 10, 11, 12, 13, 14, 15))
	} else {
		vstore(row0, v)
	}
}
blend16 :: #force_inline proc(mask, v: V, row0, row1: [^]i16, both: bool) {
	store16(simd.select(mask, v, load16(row0, row1)), row0, row1, both)
}

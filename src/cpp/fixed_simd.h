#pragma once
// SIMD vocabulary of the 16-bit back end (raster_fixed.cpp, ssao_fixed.cpp): the
// handful of int16 operations every port has to provide. Everything is built on
// the rounding Q15 multiply (pmulhrsw / sqrdmulh / q15mulr_sat) and saturating adds.

#include <cstdint>
#include <cstring>

#include "hwy/highway.h"

namespace fixed_point {

namespace hs = hwy::HWY_NAMESPACE;

// ---- Vector shapes ----
// One int16 vector holds 8 pixels of one row (NEON, wasm) or 8 pixels of two
// rows (AVX2), so a block is always 8 columns wide whatever the lane count.
constexpr hs::CappedTag<int16_t, 16> d16;
constexpr hs::RebindToUnsigned<decltype(d16)> du16;
constexpr hs::Repartition<uint32_t, decltype(d16)> du32;
constexpr hs::Repartition<int32_t, decltype(d16)> di32;
constexpr hs::Repartition<uint64_t, decltype(d16)> du64;
constexpr hs::FixedTag<float, 4> d4;
constexpr hs::FixedTag<int32_t, 4> d4i;
constexpr hs::FixedTag<int16_t, 8> d8;
using V   = hs::VFromD<decltype(d16)>;
using V32 = hs::VFromD<decltype(du32)>;
using F4  = hs::VFromD<decltype(d4)>;
constexpr int LANES    = (int)hs::MaxLanes(d16);
constexpr int BLOCK_W  = 8;
constexpr int VEC_ROWS = LANES / BLOCK_W;
constexpr int BLOCK_H  = 8;
static_assert(VEC_ROWS == 1 || VEC_ROWS == 2, "int16 vectors must hold one or two 8-pixel rows");

// Plain conversions: lrintf is a library call that saves the FP environment.
static inline int  round_int(float f) { return (int)(f + (f < 0.0f ? -0.5f : 0.5f)); }
static inline V    set16(int v) { return hs::Set(d16, (int16_t)v); }
static inline V    mulq15(V a, V b) { return hs::MulFixedPoint15(a, b); }
static inline V    as16(V32 v) { return hs::BitCast(d16, v); }
static inline V32  as32(V v) { return hs::BitCast(du32, v); }
// Lane masks are int16 vectors of 0 / -1 so they port as plain vectors.
static inline V    select(V mask, V yes, V no) { return hs::IfVecThenElse(mask, yes, no); }
static inline V    gt(V a, V b) { return hs::VecFromMask(d16, hs::Gt(a, b)); }
// Unsigned a <= b, without an unsigned compare: saturating a - b is zero.
static inline V    le_u16(V a, V b) {
    auto over = hs::SaturatedSub(hs::BitCast(du16, a), hs::BitCast(du16, b));
    return hs::VecFromMask(d16, hs::Eq(hs::BitCast(d16, over), hs::Zero(d16)));
}
static inline bool none(V mask) { return hs::AllFalse(d16, hs::MaskFromVec(mask)); }
static inline uint32_t lane_bits(V mask) {
    uint8_t bytes[8] = {};
    hs::StoreMaskBits(d16, hs::MaskFromVec(mask), bytes);
    return (uint32_t)bytes[0] | ((uint32_t)bytes[1] << 8);
}

// ---- Pixel rows ----
// Pointers to a vector's two halves: the next row (two-row vectors) or columns
// 4..7 of the same row.
template <class T>
struct Halves { T* lo; T* hi; };
template <class T>
static inline Halves<T> halves(T* row0, T* row1) {
    return VEC_ROWS == 2 ? Halves<T>{row0, row1} : Halves<T>{row0, row0 + 4};
}
static inline V load16(const int16_t* row0, const int16_t* row1) {
    const hs::Half<decltype(d16)> h;
    Halves<const int16_t> p = halves(row0, row1);
    return hs::Combine(d16, hs::LoadU(h, p.hi), hs::LoadU(h, p.lo));
}
static inline void store16(V v, int16_t* row0, int16_t* row1, bool both) {
    const hs::Half<decltype(d16)> h;
    if (VEC_ROWS == 1) { hs::StoreU(v, d16, row0); return; }
    hs::StoreU(hs::LowerHalf(h, v), h, row0);
    if (both) hs::StoreU(hs::UpperHalf(h, v), h, row1);
}
static inline void blend16(V mask, V v, int16_t* row0, int16_t* row1, bool both) {
    store16(select(mask, v, load16(row0, row1)), row0, row1, both);
}

} // namespace fixed_point

#include "raster_fixed.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "fixed_simd.h"
#include "render_buffers.h"

using namespace Eigen;
using namespace fixed_point;

namespace {

// ---- Formats ----
// 1/64 pixel vertex snapping. Edge values step by whole pixels, so the low six
// bits never change inside a triangle and drop out exactly (see EdgeSetup).
constexpr int   SUBPIXEL_BITS = 6;
constexpr int   SUBPIXEL      = 1 << SUBPIXEL_BITS;
constexpr float Q15    = 32767.0f;
constexpr float Q14    = 16383.0f;
constexpr float Q13    = 8192.0f;
constexpr float Q12    = 4096.0f;
constexpr float NORMAL = FIXED_NORMAL_ONE / 4.0f;   // room for extrapolated corners
constexpr float TEXEL  = 256.0f;                    // 8.8, relative to a per-block base texel
// Split a block when 1/w changes by more than this fraction across it. The
// affine error is about a quarter of the change, so 2.5% of a block's texel span.
constexpr float MAX_W_CHANGE = 0.10f;

// ---- Lane tables ----
struct LaneTables {
    HWY_ALIGN int16_t col[LANES];                 // 0..7 per row
    HWY_ALIGN int16_t odd_row[LANES];             // -1 on a vector's second row
    HWY_ALIGN int16_t fy[3][BLOCK_H * BLOCK_W];   // row / 8, row / 4, row / 2, Q15
    int16_t stipple[8][4][BLOCK_W + 3];           // shadow screendoor, -1 = hole; index [mask][y & 3][x & 3 + i]
    LaneTables() {
        for (int i = 0; i < LANES; i++) {
            col[i]     = (int16_t)(i & 7);
            odd_row[i] = (int16_t)(i >= 8 ? -1 : 0);
        }
        for (int s = 0; s < 3; s++)
            for (int i = 0; i < BLOCK_H * BLOCK_W; i++)
                fy[s][i] = (int16_t)(((i / BLOCK_W) & ((8 >> s) - 1)) * (4096 << s));
        static const uint16_t masks[8] = {0xA5A5, 0x5A5A, 0x5555, 0xAAAA, 0x0F0F, 0xF0F0, 0x3C3C, 0xC3C3};
        for (int m = 0; m < 8; m++)
            for (int y = 0; y < 4; y++)
                for (int x = 0; x < BLOCK_W + 3; x++)
                    stipple[m][y][x] = (int16_t)((masks[m] >> (y * 4 + (x & 3))) & 1 ? 0 : -1);
    }
};
const LaneTables lane_tables;

// ---- Interpolated values ----
// Order matches VertexVaryings from .r on; the setup loads them as one array.
enum Attr { A_R, A_G, A_B, A_A, A_U, A_V, A_NX, A_NY, A_NZ, A_EX, A_EY, A_EZ, A_SS, A_ST, A_SR, A_SQ, ATTR_COUNT };
static_assert(sizeof(VertexVaryings) == (4 + ATTR_COUNT) * sizeof(float), "VertexVaryings layout");

// int16 values at the four handoff points: block corners (0,0) (1,0) (0,1) (1,1),
// or the three triangle vertices (fourth lane unused).
enum Point {
    C_U, C_V, C_R, C_G, C_B, C_A, C_NX, C_NY, C_NZ, C_PAD,
    C_LX, C_LY, C_LZ, C_HX, C_HY, C_HZ, C_CONE, C_ATTEN, C_S, C_T, C_RECV,
    POINT_COUNT
};

// Interpolators from the handoff points to a vector of pixels. Both are exact at
// the points and round once per multiply.
//
// Block: a bilinear patch. `a` is the block's first row, `b` the change one block
// height down. One multiply + add per vector.
struct BlockLerp {
    V fx;          // column / span, Q15
    V fy;          // row / span, Q15; reloaded per vector
    struct Value { V a, b; };
    Value make(const int16_t c[4]) const {
        V c00 = set16(c[0]), c01 = set16(c[2]);
        V top = hs::Add(c00, mulq15(hs::Sub(set16(c[1]), c00), fx));
        V bot = hs::Add(c01, mulq15(hs::Sub(set16(c[3]), c01), fx));
        return {top, hs::Sub(bot, top)};
    }
    V at(const Value& v) const { return hs::Add(v.a, mulq15(v.b, fy)); }
};
// Triangle: barycentric blend of the three vertices. Covered pixels never leave
// the vertices' range, so slivers and tiny triangles need no extrapolation.
struct TriLerp {
    V b1, b2;      // barycentrics of v1 and v2, Q15; recomputed per vector
    struct Value { V a, d1, d2; };
    Value make(const int16_t c[4]) const {
        V a = set16(c[0]);
        return {a, hs::Sub(set16(c[1]), a), hs::Sub(set16(c[2]), a)};
    }
    V at(const Value& v) const { return hs::Add(v.a, hs::Add(mulq15(v.d1, b1), mulq15(v.d2, b2))); }
};

// The handoff: two values at four corners -> one int16x8, clamped so corners
// extrapolated past a small triangle saturate instead of wrapping.
static inline void convert_pair(F4 a, F4 b, float lo, float hi, int16_t* out) {
    const F4 vlo = hs::Set(d4, lo), vhi = hs::Set(d4, hi);
    auto ia = hs::NearestInt(hs::Min(hs::Max(a, vlo), vhi));
    auto ib = hs::NearestInt(hs::Min(hs::Max(b, vlo), vhi));
    hs::StoreU(hs::ReorderDemote2To(d8, ia, ib), d8, out);
}
// Same for values that use the full unsigned range.
static inline void convert_u16(F4 a, int16_t out[4]) {
    const F4 half = hs::Set(d4, 32768.0f);
    auto ia = hs::NearestInt(hs::Sub(hs::Min(hs::Max(a, hs::Zero(d4)), hs::Set(d4, 65535.0f)), half));
    HWY_ALIGN int32_t t[4];
    hs::Store(ia, d4i, t);
    for (int i = 0; i < 4; i++) out[i] = (int16_t)(t[i] + 32768);
}

static inline F4 rsqrt4(F4 x) {
    F4 e = hs::ApproximateReciprocalSqrt(x);
    return hs::Mul(e, hs::Sub(hs::Set(d4, 1.5f), hs::Mul(hs::Set(d4, 0.5f), hs::Mul(x, hs::Mul(e, e)))));
}

// ---- Coverage ----
// Exact integer edge functions with a top-left rule. In 1/64 pixel units
// E = a*dx + b*dy steps by multiples of 64 per pixel, so floor(E / 64) keeps the
// sign of every pixel and steps by plain a, b.
struct EdgeSetup {
    int64_t a[3], b[3], c[3];
    int64_t area;
};
template <class Vertex>
static bool build_edges(const Vertex& v0, const Vertex& v1, const Vertex& v2, EdgeSetup& e) {
    const int64_t X[3] = {round_int(v0.x * SUBPIXEL), round_int(v1.x * SUBPIXEL), round_int(v2.x * SUBPIXEL)};
    const int64_t Y[3] = {round_int(v0.y * SUBPIXEL), round_int(v1.y * SUBPIXEL), round_int(v2.y * SUBPIXEL)};
    int64_t area = (X[1] - X[0]) * (Y[2] - Y[0]) - (Y[1] - Y[0]) * (X[2] - X[0]);
    if (area == 0) return false;
    e.area = std::abs(area);
    for (int i = 0; i < 3; i++) {
        int p = (i + 1) % 3, q = (i + 2) % 3;
        int64_t a = Y[q] - Y[p], b = X[p] - X[q];
        if (area > 0) { a = -a; b = -b; }          // inside is E >= 0 for both windings
        bool top_left = a > 0 || (a == 0 && b > 0);
        int64_t c = a * (SUBPIXEL / 2 - X[q]) + b * (SUBPIXEL / 2 - Y[q]) - (top_left ? 0 : 1);
        e.a[i] = a; e.b[i] = b; e.c[i] = c >> SUBPIXEL_BITS;
    }
    return true;
}

// ---- Texture ----
// Bilinear filter for the live lanes. Texel channels stay in the classic
// 0x00RR00BB / 0x00GG layout as Q8.7, so one int16 lerp filters two channels.
struct Rgb { V r, g, b; };

static inline Rgb sample_bilinear(const PackedTextureLevel& level, V u, V v, int base_u, int base_v, uint32_t live) {
    HWY_ALIGN uint64_t top[LANES], bot[LANES];
    HWY_ALIGN int16_t tx[LANES], ty[LANES];
    hs::Store(hs::Add(hs::ShiftRight<8>(u), set16(base_u)), d16, tx);
    hs::Store(hs::Add(hs::ShiftRight<8>(v), set16(base_v)), d16, ty);
    const uint32_t* texels = level.rgb_wrap.data();
    const int stride = level.w + 1, xm = level.w - 1, ym = level.h - 1;
    for (uint32_t m = live; m; m &= m - 1) {
        int k = (int)hwy::Num0BitsBelowLS1Bit_Nonzero32(m);
        int x = tx[k] & xm, y = ty[k];
        memcpy(&top[k], texels + (size_t)(y & ym) * stride + x, 8);
        memcpy(&bot[k], texels + (size_t)((y + 1) & ym) * stride + x, 8);
    }
    const V byte = set16(0xff);
    const V fu = hs::ShiftLeft<7>(hs::And(u, byte)), fv = hs::ShiftLeft<7>(hs::And(v, byte));
    const V32 rb_mask = hs::Set(du32, 0x00ff00ffu), g_mask = hs::Set(du32, 0xff00ff00u);
    auto lerp = [](V a, V b, V t) { return hs::Add(a, mulq15(hs::Sub(b, a), t)); };
    V rb[2], ga[2];
    for (int half = 0; half < 2; half++) {
        const int n = LANES / 4;
        auto load = [&](const uint64_t* p) { return hs::BitCast(du32, hs::Load(du64, p + half * 2 * n)); };
        auto next = [&](const uint64_t* p) { return hs::BitCast(du32, hs::Load(du64, p + half * 2 * n + n)); };
        V32 t0 = load(top), t1 = next(top), b0 = load(bot), b1 = next(bot);
        V32 c00 = hs::ConcatEven(du32, t1, t0), c10 = hs::ConcatOdd(du32, t1, t0);
        V32 c01 = hs::ConcatEven(du32, b1, b0), c11 = hs::ConcatOdd(du32, b1, b0);
        V wu = half ? hs::InterleaveWholeUpper(d16, fu, fu) : hs::InterleaveWholeLower(d16, fu, fu);
        V wv = half ? hs::InterleaveWholeUpper(d16, fv, fv) : hs::InterleaveWholeLower(d16, fv, fv);
        auto lo = [&](V32 c) { return hs::ShiftLeft<7>(as16(hs::And(c, rb_mask))); };
        auto hi = [&](V32 c) { return hs::BitCast(d16, hs::ShiftRight<1>(hs::BitCast(du16, hs::And(c, g_mask)))); };
        rb[half] = lerp(lerp(lo(c00), lo(c10), wu), lerp(lo(c01), lo(c11), wu), wv);
        ga[half] = lerp(lerp(hi(c00), hi(c10), wu), lerp(hi(c01), hi(c11), wu), wv);
    }
    return {hs::ConcatOdd(d16, rb[1], rb[0]), hs::ConcatEven(d16, ga[1], ga[0]), hs::ConcatEven(d16, rb[1], rb[0])};
}

// ---- Shadow ----
// The 3x3 PCF of sample_shadow_compare_bilinear_2x2. `s`, `t` are 8.8 texels with
// the half-texel offset already applied, `recv` is the biased receiver depth.
// Returns visibility in Q15.
static inline V sample_shadow(const ShadowDepth* map, int size, V s, V t, V recv, int base_s, int base_t, uint32_t live) {
    HWY_ALIGN uint64_t rows[3][LANES];
    HWY_ALIGN int16_t sx[LANES], sy[LANES];
    const V zero = hs::Zero(d16), last = set16(size - 4);
    hs::Store(hs::Min(hs::Max(hs::Add(hs::ShiftRight<8>(s), set16(base_s)), zero), last), d16, sx);
    hs::Store(hs::Min(hs::Max(hs::Add(hs::ShiftRight<8>(t), set16(base_t)), zero), last), d16, sy);
    for (uint32_t m = live; m; m &= m - 1) {
        int k = (int)hwy::Num0BitsBelowLS1Bit_Nonzero32(m);
        const ShadowDepth* p = map + (size_t)sy[k] * size + sx[k];
        memcpy(&rows[0][k], p, 8);
        memcpy(&rows[1][k], p + size, 8);
        memcpy(&rows[2][k], p + 2 * size, 8);
    }
    const V one = set16(8191), byte = set16(0xff);
    const V cw2 = hs::ShiftLeft<5>(hs::And(s, byte)), cw0 = hs::Sub(one, cw2);
    const V rw2 = hs::ShiftLeft<7>(hs::And(t, byte)), rw0 = hs::Sub(set16(32767), rw2);
    V sum[3];
    for (int r = 0; r < 3; r++) {
        const int n = LANES / 4;
        auto q = [&](int i) { return hs::BitCast(d16, hs::Load(du64, rows[r] + i * n)); };
        V e0 = hs::ConcatEven(d16, q(1), q(0)), e1 = hs::ConcatEven(d16, q(3), q(2));
        V o0 = hs::ConcatOdd(d16, q(1), q(0)), o1 = hs::ConcatOdd(d16, q(3), q(2));
        V c0 = hs::ConcatEven(d16, e1, e0), c2 = hs::ConcatOdd(d16, e1, e0), c1 = hs::ConcatEven(d16, o1, o0);
        sum[r] = hs::Add(hs::And(le_u16(recv, c0), cw0),
                         hs::Add(hs::And(le_u16(recv, c1), one), hs::And(le_u16(recv, c2), cw2)));
    }
    return hs::Add(hs::Add(mulq15(sum[0], rw0), sum[1]), mulq15(sum[2], rw2));
}

// ---- Per-triangle state ----
struct Draw {
    const FixedTarget&   target;
    const FixedLighting& light;
    TextureFootprint     fp;
    int16_t tap_u[4] = {}, tap_v[4] = {};
    bool textured = false, blend = false, has_shadow = false, depth_write = false, swap_rb = false;
};

// ---- The handoff ----
// Everything the int16 shader needs at the handoff points. Light and half vectors
// are normalized here, in float, and only interpolated afterwards.
struct Handoff {
    HWY_ALIGN int16_t c[POINT_COUNT][4];
    int  base_u = 0, base_v = 0, base_s = 0, base_t = 0;
    bool lit = false;
};

// `at` holds the vertex attributes at the points (perspective already divided out).
static void convert_points(const Draw& dr, const F4 at[ATTR_COUNT], Handoff& out) {
    auto scaled = [&](int k, float scale) { return hs::Mul(at[k], hs::Set(d4, scale)); };
    // Coordinates are rebased to the first point's texel, so 8.8 spans any
    // texture size and any amount of wrapping.
    auto rebase = [](F4 a, int& base) {
        F4 f = hs::Floor(hs::Set(d4, hs::GetLane(a)));
        base = (int)hs::GetLane(f);
        return hs::Mul(hs::Sub(a, f), hs::Set(d4, TEXEL));
    };
    const F4 half = hs::Set(d4, 0.5f), one = hs::Set(d4, 1.0f);
    convert_pair(scaled(A_R, Q15), scaled(A_G, Q15), 0.0f, Q15, out.c[C_R]);
    convert_pair(scaled(A_B, Q15), scaled(A_A, Q15), 0.0f, Q15, out.c[C_B]);
    convert_pair(scaled(A_NX, NORMAL), scaled(A_NY, NORMAL), -16383.0f, 16383.0f, out.c[C_NX]);
    convert_pair(scaled(A_NZ, NORMAL), half, -16383.0f, 16383.0f, out.c[C_NZ]);
    if (dr.textured) {
        F4 u = rebase(hs::Sub(scaled(A_U, (float)dr.fp.level->w), half), out.base_u);
        F4 v = rebase(hs::Sub(scaled(A_V, (float)dr.fp.level->h), half), out.base_v);
        convert_pair(u, v, -16383.0f, 16383.0f, out.c[C_U]);
    }
    out.lit = false;
    if (!ENABLE_PHONG_SHADING) return;

    const FixedLighting& light = dr.light;
    const F4 zero4 = hs::Zero(d4), tiny = hs::Set(d4, 1e-12f);
    const F4 ex = at[A_EX], ey = at[A_EY], ez = at[A_EZ];
    auto dot = [](F4 ax, F4 ay, F4 az, F4 bx, F4 by, F4 bz) {
        return hs::MulAdd(az, bz, hs::MulAdd(ay, by, hs::Mul(ax, bx)));
    };
    F4 lx = hs::Set(d4, light.light_dir.x()), ly = hs::Set(d4, light.light_dir.y()), lz = hs::Set(d4, light.light_dir.z());
    F4 cone = one, atten = one;
    if (light.use_spotlight) {
        lx = hs::Sub(hs::Set(d4, light.light_pos.x()), ex);
        ly = hs::Sub(hs::Set(d4, light.light_pos.y()), ey);
        lz = hs::Sub(hs::Set(d4, light.light_pos.z()), ez);
        const F4 l2 = dot(lx, ly, lz, lx, ly, lz), il = rsqrt4(hs::Max(l2, tiny));
        lx = hs::Mul(lx, il); ly = hs::Mul(ly, il); lz = hs::Mul(lz, il);
        const F4 toward = dot(lx, ly, lz, hs::Set(d4, -light.spot_dir.x()), hs::Set(d4, -light.spot_dir.y()), hs::Set(d4, -light.spot_dir.z()));
        cone  = hs::Mul(hs::Sub(toward, hs::Set(d4, light.spot_outer_cos)), hs::Set(d4, 1.0f / (light.spot_inner_cos - light.spot_outer_cos)));
        atten = hs::Div(hs::Set(d4, 3.5f), hs::MulAdd(hs::Set(d4, 0.004f), l2, one));
    }
    // Wholly outside the cone or facing away: no shadow map, half vector or specular.
    const F4 ndotl = dot(at[A_NX], at[A_NY], at[A_NZ], lx, ly, lz);
    if (hs::AllFalse(d4, hs::Gt(cone, zero4)) || hs::AllFalse(d4, hs::Gt(ndotl, zero4))) return;
    out.lit = true;

    const F4 iv = rsqrt4(hs::Max(dot(ex, ey, ez, ex, ey, ez), tiny));   // eye at origin
    const F4 hx = hs::NegMulAdd(ex, iv, lx), hy = hs::NegMulAdd(ey, iv, ly), hz = hs::NegMulAdd(ez, iv, lz);
    const F4 q14 = hs::Set(d4, Q14), ih = hs::Mul(rsqrt4(hs::Max(dot(hx, hy, hz, hx, hy, hz), tiny)), q14);
    convert_pair(hs::Mul(lx, q14), hs::Mul(ly, q14), -Q14, Q14, out.c[C_LX]);
    convert_pair(hs::Mul(lz, q14), hs::Mul(hx, ih), -Q14, Q14, out.c[C_LZ]);
    convert_pair(hs::Mul(hy, ih), hs::Mul(hz, ih), -Q14, Q14, out.c[C_HY]);
    convert_pair(hs::Mul(hs::Min(cone, hs::Set(d4, 3.9f)), hs::Set(d4, Q12)), hs::Mul(atten, hs::Set(d4, Q13)), -16383.0f, 32767.0f, out.c[C_CONE]);
    if (dr.has_shadow) {
        const F4 size1 = hs::Set(d4, (float)(light.shadow_size - 1));
        const F4 iq = hs::Div(one, hs::Max(at[A_SQ], hs::Set(d4, 1e-6f)));
        F4 s = rebase(hs::MulSub(hs::Mul(at[A_SS], iq), size1, half), out.base_s);
        F4 t = rebase(hs::MulSub(hs::Mul(at[A_ST], iq), size1, half), out.base_t);
        convert_pair(s, t, -16383.0f, 16383.0f, out.c[C_S]);
        // Receiver bias is subtracted once here instead of added to nine map
        // samples per pixel.
        convert_u16(hs::MulSub(hs::Mul(at[A_SR], iq), hs::Set(d4, 65535.0f), hs::Set(d4, (float)SHADOW_DEPTH_BIAS_U16)), out.c[C_RECV]);
    }
}

// ---- int16 shading ----
// Interpolant values for one block or triangle, then one vector at a time.
template <class Lerp>
struct Interpolants {
    typename Lerp::Value depth, r, g, b, a, u, v, nx, ny, nz, lx, ly, lz, hx, hy, hz, cone, atten, s, t, recv;
    void load(const Lerp& lerp, const Draw& dr, const Handoff& h) {
        r = lerp.make(h.c[C_R]); g = lerp.make(h.c[C_G]); b = lerp.make(h.c[C_B]);
        nx = lerp.make(h.c[C_NX]); ny = lerp.make(h.c[C_NY]); nz = lerp.make(h.c[C_NZ]);
        if (dr.blend) a = lerp.make(h.c[C_A]);
        if (dr.textured) { u = lerp.make(h.c[C_U]); v = lerp.make(h.c[C_V]); }
        if (!h.lit) return;
        lx = lerp.make(h.c[C_LX]); ly = lerp.make(h.c[C_LY]); lz = lerp.make(h.c[C_LZ]);
        hx = lerp.make(h.c[C_HX]); hy = lerp.make(h.c[C_HY]); hz = lerp.make(h.c[C_HZ]);
        cone = lerp.make(h.c[C_CONE]); atten = lerp.make(h.c[C_ATTEN]);
        if (dr.has_shadow) { s = lerp.make(h.c[C_S]); t = lerp.make(h.c[C_T]); recv = lerp.make(h.c[C_RECV]); }
    }
};

template <class Lerp>
static HWY_INLINE void shade_vector(const Draw& dr, const Handoff& h, const Lerp& lerp, const Interpolants<Lerp>& sf,
                                    V z, V live, uint32_t bits, int x, int y, bool both) {
    const FixedTarget& target = dr.target;
    const V zero = hs::Zero(d16);

    // Albedo, Q8.7.
    Rgb tex;
    if (dr.textured) {
        const V u = lerp.at(sf.u), v = lerp.at(sf.v);
        if (dr.fp.taps <= 1) {
            tex = sample_bilinear(*dr.fp.level, u, v, h.base_u, h.base_v, bits);
        } else {
            const V share = set16((32768 + dr.fp.taps / 2) / dr.fp.taps);
            tex = {zero, zero, zero};
            for (int i = 0; i < dr.fp.taps; i++) {
                Rgb s = sample_bilinear(*dr.fp.level, hs::Add(u, set16(dr.tap_u[i])), hs::Add(v, set16(dr.tap_v[i])), h.base_u, h.base_v, bits);
                tex.r = hs::Add(tex.r, mulq15(s.r, share));
                tex.g = hs::Add(tex.g, mulq15(s.g, share));
                tex.b = hs::Add(tex.b, mulq15(s.b, share));
            }
        }
    } else {
        tex.r = tex.g = tex.b = set16(255 << 7);
    }
    V r = mulq15(tex.r, lerp.at(sf.r)), g = mulq15(tex.g, lerp.at(sf.g)), b = mulq15(tex.b, lerp.at(sf.b));

    // Unit normal, Q15. Interpolated length falls short of one, and x^48 magnifies
    // that, so renormalize: 1/sqrt(1-e) = 1 + e/2 + 3e^2/8 + 5e^3/16.
    V nx = zero, ny = zero, nz = zero;
    if (h.lit || dr.depth_write) {
        nx = hs::ShiftLeft<2>(lerp.at(sf.nx)); ny = hs::ShiftLeft<2>(lerp.at(sf.ny)); nz = hs::ShiftLeft<2>(lerp.at(sf.nz));
        V len2 = hs::SaturatedAdd(hs::SaturatedAdd(mulq15(nx, nx), mulq15(ny, ny)), mulq15(nz, nz));
        V e = hs::Max(hs::Sub(set16((int)FIXED_NORMAL_ONE), len2), zero);
        V k = hs::Add(set16(12288), mulq15(e, set16(10240)));
        k = mulq15(e, hs::Add(set16(16384), mulq15(e, k)));
        nx = hs::SaturatedAdd(nx, mulq15(nx, k));
        ny = hs::SaturatedAdd(ny, mulq15(ny, k));
        nz = hs::SaturatedAdd(nz, mulq15(nz, k));
    }

    // Phong. Light scale and diffuse are Q13 (they reach 3.5); colour leaves as
    // Q10.5 so specular can overshoot 255 before the clamp.
    V diffuse = set16((int)(0.35f * Q13)), spec = zero;
    if (h.lit) {
        auto dot = [](V ax, V ay, V az, V bx, V by, V bz) {
            return hs::SaturatedAdd(hs::SaturatedAdd(mulq15(ax, bx), mulq15(ay, by)), mulq15(az, bz));
        };
        V cone  = hs::Min(hs::Max(lerp.at(sf.cone), zero), set16((int)Q12 - 1));
        V scale = mulq15(hs::ShiftLeft<3>(cone), lerp.at(sf.atten));
        V ndotl = hs::Max(dot(nx, ny, nz, lerp.at(sf.lx), lerp.at(sf.ly), lerp.at(sf.lz)), zero);   // Q14
        if (dr.has_shadow) {
            const uint32_t need = lane_bits(hs::And(live, hs::And(gt(scale, zero), gt(ndotl, zero))));
            if (need) {
                scale = mulq15(scale, sample_shadow(dr.light.shadow_depth, dr.light.shadow_size, lerp.at(sf.s), lerp.at(sf.t),
                                                    lerp.at(sf.recv), h.base_s, h.base_t, need));
            }
        }
        ndotl   = hs::SaturatedAdd(ndotl, ndotl);                                                   // Q15
        diffuse = hs::Add(diffuse, mulq15(mulq15(ndotl, scale), set16((int)(0.8f * Q15))));
        V sd = hs::Max(dot(nx, ny, nz, lerp.at(sf.hx), lerp.at(sf.hy), lerp.at(sf.hz)), zero);
        sd = hs::SaturatedAdd(sd, sd);
        V sd2 = mulq15(sd, sd), sd4 = mulq15(sd2, sd2), sd8 = mulq15(sd4, sd4);
        V sd16 = mulq15(sd8, sd8), sd32 = mulq15(sd16, sd16);
        // 150 * scale in Q10.5: 150 * 32 * 2^15 / 2^13 = 19200.
        spec = hs::And(mulq15(mulq15(sd32, sd16), mulq15(scale, set16(19200))), gt(ndotl, zero));
    }
    const V white = set16(255 << 5);
    r = hs::Min(hs::SaturatedAdd(mulq15(r, diffuse), spec), white);
    g = hs::Min(hs::SaturatedAdd(mulq15(g, diffuse), spec), white);
    b = hs::Min(hs::SaturatedAdd(mulq15(b, diffuse), spec), white);

    // Blend and write.
    uint32_t* row0 = (uint32_t*)(target.pixels + (size_t)y * target.pitch) + x;
    const Halves<uint32_t> pix = halves(row0, both ? (uint32_t*)((uint8_t*)row0 + target.pitch) : row0);
    const V32 old0 = hs::LoadU(du32, pix.lo), old1 = hs::LoadU(du32, pix.hi);
    if (dr.blend) {
        const V32 m = hs::Set(du32, 0x00ff00ffu);
        const V rb0 = as16(hs::And(old0, m)), rb1 = as16(hs::And(old1, m));
        const V ga0 = as16(hs::And(hs::ShiftRight<8>(old0), m)), ga1 = as16(hs::And(hs::ShiftRight<8>(old1), m));
        V db = hs::ConcatEven(d16, rb1, rb0), dred = hs::ConcatOdd(d16, rb1, rb0), dg = hs::ConcatEven(d16, ga1, ga0);
        if (dr.swap_rb) std::swap(db, dred);
        const V a = lerp.at(sf.a);
        auto mix = [&](V s, V d) { V d5 = hs::ShiftLeft<5>(d); return hs::Add(d5, mulq15(hs::Sub(s, d5), a)); };
        r = mix(r, dred); g = mix(g, dg); b = mix(b, db);
    }
    r = hs::ShiftRight<5>(r); g = hs::ShiftRight<5>(g); b = hs::ShiftRight<5>(b);
    if (dr.swap_rb) std::swap(r, b);
    const V lo = hs::Or(b, hs::ShiftLeft<8>(g)), hi = hs::Or(r, set16((int16_t)0xff00));
    const V new0 = hs::InterleaveWholeLower(d16, lo, hi), new1 = hs::InterleaveWholeUpper(d16, lo, hi);
    const V m0 = hs::InterleaveWholeLower(d16, live, live), m1 = hs::InterleaveWholeUpper(d16, live, live);
    hs::StoreU(as32(select(m0, new0, as16(old0))), du32, pix.lo);
    if (both) hs::StoreU(as32(select(m1, new1, as16(old1))), du32, pix.hi);

    if (dr.depth_write) {
        const size_t at = (size_t)y * target.width + x, at1 = both ? at + target.width : at;
        const size_t plane = (size_t)target.width * target.height;
        int16_t* zp = (int16_t*)target.depth;
        blend16(live, z, zp + at, zp + at1, both);
        if (target.normal) {
            int16_t* np = target.normal;
            blend16(live, nx, np + at, np + at1, both);
            blend16(live, ny, np + plane + at, np + plane + at1, both);
            blend16(live, nz, np + 2 * plane + at, np + 2 * plane + at1, both);
        }
    }
}

// ---- Block coverage ----
// Sign vectors for one 8-wide block. Edges the block lies wholly inside become
// zero, so whatever is left crosses the block and is bounded by its own swing;
// past int16 (edges over ~70 px) the block's coverage is built per pixel instead.
struct Coverage {
    V    row[3], step[3];
    bool wide;
    HWY_ALIGN int16_t outside[BLOCK_H * BLOCK_W];

    bool begin(const EdgeSetup& e, int bx, int by, int rows, V cols, V odd_row) {
        int ea[3], eb[3], ec[3];
        wide = false;
        for (int i = 0; i < 3; i++) {
            const int64_t a = e.a[i], b = e.b[i], c = e.c[i] + a * bx + b * by;
            const int64_t across = a * (BLOCK_W - 1), down = b * (rows - 1);
            if (c + std::max<int64_t>(across, 0) + std::max<int64_t>(down, 0) < 0) return false;
            if (c + std::min<int64_t>(across, 0) + std::min<int64_t>(down, 0) >= 0) { ea[i] = eb[i] = ec[i] = 0; continue; }
            if (std::abs(across) + std::abs(b) * BLOCK_H > 32767) wide = true;
            ea[i] = (int)a; eb[i] = (int)b; ec[i] = (int)c;
        }
        if (wide) {
            for (int j = 0; j < BLOCK_H; j++)
                for (int i = 0; i < BLOCK_W; i++) {
                    int64_t sign = 0;
                    for (int k = 0; k < 3; k++) sign |= e.c[k] + e.a[k] * (bx + i) + e.b[k] * (by + j);
                    outside[j * BLOCK_W + i] = (int16_t)(sign < 0 ? -1 : 0);
                }
            return true;
        }
        for (int i = 0; i < 3; i++) {
            row[i]  = hs::Add(hs::Add(hs::Mul(cols, set16(ea[i])), set16(ec[i])), hs::And(odd_row, set16(eb[i])));
            step[i] = set16(eb[i] * VEC_ROWS);
        }
        return true;
    }
    // -1 where the pixel is outside; call once per vector, top to bottom.
    V next(int j) {
        if (wide) return hs::Load(d16, outside + j * BLOCK_W);
        V sign = hs::Or(row[0], hs::Or(row[1], row[2]));
        for (int i = 0; i < 3; i++) row[i] = hs::Add(row[i], step[i]);
        return hs::BroadcastSignBit(sign);
    }
};

// Barycentrics of v1 and v2 for triangles whose doubled area fits int16: E / area,
// as a shift up to 15 bits and one Q15 multiply. Wraps outside the triangle.
struct Barycentrics {
    V    e1, e2, s1, s2, shift, scale;
    int  up;
    // At least one, so slivers that round to nothing still divide.
    static int64_t whole_area(const EdgeSetup& e) { return std::max<int64_t>(1, e.area >> SUBPIXEL_BITS); }
    static bool    fits(const EdgeSetup& e) { return whole_area(e) < 32000; }
    explicit Barycentrics(const EdgeSetup& e) {
        const int64_t area = whole_area(e);
        up = 0;
        while (up < 14 && (area << (up + 1)) < 32768) up++;
        shift = set16(1 << up);
        scale = set16((int)(((int64_t)1 << 29) / (area << up)) - 1);
        s1 = set16((int)e.b[1] * VEC_ROWS);
        s2 = set16((int)e.b[2] * VEC_ROWS);
    }
    void begin(const EdgeSetup& e, int bx, int by, V cols, V odd_row) {
        auto first = [&](int k) {
            return hs::Add(hs::Add(hs::Mul(cols, set16((int)e.a[k])), set16((int)(e.c[k] + e.a[k] * bx + e.b[k] * by))),
                           hs::And(odd_row, set16((int)e.b[k])));
        };
        e1 = first(1); e2 = first(2);
    }
    void load(TriLerp& lerp) const {
        auto ratio = [&](V e) { V b = mulq15(hs::Mul(hs::Max(e, hs::Zero(d16)), shift), scale); return hs::SaturatedAdd(b, b); };
        lerp.b1 = ratio(e1); lerp.b2 = ratio(e2);
    }
    void step() { e1 = hs::Add(e1, s1); e2 = hs::Add(e2, s2); }
};

static inline V depth_test(const FixedTarget& t, V z, int x, int y, bool both) {
    const int16_t* p = (const int16_t*)t.depth + (size_t)y * t.width + x;
    return le_u16(load16(p, both ? p + t.width : p), z);   // -1 where hidden
}

// ---- Block walker ----
// Attribute planes premultiplied by 1/w, anchored at v0. Gradients come from
// differences, so nothing cancels far from the origin.
struct Planes {
    HWY_ALIGN float base[ATTR_COUNT], dx[ATTR_COUNT], dy[ATTR_COUNT];
};
struct BlockCorners {
    const Planes& planes;
    float ox, oy;      // block origin relative to v0
    F4    cx, cy, w;   // corner offsets, and 1 / (1/w) at each corner
    F4 plane(float base, float dx, float dy) const {
        return hs::MulAdd(hs::Set(d4, dx), cx, hs::MulAdd(hs::Set(d4, dy), cy, hs::Set(d4, base + dx * ox + dy * oy)));
    }
    F4 attr(int k) const { return hs::Mul(plane(planes.base[k], planes.dx[k], planes.dy[k]), w); }
};

// Visit every block with visible pixels. `on_block(lerp, corners, each_vector)`
// runs per block; `each_vector(fn)` then calls fn for each vector with live lanes.
template <class OnBlock>
static HWY_INLINE void walk_blocks(const FixedTarget& target, const EdgeSetup& edges,
                                   const VertexVaryings& v0, const VertexVaryings& v1, const VertexVaryings& v2,
                                   const RasterTriangleSetup& setup,
                                   int x_min, int x_max, int y_min, int y_max, int x_tile_max, OnBlock&& on_block) {
    const V cols = hs::Load(d16, lane_tables.col), odd_row = hs::Load(d16, lane_tables.odd_row);
    const float inv_area = -1.0f / setup.area;
    const float gx1 = setup.A1 * inv_area, gy1 = setup.B1 * inv_area;
    const float gx2 = setup.A2 * inv_area, gy2 = setup.B2 * inv_area;
    Planes planes;
    {
        const hs::CappedTag<float, 8> df;
        const auto w0 = hs::Set(df, v0.inv_w), w1 = hs::Set(df, v1.inv_w), w2 = hs::Set(df, v2.inv_w);
        for (int i = 0; i < ATTR_COUNT; i += (int)hs::Lanes(df)) {
            auto a0 = hs::Mul(hs::LoadU(df, &v0.r + i), w0);
            auto d1 = hs::Sub(hs::Mul(hs::LoadU(df, &v1.r + i), w1), a0);
            auto d2 = hs::Sub(hs::Mul(hs::LoadU(df, &v2.r + i), w2), a0);
            hs::StoreU(a0, df, planes.base + i);
            hs::StoreU(hs::MulAdd(d1, hs::Set(df, gx1), hs::Mul(d2, hs::Set(df, gx2))), df, planes.dx + i);
            hs::StoreU(hs::MulAdd(d1, hs::Set(df, gy1), hs::Mul(d2, hs::Set(df, gy2))), df, planes.dy + i);
        }
    }
    const float qx = (v1.inv_w - v0.inv_w) * gx1 + (v2.inv_w - v0.inv_w) * gx2;
    const float qy = (v1.inv_w - v0.inv_w) * gy1 + (v2.inv_w - v0.inv_w) * gy2;
    const float q_least = std::min(v0.inv_w, std::min(v1.inv_w, v2.inv_w));

    for (int by = y_min, bh; by <= y_max; by += bh) {
        // Block height for this row of blocks, from how fast 1/w changes.
        const float oy = (float)by + 0.5f - v0.y, q_row = v0.inv_w + qy * oy;
        const float q_near = std::max(q_least, std::min(q_row + qx * ((float)x_min + 0.5f - v0.x),
                                                        q_row + qx * ((float)x_max + 0.5f - v0.x)));
        const float limit = MAX_W_CHANGE * q_near;
        int split = 0;
        while (split < 2 && (fabsf(qy) * (float)(8 >> split) > limit || y_max - by < (4 >> split))) split++;
        bh = 8 >> split;
        const int rows = std::min(bh, y_max - by + 1);
        const bool narrow = fabsf(qx) * 8.0f > limit;

        for (int first = x_min, span; first <= x_max; first += span) {
            span = (narrow || x_max - first < 4) ? 4 : 8;
            // Keep all 8 columns inside the tile: its neighbours belong to other
            // workers. `skip` masks columns an earlier block already drew.
            const int bx = std::min(first, x_tile_max - (BLOCK_W - 1)), skip = first - bx;
            Coverage cov;
            if (!cov.begin(edges, bx, by, rows, cols, odd_row)) continue;
            const V col = hs::Sub(cols, set16(skip));
            const V col_dead = hs::Or(gt(hs::Zero(d16), col), gt(col, set16(span - 1)));

            BlockLerp lerp;
            lerp.fx = span == 8 ? hs::ShiftLeft<12>(col) : hs::ShiftLeft<13>(col);
            HWY_ALIGN static const float right[4] = {0, 1, 0, 1}, below[4] = {0, 0, 1, 1};
            BlockCorners corners{planes, (float)first + 0.5f - v0.x, oy,
                                 hs::Mul(hs::Load(d4, right), hs::Set(d4, (float)span)),
                                 hs::Mul(hs::Load(d4, below), hs::Set(d4, (float)bh)), hs::Zero(d4)};
            corners.w = hs::Div(hs::Set(d4, 1.0f), hs::Max(corners.plane(v0.inv_w, qx, qy), hs::Set(d4, 0.5f * q_least)));
            HWY_ALIGN int16_t zc[4];
            convert_u16(hs::Mul(corners.w, hs::Set(d4, FIXED_DEPTH_SCALE)), zc);
            const BlockLerp::Value depth = lerp.make(zc);
            on_block(lerp, corners, [&](auto&& fn) {
                BlockLerp at_row = lerp;
                for (int j = 0; j < rows; j += VEC_ROWS) {
                    const bool both = VEC_ROWS == 1 || j + 1 < rows;
                    V dead = hs::Or(cov.next(j), col_dead);
                    if (!both) dead = hs::Or(dead, odd_row);
                    at_row.fy = hs::Load(d16, lane_tables.fy[split] + j * BLOCK_W);
                    const V z = at_row.at(depth);
                    const V live = hs::Not(hs::Or(dead, depth_test(target, z, bx, by + j, both)));
                    if (const uint32_t bits = lane_bits(live)) fn(at_row, z, live, bits, bx, by + j, both);
                }
            });
        }
    }
}

} // namespace

void draw_triangle_fixed(const FixedTarget& target, const FixedLighting& light,
                         const VertexVaryings& v0, const VertexVaryings& v1, const VertexVaryings& v2,
                         const RasterTriangleSetup& setup, const PackedTexture* texture,
                         int x_tile_min, int x_tile_max, int y_tile_min, int y_tile_max,
                         bool depth_write) {
    const int x_min = std::max(setup.x_min, x_tile_min), x_max = std::min(setup.x_max, x_tile_max);
    const int y_min = std::max(setup.y_min, y_tile_min), y_max = std::min(setup.y_max, y_tile_max);
    if (x_min > x_max || y_min > y_max) return;
    EdgeSetup edges;
    if (!build_edges(v0, v1, v2, edges)) return;

    Draw dr{target, light, {}};
    dr.textured    = texture && !texture->levels.empty() && !texture->levels[0].rgb.empty();
    dr.blend       = !setup.opaque;
    dr.has_shadow  = light.shadow_depth && light.shadow_size > 0;
    dr.depth_write = depth_write;
    dr.swap_rb     = target.format->Rshift == 0;            // web canvas order
    if (dr.textured) {
        dr.fp = select_texture_footprint(*texture, setup, v0, v1, v2, x_min, x_max, y_min, y_max);
        for (int i = 0; dr.fp.taps > 1 && i < dr.fp.taps; i++) {
            float t = ((float)i + 0.5f) / (float)dr.fp.taps - 0.5f;
            dr.tap_u[i] = (int16_t)round_int(dr.fp.axis_u * t * dr.fp.level->w * TEXEL);
            dr.tap_v[i] = (int16_t)round_int(dr.fp.axis_v * t * dr.fp.level->h * TEXEL);
        }
    }

    const V cols = hs::Load(d16, lane_tables.col), odd_row = hs::Load(d16, lane_tables.odd_row);
    const float q_least = std::min(v0.inv_w, std::min(v1.inv_w, v2.inv_w));
    const float q_most  = std::max(v0.inv_w, std::max(v1.inv_w, v2.inv_w));

    // ---- Small triangles: hand off at the vertices ----
    // Needs the edge values themselves in int16 (area under 256 px) and little
    // enough perspective that a linear blend is as good as a divided one.
    if (Barycentrics::fits(edges) && q_most <= q_least * (1.0f + MAX_W_CHANGE)) {
        Handoff h;
        TriLerp lerp;
        Interpolants<TriLerp> sf;
        Barycentrics bary(edges);
        bool loaded = false;
        HWY_ALIGN const float iw[4] = {v0.inv_w, v1.inv_w, v2.inv_w, v2.inv_w};
        HWY_ALIGN int16_t zc[4];
        convert_u16(hs::Div(hs::Set(d4, FIXED_DEPTH_SCALE), hs::Load(d4, iw)), zc);
        sf.depth = lerp.make(zc);

        for (int by = y_min; by <= y_max; by += BLOCK_H) {
            const int rows = std::min(BLOCK_H, y_max - by + 1);
            for (int first = x_min; first <= x_max; first += BLOCK_W) {
                const int bx = std::min(first, x_tile_max - (BLOCK_W - 1)), skip = first - bx;
                Coverage cov;
                if (!cov.begin(edges, bx, by, rows, cols, odd_row)) continue;
                const V col_dead = skip ? gt(set16(skip), cols) : hs::Zero(d16);
                bary.begin(edges, bx, by, cols, odd_row);
                for (int j = 0; j < rows; j += VEC_ROWS, bary.step()) {
                    const bool both = VEC_ROWS == 1 || j + 1 < rows;
                    V dead = hs::Or(cov.next(j), col_dead);
                    if (!both) dead = hs::Or(dead, odd_row);
                    bary.load(lerp);
                    const V z = lerp.at(sf.depth);
                    const V live = hs::Not(hs::Or(dead, depth_test(target, z, bx, by + j, both)));
                    const uint32_t bits = lane_bits(live);
                    if (!bits) continue;
                    if (!loaded) {
                        F4 at[ATTR_COUNT];
                        for (int k = 0; k < ATTR_COUNT; k++) {
                            HWY_ALIGN const float t[4] = {(&v0.r)[k], (&v1.r)[k], (&v2.r)[k], (&v2.r)[k]};
                            at[k] = hs::Load(d4, t);
                        }
                        convert_points(dr, at, h);
                        sf.load(lerp, dr, h);
                        loaded = true;
                    }
                    shade_vector(dr, h, lerp, sf, z, live, bits, bx, by + j, both);
                }
            }
        }
        return;
    }

    // ---- Large triangles: hand off at block corners ----
    walk_blocks(target, edges, v0, v1, v2, setup, x_min, x_max, y_min, y_max, x_tile_max,
        [&](const BlockLerp& lerp, const BlockCorners& corners, auto&& each_vector) {
            Handoff h;
            Interpolants<BlockLerp> sf;
            bool loaded = false;
            each_vector([&](const BlockLerp& at_row, V z, V live, uint32_t bits, int x, int y, bool both) {
                if (!loaded) {
                    F4 at[ATTR_COUNT];
                    for (int k = 0; k < ATTR_COUNT; k++) at[k] = corners.attr(k);
                    convert_points(dr, at, h);
                    sf.load(lerp, dr, h);
                    loaded = true;
                }
                shade_vector(dr, h, at_row, sf, z, live, bits, x, y, both);
            });
        });
}

void draw_cone_fixed(const FixedTarget& target, const LuminaireConeBuffer& cone,
                     const Vector3f& light_pos, const Vector3f& spot_dir,
                     int x_tile_min, int x_tile_max, int y_tile_min, int y_tile_max) {
    const Vector3f axis = spot_dir.normalized();
    const hs::Repartition<uint8_t, decltype(d16)> d8u;
    const uint32_t rgb_bits = target.format->Rmask | target.format->Gmask | target.format->Bmask;
    for (size_t i = 0; i < cone.tris.count; i++) {
        const RasterTriangleSetup& setup = cone.tris[i].setup;
        const TriangleIndices& corner = cone.tris[i].indices;
        const VertexVaryings& v0 = cone.vertices[corner.v[0]];
        const VertexVaryings& v1 = cone.vertices[corner.v[1]];
        const VertexVaryings& v2 = cone.vertices[corner.v[2]];
        EdgeSetup edges;
        if (!build_edges(v0, v1, v2, edges)) continue;
        const int x_min = std::max(setup.x_min, x_tile_min), x_max = std::min(setup.x_max, x_tile_max);
        const int y_min = std::max(setup.y_min, y_tile_min), y_max = std::min(setup.y_max, y_tile_max);
        if (x_min > x_max || y_min > y_max) continue;
        walk_blocks(target, edges, v0, v1, v2, setup, x_min, x_max, y_min, y_max, x_tile_max,
            [&](const BlockLerp& lerp, const BlockCorners& corners, auto&& each_vector) {
                BlockLerp::Value glow;
                bool loaded = false;
                each_vector([&](const BlockLerp& at_row, V, V live, uint32_t, int x, int y, bool both) {
                    if (!loaded) {
                        // Brightness is smooth, so the whole falloff is evaluated at
                        // the corners and only its result (Q10.5) is interpolated.
                        HWY_ALIGN float a[ATTR_COUNT][4], add[4];
                        for (int k = A_NX; k <= A_EZ; k++) hs::Store(corners.attr(k), d4, a[k]);
                        for (int i = 0; i < 4; i++) {
                            const Vector3f n(a[A_NX][i], a[A_NY][i], a[A_NZ][i]), p(a[A_EX][i], a[A_EY][i], a[A_EZ][i]);
                            constexpr float cone_len = 4.5f;
                            const float along = fminf(1.0f, fmaxf(0.0f, (p - light_pos).dot(axis) / cone_len));
                            const float len2  = fmaxf(n.squaredNorm() * p.squaredNorm(), 1e-12f);
                            const float edge  = fminf(1.0f, fabsf(n.dot(p)) / (sqrtf(len2) * 0.45f));
                            add[i] = 255.0f * 32.0f * 0.22f * (0.5f + 0.5f * cosf((float)M_PI * along)) * edge * edge * (3.0f - 2.0f * edge);
                        }
                        HWY_ALIGN int16_t c[8];
                        convert_pair(hs::Load(d4, add), hs::Load(d4, add), 0.0f, 16383.0f, c);
                        glow = lerp.make(c);
                        loaded = true;
                    }
                    // Same add on every channel: replicate to bytes, saturate.
                    V v = hs::And(hs::ShiftRight<5>(hs::Max(at_row.at(glow), hs::Zero(d16))), live);
                    v = hs::Or(v, hs::ShiftLeft<8>(v));
                    const V32 keep = hs::Set(du32, rgb_bits);
                    uint32_t* row0 = (uint32_t*)(target.pixels + (size_t)y * target.pitch) + x;
                    const Halves<uint32_t> pix = halves(row0, both ? (uint32_t*)((uint8_t*)row0 + target.pitch) : row0);
                    auto add_to = [&](uint32_t* p, V twice) {
                        auto sum = hs::SaturatedAdd(hs::BitCast(d8u, hs::LoadU(du32, p)), hs::BitCast(d8u, hs::And(as32(twice), keep)));
                        hs::StoreU(hs::BitCast(du32, sum), du32, p);
                    };
                    add_to(pix.lo, hs::InterleaveWholeLower(d16, v, v));
                    if (both) add_to(pix.hi, hs::InterleaveWholeUpper(d16, v, v));
                });
            });
    }
}

// ---- Shadow map ----
void draw_shadow_triangle_fixed(ShadowDepth* shadow_depth, int shadow_size,
                                const ShadowVertex& v0, const ShadowVertex& v1, const ShadowVertex& v2,
                                int x_tile_min, int x_tile_max, int y_tile_min, int y_tile_max, int screendoor_mask) {
    const int x_min = std::max((int)floorf(fminf(v0.x, fminf(v1.x, v2.x))), x_tile_min);
    const int x_max = std::min((int)ceilf (fmaxf(v0.x, fmaxf(v1.x, v2.x))), x_tile_max);
    const int y_min = std::max((int)floorf(fminf(v0.y, fminf(v1.y, v2.y))), y_tile_min);
    const int y_max = std::min((int)ceilf (fmaxf(v0.y, fmaxf(v1.y, v2.y))), y_tile_max);
    if (x_min > x_max || y_min > y_max) return;
    EdgeSetup edges;
    if (!build_edges(v0, v1, v2, edges)) return;

    const V cols = hs::Load(d16, lane_tables.col), odd_row = hs::Load(d16, lane_tables.odd_row);
    const V far_ = set16(-1);
    // Depth is linear in screen space here, so either handoff is exact.
    const bool small = Barycentrics::fits(edges);
    TriLerp tri;
    TriLerp::Value tri_z;
    Barycentrics bary(edges);
    float z0 = v0.z * 65535.0f, zx = 0.0f, zy = 0.0f;
    if (small) {
        HWY_ALIGN const float z[4] = {v0.z, v1.z, v2.z, v2.z};
        HWY_ALIGN int16_t c[4];
        convert_u16(hs::Mul(hs::Load(d4, z), hs::Set(d4, 65535.0f)), c);
        tri_z = tri.make(c);
    } else {
        const float area = (v1.x - v0.x) * (v2.y - v0.y) - (v1.y - v0.y) * (v2.x - v0.x);
        if (area == 0.0f) return;
        const float d1 = (v1.z - v0.z) * 65535.0f / area, d2 = (v2.z - v0.z) * 65535.0f / area;
        zx = d1 * (v2.y - v0.y) - d2 * (v1.y - v0.y);
        zy = d2 * (v1.x - v0.x) - d1 * (v2.x - v0.x);
    }

    for (int by = y_min; by <= y_max; by += BLOCK_H) {
        const int rows = std::min(BLOCK_H, y_max - by + 1);
        for (int first = x_min; first <= x_max; first += BLOCK_W) {
            const int bx = std::min(first, x_tile_max - (BLOCK_W - 1)), skip = first - bx;
            Coverage cov;
            if (!cov.begin(edges, bx, by, rows, cols, odd_row)) continue;
            const V col_dead = gt(set16(skip), cols);
            BlockLerp block;
            BlockLerp::Value block_z;
            if (small) {
                bary.begin(edges, bx, by, cols, odd_row);
            } else {
                const float z = z0 + zx * ((float)bx + 0.5f - v0.x) + zy * ((float)by + 0.5f - v0.y);
                HWY_ALIGN const float zc[4] = {z, z + zx * 8.0f, z + zy * 8.0f, z + (zx + zy) * 8.0f};
                HWY_ALIGN int16_t c[4];
                convert_u16(hs::Load(d4, zc), c);
                block.fx = hs::ShiftLeft<12>(cols);
                block_z  = block.make(c);
            }
            for (int j = 0; j < rows; j += VEC_ROWS) {
                const bool both = VEC_ROWS == 1 || j + 1 < rows;
                V dead = hs::Or(cov.next(j), col_dead), z;
                if (small) {
                    bary.load(tri);
                    bary.step();
                    z = tri.at(tri_z);
                } else {
                    block.fy = hs::Load(d16, lane_tables.fy[0] + j * BLOCK_W);
                    z = block.at(block_z);
                }
                if (screendoor_mask >= 0) {
                    const int y = by + j;
                    dead = hs::Or(dead, load16(lane_tables.stipple[screendoor_mask & 7][y & 3] + (bx & 3),
                                               lane_tables.stipple[screendoor_mask & 7][(y + 1) & 3] + (bx & 3)));
                }
                int16_t* row0 = (int16_t*)shadow_depth + (size_t)(by + j) * shadow_size + bx;
                int16_t* row1 = both ? row0 + shadow_size : row0;
                // Dead lanes become the far value, which the min ignores.
                auto nearest = hs::Min(hs::BitCast(du16, load16(row0, row1)), hs::BitCast(du16, hs::Or(z, hs::And(dead, far_))));
                store16(hs::BitCast(d16, nearest), row0, row1, both);
            }
        }
    }
}

#pragma once
// SIMD kernels of the T&L stage: vertex transform, triangle culling, raster setup
// and sphere occlusion. Each handles one vertex, triangle or sphere per lane, 8 at a
// time with AVX2 and 4 with NEON / wasm.

#include <cstdint>
#include <cstring>
#include <vector>

#include <Eigen/Dense>
#include "hwy/highway.h"

#include "clip.h"
#include "cull.h"
#include "draw.h"
#include "geometry.h"
#include "render_buffers.h"
#include "render_config.h"
#include "shadow.h"

namespace tl_simd {

namespace hs = hwy::HWY_NAMESPACE;

constexpr hs::CappedTag<float, 8> df;
constexpr hs::RebindToSigned<decltype(df)> di;
using F = hs::VFromD<decltype(df)>;
using I = hs::VFromD<decltype(di)>;
using M = hs::MFromD<decltype(df)>;
constexpr int LANES = (int)hs::MaxLanes(df);
static_assert(LANES <= FRAME_ARRAY_SLACK, "kernels store whole vectors past the last element");

static inline F set(float v) { return hs::Set(df, v); }
static inline F as_float(I v) { return hs::BitCast(df, v); }
static inline I as_int(F v) { return hs::BitCast(di, v); }
static inline F min3(F a, F b, F c) { return hs::Min(a, hs::Min(b, c)); }
static inline F max3(F a, F b, F c) { return hs::Max(a, hs::Max(b, c)); }
static inline uint32_t mask_bits(M m) {
    uint8_t bytes[8] = {};
    hs::StoreMaskBits(df, m, bytes);
    return bytes[0];
}

struct Vec3 {
    F x, y, z;
    static Vec3 splat(const Eigen::Vector3f& v) { return {set(v.x()), set(v.y()), set(v.z())}; }
};
static inline Vec3 operator-(const Vec3& a, const Vec3& b) { return {hs::Sub(a.x, b.x), hs::Sub(a.y, b.y), hs::Sub(a.z, b.z)}; }
static inline F dot(const Vec3& a, const Vec3& b) { return hs::MulAdd(a.x, b.x, hs::MulAdd(a.y, b.y, hs::Mul(a.z, b.z))); }
static inline Vec3 cross(const Vec3& a, const Vec3& b) {
    return {hs::MulSub(a.y, b.z, hs::Mul(a.z, b.y)), hs::MulSub(a.z, b.x, hs::Mul(a.x, b.z)), hs::MulSub(a.x, b.y, hs::Mul(a.y, b.x))};
}

// One matrix row; `point` includes the translation, `direction` does not.
struct Row {
    F x, y, z, w;
    Row(const Eigen::Matrix4f& m, int r) : x(set(m(r, 0))), y(set(m(r, 1))), z(set(m(r, 2))), w(set(m(r, 3))) {}
    F point(const Vec3& p) const { return hs::MulAdd(x, p.x, hs::MulAdd(y, p.y, hs::MulAdd(z, p.z, w))); }
    F direction(const Vec3& p) const { return hs::MulAdd(x, p.x, hs::MulAdd(y, p.y, hs::Mul(z, p.z))); }
};

// ---- Four floats per element <-> four vectors ----
struct Quad { F a, b, c, d; };
// 4x4 transpose within each 128-bit half; its own inverse.
static inline Quad transpose(const Quad& q) {
    const F ac0 = hs::InterleaveLower(df, q.a, q.c), ac1 = hs::InterleaveUpper(df, q.a, q.c);
    const F bd0 = hs::InterleaveLower(df, q.b, q.d), bd1 = hs::InterleaveUpper(df, q.b, q.d);
    return {hs::InterleaveLower(df, ac0, bd0), hs::InterleaveUpper(df, ac0, bd0),
            hs::InterleaveLower(df, ac1, bd1), hs::InterleaveUpper(df, ac1, bd1)};
}
// Lanes k and k + 4 of four-float elements share a vector when there are 8 lanes.
// Templates, so the 128-bit targets never instantiate the split.
template <class D, class Address>
static HWY_INLINE hs::VFromD<D> load_rows(D d, Address&& address, int k) {
    if constexpr (hs::MaxLanes(D()) == 8) {
        const hs::Half<D> half;
        return hs::Combine(d, hs::LoadU(half, address(k + 4)), hs::LoadU(half, address(k)));
    } else {
        return hs::LoadU(d, address(k));
    }
}
template <class D, class Address>
static HWY_INLINE void store_rows(D d, hs::VFromD<D> v, Address&& address, int k) {
    if constexpr (hs::MaxLanes(D()) == 8) {
        const hs::Half<D> half;
        hs::StoreU(hs::LowerHalf(half, v), half, address(k));
        hs::StoreU(hs::UpperHalf(half, v), half, address(k + 4));
    } else {
        hs::StoreU(v, d, address(k));
    }
}
// Element `lane` is the float4 at address(lane).
template <class Address>
static HWY_INLINE Quad load4(Address&& address) {
    return transpose({load_rows(df, address, 0), load_rows(df, address, 1), load_rows(df, address, 2), load_rows(df, address, 3)});
}
template <class T>
static HWY_INLINE void store4(const Quad& q, T* first, int float_offset) {
    static_assert(sizeof(T) % sizeof(float) == 0, "stored through float pointers");
    auto address = [&](int k) { return (float*)(first + k) + float_offset; };
    const Quad rows = transpose(q);
    store_rows(df, rows.a, address, 0);
    store_rows(df, rows.b, address, 1);
    store_rows(df, rows.c, address, 2);
    store_rows(df, rows.d, address, 3);
}

// ---- Vertices ----
enum VertexFlag : int {
    OUTSIDE_NEAR        = 1, // in front of the camera near plane
    OUTSIDE_SHADOW_NEAR = 2, // in front of the spotlight's
    OUTSIDE_CONE        = 4, // outside the spotlight's outer cone
};
struct EyeVertex { float x, y, z; int flags; };

// Transform every vertex of `mesh` once. Always writes `eye`; writes `varyings` when
// the instance is on camera and `shadow_out` when it can cast a shadow. Vertices in
// front of a near plane hold garbage there: their flag sends triangles to the clipper.
static inline void transform_vertices(const Mesh& mesh, const Eigen::Matrix4f& model_view, const TLSharedData& tl,
                                      const Eigen::Vector3f* tint,
                                      EyeVertex* eye, VertexVaryings* varyings, ShadowVertex* shadow_out) {
    const Row mv[3] = {{model_view, 0}, {model_view, 1}, {model_view, 2}};
    const Row pr[4] = {{tl.projection, 0}, {tl.projection, 1}, {tl.projection, 2}, {tl.projection, 3}};
    const Row sh[4] = {{tl.shadow_matrix, 0}, {tl.shadow_matrix, 1}, {tl.shadow_matrix, 2}, {tl.shadow_matrix, 3}};
    const Row shadow_view_z(tl.shadow_view_matrix, 2);
    const Vec3 light_pos = Vec3::splat(tl.light_pos), light_dir = Vec3::splat(tl.light_dir), spot_dir = Vec3::splat(tl.spot_dir);
    const F one = set(1.0f), zero = hs::Zero(df);
    const F half_w = set(0.5f * (float)tl.screen_width), half_h = set(0.5f * (float)tl.screen_height);
    const F map_scale = set((float)(SHADOW_MAP_SIZE - 1));
    const F outer_cos2 = set(tl.spot_outer_cos * tl.spot_outer_cos);
    auto flag = [](M m, int bit) { return hs::And(as_int(hs::VecFromMask(df, m)), hs::Set(di, bit)); };

    for (int i = 0; i < mesh.vertex_count; i += LANES) {
        auto in = [&](Mesh::Stream s) { return hs::LoadU(df, mesh.stream(s) + i); };
        const Vec3 p{in(Mesh::PX), in(Mesh::PY), in(Mesh::PZ)};
        const Vec3 e{mv[0].point(p), mv[1].point(p), mv[2].point(p)};
        I flags = flag(hs::Gt(hs::Add(e.z, set(NEAR_PLANE)), zero), OUTSIDE_NEAR);
        const F s = sh[0].point(e), t = sh[1].point(e), r = sh[2].point(e), q = sh[3].point(e);

        if (shadow_out) {
            const F inv_q = hs::Div(one, q);
            store4({hs::Mul(hs::Mul(s, inv_q), map_scale), hs::Mul(hs::Mul(t, inv_q), map_scale), hs::Mul(r, inv_q), zero},
                   shadow_out + i, 0);
            if (tl.use_spotlight) {
                flags = hs::Or(flags, flag(hs::Gt(hs::Add(shadow_view_z.point(e), set(tl.shadow_near)), zero), OUTSIDE_SHADOW_NEAR));
                const Vec3 from_light = e - light_pos;
                const F along = dot(from_light, spot_dir);
                flags = hs::Or(flags, flag(hs::Or(hs::Le(along, zero),
                                                  hs::Lt(hs::Mul(along, along), hs::Mul(outer_cos2, dot(from_light, from_light)))),
                                           OUTSIDE_CONE));
            }
        }
        store4({e.x, e.y, e.z, as_float(flags)}, eye + i, 0);
        if (!varyings) continue;

        const F inv_w = hs::Div(one, pr[3].point(e));
        const Vec3 src_n{in(Mesh::NX), in(Mesh::NY), in(Mesh::NZ)};
        // The model-view 3x3 is orthonormal, so unit normals stay unit.
        const Vec3 n{mv[0].direction(src_n), mv[1].direction(src_n), mv[2].direction(src_n)};
        Vec3 color = tint ? Vec3::splat(*tint) : Vec3{in(Mesh::R), in(Mesh::G), in(Mesh::B)};
        if constexpr (!ENABLE_PHONG_SHADING) {
            Vec3 l = light_dir;
            F light_scale = one;
            if (tl.use_spotlight) {
                l = light_pos - e;
                const F len2 = hs::Max(dot(l, l), set(1e-6f)), inv_len = hs::Div(one, hs::Sqrt(len2));
                l = {hs::Mul(l.x, inv_len), hs::Mul(l.y, inv_len), hs::Mul(l.z, inv_len)};
                const F cone = hs::Mul(hs::Sub(hs::Neg(dot(l, spot_dir)), set(tl.spot_outer_cos)),
                                       set(1.0f / (tl.spot_inner_cos - tl.spot_outer_cos)));
                light_scale = hs::Mul(hs::Min(one, hs::Max(zero, cone)), hs::Div(set(3.5f), hs::MulAdd(set(0.004f), len2, one)));
            }
            const F lit = hs::MulAdd(hs::Mul(hs::Max(zero, dot(n, l)), set(0.8f)), light_scale, set(0.35f));
            color = {hs::Mul(color.x, lit), hs::Mul(color.y, lit), hs::Mul(color.z, lit)};
        }
        VertexVaryings* out = varyings + i;
        static_assert(sizeof(VertexVaryings) == 20 * sizeof(float), "written as five groups of four floats");
        store4({hs::Mul(hs::MulAdd(pr[0].point(e), inv_w, one), half_w),
                hs::Mul(hs::NegMulAdd(pr[1].point(e), inv_w, one), half_h),
                hs::Mul(pr[2].point(e), inv_w), inv_w}, out, 0);
        store4({color.x, color.y, color.z, in(Mesh::A)}, out, 4);
        store4({in(Mesh::U), in(Mesh::V), n.x, n.y}, out, 8);
        store4({n.z, e.x, e.y, e.z}, out, 12);
        store4({s, t, r, q}, out, 16);
    }
}

// ---- Triangle culling ----
// Indices into Mesh::triangles. `clip` lists straddle a near plane.
struct CullLists {
    std::vector<uint32_t> camera, camera_clip, shadow, shadow_clip;
};
// Lit side for the camera, unlit side for the shadow map (which avoids acne).
static inline void cull_triangles(const Mesh& mesh, const EyeVertex* eye, const TLSharedData& tl,
                                  bool camera, bool shadow, bool cone_cull, CullLists& lists) {
    lists.camera.clear(); lists.camera_clip.clear(); lists.shadow.clear(); lists.shadow_clip.clear();
    const Vec3 light = Vec3::splat(tl.use_spotlight ? tl.light_pos : tl.light_dir);
    const F zero = hs::Zero(df);
    const int count = (int)mesh.triangles.size();
    for (int i = 0; i < count; i += LANES) {
        auto corner = [&](int c) { return load4([&](int k) { return &eye[mesh.triangles[std::min(i + k, count - 1)].v[c]].x; }); };
        const Quad q0 = corner(0), q1 = corner(1), q2 = corner(2);
        const Vec3 p0{q0.a, q0.b, q0.c}, p1{q1.a, q1.b, q1.c}, p2{q2.a, q2.b, q2.c};
        const Vec3 n = cross(p1 - p0, p2 - p0);
        const I any = hs::Or(as_int(q0.d), hs::Or(as_int(q1.d), as_int(q2.d)));
        const I all = hs::And(as_int(q0.d), hs::And(as_int(q1.d), as_int(q2.d)));
        auto bits_of = [&](I flags, int bit) { return mask_bits(hs::RebindMask(df, hs::Ne(hs::And(flags, hs::Set(di, bit)), hs::Zero(di)))); };
        const uint32_t valid = i + LANES <= count ? (1u << LANES) - 1 : (1u << (count - i)) - 1;
        auto append = [&](std::vector<uint32_t>& list, uint32_t bits) {
            for (bits &= valid; bits; bits &= bits - 1) list.push_back((uint32_t)(i + __builtin_ctz(bits)));
        };
        if (camera) {
            const uint32_t clipped = bits_of(any, OUTSIDE_NEAR);
            append(lists.camera, mask_bits(hs::Le(dot(n, p0), zero)) & ~clipped);
            append(lists.camera_clip, clipped & ~bits_of(all, OUTSIDE_NEAR));
        }
        if (shadow) {
            uint32_t casts = mask_bits(hs::Lt(dot(n, tl.use_spotlight ? light - p0 : light), zero));
            if (cone_cull) casts &= ~bits_of(all, OUTSIDE_CONE);
            const uint32_t clipped = bits_of(any, OUTSIDE_SHADOW_NEAR);
            append(lists.shadow, casts & ~clipped);
            append(lists.shadow_clip, casts & clipped & ~bits_of(all, OUTSIDE_SHADOW_NEAR));
        }
    }
}

// ---- Tiles ----
struct TileRange { int first_col, last_col, first_strip, last_strip; };
struct TileRanges {
    HWY_ALIGN int first_col[LANES], last_col[LANES], first_strip[LANES], last_strip[LANES];
    // From inclusive pixel bounds already clamped to the surface. The operands are
    // small integers, so the rounded quotient never reaches the next integer.
    TileRanges(I x_min, I x_max, I y_min, I y_max, int width, int height) {
        auto tile = [](I v, int splits, int extent, int* out) {
            hs::Store(hs::ConvertTo(di, hs::Div(hs::ConvertTo(df, hs::Mul(v, hs::Set(di, splits))), set((float)extent))), di, out);
        };
        tile(x_min, TILE_X_SPLITS, width, first_col);
        tile(x_max, TILE_X_SPLITS, width, last_col);
        tile(y_min, NUM_STRIPS, height, first_strip);
        tile(y_max, NUM_STRIPS, height, last_strip);
    }
    TileRange operator[](int k) const { return {first_col[k], last_col[k], first_strip[k], last_strip[k]}; }
};
// True where [lo, hi] contains a pixel centre, with room for the fixed-point raster's
// snap to 1/64 px. Slivers between centres never draw.
static inline M spans_center(F lo, F hi) {
    return hs::Le(hs::Ceil(hs::Sub(lo, set(0.5f + 1.0f / 64.0f))), hs::Floor(hs::Sub(hi, set(0.5f - 1.0f / 64.0f))));
}

// ---- Raster setup ----
// Appends the triangles that can touch a pixel to `out` and calls
// emit(index in out, mean z, tiles) for each.
template <class Emit>
static HWY_INLINE void setup_triangles(const TriangleIndices* tris, size_t count, const VertexVaryings* vertices,
                                       const PackedTexture* texture, bool opaque, bool debug_unlit_red,
                                       int width, int height, FrameArray<RenderTriangle>& out, Emit&& emit) {
    RenderTriangle* dst = out.grow(count);
    const F half = set(0.5f);
    const I zero_i = hs::Zero(di);
    for (size_t i = 0; i < count; i += LANES) {
        auto corner = [&](int c) { return load4([&](int k) { return &vertices[tris[std::min(i + k, count - 1)].v[c]].x; }); };
        const Quad v0 = corner(0), v1 = corner(1), v2 = corner(2);
        const F x_lo = min3(v0.a, v1.a, v2.a), x_hi = max3(v0.a, v1.a, v2.a);
        const F y_lo = min3(v0.b, v1.b, v2.b), y_hi = max3(v0.b, v1.b, v2.b);
        const I x_min = hs::Max(hs::ConvertTo(di, x_lo), zero_i), x_max = hs::Min(hs::ConvertTo(di, x_hi), hs::Set(di, width - 1));
        const I y_min = hs::Max(hs::ConvertTo(di, y_lo), zero_i), y_max = hs::Min(hs::ConvertTo(di, y_hi), hs::Set(di, height - 1));
        // Edge functions w0:v1->v2, w1:v2->v0, w2:v0->v1; A=dw/dx, B=dw/dy.
        const F A0 = hs::Sub(v2.b, v1.b), B0 = hs::Sub(v1.a, v2.a);
        const F A1 = hs::Sub(v0.b, v2.b), B1 = hs::Sub(v2.a, v0.a);
        const F A2 = hs::Sub(v1.b, v0.b), B2 = hs::Sub(v0.a, v1.a);
        const F area = hs::MulSub(A1, B2, hs::Mul(A2, B1));

        M keep = hs::And(hs::Ge(hs::Abs(area), set(0.0001f)), hs::And(spans_center(x_lo, x_hi), spans_center(y_lo, y_hi)));
        keep = hs::And(keep, hs::RebindMask(df, hs::And(hs::Le(x_min, x_max), hs::Le(y_min, y_max))));
        uint32_t bits = mask_bits(keep);
        if (count - i < (size_t)LANES) bits &= (1u << (count - i)) - 1;
        if (!bits) continue;

        // Edge constants anchored at the pixel centre and computed once per triangle,
        // so every tile sees identical edge values (watertight shared edges).
        auto edge_constant = [&](F A, F B, const Quad& v) { return hs::MulAdd(A, hs::Sub(half, v.a), hs::Mul(B, hs::Sub(half, v.b))); };
        const F K0 = edge_constant(A0, B0, v2), K1 = edge_constant(A1, B1, v0), K2 = edge_constant(A2, B2, v1);
        const F invw_max = max3(v0.d, v1.d, v2.d), invw_min = min3(v0.d, v1.d, v2.d);
        const F span = hs::Div(hs::Sub(invw_max, invw_min), hs::Max(invw_max, set(0.000001f)));
        const F extent = hs::ConvertTo(df, hs::Max(hs::Sub(x_max, x_min), hs::Sub(y_max, y_min)));
        const F perspective = hs::IfThenElseZero(hs::Gt(hs::Mul(span, extent), set(NORMAL_PERSPECTIVE_THRESHOLD)),
                                                 as_float(hs::Set(di, 1)));

        static_assert(sizeof(RasterTriangleSetup) == 16 * sizeof(float), "written as four groups of four words");
        RasterTriangleSetup setups[LANES];
        store4({as_float(x_min), as_float(x_max), as_float(y_min), as_float(y_max)}, setups, 0);
        store4({area, A0, B0, A1}, setups, 4);
        store4({B1, A2, B2, K0}, setups, 8);
        store4({K1, K2, perspective, as_float(hs::Set(di, opaque))}, setups, 12);
        HWY_ALIGN float mean_z[LANES];
        hs::Store(hs::Mul(hs::Add(v0.c, hs::Add(v1.c, v2.c)), set(1.0f / 3.0f)), df, mean_z);
        const TileRanges tiles(x_min, x_max, y_min, y_max, width, height);
        for (; bits; bits &= bits - 1) {
            const int k = __builtin_ctz(bits);
            *dst++ = {setups[k], tris[i + k], debug_unlit_red, texture};
            emit(out.count++, mean_z[k], tiles[k]);
        }
    }
}

// The shadow map's counterpart: its rasterizer needs no setup, only bounds and tiles.
template <class Emit>
static HWY_INLINE void setup_shadow_triangles(const TriangleIndices* tris, size_t count, const ShadowVertex* vertices,
                                              int screendoor_mask, FrameArray<ShadowTriangle>& out, Emit&& emit) {
    ShadowTriangle* dst = out.grow(count);
    const F zero = hs::Zero(df), last = set((float)(SHADOW_MAP_SIZE - 1));
    for (size_t i = 0; i < count; i += LANES) {
        auto corner = [&](int c) { return load4([&](int k) { return &vertices[tris[std::min(i + k, count - 1)].v[c]].x; }); };
        const Quad v0 = corner(0), v1 = corner(1), v2 = corner(2);
        const F x_lo = min3(v0.a, v1.a, v2.a), x_hi = max3(v0.a, v1.a, v2.a);
        const F y_lo = min3(v0.b, v1.b, v2.b), y_hi = max3(v0.b, v1.b, v2.b);
        const F x_min = hs::Floor(x_lo), x_max = hs::Ceil(x_hi), y_min = hs::Floor(y_lo), y_max = hs::Ceil(y_hi);
        const M on_map = hs::And(hs::And(hs::Ge(x_max, zero), hs::Le(x_min, last)), hs::And(hs::Ge(y_max, zero), hs::Le(y_min, last)));
        uint32_t bits = mask_bits(hs::And(on_map, hs::And(spans_center(x_lo, x_hi), spans_center(y_lo, y_hi))));
        if (count - i < (size_t)LANES) bits &= (1u << (count - i)) - 1;
        if (!bits) continue;
        HWY_ALIGN float mean_z[LANES];
        hs::Store(hs::Mul(hs::Add(v0.c, hs::Add(v1.c, v2.c)), set(1.0f / 3.0f)), df, mean_z);
        auto clamped = [&](F v) { return hs::ConvertTo(di, hs::Min(hs::Max(v, zero), last)); };
        const TileRanges tiles(clamped(x_min), clamped(x_max), clamped(y_min), clamped(y_max), SHADOW_MAP_SIZE, SHADOW_MAP_SIZE);
        for (; bits; bits &= bits - 1) {
            const int k = __builtin_ctz(bits);
            *dst++ = {tris[i + k], screendoor_mask};
            emit(out.count++, mean_z[k], tiles[k]);
        }
    }
}

// ---- Occlusion ----
// Is a sphere at `p` fully hidden behind any occluder, seen from the point `viewer`?
// With A and B the half-angles of occluder and sphere, hidden means the angle between
// their centres is at most A - 2B; sin and cos of both follow from the radii.
static inline bool occluded_from_point(const Eigen::Vector3f& viewer, const Eigen::Vector3f& p, float p_radius,
                                       const std::vector<OccluderEye>& occluders) {
    static_assert(sizeof(OccluderEye) == 4 * sizeof(float), "loaded as four floats");
    const Eigen::Vector3f to_p = p - viewer;
    const float p_dist2 = to_p.squaredNorm(), p_dist = sqrtf(p_dist2);
    const float sin_b = fminf(0.999f, p_radius / p_dist);
    const float cos_2b = 1.0f - 2.0f * sin_b * sin_b, sin_2b = 2.0f * sin_b * sqrtf(1.0f - sin_b * sin_b);
    if (cos_2b <= 0.0f) return false;
    const Vec3 eye = Vec3::splat(viewer), to_pv = Vec3::splat(to_p);
    const int count = (int)occluders.size();
    for (int i = 0; i < count; i += LANES) {
        const Quad o = load4([&](int k) { return occluders[std::min(i + k, count - 1)].eye_pos.data(); });
        const Vec3 to_occ = Vec3{o.a, o.b, o.c} - eye;
        const F dist2 = dot(to_occ, to_occ), dist = hs::Sqrt(dist2);
        const F sin_a = hs::Min(set(0.999f), hs::Div(o.d, dist));
        const F cos_a = hs::Sqrt(hs::NegMulAdd(sin_a, sin_a, set(1.0f)));
        const F cos_limit = hs::MulAdd(cos_a, set(cos_2b), hs::Mul(sin_a, set(sin_2b)));
        const M hidden = hs::And(hs::And(hs::Gt(dist2, set(0.000001f)), hs::Lt(dist2, set(p_dist2))),
                                 hs::And(hs::Gt(sin_a, set(sin_2b)),
                                         hs::Ge(dot(to_occ, to_pv), hs::Mul(cos_limit, hs::Mul(dist, set(p_dist))))));
        if (!hs::AllFalse(df, hidden)) return true;
    }
    return false;
}
// The same for a directional light: inside the cylinder an occluder casts along -light_dir?
static inline bool occluded_from_direction(const Eigen::Vector3f& light_dir, const Eigen::Vector3f& p, float p_radius,
                                           const std::vector<OccluderEye>& occluders) {
    const Vec3 pv = Vec3::splat(p), axis = Vec3::splat(light_dir);
    const int count = (int)occluders.size();
    for (int i = 0; i < count; i += LANES) {
        const Quad o = load4([&](int k) { return occluders[std::min(i + k, count - 1)].eye_pos.data(); });
        const Vec3 to_occ = Vec3{o.a, o.b, o.c} - pv;
        const F behind = dot(to_occ, axis), reach = hs::Add(o.d, set(p_radius));
        const M hidden = hs::And(hs::Gt(behind, set(p_radius)),
                                 hs::Le(hs::NegMulAdd(behind, behind, dot(to_occ, to_occ)), hs::Mul(reach, reach)));
        if (!hs::AllFalse(df, hidden)) return true;
    }
    return false;
}

} // namespace tl_simd

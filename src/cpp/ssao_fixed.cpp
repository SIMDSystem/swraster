#include "raster_fixed.h"

#include <algorithm>
#include <cmath>

#include "fixed_simd.h"

using namespace fixed_point;

// Hemisphere SSAO in int16, one kernel tap at a time across a vector of pixels
// (the float version runs four taps of one pixel at a time). Same kernel, radius,
// bias and falloff as apply_ssao_strip; reads the 16-bit linear depth buffer.

namespace {

constexpr int   TAPS          = 8;
constexpr float WORLD_RADIUS  = 0.7f;
constexpr float DEPTH_BIAS    = 0.03f;
constexpr int   MAX_RADIUS_PX = 16;       // keeps reads inside the 3x3 tile neighbourhood
constexpr float ONE15         = 32767.0f;

struct Tap { int16_t x, y, z; };
struct SsaoTables {
    Tap     taps[TAPS];
    int16_t lane[LANES];                  // 0, 1, 2, ...
    int16_t noise[LANES];                 // interleaved gradient noise step per column, turns * 2^16
    SsaoTables() {
        uint32_t s = 0x9e3779b9u;
        auto rnd = [&] { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return (s & 0xffffffu) / 16777216.0f; };
        for (int i = 0; i < TAPS; i++) {
            float x = rnd() * 2.0f - 1.0f, y = rnd() * 2.0f - 1.0f, z = rnd();
            float l = sqrtf(x * x + y * y + z * z);
            if (l < 1e-4f) { x = 0; y = 0; z = 1; l = 1; }
            float f = (float)i / (float)TAPS, scale = (0.1f + 0.9f * f * f) * ONE15 / l;
            taps[i] = {(int16_t)round_int(x * scale), (int16_t)round_int(y * scale), (int16_t)round_int(z * scale)};
        }
        for (int i = 0; i < LANES; i++) {
            lane[i]  = (int16_t)i;
            noise[i] = (int16_t)(uint16_t)round_int(0.06711056f * 65536.0f * (float)i);
        }
    }
};
const SsaoTables tables;

static inline V neg_if(V v, V sign) { return hs::Sub(hs::Xor(v, sign), sign); }   // sign: 0 / -1

// sin(pi * x) for x in Q15 [-1, 1): a parabola plus one correction, within 0.1%.
static inline V sin_pi(V x) {
    V p = mulq15(x, hs::Sub(set16(32767), hs::Abs(x)));
    p = hs::SaturatedAdd(p, p);
    p = hs::SaturatedAdd(p, p);
    return hs::Add(p, mulq15(hs::Sub(mulq15(p, hs::Abs(p)), p), set16((int)(0.225f * ONE15))));
}

// 1 / (1 + a) for a in Q15 [0, 1]: linear guess, two Newton steps. Q15 result.
static inline V recip_one_plus(V a) {
    const V d = hs::Add(set16(16384), hs::ShiftRight<1>(a));          // (1 + a) / 2, Q15
    V y = hs::Sub(set16(23130), mulq15(d, set16(15420)));             // 48/17 - 32/17 d, Q13
    for (int i = 0; i < 2; i++) y = hs::Add(y, mulq15(y, hs::ShiftLeft<2>(hs::Sub(set16(8192), mulq15(d, y)))));
    return hs::SaturatedAdd(y, y);
}

// smoothstep(min(1, radius / distance)) without the divide: the curve is convex
// past the radius, so it is the maximum of a few lines. Distance in depth steps,
// result Q14.
static inline V range_falloff(V dist) {
    const V near_ = hs::Min(dist, set16(700)), mid = hs::Min(dist, set16(1500)), far_ = hs::Min(dist, set16(4000));
    V v = hs::Sub(set16(25674), hs::Mul(near_, set16(39)));
    v = hs::Max(v, hs::Sub(set16(15509), hs::Mul(mid, set16(16))));
    v = hs::Max(v, hs::Sub(set16(6630), hs::Mul(mid, set16(4))));
    v = hs::Max(v, hs::Sub(set16(1901), hs::ShiftRight<1>(far_)));
    return hs::Min(hs::Max(v, hs::Zero(d16)), set16(16383));
}

} // namespace

void apply_ssao_fixed(const FixedTarget& target, int x_tile_min, int x_tile_max, int y_tile_min, int y_tile_max,
                      uint32_t frame_index, float proj00, float proj11) {
    static_assert(WORLD_RADIUS * FIXED_DEPTH_SCALE > 223.0f && WORLD_RADIUS * FIXED_DEPTH_SCALE < 225.0f,
                  "range_falloff is fitted to a radius of 224 depth steps");
    const int width = target.width, height = target.height;
    const float focal_y = 0.5f * (float)height * proj11, focal_x = 0.5f * (float)width * proj00;
    const V zero = hs::Zero(d16), lanes = hs::LoadU(d16, tables.lane), one = set16(32767);

    // Screen reach is capped at 16 px, so up to `far_depth` the reach is constant
    // and the world radius is a fixed fraction of depth; past it, the reverse.
    const float far_depth = WORLD_RADIUS * focal_y / (float)MAX_RADIUS_PX * FIXED_DEPTH_SCALE;
    const V radius_share = set16(round_int(2.0f * ONE15 * (float)MAX_RADIUS_PX / focal_y));
    const V radius_cap   = set16(round_int(WORLD_RADIUS * FIXED_DEPTH_SCALE));
    int16_t reach_table[256];                                        // Q10 pixels by depth >> 8
    for (int i = 0; i < 256; i++)
        reach_table[i] = (int16_t)round_int(1024.0f * fminf((float)MAX_RADIUS_PX, WORLD_RADIUS * focal_y * FIXED_DEPTH_SCALE / ((float)i * 256.0f + 128.0f)));
    const V aspect = set16(std::min(32767, round_int(16384.0f * focal_x / focal_y)));   // Q14, ~1

    // View ray per pixel, Q14: eye position = depth * (ray_x, ray_y, -1).
    const float ray_dx = 2.0f / ((float)width * proj00);
    HWY_ALIGN int32_t row_offset[2 * 32 + 1];
    for (int i = -32; i <= 32; i++) row_offset[i + 32] = i * width;

    for (int y = y_tile_min; y <= y_tile_max; y++) {
        const float ray_y = (1.0f - ((float)y + 0.5f) * 2.0f / (float)height) / proj11;
        const V ry = set16(round_int(ray_y * 16384.0f));
        for (int first = x_tile_min; first <= x_tile_max; first += LANES) {
            const int x = std::max(0, std::min(first, x_tile_max - (LANES - 1)));
            const size_t at = (size_t)y * width + x;
            const uint16_t* zp = target.depth + at;
            const V depth = hs::LoadU(d16, (const int16_t*)zp);
            const V sky   = hs::VecFromMask(d16, hs::Eq(depth, set16(-1)));
            const V skip  = hs::Or(sky, gt(set16(first - x), lanes));
            if (hs::AllTrue(d16, hs::MaskFromVec(skip))) continue;

            const size_t plane = (size_t)width * height;
            V nx = hs::LoadU(d16, target.normal + at), ny = hs::LoadU(d16, target.normal + plane + at), nz = hs::LoadU(d16, target.normal + 2 * plane + at);
            HWY_ALIGN int16_t ray[LANES];
            for (int i = 0; i < LANES; i++) ray[i] = (int16_t)round_int((((float)(x + i) + 0.5f) * ray_dx - 1.0f / proj00) * 16384.0f);
            const V rx = hs::Load(d16, ray);
            // Turn the normal toward the eye.
            const V away = hs::BroadcastSignBit(hs::Sub(hs::ShiftRight<1>(nz), hs::Add(mulq15(nx, rx), mulq15(ny, ry))));
            nx = neg_if(nx, away); ny = neg_if(ny, away); nz = neg_if(nz, away);

            // Orthonormal frame around the normal (Duff et al. 2017), then spun by
            // interleaved gradient noise. One divide, by 1 + |nz|.
            const V sign = hs::BroadcastSignBit(nz);
            const V inv  = recip_one_plus(hs::Abs(nz));
            const V xy   = mulq15(mulq15(nx, ny), inv);
            const V tx = hs::Sub(one, mulq15(mulq15(nx, nx), inv)), ty = hs::Neg(xy), tz = hs::Neg(neg_if(nx, sign));
            const V bx = hs::Neg(neg_if(xy, sign)), by = neg_if(hs::Sub(one, mulq15(mulq15(ny, ny), inv)), sign), bz = hs::Neg(ny);

            const float phase = 0.06711056f * (float)x + 0.00583715f * (float)y + 5.588238f * (float)(frame_index & 63u);
            const V n16 = hs::Add(set16((int16_t)(uint16_t)((phase - floorf(phase)) * 65535.0f)), hs::LoadU(d16, tables.noise));
            // frac(52.98 * n): keep the fraction bits of a 0.16 * 6.10 product.
            const auto k = hs::Set(du16, (uint16_t)54254);
            const auto nu = hs::BitCast(du16, n16);
            const V turn = hs::BitCast(d16, hs::Or(hs::ShiftRight<10>(hs::Mul(nu, k)), hs::ShiftLeft<6>(hs::MulHigh(nu, k))));
            const V sn = sin_pi(turn), cs = sin_pi(hs::Add(turn, set16(16384)));
            auto spin = [&](V t, V b, V& t2, V& b2) {
                t2 = hs::SaturatedAdd(mulq15(t, cs), mulq15(b, sn));
                b2 = hs::SaturatedSub(mulq15(b, cs), mulq15(t, sn));
            };
            V ux, uy, uz, vx, vy, vz;
            spin(tx, bx, ux, vx); spin(ty, by, uy, vy); spin(tz, bz, uz, vz);

            // Reach in pixels (Q10) and radius in depth steps.
            const V half_depth = hs::BitCast(d16, hs::ShiftRight<1>(hs::BitCast(du16, depth)));
            const V radius = hs::Min(mulq15(half_depth, radius_share), radius_cap);
            V reach = set16(MAX_RADIUS_PX * 1024);
            const V distant = hs::AndNot(sky, gt(half_depth, set16(std::min(32767, (int)(far_depth * 0.5f)))));
            if (!none(distant)) {
                HWY_ALIGN int16_t r[LANES];
                for (int i = 0; i < LANES; i++) r[i] = reach_table[zp[i] >> 8];
                reach = hs::Load(d16, r);
            }
            const V reach_x = hs::ShiftLeft<1>(mulq15(reach, aspect));
            const V flip = set16((int16_t)0x8000), signed_depth = hs::Xor(depth, flip);
            const V xs = hs::Add(set16(x), lanes);

            V occluded = zero;
            for (const Tap& tap : tables.taps) {
                const V kx = set16(tap.x), ky = set16(tap.y), kz = set16(tap.z);
                auto axis = [&](V u, V v, V n) { return hs::Add(hs::Add(mulq15(u, kx), mulq15(v, ky)), mulq15(n, kz)); };
                const V ox = axis(ux, vx, nx), oy = axis(uy, vy, ny), oz = axis(uz, vz, nz);
                // The radius is under 2% of depth wherever it matters, so the
                // perspective divide reduces to its first-order term, ray * oz.
                V dx = mulq15(hs::Add(hs::ShiftRight<1>(ox), mulq15(oz, rx)), reach_x);         // Q9
                V dy = hs::Neg(mulq15(hs::Add(hs::ShiftRight<1>(oy), mulq15(oz, ry)), reach));
                dx = hs::ShiftRight<9>(hs::Add(dx, set16(256)));
                dy = hs::ShiftRight<9>(hs::Add(dy, set16(256)));
                const V sx = hs::Add(xs, dx), sy = hs::Add(set16(y), dy);
                const V off = hs::Or(hs::BroadcastSignBit(hs::Or(sx, sy)), hs::Or(gt(sx, set16(width - 1)), gt(sy, set16(height - 1))));
                HWY_ALIGN int16_t ix[LANES], iy[LANES], g[LANES];
                hs::Store(hs::AndNot(off, dx), d16, ix);
                hs::Store(hs::AndNot(off, dy), d16, iy);
                for (int i = 0; i < LANES; i++) g[i] = (int16_t)zp[i + ix[i] + row_offset[iy[i] + 32]];

                // In front of the sample by more than the bias, and within range.
                const V closer = hs::SaturatedSub(signed_depth, hs::Xor(hs::Load(d16, g), flip));
                const V limit  = hs::Add(mulq15(oz, radius), set16(round_int(DEPTH_BIAS * FIXED_DEPTH_SCALE)));
                const V hit    = hs::AndNot(hs::Or(off, gt(limit, closer)), range_falloff(hs::Abs(hs::Max(closer, set16(-32767)))));
                occluded = hs::Add(occluded, hs::ShiftRight<3>(hit));                            // mean, Q14
            }

            // ao = 1 - 1.25 * mean, no darker than 8%. Skipped lanes keep 1.0,
            // which leaves their pixels unchanged.
            V dark = hs::SaturatedAdd(occluded, occluded);
            dark = hs::SaturatedAdd(dark, hs::ShiftRight<2>(dark));
            const V ao = select(skip, one, hs::Max(hs::Sub(one, dark), set16((int)(0.08f * ONE15))));
            uint32_t* row = (uint32_t*)(target.pixels + (size_t)y * target.pitch) + x;
            const V32 rb_mask = hs::Set(du32, 0x00ff00ffu);
            auto shade = [&](uint32_t* p, V a) {
                const V32 c = hs::LoadU(du32, p);
                auto scale = [&](V v) { return hs::ShiftRight<7>(hs::Add(mulq15(hs::ShiftLeft<7>(v), a), set16(64))); };
                V rb = scale(as16(hs::And(c, rb_mask))), g = scale(as16(hs::And(hs::ShiftRight<8>(c), hs::Set(du32, 0xffu))));
                V32 alpha = hs::And(c, hs::Set(du32, 0xff000000u));
                hs::StoreU(hs::Or(hs::Or(as32(rb), hs::ShiftLeft<8>(as32(g))), alpha), du32, p);
            };
            shade(row, hs::InterleaveWholeLower(d16, ao, ao));
            shade(row + LANES / 2, hs::InterleaveWholeUpper(d16, ao, ao));
        }
    }
}

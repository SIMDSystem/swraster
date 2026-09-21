#include "shadow.h"
#include "draw.h"

#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <algorithm>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__SSE2__) && !defined(__EMSCRIPTEN__)
#include <emmintrin.h>
#endif

using namespace Eigen;

float sample_shadow_compare_bilinear(const ShadowDepth* shadow_depth, int shadow_size,
                                     float s, float t, float r) {
    if (!shadow_depth || shadow_size <= 0) return 1.0f;
    if (s < 0.0f || s > 1.0f || t < 0.0f || t > 1.0f || r < 0.0f || r > 1.0f) {
        return 1.0f;
    }

    float fx = s * (shadow_size - 1);
    float fy = t * (shadow_size - 1);
    int x0 = (int)floorf(fx);
    int y0 = (int)floorf(fy);
    float tx = fx - x0;
    float ty = fy - y0;
    ShadowDepth r16 = shadow_depth_to_u16(r);

    float c00, c10, c01, c11;
#if defined(__ARM_NEON)
    if (x0 >= 0 && y0 >= 0 && x0 + 1 < shadow_size && y0 + 1 < shadow_size) {
        uint16_t d[4] = {
            shadow_depth[(size_t)y0 * shadow_size + x0],
            shadow_depth[(size_t)y0 * shadow_size + x0 + 1],
            shadow_depth[(size_t)(y0 + 1) * shadow_size + x0],
            shadow_depth[(size_t)(y0 + 1) * shadow_size + x0 + 1]
        };
        uint16x4_t depths  = vld1_u16(d);
        uint16x4_t biased  = vqadd_u16(depths, vdup_n_u16(SHADOW_DEPTH_BIAS_U16));
        uint16x4_t visible = vcge_u16(biased, vdup_n_u16(r16));
        uint16_t mask[4];
        vst1_u16(mask, visible);
        c00 = mask[0] ? 1.0f : 0.0f;
        c10 = mask[1] ? 1.0f : 0.0f;
        c01 = mask[2] ? 1.0f : 0.0f;
        c11 = mask[3] ? 1.0f : 0.0f;
    } else
#elif defined(__SSE2__) && !defined(__EMSCRIPTEN__)
    if (x0 >= 0 && y0 >= 0 && x0 + 1 < shadow_size && y0 + 1 < shadow_size) {
        // SSE2 has no unsigned 16-bit compare: biased >= r16 <=> sat(r16 - biased) == 0.
        __m128i depths  = _mm_setr_epi16(
            shadow_depth[(size_t)y0 * shadow_size + x0],
            shadow_depth[(size_t)y0 * shadow_size + x0 + 1],
            shadow_depth[(size_t)(y0 + 1) * shadow_size + x0],
            shadow_depth[(size_t)(y0 + 1) * shadow_size + x0 + 1], 0, 0, 0, 0);
        __m128i biased  = _mm_adds_epu16(depths, _mm_set1_epi16((short)SHADOW_DEPTH_BIAS_U16));
        __m128i visible = _mm_cmpeq_epi16(_mm_subs_epu16(_mm_set1_epi16((short)r16), biased), _mm_setzero_si128());
        int bits = _mm_movemask_epi8(visible);
        c00 = (bits & 0x0001) ? 1.0f : 0.0f;
        c10 = (bits & 0x0004) ? 1.0f : 0.0f;
        c01 = (bits & 0x0010) ? 1.0f : 0.0f;
        c11 = (bits & 0x0040) ? 1.0f : 0.0f;
    } else
#endif
    {
        auto compare = [&](int x, int y) {
            if (x < 0 || x >= shadow_size || y < 0 || y >= shadow_size) return 1.0f;
            ShadowDepth fetched = shadow_depth[(size_t)y * shadow_size + x];
            ShadowDepth biased  = (ShadowDepth)std::min(0xffffu, (uint32_t)fetched + SHADOW_DEPTH_BIAS_U16);
            return (r16 <= biased) ? 1.0f : 0.0f;
        };
        c00 = compare(x0,     y0);
        c10 = compare(x0 + 1, y0);
        c01 = compare(x0,     y0 + 1);
        c11 = compare(x0 + 1, y0 + 1);
    }
    float cx0 = c00 + (c10 - c00) * tx;
    float cx1 = c01 + (c11 - c01) * tx;
    return cx0 + (cx1 - cx0) * ty;
}

float sample_shadow_compare_bilinear_2x2(const ShadowDepth* shadow_depth, int shadow_size,
                                         float s, float t, float r) {
    if (!shadow_depth || shadow_size <= 0) return 1.0f;
    if (r < 0.0f || r > 1.0f) return 1.0f;

    // The four bilinear taps span one 3x3 texel block; resolve each of the 9
    // compares once instead of refetching the 16 overlapping texels of a naive 2x2.
    float sizef = (float)(shadow_size - 1);
    uint32_t r16 = (uint32_t)shadow_depth_to_u16(r);

    float fx = s * sizef;
    float fy = t * sizef;
    int   nx = (int)floorf(fx);
    int   ny = (int)floorf(fy);
    float fxr = fx - (float)nx;
    float fyr = fy - (float)ny;

    float wx = fxr < 0.5f ? fxr + 0.5f : fxr - 0.5f;
    float wy = fyr < 0.5f ? fyr + 0.5f : fyr - 0.5f;

    // Clamp is a branch-free backstop; callers gate this on the spotlight cone.
    int max_base = shadow_size - 3;
    int col_base = std::min(std::max(fxr < 0.5f ? nx - 1 : nx, 0), max_base);
    int row_base = std::min(std::max(fyr < 0.5f ? ny - 1 : ny, 0), max_base);

    const uint32_t bias = SHADOW_DEPTH_BIAS_U16;
    float grid[3][3];
    for (int gy = 0; gy < 3; gy++) {
        size_t base = (size_t)(row_base + gy) * shadow_size + col_base;
        for (int gx = 0; gx < 3; gx++) {
            uint32_t biased = std::min(0xffffu, (uint32_t)shadow_depth[base + gx] + bias);
            grid[gy][gx] = (float)(r16 <= biased);
        }
    }

    // The four 2x2 bilinear taps over the 3x3 grid collapse to one separable
    // weighted sum: column weights {1-wx, 1, wx}, row weights {1-wy, 1, wy}
    // (each grid cell's total contribution across the four taps). Fewer ops than
    // the tap loop and trivially vectorizable; identical result (grid is 0/1).
    float cw0 = 1.0f - wx, cw2 = wx;
    float rw0 = 1.0f - wy, rw2 = wy;
    float rc0 = grid[0][0] * cw0 + grid[0][1] + grid[0][2] * cw2;
    float rc1 = grid[1][0] * cw0 + grid[1][1] + grid[1][2] * cw2;
    float rc2 = grid[2][0] * cw0 + grid[2][1] + grid[2][2] * cw2;
    return (rc0 * rw0 + rc1 + rc2 * rw2) * 0.25f;
}

float sample_shadow_pcf(const ShadowDepth* shadow_depth, int shadow_size, const Vector4f& shadow) {
    if (!shadow_depth || shadow_size <= 0 || shadow.w() == 0.0f) return 1.0f;
    float inv_w = 1.0f / shadow.w();
    float s = shadow.x() * inv_w;
    float t = shadow.y() * inv_w;
    float r = shadow.z() * inv_w;
    if (s < 0.0f || s > 1.0f || t < 0.0f || t > 1.0f || r < 0.0f || r > 1.0f) {
        return 1.0f;
    }
    return sample_shadow_compare_bilinear_2x2(shadow_depth, shadow_size, s, t, r);
}

void draw_shadow_triangle(ShadowDepth* shadow_depth, int shadow_size,
                          const ShadowVertex& v0, const ShadowVertex& v1, const ShadowVertex& v2) {
    int x_min = (int)floorf(fminf(v0.x, fminf(v1.x, v2.x)));
    int x_max = (int)ceilf (fmaxf(v0.x, fmaxf(v1.x, v2.x)));
    int y_min = (int)floorf(fminf(v0.y, fminf(v1.y, v2.y)));
    int y_max = (int)ceilf (fmaxf(v0.y, fmaxf(v1.y, v2.y)));

    if (x_min < 0) x_min = 0;
    if (y_min < 0) y_min = 0;
    if (x_max >= shadow_size) x_max = shadow_size - 1;
    if (y_max >= shadow_size) y_max = shadow_size - 1;
    if (x_min > x_max || y_min > y_max) return;

    float area_signed = (v1.x - v0.x) * (v2.y - v0.y) - (v1.y - v0.y) * (v2.x - v0.x);
    if (fabsf(area_signed) < 0.0001f) return;

    // Flip the CCW case so the inside-test is one "all w >= 0" for either winding.
    float A0 = v2.y - v1.y, B0 = v1.x - v2.x;
    float A1 = v0.y - v2.y, B1 = v2.x - v0.x;
    float A2 = v1.y - v0.y, B2 = v0.x - v1.x;
    if (area_signed > 0.0f) {
        A0 = -A0; B0 = -B0;
        A1 = -A1; B1 = -B1;
        A2 = -A2; B2 = -B2;
    }

    float px0 = (float)x_min + 0.5f;
    float py0 = (float)y_min + 0.5f;
    float w0_row = A0 * (px0 - v2.x) + B0 * (py0 - v2.y);
    float w1_row = A1 * (px0 - v0.x) + B1 * (py0 - v0.y);
    float w2_row = A2 * (px0 - v1.x) + B2 * (py0 - v1.y);

    // w0+w1+w2 == |area_signed| inside, so z = (z0*w0+z1*w1+z2*w2)/|area|;
    // prescaling the z weights makes the inner loop a 3-term FMA.
    float inv_area = 1.0f / fabsf(area_signed);
    float z0w = v0.z * inv_area;
    float z1w = v1.z * inv_area;
    float z2w = v2.z * inv_area;

    for (int y = y_min; y <= y_max; y++) {
        float w0 = w0_row, w1 = w1_row, w2 = w2_row;
        ShadowDepth* row = shadow_depth + y * shadow_size;
        for (int x = x_min; x <= x_max; x++) {
            if (w0 >= 0.0f && w1 >= 0.0f && w2 >= 0.0f) {
                float z = z0w * w0 + z1w * w1 + z2w * w2;
                if (z >= 0.0f && z <= 1.0f) {
                    ShadowDepth z16 = (ShadowDepth)(z * 65535.0f + 0.5f);
                    if (z16 < row[x]) row[x] = z16;
                }
            }
            w0 += A0; w1 += A1; w2 += A2;
        }
        w0_row += B0; w1_row += B1; w2_row += B2;
    }
}

void draw_shadow_triangle_strip(ShadowDepth* shadow_depth, int shadow_size,
                                const ShadowVertex& v0, const ShadowVertex& v1, const ShadowVertex& v2,
                                int x_tile_min, int x_tile_max,
                                int y_strip_min, int y_strip_max, int screendoor_mask) {
    int x_min = (int)floorf(fminf(v0.x, fminf(v1.x, v2.x)));
    int x_max = (int)ceilf (fmaxf(v0.x, fmaxf(v1.x, v2.x)));
    int y_min = (int)floorf(fminf(v0.y, fminf(v1.y, v2.y)));
    int y_max = (int)ceilf (fmaxf(v0.y, fmaxf(v1.y, v2.y)));

    if (x_min < 0) x_min = 0;
    if (x_max >= shadow_size) x_max = shadow_size - 1;
    if (x_min < x_tile_min)   x_min = x_tile_min;
    if (x_max > x_tile_max)   x_max = x_tile_max;
    if (y_min < y_strip_min)  y_min = y_strip_min;
    if (y_max > y_strip_max)  y_max = y_strip_max;
    if (x_min > x_max || y_min > y_max) return;

    float area_signed = (v1.x - v0.x) * (v2.y - v0.y) - (v1.y - v0.y) * (v2.x - v0.x);
    if (fabsf(area_signed) < 0.0001f) return;

    // Flip the CCW case so the inside-test is one "all w >= 0" for either winding.
    float A0 = v2.y - v1.y, B0 = v1.x - v2.x;
    float A1 = v0.y - v2.y, B1 = v2.x - v0.x;
    float A2 = v1.y - v0.y, B2 = v0.x - v1.x;
    if (area_signed > 0.0f) {
        A0 = -A0; B0 = -B0;
        A1 = -A1; B1 = -B1;
        A2 = -A2; B2 = -B2;
    }

    // K_i are edge constants at pixel-center, computed once per triangle so a
    // pixel's edge value is tile-independent (watertight shared edges).
    float K0 = A0 * (0.5f - v2.x) + B0 * (0.5f - v2.y);
    float K1 = A1 * (0.5f - v0.x) + B1 * (0.5f - v0.y);
    float K2 = A2 * (0.5f - v1.x) + B2 * (0.5f - v1.y);
    float w0_row = A0 * (float)x_min + B0 * (float)y_min + K0;
    float w1_row = A1 * (float)x_min + B1 * (float)y_min + K1;
    float w2_row = A2 * (float)x_min + B2 * (float)y_min + K2;

    // w0+w1+w2 == |area_signed| inside, so z = (z0*w0+z1*w1+z2*w2)/|area|;
    // prescaling the z weights drops the per-pixel fdiv from the hot loop.
    float inv_area = 1.0f / fabsf(area_signed);
    float z0w = v0.z * inv_area;
    float z1w = v1.z * inv_area;
    float z2w = v2.z * inv_area;

    if (screendoor_mask < 0) {
        for (int y = y_min; y <= y_max; y++) {
            float w0 = w0_row, w1 = w1_row, w2 = w2_row;
            ShadowDepth* row = shadow_depth + y * shadow_size;
            for (int x = x_min; x <= x_max; x++) {
                if (w0 >= 0.0f && w1 >= 0.0f && w2 >= 0.0f) {
                    float z = z0w * w0 + z1w * w1 + z2w * w2;
                    if (z >= 0.0f && z <= 1.0f) {
                        ShadowDepth z16 = (ShadowDepth)(z * 65535.0f + 0.5f);
                        if (z16 < row[x]) row[x] = z16;
                    }
                }
                w0 += A0; w1 += A1; w2 += A2;
            }
            w0_row += B0; w1_row += B1; w2_row += B2;
        }
    } else {
        // Screendoor stipple: a 16-bit pattern tiling every 4 px in x and y.
        static const uint16_t masks[8] = {
            0xA5A5, 0x5A5A, 0x5555, 0xAAAA,
            0x0F0F, 0xF0F0, 0x3C3C, 0xC3C3
        };
        uint16_t maskword = masks[screendoor_mask & 7];
        for (int y = y_min; y <= y_max; y++) {
            float w0 = w0_row, w1 = w1_row, w2 = w2_row;
            ShadowDepth* row = shadow_depth + y * shadow_size;
            int y_lo = (y & 3) << 2;
            for (int x = x_min; x <= x_max; x++) {
                if (w0 >= 0.0f && w1 >= 0.0f && w2 >= 0.0f) {
                    int mask_bit = y_lo | (x & 3);
                    if (maskword & (1u << mask_bit)) {
                        float z = z0w * w0 + z1w * w1 + z2w * w2;
                        if (z >= 0.0f && z <= 1.0f) {
                            ShadowDepth z16 = (ShadowDepth)(z * 65535.0f + 0.5f);
                            if (z16 < row[x]) row[x] = z16;
                        }
                    }
                }
                w0 += A0; w1 += A1; w2 += A2;
            }
            w0_row += B0; w1_row += B1; w2_row += B2;
        }
    }
}

void draw_shadow_line(ShadowDepth* shadow_depth, int shadow_size,
                      const ShadowVertex& v0, const ShadowVertex& v1) {
    int x0 = (int)(v0.x + 0.5f), y0 = (int)(v0.y + 0.5f);
    int x1 = (int)(v1.x + 0.5f), y1 = (int)(v1.y + 0.5f);
    int dx = abs(x1 - x0), sx = x0 < x1 ? 1 : -1;
    int dy = -abs(y1 - y0), sy = y0 < y1 ? 1 : -1;
    int err = dx + dy;
    int steps = std::max(abs(x1 - x0), abs(y1 - y0));
    float z  = v0.z;
    float dz = (steps > 0) ? (v1.z - v0.z) / steps : 0.0f;

    while (true) {
        if (x0 >= 0 && x0 < shadow_size && y0 >= 0 && y0 < shadow_size && z >= 0.0f && z <= 1.0f) {
            ShadowDepth& dst = shadow_depth[y0 * shadow_size + x0];
            ShadowDepth z16  = shadow_depth_to_u16(z);
            if (z16 < dst) dst = z16;
        }
        if (x0 == x1 && y0 == y1) break;
        int e2 = 2 * err;
        if (e2 >= dy) { err += dy; x0 += sx; }
        if (e2 <= dx) { err += dx; y0 += sy; }
        z += dz;
    }
}

void draw_shadow_line_strip(ShadowDepth* shadow_depth, int shadow_size,
                            const ShadowVertex& v0, const ShadowVertex& v1,
                            int x_tile_min, int x_tile_max,
                            int y_strip_min, int y_strip_max) {
    // Liang-Barsky pre-clip to the tile rect; shadow-space z is already NDC depth
    // so it interpolates linearly across the clipped span.
    float clip_xmin = (float)std::max(x_tile_min, 0);
    float clip_ymin = (float)std::max(y_strip_min, 0);
    float clip_xmax = (float)std::min(x_tile_max, shadow_size - 1);
    float clip_ymax = (float)std::min(y_strip_max, shadow_size - 1);
    if (clip_xmin > clip_xmax || clip_ymin > clip_ymax) return;
    float t_a, t_b;
    if (!clip_line_to_rect(v0.x, v0.y, v1.x, v1.y,
                           clip_xmin, clip_ymin, clip_xmax, clip_ymax,
                           t_a, t_b)) return;
    float dx_f = v1.x - v0.x;
    float dy_f = v1.y - v0.y;
    float dz_f = v1.z - v0.z;
    int   x0 = (int)(v0.x + t_a * dx_f + 0.5f);
    int   y0 = (int)(v0.y + t_a * dy_f + 0.5f);
    float z0 = v0.z + t_a * dz_f;
    int   x1 = (int)(v0.x + t_b * dx_f + 0.5f);
    int   y1 = (int)(v0.y + t_b * dy_f + 0.5f);
    float z1 = v0.z + t_b * dz_f;
    int dx = abs(x1 - x0), sx = x0 < x1 ? 1 : -1;
    int dy = -abs(y1 - y0), sy = y0 < y1 ? 1 : -1;
    int err = dx + dy;
    int steps = std::max(abs(x1 - x0), abs(y1 - y0));
    float z  = z0;
    float dz = (steps > 0) ? (z1 - z0) / steps : 0.0f;

    while (true) {
        if (z >= 0.0f && z <= 1.0f) {
            ShadowDepth& dst = shadow_depth[y0 * shadow_size + x0];
            ShadowDepth z16  = shadow_depth_to_u16(z);
            if (z16 < dst) dst = z16;
        }
        if (x0 == x1 && y0 == y1) break;
        int e2 = 2 * err;
        if (e2 >= dy) { err += dy; x0 += sx; }
        if (e2 <= dx) { err += dx; y0 += sy; }
        z += dz;
    }
}

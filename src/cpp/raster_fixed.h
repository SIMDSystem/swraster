#pragma once
// 16-bit fixed-point raster back end: the int16 twin of the float32 path in
// draw.cpp, selected per frame by RasterSharedData::fixed_point.
//
// The float -> int16 handoff is the corners of small pixel blocks (8x8, split to
// 4x8 / 8x4 / 8x2 where perspective is steep). Float evaluates the perspective
// divide and the light vectors exactly at the four corners, each value is
// converted once, and everything inside the block (coverage, interpolation,
// texture filtering, shadow filtering, Phong, blending, depth) is int16.

#include <cstdint>
#include <Eigen/Dense>

#include "clip.h"
#include "draw.h"
#include "platform.h"
#include "render_config.h"
#include "shadow.h"
#include "texture.h"

// Linear eye depth in the 16-bit depth buffer; 0xffff is background. Doubles as
// the SSAO depth source, so there is no separate linear-Z buffer.
constexpr float    FIXED_DEPTH_SCALE = 65535.0f / 204.8f;   // 320 steps per unit
constexpr uint16_t FIXED_DEPTH_SKY   = 0xffff;
constexpr float    FIXED_NORMAL_ONE  = 32764.0f;            // G-buffer normals, ~Q15

// Render targets owned by the fixed path.
struct FixedTarget {
    uint8_t*           pixels = nullptr;
    int                pitch  = 0;
    uint16_t*          depth  = nullptr;   // linear eye depth, width * height
    int16_t*           normal = nullptr;   // nx, ny, nz planes, each width * height
    int                width  = 0;
    int                height = 0;
    const PixelFormat* format = nullptr;
};

struct FixedLighting {
    Eigen::Vector3f    light_dir, light_pos, spot_dir;
    bool               use_spotlight = false;
    float              spot_inner_cos = 0.0f, spot_outer_cos = 0.0f;
    const ShadowDepth* shadow_depth = nullptr;
    int                shadow_size  = 0;
};

// Lit triangle, clipped to an inclusive tile rect at least 8 pixels wide.
void draw_triangle_fixed(const FixedTarget& target, const FixedLighting& light,
                         const VertexVaryings& v0, const VertexVaryings& v1, const VertexVaryings& v2,
                         const RasterTriangleSetup& setup, const PackedTexture* texture,
                         int x_tile_min, int x_tile_max, int y_tile_min, int y_tile_max,
                         bool depth_write);

// Volumetric spotlight cone, added over the lit image; depth-tested, no depth write.
void draw_cone_fixed(const FixedTarget& target, const LuminaireConeBuffer& cone,
                     const Eigen::Vector3f& light_pos, const Eigen::Vector3f& spot_dir,
                     int x_tile_min, int x_tile_max, int y_tile_min, int y_tile_max);

// Twin of draw_shadow_triangle_strip; both write the same 16-bit shadow map.
void draw_shadow_triangle_fixed(ShadowDepth* shadow_depth, int shadow_size,
                                const ShadowVertex& v0, const ShadowVertex& v1, const ShadowVertex& v2,
                                int x_tile_min, int x_tile_max, int y_tile_min, int y_tile_max, int screendoor_mask);

// Screen-space ambient occlusion over the fixed G-buffer (ssao_fixed.cpp).
void apply_ssao_fixed(const FixedTarget& target, int x_tile_min, int x_tile_max, int y_tile_min, int y_tile_max,
                      uint32_t frame_index, float proj00, float proj11);

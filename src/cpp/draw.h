#pragma once
// Color-buffer rasterizer plus the secondary passes (spotlight cone, SSAO,
// luminaire) that share its strip-clipped dispatch.

#include <atomic>

#include <Eigen/Dense>
#include "render_config.h"
#include "platform.h"
#include "texture.h"
#include "clip.h"

struct LuminaireConeBuffer;

// Depth buffer as seen by the overlays main draws after raster: NDC float from
// the float32 path, or 16-bit linear eye depth from the fixed-point path.
struct DepthView {
    float*    ndc    = nullptr;
    uint16_t* linear = nullptr;
    float     p22 = 0.0f, p23 = 0.0f, scale = 0.0f;   // projection terms, steps per unit

    // Eye depth in buffer steps from NDC z: z = -p22 + p23 / depth.
    float steps(float z) const { return scale * p23 / (z + p22); }
    bool  passes(size_t i, float z) const { return linear ? steps(z) < (float)linear[i] : z < ndc[i]; }
    void  write(size_t i, float z) const {
        if (linear) linear[i] = (uint16_t)fminf(steps(z), 65534.0f);
        else        ndc[i] = z;
    }
};

// Q-key A/B toggle: force the scalar path instead of the 4-wide quad path.
extern std::atomic<bool> g_quad_path_enabled;

enum class TriangleShader {
    Lit,
    DebugUnlitRed,
    LuminaireCone
};

// Per-triangle screen-space constants, built once on the T&L thread so raster
// threads don't redo it per tile. Only drawable triangles get one.
struct RasterTriangleSetup {
    int   x_min, x_max, y_min, y_max;
    float area;
    float A0, B0, A1, B1, A2, B2;
    // Edge constants at a shared origin: w_i = A_i*x + B_i*y + K_i. Tile-origin
    // seeding makes a pixel's edge value tile-independent; folding the vertex
    // coordinate per-tile instead rounded differently and cracked shared edges.
    float K0, K1, K2;
    int   perspective_correct_normals;
    int   opaque;  // all three vertex alphas ~1: skip per-pixel alpha interp/blend
};

// Texture level and anisotropic tap axis (in uv) chosen per triangle per tile.
struct TextureFootprint {
    const PackedTextureLevel* level = nullptr;
    float axis_u = 0.0f, axis_v = 0.0f;
    int   taps   = 1;
};
TextureFootprint select_texture_footprint(const PackedTexture& texture, const RasterTriangleSetup& setup,
                                          const VertexVaryings& v0, const VertexVaryings& v1, const VertexVaryings& v2,
                                          int x_min, int x_max, int y_min, int y_max);

// Single-pixel utility used by debug overlays.
void draw_pixel(uint8_t* pixels, int pitch, int x, int y, uint32_t color, int w, int h);

// Liang-Barsky clip of segment p0->p1 against inclusive rect. On success t_a/t_b
// are the in-rect parametric endpoints in [0,1]; false if fully outside.
static inline bool clip_line_to_rect(float x0, float y0, float x1, float y1,
                                     float xmin, float ymin, float xmax, float ymax,
                                     float& t_a, float& t_b) {
    float dx = x1 - x0;
    float dy = y1 - y0;
    float t0 = 0.0f, t1 = 1.0f;
    float p[4] = { -dx,        dx,        -dy,        dy        };
    float q[4] = { x0 - xmin,  xmax - x0,  y0 - ymin,  ymax - y0 };
    for (int i = 0; i < 4; i++) {
        if (p[i] == 0.0f) {
            if (q[i] < 0.0f) return false;
        } else {
            float r = q[i] / p[i];
            if (p[i] < 0.0f) {
                if (r > t1) return false;
                if (r > t0) t0 = r;
            } else {
                if (r < t0) return false;
                if (r < t1) t1 = r;
            }
        }
    }
    t_a = t0;
    t_b = t1;
    return true;
}

// Depth-tested Bresenham line drawers; each pre-clips to its drawable rect.
void draw_line_depth(uint8_t* pixels, int pitch, const DepthView& depth,
                     int x0, int y0, float z0, int x1, int y1, float z1,
                     uint32_t color, int w, int h);

void draw_lit_shadowed_line_depth(uint8_t* pixels, int pitch, const DepthView& depth,
                                  int x0, int y0, float z0,
                                  const Eigen::Vector3f& p0_eye, float inv_w0,
                                  int x1, int y1, float z1,
                                  const Eigen::Vector3f& p1_eye, float inv_w1,
                                  int w, int h, PixelFormat* format,
                                  const ShadowDepth* shadow_depth, int shadow_size,
                                  const Eigen::Vector3f& light_pos,
                                  const Eigen::Vector3f& spot_dir,
                                  bool use_spotlight, float spot_inner_cos, float spot_outer_cos,
                                  const Eigen::Matrix4f& shadow_matrix);

// Soft additive disk for the spotlight bulb; depth-tested, not depth-writing.
void draw_spotlight_luminaire(uint8_t* pixels, int pitch, const DepthView& depth,
                              int screen_width, int screen_height, PixelFormat* format,
                              const Eigen::Matrix4f& projection,
                              const Eigen::Vector3f& light_pos);

// Strip-clipped barycentric rasterizer: perspective-correct interpolation,
// optional Phong + shadow PCF, alternate shaders via TriangleShader.
void draw_triangle_barycentric_strip(uint8_t* pixels, int pitch, float* depth_buffer,
                                     float* normal_buffer, float* linear_z,
                                     int screen_width,
                                     const VertexVaryings& v0, const VertexVaryings& v1, const VertexVaryings& v2,
                                     const RasterTriangleSetup& setup,
                                     PixelFormat* format, const PackedTexture* texture,
                                     const Eigen::Vector3f& light_dir,
                                     const Eigen::Vector3f& light_pos,
                                     const Eigen::Vector3f& spot_dir,
                                     bool use_spotlight, float spot_inner_cos, float spot_outer_cos,
                                     const ShadowDepth* shadow_depth, int shadow_size,
                                     int x_tile_min, int x_tile_max,
                                     int y_strip_min, int y_strip_max,
                                     bool depth_write,
                                     TriangleShader shader);

// T&L for the spotlight luminaire cone fan; `out.tris` ends up empty if no segment
// was projectable. Runs once per frame on one T&L worker.
void build_luminaire_cone_tl(LuminaireConeBuffer& out,
                             const Eigen::Matrix4f& projection,
                             const Eigen::Vector3f& light_pos,
                             const Eigen::Vector3f& spot_dir,
                             float spot_outer_cos,
                             int screen_width, int screen_height);

// Volumetric cone (depth-tested additive); rasterizes the pre-T&L'd fan clipped
// to the tile rect. Light pos/dir/angle feed the per-pixel rim falloff.
void draw_spotlight_cone_strip(uint8_t* pixels, int pitch, float* depth_buffer,
                               int screen_width, PixelFormat* format,
                               const LuminaireConeBuffer& cone,
                               const Eigen::Vector3f& light_pos,
                               const Eigen::Vector3f& spot_dir, float spot_outer_cos,
                               int x_tile_min, int x_tile_max,
                               int y_strip_min, int y_strip_max);

// Screen-space ambient occlusion, multiplied over the color buffer. frame_index
// drives temporal jitter. proj00/proj11 come from the live camera projection so
// eye-space reconstruction stays exact rather than re-derived from FOV/near/far.
void apply_ssao_strip(uint8_t* pixels, int pitch, const float* linear_z,
                      const float* normal_buffer,
                      int screen_width, int screen_height, PixelFormat* format,
                      int x_tile_min, int x_tile_max,
                      int y_strip_min, int y_strip_max,
                      uint32_t frame_index,
                      float proj00, float proj11);

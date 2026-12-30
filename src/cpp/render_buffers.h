#pragma once

// Per-frame IPC buffers between T&L workers, raster workers, and main. POD only.

#include <algorithm>
#include <cstdint>
#include <cstddef>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include "platform.h"
#include "render_config.h"
#include "geometry.h"
#include "clip.h"
#include "cull.h"
#include "draw.h"
#include "shadow.h"
#include "texture.h"
#include "raster_fixed.h"

struct CubeInstance;

// Grow-only array filled in place through SIMD stores: elements past `count` are
// garbage, and FRAME_ARRAY_SLACK of them are always writable.
constexpr int FRAME_ARRAY_SLACK = 8;
template <class T>
struct FrameArray {
    std::vector<T> storage;
    size_t         count = 0;

    T*       data()       { return storage.data(); }
    const T* data() const { return storage.data(); }
    T&       operator[](size_t i)       { return storage[i]; }
    const T& operator[](size_t i) const { return storage[i]; }
    // Room for `more` elements after `count`; the caller fills them and bumps count.
    T* grow(size_t more) {
        const size_t need = count + more + FRAME_ARRAY_SLACK;
        if (storage.size() < need) storage.resize(std::max(need, storage.size() * 2));
        return storage.data() + count;
    }
    void push_back(const T& v) { *grow(1) = v; count++; }
    void shrink_if_bloated() {
        if (storage.size() <= count * 4 + 4096) return;
        storage.resize(count + FRAME_ARRAY_SLACK);
        storage.shrink_to_fit();
    }
};

// One triangle ready for rasterization. The indices point into the pool's `vertices`.
struct RenderTriangle {
    RasterTriangleSetup  setup;
    TriangleIndices      indices;
    int                  debug_unlit_red;
    const PackedTexture* texture;
};

// One shadow-map triangle; the indices point into the pool's `shadow_vertices`.
struct ShadowTriangle {
    TriangleIndices indices;
    int             screendoor_mask; // -1 = solid, 0..7 = 4x4 50% mask
};

// Everything one T&L worker emits in a frame, read in place by raster: each vertex and
// each triangle is written once. Cache-line aligned: every append writes the counts,
// which neighbours must not share.
struct alignas(64) TrianglePool {
    FrameArray<VertexVaryings> vertices;
    FrameArray<ShadowVertex>   shadow_vertices; // in shadow-map pixels
    FrameArray<RenderTriangle> rgb;
    FrameArray<ShadowTriangle> shadow;
};

// What the bins, sorts and merges move instead of the triangle: sort key plus
// (worker, index) into that worker's TrianglePool.
struct TriRef {
    float    sort_z;
    uint32_t id;
};
constexpr int TRI_REF_INDEX_BITS = 22;
static inline TriRef make_tri_ref(float sort_z, int worker, size_t index) {
    return {sort_z, ((uint32_t)worker << TRI_REF_INDEX_BITS) | (uint32_t)index};
}
static inline uint32_t tri_ref_worker(TriRef r) { return r.id >> TRI_REF_INDEX_BITS; }
static inline uint32_t tri_ref_index(TriRef r)  { return r.id & ((1u << TRI_REF_INDEX_BITS) - 1); }

struct TriangleBuffer {
    std::vector<TriRef> triangles;
    size_t count; // valid-triangle count published by T&L
};

// Per-tile bins (NUM_TILE_BINS) for the tile-binned raster dispatch.
struct StripTriangleBuffer {
    std::vector<std::vector<TriRef>> bins;
};

// Camera near box projected into shadow space; filled by T&L, read by the shadow stage.
struct ShadowBoxBuffer {
    ShadowVertex vertices[8];
    bool         visible[8];
};

// Pre-T&L'd spotlight cone fan: transformed once per frame by T&L worker 0
// instead of per raster tile. Empty when the spotlight is off.
struct LuminaireConeBuffer {
    std::vector<VertexVaryings> vertices;
    FrameArray<RenderTriangle>  tris;
};

struct InstancePose {
    float tx, ty, tz;
    float qx, qy, qz, qw;
};

struct PoseSnapshot {
    std::vector<InstancePose> poses;
    float    sim_time = 0.0f;
    uint64_t sequence = 0;
};

// Read-only inputs for every T&L worker; filled by main once per frame.
struct TLSharedData {
    const std::vector<CubeInstance>* instances;
    const std::vector<std::pair<float, size_t>>* sorted_instances;
    const Mesh* meshes; // indexed by CubeInstance::type
    std::vector<TriRef>* opaque_triangles;
    std::vector<TriRef>* trans_triangles;
    std::vector<TriRef>* shadow_triangles;
    StripTriangleBuffer* opaque_strip_triangles;
    StripTriangleBuffer* trans_strip_triangles;
    StripTriangleBuffer* shadow_strip_triangles;
    Eigen::Matrix4f projection;
    Eigen::Matrix4f view_matrix;
    Eigen::Matrix4f shadow_matrix;
    Eigen::Matrix4f shadow_view_matrix;
    Eigen::Vector3f light_dir;
    Eigen::Vector3f light_pos;
    Eigen::Vector3f spot_dir;
    bool  use_spotlight;
    float spot_inner_cos;
    float spot_outer_cos;
    float shadow_near;
    float shadow_far;
    float camera_aspect;
    float camera_tan_half_fov_y;
    float camera_far;
    float time;
    int   screen_width;
    int   screen_height;
    PixelFormat* format;
    // Eye-space occluders (type 0/1), so small-ball occlusion is O(occluders)
    // not O(all instances).
    const std::vector<OccluderEye>* occluders_eye;
    // Physics pose-ring read slot. T&L reads poses directly (no copy into
    // CubeInstance); physics writes the opposite slot, so this stays valid.
    const PoseSnapshot* pose_snapshot;
    // Cone-fan write slot (T&L worker 0); raster reads it next frame via cone_buf_read.
    LuminaireConeBuffer* cone_buf_write;
};

// Per-T&L-thread scratch output, allocated once and cleared each frame.
struct TLThreadOutput {
    std::vector<TriRef> opaque;
    std::vector<TriRef> trans;
    std::vector<TriRef> shadow;
    std::vector<std::vector<TriRef>> opaque_bins;
    std::vector<std::vector<TriRef>> trans_bins;
    std::vector<std::vector<TriRef>> shadow_bins;
};

// Read-only inputs for every raster worker; double-buffered so frame N+1's setup
// can publish while frame N's raster drains.
struct RasterSharedData {
    const TrianglePool* triangle_pools; // indexed by T&L worker; TriRef resolves here
    const std::vector<TriRef>* opaque_triangles;
    const std::vector<TriRef>* trans_triangles;
    const std::vector<TriRef>* shadow_triangles;
    const StripTriangleBuffer*         opaque_strip_triangles;
    const StripTriangleBuffer*         trans_strip_triangles;
    const StripTriangleBuffer*         shadow_strip_triangles;
    size_t opaque_count;
    size_t trans_count;
    size_t shadow_count;
    uint8_t* pixels;
    int      pitch;
    float*   depth_buffer;
    float*   normal_buffer; // eye-space normals; Color writes, SSAO reads
    float*   linear_z;      // linear eye depth; Color writes, SSAO reads
    int      screen_width;
    int      screen_height;
    PixelFormat* format;
    uint32_t clear_color;
    Eigen::Matrix4f projection;
    Eigen::Vector3f light_dir;
    Eigen::Vector3f light_pos;
    Eigen::Vector3f spot_dir;
    bool  use_spotlight;
    float spot_inner_cos;
    float spot_outer_cos;
    const ShadowDepth* shadow_depth;
    ShadowDepth*       shadow_depth_write;
    int                shadow_size;
    const ShadowBoxBuffer* shadow_box;
    bool depth_write_enabled;
    uint32_t frame_index; // SSAO temporal jitter
    // Pre-T&L'd cone fan from the previous frame; !valid when spotlight is off.
    const LuminaireConeBuffer* cone_buf_read;
    // int16 back end instead of float32 for every raster pass of this frame. Set
    // once at publish: the two paths keep separate depth and normal buffers.
    bool        fixed_point = false;
    FixedTarget fixed;
};

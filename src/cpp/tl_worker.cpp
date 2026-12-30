#include "tl_worker.h"

#include <algorithm>
#include <cmath>
#include <mutex>
#include <thread>

#include <Eigen/Dense>

#include "renderer_context.h"
#include "physics_pipeline.h"
#include "threading.h"
#include "render_config.h"
#include "render_buffers.h"
#include "scene.h"
#include "clip.h"
#include "cull.h"
#include "shadow.h"
#include "draw.h"
#include "render_buffers.h"
#include "thread_profiler.h"
#include "tl_simd.h"

using namespace Eigen;

// T&L half of the pool. Each worker transforms/lights/clips/projects/tile-bins
// its instance slice into a private TLThreadOutput, then merges its sorted bins
// into the published double-buffer slot and bumps tl_done_counter.
void tl_worker_frame(int worker_id, int active_tl_threads, RendererContext& ctx, int current_frame) {
    auto& output = (*ctx.tl_thread_outputs)[worker_id];
    auto& local_opaque = output.opaque;
    auto& local_trans  = output.trans;
    auto& local_shadow = output.shadow;
    auto& local_opaque_bins = output.opaque_bins;
    auto& local_trans_bins  = output.trans_bins;
    auto& local_shadow_bins = output.shadow_bins;

    TLSharedData& tl_shared = *ctx.tl_shared;
    TrianglePool& pool = ctx.triangle_pools[current_frame % 2][worker_id];

    {
        Uint64 work_start_ts = Platform::PerfCounter();
        Uint64 work_start_cpu_ns = Platform::ThreadCpuNs();

        local_opaque.clear();
        local_trans.clear();
        local_shadow.clear();
        pool.vertices.count = pool.shadow_vertices.count = 0;
        pool.rgb.count = pool.shadow.count = 0;
        for (int s = 0; s < NUM_TILE_BINS; s++) {
            local_opaque_bins[s].clear();
            local_trans_bins[s].clear();
            local_shadow_bins[s].clear();
        }

        int num_instances        = (int)tl_shared.sorted_instances->size();
        int instances_per_thread = (num_instances + active_tl_threads - 1) / active_tl_threads;
        int start_idx            = worker_id * instances_per_thread;
        int end_idx              = std::min(start_idx + instances_per_thread, num_instances);

        // File a triangle under each tile it touches, or in the global list when it
        // spans more than 4.
        auto bin_triangle = [](TriRef ref, const tl_simd::TileRange& t,
                               std::vector<std::vector<TriRef>>& bins, std::vector<TriRef>& global) {
            if ((t.last_col - t.first_col + 1) * (t.last_strip - t.first_strip + 1) > 4) {
                global.push_back(ref);
                return;
            }
            for (int cc = t.first_col; cc <= t.last_col; cc++) {
                for (int s = t.first_strip; s <= t.last_strip; s++) bins[cc * NUM_STRIPS + s].push_back(ref);
            }
        };

        static thread_local std::vector<tl_simd::EyeVertex> eye_vertices;
        static thread_local tl_simd::CullLists              visible;
        static thread_local std::vector<TriangleIndices>    triangles;

        const PoseSnapshot* pose_snapshot = tl_shared.pose_snapshot;
        for (int i = start_idx; i < end_idx; i++) {
            const auto& depth_pair = (*tl_shared.sorted_instances)[i];
            size_t instance_idx = depth_pair.second;
            const auto& inst = (*tl_shared.instances)[instance_idx];

            const Mesh& mesh = tl_shared.meshes[inst.type];
            const float src_bound_radius = mesh.bound_radius;

            // Read the pose ring directly; physics writes the opposite slot.
            const InstancePose& pose = pose_snapshot->poses[instance_idx];
            float qx = pose.qx, qy = pose.qy, qz = pose.qz, qw = pose.qw;
            Matrix4f model;
            model(0,0) = 1.0f - 2.0f*(qy*qy + qz*qz);
            model(0,1) = 2.0f*(qx*qy - qz*qw);
            model(0,2) = 2.0f*(qx*qz + qy*qw);
            model(0,3) = pose.tx;
            model(1,0) = 2.0f*(qx*qy + qz*qw);
            model(1,1) = 1.0f - 2.0f*(qx*qx + qz*qz);
            model(1,2) = 2.0f*(qy*qz - qx*qw);
            model(1,3) = pose.ty;
            model(2,0) = 2.0f*(qx*qz - qy*qw);
            model(2,1) = 2.0f*(qy*qz + qx*qw);
            model(2,2) = 1.0f - 2.0f*(qx*qx + qy*qy);
            model(2,3) = pose.tz;
            model(3,0) = 0; model(3,1) = 0; model(3,2) = 0; model(3,3) = 1;

            Matrix4f mv          = tl_shared.view_matrix * model;
            Vector4f center_eye  = mv * Vector4f(0, 0, 0, 1);
            Vector3f center_eye3 = center_eye.head<3>();

            bool camera_visible = sphere_intersects_camera_frustum_eye(
                center_eye3, src_bound_radius,
                tl_shared.camera_aspect, tl_shared.camera_tan_half_fov_y,
                NEAR_PLANE, tl_shared.camera_far);
            bool shadow_visible = !tl_shared.use_spotlight ||
                sphere_intersects_spotlight_frustum_eye(
                    center_eye3, src_bound_radius,
                    tl_shared.light_pos, tl_shared.spot_dir, tl_shared.spot_outer_cos,
                    tl_shared.shadow_near, tl_shared.shadow_far);

            // Small-ball occlusion against the eye-space occluder list.
            bool small_ball_camera_occluded = false;
            if (inst.type == 4 && tl_shared.occluders_eye &&
                (camera_visible || shadow_visible)) {
                const auto& occluders = *tl_shared.occluders_eye;
                bool cam_occ = !camera_visible ||
                    tl_simd::occluded_from_point(Vector3f::Zero(), center_eye3, src_bound_radius, occluders);
                bool shd_occ = !shadow_visible || (tl_shared.use_spotlight
                    ? tl_simd::occluded_from_point(tl_shared.light_pos, center_eye3, src_bound_radius, occluders)
                    : tl_simd::occluded_from_direction(tl_shared.light_dir, center_eye3, src_bound_radius, occluders));
                if (cam_occ) {
                    small_ball_camera_occluded = true;
                    if (!DEBUG_DRAW_CAMERA_OCCLUDED_RED) camera_visible = false;
                }
                if (shd_occ) shadow_visible = false;
            }
            if (!camera_visible && !shadow_visible) continue;

            // Objects wholly in front of the near plane drop out; for the rest only
            // triangles that straddle it reach the clipper.
            if (camera_visible && center_eye.z() - src_bound_radius > -NEAR_PLANE) camera_visible = false;
            if (!camera_visible && !shadow_visible) continue;

            // Transform each vertex once, then cull, set up and bin whole vectors of
            // triangles that only refer to them.
            // Untextured uses the instance tint, except the lamp housing (type 6),
            // which carries per-face colour; textured uses the mesh's.
            const Vector3f tint(inst.color_r, inst.color_g, inst.color_b);
            const bool tinted = inst.texture == nullptr && inst.type != 6;
            const uint32_t first_vertex        = (uint32_t)pool.vertices.count;
            const uint32_t first_shadow_vertex = (uint32_t)pool.shadow_vertices.count;
            VertexVaryings* varyings = camera_visible ? pool.vertices.grow(mesh.vertex_count) : nullptr;
            ShadowVertex* shadow_out = shadow_visible ? pool.shadow_vertices.grow(mesh.vertex_count) : nullptr;
            if (eye_vertices.size() < (size_t)mesh.stride) eye_vertices.resize(mesh.stride);
            tl_simd::transform_vertices(mesh, mv, tl_shared, tinted ? &tint : nullptr,
                                        eye_vertices.data(), varyings, shadow_out);
            if (camera_visible) pool.vertices.count += mesh.vertex_count;
            if (shadow_visible) pool.shadow_vertices.count += mesh.vertex_count;
            // The cone test excludes the ground (type 5): its huge triangles have all
            // corners outside but their interiors carry the visible floor shadow.
            tl_simd::cull_triangles(mesh, eye_vertices.data(), tl_shared, camera_visible, shadow_visible,
                                    tl_shared.use_spotlight && inst.type != 5, visible);

            // Triangles straddling a near plane become one or two with new vertices.
            auto gather = [&](const std::vector<uint32_t>& list, uint32_t base) {
                triangles.clear();
                for (uint32_t t : list) {
                    const TriangleIndices& tri = mesh.triangles[t];
                    triangles.push_back({{base + tri.v[0], base + tri.v[1], base + tri.v[2]}});
                }
            };
            auto add_clipped = [&](const ClipVertex (&in)[3], const Matrix4f& view, float near_plane, auto&& keep, auto&& add_vertex) {
                ClipVertex clipped[4];
                const int count = clip_triangle_near(in, clipped, view, near_plane);
                for (int k = 2; k < count; k++) {
                    if (!keep(clipped[0], clipped[k - 1], clipped[k])) continue;
                    const uint32_t v0 = add_vertex(clipped[0]), v1 = add_vertex(clipped[k - 1]), v2 = add_vertex(clipped[k]);
                    triangles.push_back({{v0, v1, v2}});
                }
            };

            if (shadow_visible) {
                gather(visible.shadow, first_shadow_vertex);
                for (uint32_t t : visible.shadow_clip) {
                    ClipVertex in[3] = {};
                    for (int c = 0; c < 3; c++) {
                        const tl_simd::EyeVertex& e = eye_vertices[mesh.triangles[t].v[c]];
                        in[c].position = Vector4f(e.x, e.y, e.z, 1.0f);
                    }
                    add_clipped(in, tl_shared.shadow_view_matrix, tl_shared.shadow_near,
                                [](auto&&...) { return true; },
                                [&](const ClipVertex& v) {
                                    ShadowVertex out;
                                    shadow_vertex_from_homogeneous(tl_shared.shadow_matrix * v.position, out);
                                    pool.shadow_vertices.push_back(out);
                                    return (uint32_t)pool.shadow_vertices.count - 1;
                                });
                }
                tl_simd::setup_shadow_triangles(triangles.data(), triangles.size(), pool.shadow_vertices.data(),
                                                inst.shadow_screendoor_mask, pool.shadow,
                                                [&](size_t index, float mean_z, const tl_simd::TileRange& tiles) {
                    bin_triangle(make_tri_ref(mean_z, worker_id, index), tiles, local_shadow_bins, local_shadow);
                });
            }
            if (camera_visible) {
                gather(visible.camera, first_vertex);
                for (uint32_t t : visible.camera_clip) {
                    ClipVertex in[3];
                    for (int c = 0; c < 3; c++) {
                        const VertexVaryings& v = pool.vertices[first_vertex + mesh.triangles[t].v[c]];
                        in[c] = {Vector4f(v.ex, v.ey, v.ez, 1.0f), Vector3f(v.nx, v.ny, v.nz), v.r, v.g, v.b, v.a, v.u, v.v};
                    }
                    add_clipped(in, Matrix4f::Identity(), NEAR_PLANE,
                                [](const ClipVertex& a, const ClipVertex& b, const ClipVertex& c) { return !is_back_face_clip_vertices(a, b, c); },
                                [&](const ClipVertex& v) {
                                    pool.vertices.push_back(project_clip_vertex(v, tl_shared.projection, tl_shared.shadow_matrix,
                                                                                tl_shared.screen_width, tl_shared.screen_height));
                                    return (uint32_t)pool.vertices.count - 1;
                                });
                }
                const bool debug_unlit_red = DEBUG_DRAW_CAMERA_OCCLUDED_RED && inst.type == 4 && small_ball_camera_occluded;
                // Bias ground sort_z so it draws last; early-Z then skips its
                // shadow/lighting/texture work for any pixel already covered.
                const float ground_sort_bias = (inst.type == 5) ? 1.0e6f : 0.0f;
                const bool  trans = inst.type == 2;
                tl_simd::setup_triangles(triangles.data(), triangles.size(), pool.vertices.data(), inst.texture,
                                         mesh.opaque, debug_unlit_red, tl_shared.screen_width, tl_shared.screen_height, pool.rgb,
                                         [&](size_t index, float mean_z, const tl_simd::TileRange& tiles) {
                    bin_triangle(make_tri_ref(mean_z + ground_sort_bias, worker_id, index), tiles,
                                 trans ? local_trans_bins : local_opaque_bins, trans ? local_trans : local_opaque);
                });
            }
        }

        // Close the per-instance interval before the sort so the overlay shows
        // the two phase-1 sub-stages separately.
        Uint64 sort_start_ts     = Platform::PerfCounter();
        Uint64 sort_start_cpu_ns = Platform::ThreadCpuNs();
        Uint64 per_instance_cpu_ns = sort_start_cpu_ns > work_start_cpu_ns
            ? sort_start_cpu_ns - work_start_cpu_ns : 0;
        profiler_record_tl(*ctx.profiler, worker_id, work_start_ts, sort_start_ts, per_instance_cpu_ns,
                           (uint8_t)TLJobTag::PerInstance);

        // Ascending = front-to-back, descending = back-to-front.
        auto front_to_back = [](TriRef a, TriRef b) { return a.sort_z < b.sort_z; };
        auto back_to_front = [](TriRef a, TriRef b) { return a.sort_z > b.sort_z; };
        if (ENABLE_RGB_TRIANGLE_SORT) {
            std::sort(local_opaque.begin(), local_opaque.end(), front_to_back);
            std::sort(local_trans.begin(),  local_trans.end(),  back_to_front);
            for (int s = 0; s < NUM_TILE_BINS; s++) {
                std::sort(local_opaque_bins[s].begin(), local_opaque_bins[s].end(), front_to_back);
                std::sort(local_trans_bins[s].begin(),  local_trans_bins[s].end(),  back_to_front);
            }
        }
        if (ENABLE_SHADOW_TRIANGLE_SORT) {
            std::sort(local_shadow.begin(), local_shadow.end(), front_to_back);
            for (int s = 0; s < NUM_TILE_BINS; s++) {
                std::sort(local_shadow_bins[s].begin(), local_shadow_bins[s].end(), front_to_back);
            }
        }

        Uint64 phase1_end_ts = Platform::PerfCounter();
        Uint64 phase1_end_cpu_ns = Platform::ThreadCpuNs();
        Uint64 local_sort_cpu_ns = phase1_end_cpu_ns > sort_start_cpu_ns
            ? phase1_end_cpu_ns - sort_start_cpu_ns : 0;
        profiler_record_tl(*ctx.profiler, worker_id, sort_start_ts, phase1_end_ts, local_sort_cpu_ns,
                           (uint8_t)TLJobTag::LocalSort);

        // Spotlight cone T&L on thread 0 only, here so it overlaps other workers'
        // tail-end per-instance work.
        if (worker_id == 0) {
            LuminaireConeBuffer* cone_buf = tl_shared.cone_buf_write;
            if (cone_buf) {
                if (tl_shared.use_spotlight) {
                    Uint64 cone_start_ts     = Platform::PerfCounter();
                    Uint64 cone_start_cpu_ns = Platform::ThreadCpuNs();
                    build_luminaire_cone_tl(*cone_buf,
                                            tl_shared.projection,
                                            tl_shared.light_pos,
                                            tl_shared.spot_dir,
                                            tl_shared.spot_outer_cos,
                                            tl_shared.screen_width,
                                            tl_shared.screen_height);
                    Uint64 cone_end_ts     = Platform::PerfCounter();
                    Uint64 cone_end_cpu_ns = Platform::ThreadCpuNs();
                    Uint64 cone_cpu_ns = cone_end_cpu_ns > cone_start_cpu_ns
                        ? cone_end_cpu_ns - cone_start_cpu_ns : 0;
                    profiler_record_tl(*ctx.profiler, worker_id,
                                       cone_start_ts, cone_end_ts, cone_cpu_ns,
                                       (uint8_t)TLJobTag::Spotlight);
                } else {
                    cone_buf->tris.count = 0;
                }
            }
        }

        // Scatter-merge (no barrier): each worker merges its sorted local bins
        // into the published slot as soon as it's done, overlapping stragglers'
        // transforms. Per-tile locks; main cleared the slot pre-kick so workers
        // only append; one inplace_merge keeps each bin sorted. Scanning starts
        // at a staggered tile so workers don't collide on locks in lockstep.
        Uint64 phase2_start_ts = Platform::PerfCounter();
        Uint64 phase2_start_cpu_ns = Platform::ThreadCpuNs();

        int     tl_buf_idx = current_frame % 2;
        auto&   opaque_strip   = ctx.opaque_strip_buffers[tl_buf_idx];
        auto&   trans_strip    = ctx.trans_strip_buffers [tl_buf_idx];
        auto&   shadow_strip   = ctx.shadow_strip_buffers[tl_buf_idx];
        auto append_bin = [](std::vector<TriRef>& dst,
                             const std::vector<TriRef>& src,
                             bool keep_sorted, auto less_than) {
            if (src.empty()) return;
            size_t old_size = dst.size();
            dst.insert(dst.end(), src.begin(), src.end());
            if (keep_sorted && old_size > 0) {
                std::inplace_merge(dst.begin(), dst.begin() + old_size, dst.end(), less_than);
            }
        };
        int scatter_start = active_tl_threads > 0
            ? (worker_id * NUM_TILE_BINS) / active_tl_threads : 0;
        for (int j = 0; j < NUM_TILE_BINS; j++) {
            int s = scatter_start + j;
            if (s >= NUM_TILE_BINS) s -= NUM_TILE_BINS;
            const auto& src_opaque = local_opaque_bins[s];
            const auto& src_trans  = local_trans_bins [s];
            const auto& src_shadow = local_shadow_bins[s];
            if (src_opaque.empty() && src_trans.empty() && src_shadow.empty()) continue;
            std::lock_guard<std::mutex> tile_lock(tile_bin_locks[s]);
            append_bin(opaque_strip.bins[s], src_opaque, ENABLE_RGB_TRIANGLE_SORT,    front_to_back);
            append_bin(trans_strip .bins[s], src_trans,  ENABLE_RGB_TRIANGLE_SORT,    back_to_front);
            append_bin(shadow_strip.bins[s], src_shadow, ENABLE_SHADOW_TRIANGLE_SORT, front_to_back);
        }

        Uint64 phase2_end_cpu_ns = Platform::ThreadCpuNs();
        Uint64 phase2_cpu_ns = phase2_end_cpu_ns > phase2_start_cpu_ns
            ? phase2_end_cpu_ns - phase2_start_cpu_ns : 0;
        profiler_record_tl(*ctx.profiler, worker_id, phase2_start_ts, Platform::PerfCounter(), phase2_cpu_ns,
                           (uint8_t)TLJobTag::BinMerge);

        if (tl_done_counter.fetch_add(1, std::memory_order_release) + 1 >= active_tl_threads) {
            // Empty lock parks main's wait-side before signalling (lost-wakeup guard).
            { std::lock_guard<std::mutex> lock(mtx_main); }
            cv_main.notify_one();
        }
    }
}

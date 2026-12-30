// tl_worker — T&L half of the unified pool. Transforms / lights / clips /
// projects / tile-bins one frame's geometry into a private TLThreadOutput, then
// scatter-merges into the published double-buffer slot.

const std = @import("std");
const la = @import("linalg.zig");
const config = @import("render_config.zig");
const platform = @import("platform.zig");
const buffers = @import("render_buffers.zig");
const clip = @import("clip.zig");
const cull = @import("cull.zig");
const shadow = @import("shadow.zig");
const draw = @import("draw.zig");
const threading = @import("threading.zig");
const profiler = @import("thread_profiler.zig");
const renderer_context = @import("renderer_context.zig");
const geom = @import("geometry.zig");
const merge = @import("merge.zig");
const tl_simd = @import("tl_simd.zig");

const Vec3 = la.Vec3;
const Vec4 = la.Vec4;
const Mat4 = la.Mat4;
const TriangleIndices = geom.TriangleIndices;
const ClipVertex = clip.ClipVertex;
const ShadowVertex = shadow.ShadowVertex;
const TriRef = buffers.TriRef;
const TrianglePool = buffers.TrianglePool;
const TriRefList = buffers.TriRefList;
const TLSharedData = buffers.TLSharedData;
const RendererContext = renderer_context.RendererContext;
const TLJobTag = profiler.TLJobTag;

// Files each finished triangle under the tiles it touches, or in the global list when
// it spans more than 4.
const TriangleSink = struct {
    worker_id: i32,
    bins: []TriRefList,
    global: *TriRefList,
    sort_bias: f32 = 0.0,

    pub inline fn emit(self: TriangleSink, index: usize, mean_z: f32, t: tl_simd.TileRange) void {
        const ref = TriRef.init(mean_z + self.sort_bias, self.worker_id, index);
        if ((t.last_col - t.first_col + 1) * (t.last_strip - t.first_strip + 1) > 4) {
            self.global.append(std.heap.c_allocator, ref) catch @panic("OOM");
            return;
        }
        var cc = t.first_col;
        while (cc <= t.last_col) : (cc += 1) {
            var s = t.first_strip;
            while (s <= t.last_strip) : (s += 1) self.bins[@intCast(cc * config.NUM_STRIPS + s)].append(std.heap.c_allocator, ref) catch @panic("OOM");
        }
    }
};

// Mesh triangles `list` as indices into the pool, whose copy of the mesh starts at `base`.
fn gatherTriangles(out: *std.ArrayList(TriangleIndices), mesh: *const geom.Mesh, list: []const u32, base: u32) void {
    out.clearRetainingCapacity();
    out.ensureTotalCapacity(std.heap.c_allocator, list.len) catch @panic("OOM");
    for (list) |t| {
        const tri = mesh.triangles[t];
        out.appendAssumeCapacity(.{ base + tri[0], base + tri[1], base + tri[2] });
    }
}

// Triangles straddling a near plane become one or two with new vertices.
fn addClippedShadowTriangle(tl_shared: *const TLSharedData, in: *const [3]ClipVertex, pool: *TrianglePool, out: *std.ArrayList(TriangleIndices)) void {
    var clipped: [4]ClipVertex = undefined;
    const count: usize = @intCast(clip.clipTriangleNear(in, &clipped, &tl_shared.shadow_view_matrix, tl_shared.shadow_near));
    if (count < 3) return;
    const first: u32 = @intCast(pool.shadow_vertices.count);
    for (clipped[0..count]) |v| {
        var projected = ShadowVertex{};
        _ = shadow.shadowVertexFromHomogeneous(tl_shared.shadow_matrix.mulVec4(v.position), &projected);
        pool.shadow_vertices.append(projected);
    }
    for (2..count) |k| out.append(std.heap.c_allocator, .{ first, first + @as(u32, @intCast(k)) - 1, first + @as(u32, @intCast(k)) }) catch @panic("OOM");
}

fn addClippedTriangle(tl_shared: *const TLSharedData, in: *const [3]ClipVertex, pool: *TrianglePool, out: *std.ArrayList(TriangleIndices)) void {
    var clipped: [4]ClipVertex = undefined;
    const identity = Mat4.identity();
    const count: usize = @intCast(clip.clipTriangleNear(in, &clipped, &identity, config.NEAR_PLANE));
    if (count < 3) return;
    const first: u32 = @intCast(pool.vertices.count);
    for (clipped[0..count]) |*v| pool.vertices.append(clip.projectClipVertex(v, &tl_shared.projection, &tl_shared.shadow_matrix, tl_shared.screen_width, tl_shared.screen_height));
    for (2..count) |k| {
        if (clip.isBackFaceClipVertices(&clipped[0], &clipped[k - 1], &clipped[k])) continue;
        out.append(std.heap.c_allocator, .{ first, first + @as(u32, @intCast(k)) - 1, first + @as(u32, @intCast(k)) }) catch @panic("OOM");
    }
}

pub fn tlWorkerFrame(worker_id: i32, active_tl_threads: i32, ctx: *RendererContext, current_frame: i32) void {
    const output = &ctx.tl_thread_outputs.items[@intCast(worker_id)];
    const tl_shared = ctx.tl_shared;
    const tl_buf_idx: usize = @intCast(@mod(current_frame, 2));
    const pool = &ctx.triangle_pools[tl_buf_idx][@intCast(worker_id)];

    const work_start_ts = platform.perfCounter();
    const work_start_cpu_ns = platform.threadCpuNs();

    output.opaque_list.clearRetainingCapacity();
    output.trans.clearRetainingCapacity();
    output.shadow.clearRetainingCapacity();
    pool.vertices.count = 0;
    pool.shadow_vertices.count = 0;
    pool.rgb.count = 0;
    pool.shadow.count = 0;
    for (output.opaque_bins, output.trans_bins, output.shadow_bins) |*ob, *tb, *sb| {
        ob.clearRetainingCapacity();
        tb.clearRetainingCapacity();
        sb.clearRetainingCapacity();
    }

    const num_instances: i32 = @intCast(tl_shared.sorted_instances.?.items.len);
    const instances_per_thread = @divTrunc(num_instances + active_tl_threads - 1, active_tl_threads);
    const start_idx = worker_id * instances_per_thread;
    const end_idx = @min(start_idx + instances_per_thread, num_instances);

    const pose_snapshot = tl_shared.pose_snapshot.?;

    var i = start_idx;
    while (i < end_idx) : (i += 1) {
        const depth_pair = tl_shared.sorted_instances.?.items[@intCast(i)];
        const instance_idx = depth_pair.index;
        const inst = tl_shared.instances.?.items[instance_idx];

        const mesh = &tl_shared.meshes[@intCast(@intFromEnum(inst.type))];
        const src_bound_radius = mesh.bound_radius;

        const pose = pose_snapshot.poses.items[instance_idx];
        const qx = pose.qx;
        const qy = pose.qy;
        const qz = pose.qz;
        const qw = pose.qw;
        var model = Mat4{};
        model.m[0][0] = 1.0 - 2.0 * (qy * qy + qz * qz);
        model.m[0][1] = 2.0 * (qx * qy - qz * qw);
        model.m[0][2] = 2.0 * (qx * qz + qy * qw);
        model.m[0][3] = pose.tx;
        model.m[1][0] = 2.0 * (qx * qy + qz * qw);
        model.m[1][1] = 1.0 - 2.0 * (qx * qx + qz * qz);
        model.m[1][2] = 2.0 * (qy * qz - qx * qw);
        model.m[1][3] = pose.ty;
        model.m[2][0] = 2.0 * (qx * qz - qy * qw);
        model.m[2][1] = 2.0 * (qy * qz + qx * qw);
        model.m[2][2] = 1.0 - 2.0 * (qx * qx + qy * qy);
        model.m[2][3] = pose.tz;
        model.m[3][0] = 0;
        model.m[3][1] = 0;
        model.m[3][2] = 0;
        model.m[3][3] = 1;

        const mv = tl_shared.view_matrix.mul(model);
        const center_eye = mv.mulVec4(Vec4.init(0, 0, 0, 1));
        const center_eye3 = center_eye.head3();

        var camera_visible = cull.sphereIntersectsCameraFrustumEye(center_eye3, src_bound_radius, tl_shared.camera_aspect, tl_shared.camera_tan_half_fov_y, config.NEAR_PLANE, tl_shared.camera_far);
        var shadow_visible = !tl_shared.use_spotlight or
            cull.sphereIntersectsSpotlightFrustumEye(center_eye3, src_bound_radius, tl_shared.light_pos, tl_shared.spot_dir, tl_shared.spot_outer_cos, tl_shared.shadow_near, tl_shared.shadow_far);

        var small_ball_camera_occluded = false;
        if (inst.type == .smallball and tl_shared.occluders_eye != null and (camera_visible or shadow_visible)) {
            const occluders = tl_shared.occluders_eye.?.items;
            const cam_occ = !camera_visible or tl_simd.occludedFromPoint(Vec3.zero(), center_eye3, src_bound_radius, occluders);
            const shd_occ = !shadow_visible or if (tl_shared.use_spotlight)
                tl_simd.occludedFromPoint(tl_shared.light_pos, center_eye3, src_bound_radius, occluders)
            else
                tl_simd.occludedFromDirection(tl_shared.light_dir, center_eye3, src_bound_radius, occluders);
            if (cam_occ) {
                small_ball_camera_occluded = true;
                if (!config.DEBUG_DRAW_CAMERA_OCCLUDED_RED) camera_visible = false;
            }
            if (shd_occ) shadow_visible = false;
        }
        // Objects wholly in front of the near plane drop out; for the rest only
        // triangles that straddle it reach the clipper.
        if (center_eye.z - src_bound_radius > -config.NEAR_PLANE) camera_visible = false;
        if (!camera_visible and !shadow_visible) continue;

        // Transform each vertex once, then cull, set up and bin whole vectors of
        // triangles that only refer to them.
        // Untextured uses the instance tint, except the lamp housing, which carries
        // per-face colour; textured uses the mesh's.
        const tint: ?Vec3 = if (inst.texture == null and inst.type != .lamp) Vec3.init(inst.color_r, inst.color_g, inst.color_b) else null;
        const first_vertex: u32 = @intCast(pool.vertices.count);
        const first_shadow_vertex: u32 = @intCast(pool.shadow_vertices.count);
        const varyings = if (camera_visible) pool.vertices.grow(mesh.vertex_count) else null;
        const shadow_out = if (shadow_visible) pool.shadow_vertices.grow(mesh.vertex_count) else null;
        const eye_vertices = output.eye_vertices.grow(mesh.vertex_count);
        tl_simd.transformVertices(mesh, &mv, tl_shared, tint, eye_vertices, varyings, shadow_out);
        if (camera_visible) pool.vertices.count += mesh.vertex_count;
        if (shadow_visible) pool.shadow_vertices.count += mesh.vertex_count;
        // The cone test excludes the ground: its huge triangles have all corners
        // outside but their interiors carry the visible floor shadow.
        const visible = &output.visible;
        tl_simd.cullTriangles(mesh, eye_vertices, tl_shared, camera_visible, shadow_visible, tl_shared.use_spotlight and inst.type != .ground, visible);

        const triangles = &output.triangles;
        if (shadow_visible) {
            gatherTriangles(triangles, mesh, visible.shadow.items, first_shadow_vertex);
            for (visible.shadow_clip.items) |t| {
                var in: [3]ClipVertex = @splat(.{});
                for (&in, mesh.triangles[t]) |*v, index| {
                    const e = eye_vertices[index];
                    v.position = Vec4.init(e.x, e.y, e.z, 1.0);
                }
                addClippedShadowTriangle(tl_shared, &in, pool, triangles);
            }
            const sink = TriangleSink{ .worker_id = worker_id, .bins = output.shadow_bins, .global = &output.shadow };
            tl_simd.setupShadowTriangles(triangles.items, pool.shadow_vertices.ptr(), inst.shadow_screendoor_mask, &pool.shadow, sink);
        }
        if (camera_visible) {
            gatherTriangles(triangles, mesh, visible.camera.items, first_vertex);
            for (visible.camera_clip.items) |t| {
                var in: [3]ClipVertex = undefined;
                for (&in, mesh.triangles[t]) |*v, index| {
                    const p = pool.vertices.ptr()[first_vertex + index];
                    v.* = .{ .position = Vec4.init(p.ex, p.ey, p.ez, 1.0), .normal = Vec3.init(p.nx, p.ny, p.nz), .r = p.r, .g = p.g, .b = p.b, .a = p.a, .u = p.u, .v = p.v };
                }
                addClippedTriangle(tl_shared, &in, pool, triangles);
            }
            const transparent = inst.type == .torus;
            const sink = TriangleSink{
                .worker_id = worker_id,
                .bins = if (transparent) output.trans_bins else output.opaque_bins,
                .global = if (transparent) &output.trans else &output.opaque_list,
                // Bias ground sort_z so it draws last; early-Z then skips its
                // shadow/lighting/texture work for any pixel already covered.
                .sort_bias = if (inst.type == .ground) 1.0e6 else 0.0,
            };
            tl_simd.setupTriangles(triangles.items, pool.vertices.ptr(), .{
                .texture = inst.texture,
                .is_opaque = mesh.is_opaque,
                .debug_unlit_red = config.DEBUG_DRAW_CAMERA_OCCLUDED_RED and inst.type == .smallball and small_ball_camera_occluded,
            }, tl_shared.screen_width, tl_shared.screen_height, &pool.rgb, sink);
        }
    }

    const sort_start_ts = platform.perfCounter();
    const sort_start_cpu_ns = platform.threadCpuNs();
    const per_instance_cpu_ns = if (sort_start_cpu_ns > work_start_cpu_ns) sort_start_cpu_ns - work_start_cpu_ns else 0;
    profiler.profilerRecordTl(ctx.profiler, worker_id, work_start_ts, sort_start_ts, per_instance_cpu_ns, @intFromEnum(TLJobTag.PerInstance));

    if (config.ENABLE_RGB_TRIANGLE_SORT) {
        std.sort.pdq(TriRef, output.opaque_list.items, {}, TriRef.frontToBack);
        std.sort.pdq(TriRef, output.trans.items, {}, TriRef.backToFront);
        for (output.opaque_bins, output.trans_bins) |ob, tb| {
            std.sort.pdq(TriRef, ob.items, {}, TriRef.frontToBack);
            std.sort.pdq(TriRef, tb.items, {}, TriRef.backToFront);
        }
    }
    if (config.ENABLE_SHADOW_TRIANGLE_SORT) {
        std.sort.pdq(TriRef, output.shadow.items, {}, TriRef.frontToBack);
        for (output.shadow_bins) |sb| std.sort.pdq(TriRef, sb.items, {}, TriRef.frontToBack);
    }

    const phase1_end_ts = platform.perfCounter();
    const phase1_end_cpu_ns = platform.threadCpuNs();
    const local_sort_cpu_ns = if (phase1_end_cpu_ns > sort_start_cpu_ns) phase1_end_cpu_ns - sort_start_cpu_ns else 0;
    profiler.profilerRecordTl(ctx.profiler, worker_id, sort_start_ts, phase1_end_ts, local_sort_cpu_ns, @intFromEnum(TLJobTag.LocalSort));

    if (worker_id == 0) {
        if (tl_shared.cone_buf_write) |cone_buf| {
            if (tl_shared.use_spotlight) {
                const cone_start_ts = platform.perfCounter();
                const cone_start_cpu_ns = platform.threadCpuNs();
                draw.buildLuminaireConeTl(cone_buf, &tl_shared.projection, tl_shared.light_pos, tl_shared.spot_dir, tl_shared.spot_outer_cos, tl_shared.screen_width, tl_shared.screen_height);
                const cone_end_ts = platform.perfCounter();
                const cone_end_cpu_ns = platform.threadCpuNs();
                const cone_cpu_ns = if (cone_end_cpu_ns > cone_start_cpu_ns) cone_end_cpu_ns - cone_start_cpu_ns else 0;
                profiler.profilerRecordTl(ctx.profiler, worker_id, cone_start_ts, cone_end_ts, cone_cpu_ns, @intFromEnum(TLJobTag.Spotlight));
            } else {
                cone_buf.tris.count = 0;
            }
        }
    }

    // ----- Scatter-merge (no barrier) -----
    const phase2_start_ts = platform.perfCounter();
    const phase2_start_cpu_ns = platform.threadCpuNs();

    const opaque_strip = &ctx.opaque_strip_buffers[tl_buf_idx];
    const trans_strip = &ctx.trans_strip_buffers[tl_buf_idx];
    const shadow_strip = &ctx.shadow_strip_buffers[tl_buf_idx];

    const appendBin = struct {
        fn f(dst: *TriRefList, src: []const TriRef, keep_sorted: bool, scratch: *TriRefList, comptime less: fn (void, TriRef, TriRef) bool) void {
            if (src.len == 0) return;
            const old_size = dst.items.len;
            dst.appendSlice(std.heap.c_allocator, src) catch @panic("OOM");
            if (keep_sorted and old_size > 0) {
                // Both halves already sorted: O(n) merge of the two runs, not a
                // re-sort of the concatenation.
                merge.mergeSortedRuns(TriRef, dst.items, old_size, scratch, {}, less);
            }
        }
    }.f;

    const nb: i32 = config.NUM_TILE_BINS;
    const scatter_start = if (active_tl_threads > 0) @divTrunc(worker_id * nb, active_tl_threads) else 0;
    var j: i32 = 0;
    while (j < nb) : (j += 1) {
        var s = scatter_start + j;
        if (s >= nb) s -= nb;
        const su: usize = @intCast(s);
        const src_opaque = output.opaque_bins[su];
        const src_trans = output.trans_bins[su];
        const src_shadow = output.shadow_bins[su];
        if (src_opaque.items.len == 0 and src_trans.items.len == 0 and src_shadow.items.len == 0) continue;
        threading.tile_bin_locks[su].lock();
        defer threading.tile_bin_locks[su].unlock();
        appendBin(&opaque_strip.bins[su], src_opaque.items, config.ENABLE_RGB_TRIANGLE_SORT, &output.merge_scratch, TriRef.frontToBack);
        appendBin(&trans_strip.bins[su], src_trans.items, config.ENABLE_RGB_TRIANGLE_SORT, &output.merge_scratch, TriRef.backToFront);
        appendBin(&shadow_strip.bins[su], src_shadow.items, config.ENABLE_SHADOW_TRIANGLE_SORT, &output.merge_scratch, TriRef.frontToBack);
    }

    const phase2_end_cpu_ns = platform.threadCpuNs();
    const phase2_cpu_ns = if (phase2_end_cpu_ns > phase2_start_cpu_ns) phase2_end_cpu_ns - phase2_start_cpu_ns else 0;
    profiler.profilerRecordTl(ctx.profiler, worker_id, phase2_start_ts, platform.perfCounter(), phase2_cpu_ns, @intFromEnum(TLJobTag.BinMerge));

    if (threading.tl_done_counter.fetchAdd(1, .release) + 1 >= active_tl_threads) {
        threading.mtx_main.lock();
        threading.mtx_main.unlock();
        threading.cv_main.signal();
    }
}

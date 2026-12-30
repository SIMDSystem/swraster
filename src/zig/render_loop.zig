// render_loop — per-frame loop body, animation reset, T&L globals merge, and
// the --threadperf harness.

const std = @import("std");
const builtin = @import("builtin");
const la = @import("linalg.zig");
const config = @import("render_config.zig");
const dbg = @import("dbg.zig");
const platform = @import("platform.zig");
const buffers = @import("render_buffers.zig");
const scene = @import("scene.zig");
const clip = @import("clip.zig");
const draw = @import("draw.zig");
const raster_fixed = @import("raster_fixed.zig");
const pixel = @import("pixel.zig");
const threading = @import("threading.zig");
const profiler_mod = @import("thread_profiler.zig");
const physics_pipeline = @import("physics_pipeline.zig");
const renderer_context = @import("renderer_context.zig");
const jolt = @import("jolt.zig");
const merge = @import("merge.zig");

// std.c omits fflush in 0.16.
extern "c" fn fflush(stream: ?*std.c.FILE) c_int;

const Vec3 = la.Vec3;
const Vec4 = la.Vec4;
const Mat4 = la.Mat4;
const RendererContext = renderer_context.RendererContext;
const TriRef = buffers.TriRef;
const TriRefList = buffers.TriRefList;
const PoseSnapshot = buffers.PoseSnapshot;

fn resetAnimation(ctx: *RendererContext, sim_time: *f32, frame_num: *i32, last_physics_time: *u64) void {
    const pp = ctx.physics;

    physics_pipeline.physicsWaitForIdle(pp);
    sim_time.* = 0.0;
    frame_num.* = 1;
    ctx.fps_counter.start(platform.ticksMs());
    last_physics_time.* = platform.ticksMs();

    for (ctx.walls.items) |wall| {
        jolt.jph_body_set_position_and_rotation(pp.body_interface.?, wall.id, wall.local_pos, jolt.Quat.identity(), .activate);
        jolt.jph_body_set_velocities(pp.body_interface.?, wall.id, jolt.Vec3.zero(), jolt.Vec3.zero());
    }

    const instances = ctx.instances;
    const initial = ctx.initial_instance_states;
    const reset_count = @min(instances.items.len, initial.items.len);
    for (instances.items[0..reset_count], initial.items[0..reset_count]) |*inst, state| {
        inst.tx = state.tx;
        inst.ty = state.ty;
        inst.tz = state.tz;
        inst.qx = state.qx;
        inst.qy = state.qy;
        inst.qz = state.qz;
        inst.qw = state.qw;
        if (!inst.body_id.isInvalid()) {
            jolt.jph_body_set_position_and_rotation(pp.body_interface.?, inst.body_id, jolt.Vec3.init(state.tx, state.ty, state.tz), .{ .x = state.qx, .y = state.qy, .z = state.qz, .w = state.qw }, .activate);
            jolt.jph_body_set_velocities(pp.body_interface.?, inst.body_id, state.linear_velocity, state.angular_velocity);
        }
    }
    jolt.jph_physics_system_optimize_broadphase(pp.system.?);

    for (&pp.pose_snapshots) |*snapshot| {
        scene.writeInstancePoseSnapshot(snapshot, instances, 0.0, 0);
    }
    physics_pipeline.physicsResetPipelineState(pp);

    const nb: usize = @intCast(config.NUM_TILE_BINS);
    for (0..2) |b| {
        ctx.opaque_buffers[b].count = 0;
        ctx.trans_buffers[b].count = 0;
        ctx.shadow_buffers[b].count = 0;
        for (0..nb) |s| {
            ctx.opaque_strip_buffers[b].bins[s].clearRetainingCapacity();
            ctx.trans_strip_buffers[b].bins[s].clearRetainingCapacity();
            ctx.shadow_strip_buffers[b].bins[s].clearRetainingCapacity();
        }
    }
    threading.tl_done_counter.store(0, .monotonic);
    threading.pool_workers_done.store(0, .monotonic);
    threading.raster_pass.store(@intCast(threading.RASTER_PASS_COUNT), .monotonic);
    for (0..threading.RASTER_PASS_COUNT) |p| {
        threading.raster_pass_tiles_done[p].store(0, .monotonic);
        for (0..@intCast(config.NUM_STRIPS * 2)) |r| {
            threading.raster_row_next_col[p][r].store(0, .monotonic);
        }
    }
    for (0..@intCast(config.NUM_STRIPS * config.TILE_X_SPLITS)) |t| {
        threading.color_tile_done[t].store(0, .monotonic);
        threading.ssao_tile_claimed[t].store(0, .monotonic);
        threading.ssao_tile_done[t].store(0, .monotonic);
    }
    for (0..@intCast(config.NUM_STRIPS * 2 * config.TILE_X_SPLITS)) |t| {
        threading.lum_tile_claimed[t].store(0, .monotonic);
    }
}

var merge_warned = false;
// mergeTlGlobals is single-threaded, so one reusable merge scratch suffices.
var g_merge_scratch: TriRefList = .empty;

fn appendLimited(dst: *TriRefList, dst_count: *usize, src: []const TriRef, dropped: *usize, keep_sorted: bool, scratch: *TriRefList, comptime less: fn (void, TriRef, TriRef) bool) void {
    const room = if (dst_count.* < dst.items.len) dst.items.len - dst_count.* else 0;
    const write_count = @min(room, src.len);
    const mid = dst_count.*;
    @memcpy(dst.items[mid..][0..write_count], src[0..write_count]);
    dst_count.* += write_count;
    if (keep_sorted and write_count > 0 and mid > 0) {
        // Both runs already sorted: single O(n) merge, not a re-sort.
        merge.mergeSortedRuns(TriRef, dst.items[0..dst_count.*], mid, scratch, {}, less);
    }
    dropped.* += src.len - write_count;
}

fn mergeTlGlobals(ctx: *RendererContext, tl_buf_idx: usize) void {
    var count_opaque: usize = 0;
    var count_trans: usize = 0;
    var count_shadow: usize = 0;
    var dropped_opaque: usize = 0;
    var dropped_trans: usize = 0;
    var dropped_shadow: usize = 0;

    const scratch = &g_merge_scratch;

    const k_eff = threading.active_tl_job_thread_count;
    var tid: i32 = 0;
    while (tid < k_eff) : (tid += 1) {
        const out = &ctx.tl_thread_outputs.items[@intCast(tid)];
        appendLimited(&ctx.opaque_buffers[tl_buf_idx].triangles, &count_opaque, out.opaque_list.items, &dropped_opaque, config.ENABLE_RGB_TRIANGLE_SORT, scratch, TriRef.frontToBack);
        appendLimited(&ctx.trans_buffers[tl_buf_idx].triangles, &count_trans, out.trans.items, &dropped_trans, config.ENABLE_RGB_TRIANGLE_SORT, scratch, TriRef.backToFront);
        appendLimited(&ctx.shadow_buffers[tl_buf_idx].triangles, &count_shadow, out.shadow.items, &dropped_shadow, config.ENABLE_SHADOW_TRIANGLE_SORT, scratch, TriRef.frontToBack);
    }

    if (dropped_opaque != 0 or dropped_trans != 0 or dropped_shadow != 0) {
        if (!merge_warned) {
            dbg.print("Warning: dropped triangles: opaque={d} trans={d} shadow={d}\n", .{ dropped_opaque, dropped_trans, dropped_shadow });
            merge_warned = true;
        }
    }

    ctx.opaque_buffers[tl_buf_idx].count = count_opaque;
    ctx.trans_buffers[tl_buf_idx].count = count_trans;
    ctx.shadow_buffers[tl_buf_idx].count = count_shadow;
}

fn shrinkIfBloated(v: anytype) void {
    if (v.capacity > v.items.len * 4 + 32) {
        v.shrinkAndFree(std.heap.c_allocator, v.items.len);
    }
}

fn periodicCapacityShrink(ctx: *RendererContext) void {
    const nb: usize = @intCast(config.NUM_TILE_BINS);
    for (0..2) |b| {
        for (ctx.triangle_pools[b]) |*pool| {
            pool.vertices.shrinkIfBloated();
            pool.shadow_vertices.shrinkIfBloated();
            pool.rgb.shrinkIfBloated();
            pool.shadow.shrinkIfBloated();
        }
        for (0..nb) |s| {
            shrinkIfBloated(&ctx.opaque_strip_buffers[b].bins[s]);
            shrinkIfBloated(&ctx.trans_strip_buffers[b].bins[s]);
            shrinkIfBloated(&ctx.shadow_strip_buffers[b].bins[s]);
        }
    }
    for (ctx.tl_thread_outputs.items) |*out| {
        shrinkIfBloated(&out.opaque_list);
        shrinkIfBloated(&out.trans);
        shrinkIfBloated(&out.shadow);
        for (0..nb) |s| {
            shrinkIfBloated(&out.opaque_bins[s]);
            shrinkIfBloated(&out.trans_bins[s]);
            shrinkIfBloated(&out.shadow_bins[s]);
        }
    }
}

fn writeVariantRow(ctx: *RendererContext, prefix: []const u8, frames: i32, elapsed_ms: u64, total_frames: u64, total_elapsed_ms: u64) void {
    const tp = ctx.thread_perf;
    const log = tp.log orelse return;
    const ff: f64 = @floatFromInt(frames);
    const avg_ms = @as(f64, @floatFromInt(elapsed_ms)) / ff;
    const fps_meas = if (elapsed_ms > 0) 1000.0 * ff / @as(f64, @floatFromInt(elapsed_ms)) else 0.0;
    const avg_raster_ms = tp.raster_ms_this_variant / ff;
    const avg_tl_tail_wait_ms = tp.tl_tail_wait_ms_this_variant / ff;
    const avg_physics_ms = tp.physics_ms_this_variant / ff;
    const avg_physics_cpu_ms = tp.physics_cpu_ms_this_variant / ff;
    const avg_physics_update_ms = tp.physics_update_ms_this_variant / ff;
    const avg_physics_sync_ms = tp.physics_sync_ms_this_variant / ff;
    const total_avg_ms = if (total_frames > 0) @as(f64, @floatFromInt(total_elapsed_ms)) / @as(f64, @floatFromInt(total_frames)) else 0.0;
    const alloc = std.heap.c_allocator;
    if (std.fmt.allocPrint(alloc, "{s}{d} {d} {d} {d} {d} {d:.6} {d:.3} {d:.6} {d:.6} {d:.6} {d:.6} {d:.6} {d:.6} {d} {d} {d:.6}\n", .{ prefix, tp.variant_index, config.NUM_TL_THREADS, config.NUM_RASTER_THREADS, frames, elapsed_ms, avg_ms, fps_meas, avg_physics_ms, avg_physics_cpu_ms, avg_physics_update_ms, avg_physics_sync_ms, avg_raster_ms, avg_tl_tail_wait_ms, total_frames, total_elapsed_ms, total_avg_ms })) |row| {
        defer alloc.free(row);
        _ = std.c.fwrite(row.ptr, 1, row.len, log);
    } else |_| {}
}

fn threadperfAdvanceVariant(ctx: *RendererContext, sim_time: *f32, frame_num: *i32, last_physics_time: *u64, running: *bool) void {
    const tp = ctx.thread_perf;
    const pp = ctx.physics;

    physics_pipeline.physicsWaitForIdle(pp);
    const current_time = platform.ticksMs();
    {
        pp.mtx.lock();
        defer pp.mtx.unlock();
        tp.physics_ms_this_variant = pp.wall_ms_accum;
        tp.physics_cpu_ms_this_variant = pp.cpu_ms_accum;
        tp.physics_update_ms_this_variant = pp.update_wall_ms_accum;
        tp.physics_sync_ms_this_variant = pp.sync_wall_ms_accum;
    }
    const elapsed_ms = current_time - tp.variant_start_ticks;
    tp.total_frames += @intCast(tp.frames_this_variant);
    const total_elapsed_ms = current_time - tp.search_start_ticks;
    writeVariantRow(ctx, "", tp.frames_this_variant, elapsed_ms, tp.total_frames, total_elapsed_ms);
    if (tp.log) |log| _ = fflush(log);

    tp.variant_index += 1;
    if (tp.variant_index >= tp.variants.items.len) {
        tp.frames_this_variant = 0;
        running.* = false;
    } else {
        const next = tp.variants.items[tp.variant_index];
        config.NUM_TL_THREADS = next.tl_threads;
        config.NUM_RASTER_THREADS = next.raster_threads;
        tp.frames_this_variant = 0;
        tp.raster_ms_this_variant = 0.0;
        tp.tl_tail_wait_ms_this_variant = 0.0;
        tp.physics_ms_this_variant = 0.0;
        tp.physics_cpu_ms_this_variant = 0.0;
        tp.physics_update_ms_this_variant = 0.0;
        tp.physics_sync_ms_this_variant = 0.0;
        resetAnimation(ctx, sim_time, frame_num, last_physics_time);
        tp.variant_start_ticks = platform.ticksMs();
        dbg.print("Thread perf variant {d}/{d}: TL={d} raster={d} frames={d}\n", .{ tp.variant_index + 1, tp.variants.items.len, config.NUM_TL_THREADS, config.NUM_RASTER_THREADS, tp.frames_per_variant });
    }
}

fn threadperfWritePartialAtExit(ctx: *RendererContext) void {
    const tp = ctx.thread_perf;
    const pp = ctx.physics;
    const log = tp.log orelse return;
    if (tp.enabled and tp.frames_this_variant > 0) {
        {
            pp.mtx.lock();
            defer pp.mtx.unlock();
            tp.physics_ms_this_variant = pp.wall_ms_accum;
            tp.physics_cpu_ms_this_variant = pp.cpu_ms_accum;
            tp.physics_update_ms_this_variant = pp.update_wall_ms_accum;
            tp.physics_sync_ms_this_variant = pp.sync_wall_ms_accum;
        }
        const now = platform.ticksMs();
        const elapsed_ms = now - tp.variant_start_ticks;
        const partial_total = tp.total_frames + @as(u64, @intCast(tp.frames_this_variant));
        const total_elapsed_ms = now - tp.search_start_ticks;
        writeVariantRow(ctx, "partial ", tp.frames_this_variant, elapsed_ms, partial_total, total_elapsed_ms);
    }
    _ = std.c.fclose(log);
    tp.log = null;
}

var last_aspect: f32 = 0.0;
var ll_projection: Mat4 = Mat4.identity();

pub fn runRenderLoop(ctx: *RendererContext) void {
    const pp = ctx.physics;
    const tp = ctx.thread_perf;

    var running = true;
    var paused = false;
    var profiler_unfreeze = false;
    var trace_mode = false;
    const trace_window_size: usize = 10;
    var trace_ring: [trace_window_size]f64 = @splat(0);
    var trace_ring_count: usize = 0;
    var trace_ring_head: usize = 0;
    var trace_ring_sum: f64 = 0.0;
    var trace_skip_next = false;
    var camera_orbiting = false;
    var camera_yaw: f32 = 0.0;
    var camera_pitch: f32 = std.math.asin(@as(f32, 8.0 / @sqrt(8.0 * 8.0 + 21.7 * 21.7)));
    var camera_distance: f32 = @sqrt(8.0 * 8.0 + 21.7 * 21.7);
    var event: platform.Event = .{};

    var sim_time: f32 = 0.0;
    var frame_num: i32 = 1;
    var frame_sequence: i32 = 1;
    var last_physics_time: u64 = platform.ticksMs();

    ctx.fps_counter.start(platform.ticksMs());

    {
        const now_ts = platform.perfCounter();
        ctx.profiler.present_history[0].start_ts = now_ts;
        ctx.profiler.present_history[0].end_ts = now_ts;
        ctx.profiler.present_history[1].start_ts = now_ts;
        ctx.profiler.present_history[1].end_ts = now_ts;
    }

    if (tp.enabled) {
        resetAnimation(ctx, &sim_time, &frame_num, &last_physics_time);
        tp.search_start_ticks = platform.ticksMs();
        tp.variant_start_ticks = tp.search_start_ticks;
        dbg.print("Thread perf variant {d}/{d}: TL={d} raster={d} frames={d}\n", .{ tp.variant_index + 1, tp.variants.items.len, config.NUM_TL_THREADS, config.NUM_RASTER_THREADS, tp.frames_per_variant });
    }
    var window_renderable = platform.isRenderable();

    while (running) {
        while (platform.pollEvent(&event)) {
            switch (event.type) {
                .Quit => running = false,
                .VisibilityChanged => {
                    window_renderable = event.visible;
                    if (!event.visible) camera_orbiting = false;
                    last_physics_time = platform.ticksMs();
                },
                .KeyDown => {
                    if (event.key == ' ') {
                        paused = !paused;
                        if (!paused) {
                            trace_ring_count = 0;
                            trace_ring_head = 0;
                            trace_ring_sum = 0.0;
                            trace_skip_next = true;
                        }
                    }
                    if (event.key == 's' or event.key == 'S') {
                        const was = ctx.profiler.enabled.load(.monotonic);
                        ctx.profiler.enabled.store(!was, .monotonic);
                    }
                    if (event.key == 'f' or event.key == 'F') profiler_unfreeze = !profiler_unfreeze;
                    if (event.key == 'q' or event.key == 'Q') {
                        const was = draw.g_quad_path_enabled.load(.monotonic);
                        draw.g_quad_path_enabled.store(!was, .monotonic);
                    }
                    if (event.key == 'i' or event.key == 'I') {
                        const was = threading.raster_fixed_point.load(.monotonic);
                        threading.raster_fixed_point.store(!was, .monotonic);
                    }
                    if (event.key == 'b' or event.key == 'B') {
                        const was = threading.raster_hard_barrier.load(.monotonic);
                        threading.raster_hard_barrier.store(!was, .monotonic);
                    }
                    if (event.key == 't' or event.key == 'T') {
                        if (ctx.profiler.enabled.load(.monotonic)) {
                            trace_mode = !trace_mode;
                            trace_ring_count = 0;
                            trace_ring_head = 0;
                            trace_ring_sum = 0.0;
                            trace_skip_next = false;
                        }
                    }
                    if (event.key == '+' or event.key == '=' or event.key == '-' or event.key == '_') {
                        const delta: i32 = if (event.key == '+' or event.key == '=') 1 else -1;
                        const cur = threading.g_active_workers.load(.monotonic);
                        var next = cur + delta;
                        if (next < 1) next = 1;
                        if (next > config.NUM_RASTER_THREADS) next = config.NUM_RASTER_THREADS;
                        if (next != cur) {
                            threading.g_active_workers.store(next, .monotonic);
                        }
                    }
                    if (event.key == '[' or event.key == '{' or event.key == ']' or event.key == '}') {
                        const delta: i32 = if (event.key == ']' or event.key == '}') 1 else -1;
                        const cur = threading.g_tl_workers.load(.monotonic);
                        var next = cur + delta;
                        if (next < 1) next = 1;
                        if (next > config.NUM_RASTER_THREADS) next = config.NUM_RASTER_THREADS;
                        if (next != cur) {
                            threading.g_tl_workers.store(next, .monotonic);
                        }
                    }
                },
                .MouseButton => {
                    if (event.button == 1) camera_orbiting = event.pressed;
                },
                .MouseMotion => {
                    if (camera_orbiting) {
                        camera_yaw -= @as(f32, @floatFromInt(event.xrel)) * 0.006;
                        camera_pitch += @as(f32, @floatFromInt(event.yrel)) * 0.006;
                        const max_pitch: f32 = 1.45;
                        if (camera_pitch > max_pitch) camera_pitch = max_pitch;
                        if (camera_pitch < -max_pitch) camera_pitch = -max_pitch;
                    }
                },
                .MouseWheel => {
                    camera_distance *= std.math.pow(f32, 0.97, @floatFromInt(event.wheel_y));
                    if (camera_distance < 4.0) camera_distance = 4.0;
                    if (camera_distance > 80.0) camera_distance = 80.0;
                },
                else => {},
            }
        }

        if (!running) break;
        window_renderable = platform.isRenderable();
        if (!window_renderable) {
            camera_orbiting = false;
            last_physics_time = platform.ticksMs();
            platform.delay(16);
            continue;
        }

        const fb = platform.getFramebuffer() orelse {
            camera_orbiting = false;
            last_physics_time = platform.ticksMs();
            platform.delay(16);
            continue;
        };
        if (fb.format == null or fb.format.?.BytesPerPixel != 4) {
            camera_orbiting = false;
            last_physics_time = platform.ticksMs();
            platform.delay(16);
            continue;
        }
        const fb_w: i32 = @intCast(fb.w);
        const fb_h: i32 = @intCast(fb.h);
        if (fb_w != ctx.screen_width or fb_h != ctx.screen_height) {
            ctx.screen_width = fb_w;
            ctx.screen_height = fb_h;
            const npix: usize = @intCast(fb_w * fb_h);
            ctx.depth_buffer.clearRetainingCapacity();
            ctx.depth_buffer.appendNTimes(std.heap.c_allocator, 1.0, npix) catch @panic("OOM");
            ctx.normal_buffer.clearRetainingCapacity();
            ctx.normal_buffer.appendNTimes(std.heap.c_allocator, 0.0, npix * 3) catch @panic("OOM");
            ctx.linear_z_buffer.clearRetainingCapacity();
            ctx.linear_z_buffer.appendNTimes(std.heap.c_allocator, config.LINEAR_Z_SKY, npix) catch @panic("OOM");
            ctx.fixed_depth_buffer.clearRetainingCapacity();
            ctx.fixed_depth_buffer.appendNTimes(std.heap.c_allocator, raster_fixed.FIXED_DEPTH_SKY, npix) catch @panic("OOM");
            ctx.fixed_normal_buffer.clearRetainingCapacity();
            ctx.fixed_normal_buffer.appendNTimes(std.heap.c_allocator, 0, npix * 3) catch @panic("OOM");
            last_physics_time = platform.ticksMs();
        }
        ctx.fb = fb;

        const pixels: [*]u8 = @ptrCast(fb.pixels.?);
        const pitch: i32 = @intCast(fb.pitch);

        const now = platform.ticksMs();
        var delta_time = @as(f32, @floatFromInt(now - last_physics_time)) / 1000.0;
        last_physics_time = now;

        if (tp.enabled) {
            delta_time = 1.0 / 60.0;
        } else {
            if (delta_time > 0.016) delta_time = 0.016;
            if (paused) delta_time = 0.0;
        }

        const pose_read_idx = pp.published_snapshot.load(.acquire);
        sim_time = pp.pose_snapshots[@intCast(pose_read_idx)].sim_time;
        const time = sim_time;
        physics_pipeline.physicsArmAfterTl(pp, delta_time, time + delta_time);

        const aspect = @as(f32, @floatFromInt(fb.w)) / @as(f32, @floatFromInt(fb.h));
        if (aspect != last_aspect) {
            ll_projection = clip.buildProjectionMatrix(60.0, aspect, config.NEAR_PLANE, config.CAMERA_FAR_PLANE);
            last_aspect = aspect;
        }
        const projection = ll_projection;

        const cp = @cos(camera_pitch);
        const camera_pos = Vec3.init(camera_distance * cp * @sin(camera_yaw), camera_distance * @sin(camera_pitch), camera_distance * cp * @cos(camera_yaw));
        const target = Vec3.init(0, 0, 0);
        const up = Vec3.init(0, 1, 0);
        const view_matrix = clip.lookAt(camera_pos, target, up);

        const shadow_cube_extent = @sqrt(3.0) * ctx.box_half + ctx.wall_thick * 2.0;
        const shadow_scene_min = Vec3.init(-ctx.ground_half, ctx.ground_y, -ctx.ground_half);
        const shadow_scene_max = Vec3.init(ctx.ground_half, shadow_cube_extent, ctx.ground_half);

        var light_dir = Vec3.init(0, 0, 0);
        var light_pos_eye = Vec3.init(0, 0, 0);
        var spot_dir_eye = Vec3.init(0, 0, -1);
        const spot_inner_cos = @cos(18.0 * std.math.pi / 180.0);
        const spot_outer_cos = @cos(30.0 * std.math.pi / 180.0);
        const shadow_near: f32 = 1.0;
        const shadow_far: f32 = 80.0;
        var shadow_matrix = Mat4.identity();
        var shadow_view_matrix = Mat4.identity();
        if (config.USE_SPOTLIGHT) {
            const light_target_world = Vec3.init(0, 0, 0);
            const light_azimuth = time * 0.37 + 0.31 * @sin(time * 0.17);
            const light_radius = 10.0 + 4.0 * @sin(time * 0.23 + 1.7) + 1.5 * @sin(time * 0.41 + 0.3);
            const light_height = 7.0 + 3.0 * @sin(time * 0.29 + 2.1) + 1.25 * @sin(time * 0.43);
            const light_pos_world = Vec3.init(light_radius * @sin(light_azimuth), light_height, light_radius * @cos(light_azimuth));
            light_pos_eye = view_matrix.mulVec4(Vec4.fromVec3(light_pos_world, 1.0)).head3();
            const light_target_eye = view_matrix.mulVec4(Vec4.fromVec3(light_target_world, 1.0)).head3();
            spot_dir_eye = light_target_eye.sub(light_pos_eye).normalized();
            light_dir = spot_dir_eye;

            if (ctx.lamp_instance_index >= 0) {
                const beam = light_target_world.sub(light_pos_world).normalized();
                const q = la.quatFromTwoVectors(Vec3.init(0, 1, 0), beam);
                const lp = &pp.pose_snapshots[@intCast(pose_read_idx)].poses.items[@intCast(ctx.lamp_instance_index)];
                lp.tx = light_pos_world.x;
                lp.ty = light_pos_world.y;
                lp.tz = light_pos_world.z;
                lp.qx = q.x;
                lp.qy = q.y;
                lp.qz = q.z;
                lp.qw = q.w;
            }

            const light_view_world = clip.lookAt(light_pos_world, light_target_world, Vec3.init(0, 1, 0));
            shadow_view_matrix = light_view_world.mul(view_matrix.inverse());
            shadow_matrix = clip.buildSpotShadowTexMatrix(&shadow_view_matrix, 60.0, shadow_near, shadow_far);
        } else {
            const light_dir_world = Vec3.init(1, 2, 1).normalized();
            light_dir = view_matrix.block33().mulVec3(light_dir_world).normalized();
            shadow_matrix = clip.buildShadowTexMatrix(&view_matrix, light_dir, shadow_scene_min, shadow_scene_max);
        }

        const instance_depths = ctx.instance_depths;
        const instances = ctx.instances;
        const occluders_eye = ctx.occluders_eye;
        instance_depths.clearRetainingCapacity();
        occluders_eye.clearRetainingCapacity();

        const cube_inner_occluder_radius: f32 = 1.0;
        const sphere_inner_occluder_radius = ctx.meshes[@intCast(@intFromEnum(scene.InstanceType.sphere))].bound_radius;
        const read_snapshot = &pp.pose_snapshots[@intCast(pose_read_idx)];
        for (instances.items, read_snapshot.poses.items, 0..) |inst, pose, i| {
            const center_view = view_matrix.mulVec4(Vec4.init(pose.tx, pose.ty, pose.tz, 1.0));
            instance_depths.append(std.heap.c_allocator, .{ .depth = center_view.z, .index = i }) catch @panic("OOM");
            if (inst.type == .cube) {
                occluders_eye.append(std.heap.c_allocator, .{ .eye_pos = center_view.head3(), .inner_radius = cube_inner_occluder_radius }) catch @panic("OOM");
            } else if (inst.type == .sphere) {
                occluders_eye.append(std.heap.c_allocator, .{ .eye_pos = center_view.head3(), .inner_radius = sphere_inner_occluder_radius }) catch @panic("OOM");
            }
        }

        const SortCtx = struct {
            insts: *const std.ArrayList(scene.CubeInstance),
            fn less(self: @This(), a: buffers.InstanceDepth, b: buffers.InstanceDepth) bool {
                const type_a = self.insts.items[a.index].type;
                const type_b = self.insts.items[b.index].type;
                const trans_a = (type_a == .torus);
                const trans_b = (type_b == .torus);
                if (trans_a != trans_b) return !trans_a;
                if (trans_a) return a.depth < b.depth;
                return a.depth > b.depth;
            }
        };
        std.sort.pdq(buffers.InstanceDepth, instance_depths.items, SortCtx{ .insts = instances }, SortCtx.less);

        const tl_buf_idx: usize = @intCast(@mod(frame_num, 2));
        const raster_buf_idx: usize = @intCast(@mod(frame_num + 1, 2));
        {
            const nb: usize = @intCast(config.NUM_TILE_BINS);
            for (0..nb) |s| {
                ctx.opaque_strip_buffers[tl_buf_idx].bins[s].clearRetainingCapacity();
                ctx.trans_strip_buffers[tl_buf_idx].bins[s].clearRetainingCapacity();
                ctx.shadow_strip_buffers[tl_buf_idx].bins[s].clearRetainingCapacity();
            }
        }

        const tl_shared = ctx.tl_shared;
        tl_shared.instances = ctx.instances;
        tl_shared.sorted_instances = instance_depths;
        tl_shared.meshes = ctx.meshes;
        tl_shared.opaque_triangles = &ctx.opaque_buffers[tl_buf_idx].triangles;
        tl_shared.trans_triangles = &ctx.trans_buffers[tl_buf_idx].triangles;
        tl_shared.shadow_triangles = &ctx.shadow_buffers[tl_buf_idx].triangles;
        tl_shared.opaque_strip_triangles = &ctx.opaque_strip_buffers[tl_buf_idx];
        tl_shared.trans_strip_triangles = &ctx.trans_strip_buffers[tl_buf_idx];
        tl_shared.shadow_strip_triangles = &ctx.shadow_strip_buffers[tl_buf_idx];
        tl_shared.view_matrix = view_matrix;
        tl_shared.projection = projection;
        tl_shared.shadow_matrix = shadow_matrix;
        tl_shared.shadow_view_matrix = shadow_view_matrix;
        tl_shared.light_dir = light_dir;
        tl_shared.light_pos = light_pos_eye;
        tl_shared.spot_dir = spot_dir_eye;
        tl_shared.use_spotlight = config.USE_SPOTLIGHT;
        tl_shared.spot_inner_cos = spot_inner_cos;
        tl_shared.spot_outer_cos = spot_outer_cos;
        tl_shared.shadow_near = shadow_near;
        tl_shared.shadow_far = shadow_far;
        tl_shared.camera_aspect = aspect;
        tl_shared.camera_tan_half_fov_y = @tan(60.0 * std.math.pi / 360.0);
        tl_shared.camera_far = config.CAMERA_FAR_PLANE;
        tl_shared.time = time;
        tl_shared.screen_width = ctx.screen_width;
        tl_shared.screen_height = ctx.screen_height;
        tl_shared.format = fb.format;
        tl_shared.occluders_eye = occluders_eye;
        tl_shared.pose_snapshot = &pp.pose_snapshots[@intCast(pose_read_idx)];
        tl_shared.cone_buf_write = &ctx.cone_buffers[tl_buf_idx];

        ctx.light_dir_buffers[tl_buf_idx] = light_dir;
        ctx.light_pos_buffers[tl_buf_idx] = light_pos_eye;
        ctx.spot_dir_buffers[tl_buf_idx] = spot_dir_eye;
        ctx.view_matrix_buffers[tl_buf_idx] = view_matrix;
        ctx.projection_buffers[tl_buf_idx] = projection;
        ctx.shadow_matrix_buffers[tl_buf_idx] = shadow_matrix;
        ctx.time_buffers[tl_buf_idx] = time;

        {
            const bb = ctx.box_half;
            const corners = [8]Vec4{
                Vec4.init(-bb, -bb, -bb, 1), Vec4.init(bb, -bb, -bb, 1), Vec4.init(bb, bb, -bb, 1), Vec4.init(-bb, bb, -bb, 1),
                Vec4.init(-bb, -bb, bb, 1),  Vec4.init(bb, -bb, bb, 1),  Vec4.init(bb, bb, bb, 1),  Vec4.init(-bb, bb, bb, 1),
            };
            const box_rotation = jolt.Quat.sEulerAngles(jolt.Vec3.init(time * 0.8, time * 0.6, time * 0.4));
            for (0..8) |i| {
                const rp = box_rotation.rotate(jolt.Vec3.init(corners[i].x, corners[i].y, corners[i].z));
                const eye = view_matrix.mulVec4(Vec4.init(rp.x, rp.y, rp.z, 1.0));
                const h = shadow_matrix.mulVec4(eye);
                if (h.w != 0.0) {
                    const inv_w = 1.0 / h.w;
                    ctx.shadow_box_buffers[tl_buf_idx].vertices[i] = .{ .x = h.x * inv_w * (config.SHADOW_MAP_SIZE - 1), .y = h.y * inv_w * (config.SHADOW_MAP_SIZE - 1), .z = h.z * inv_w };
                    ctx.shadow_box_buffers[tl_buf_idx].visible[i] = true;
                } else {
                    ctx.shadow_box_buffers[tl_buf_idx].visible[i] = false;
                }
            }
        }

        const do_raster = (frame_num > 1);

        if (do_raster) {
            const clear_color = pixel.packRgbFast(fb.format.?, 45, 45, 45);
            const rs = &ctx.raster_shared[raster_buf_idx];
            rs.triangle_pools = ctx.triangle_pools[raster_buf_idx];
            rs.opaque_triangles = &ctx.opaque_buffers[raster_buf_idx].triangles;
            rs.trans_triangles = &ctx.trans_buffers[raster_buf_idx].triangles;
            rs.shadow_triangles = &ctx.shadow_buffers[raster_buf_idx].triangles;
            rs.opaque_strip_triangles = &ctx.opaque_strip_buffers[raster_buf_idx];
            rs.trans_strip_triangles = &ctx.trans_strip_buffers[raster_buf_idx];
            rs.shadow_strip_triangles = &ctx.shadow_strip_buffers[raster_buf_idx];
            rs.opaque_count = ctx.opaque_buffers[raster_buf_idx].count;
            rs.trans_count = ctx.trans_buffers[raster_buf_idx].count;
            rs.shadow_count = ctx.shadow_buffers[raster_buf_idx].count;
            rs.pixels = pixels;
            rs.pitch = pitch;
            rs.depth_buffer = ctx.depth_buffer.items.ptr;
            rs.normal_buffer = ctx.normal_buffer.items.ptr;
            rs.linear_z = ctx.linear_z_buffer.items.ptr;
            rs.screen_width = ctx.screen_width;
            rs.screen_height = ctx.screen_height;
            rs.format = fb.format;
            rs.clear_color = clear_color;
            rs.projection = ctx.projection_buffers[raster_buf_idx];
            rs.light_dir = ctx.light_dir_buffers[raster_buf_idx];
            rs.light_pos = ctx.light_pos_buffers[raster_buf_idx];
            rs.spot_dir = ctx.spot_dir_buffers[raster_buf_idx];
            rs.use_spotlight = config.USE_SPOTLIGHT;
            rs.spot_inner_cos = spot_inner_cos;
            rs.spot_outer_cos = spot_outer_cos;
            rs.shadow_depth = ctx.shadow_depth_buffers[raster_buf_idx].items.ptr;
            rs.shadow_depth_write = ctx.shadow_depth_buffers[raster_buf_idx].items.ptr;
            rs.shadow_size = config.SHADOW_MAP_SIZE;
            rs.shadow_box = &ctx.shadow_box_buffers[raster_buf_idx];
            rs.cone_buf_read = &ctx.cone_buffers[raster_buf_idx];
            rs.depth_write_enabled = true;
            rs.frame_index = @intCast(frame_num);
            rs.fixed_point = threading.raster_fixed_point.load(.monotonic);
            rs.fixed = .{
                .pixels = pixels,
                .pitch = pitch,
                .depth = ctx.fixed_depth_buffer.items.ptr,
                .normal = ctx.fixed_normal_buffer.items.ptr,
                .width = ctx.screen_width,
                .height = ctx.screen_height,
                .format = fb.format.?,
            };
            rs.fixed_light = .{
                .light_dir = rs.light_dir,
                .light_pos = rs.light_pos,
                .spot_dir = rs.spot_dir,
                .use_spotlight = rs.use_spotlight,
                .spot_inner_cos = rs.spot_inner_cos,
                .spot_outer_cos = rs.spot_outer_cos,
                .shadow_depth = rs.shadow_depth,
                .shadow_size = rs.shadow_size,
            };
        }

        {
            const prof = ctx.profiler;
            const was_frozen = prof.frozen.load(.monotonic);
            const want_frozen = paused and !profiler_unfreeze;
            if (want_frozen and !was_frozen) {
                prof.frozen_blit_start_ts = prof.present_history[1].start_ts;
                prof.frozen_blit_end_ts = prof.present_history[1].end_ts;
                prof.frozen_draw_end_ts = prof.present_history[0].start_ts;
            }
            prof.frozen.store(want_frozen, .monotonic);
        }
        profiler_mod.threadProfilerBeginFrame(ctx.profiler);

        var pool_active: i32 = undefined;
        var tl_pref: i32 = undefined;
        if (tp.enabled) {
            pool_active = config.NUM_RASTER_THREADS;
            tl_pref = config.NUM_TL_THREADS;
        } else {
            pool_active = threading.g_active_workers.load(.monotonic);
            if (pool_active < 1) pool_active = 1;
            if (pool_active > config.NUM_RASTER_THREADS) pool_active = config.NUM_RASTER_THREADS;
            tl_pref = threading.g_tl_workers.load(.monotonic);
            if (tl_pref < 1) tl_pref = 1;
            if (tl_pref > config.NUM_RASTER_THREADS) tl_pref = config.NUM_RASTER_THREADS;
        }
        const k_eff = if (tl_pref < pool_active) tl_pref else pool_active;
        {
            threading.mtx_pool.lock();
            threading.active_tl_job_thread_count = k_eff;
            threading.active_raster_job_thread_count = pool_active;
            threading.active_raster_buf_id = @intCast(raster_buf_idx);
            threading.pool_do_raster = do_raster;
            threading.pool_workers_done.store(0, .monotonic);
            threading.tl_done_counter.store(0, .monotonic);
            for (0..threading.RASTER_PASS_COUNT) |p| {
                threading.raster_pass_tiles_done[p].store(0, .monotonic);
                for (0..@intCast(config.NUM_STRIPS * 2)) |r| {
                    threading.raster_row_next_col[p][r].store(0, .monotonic);
                }
            }
            for (0..@intCast(config.NUM_STRIPS * config.TILE_X_SPLITS)) |t| {
                threading.color_tile_done[t].store(0, .monotonic);
                threading.ssao_tile_claimed[t].store(0, .monotonic);
                threading.ssao_tile_done[t].store(0, .monotonic);
            }
            for (0..@intCast(config.NUM_STRIPS * 2 * config.TILE_X_SPLITS)) |t| {
                threading.lum_tile_claimed[t].store(0, .monotonic);
            }
            threading.raster_pass.store(if (do_raster) 0 else @as(i32, @intCast(threading.RASTER_PASS_COUNT)), .monotonic);
            threading.frame_pool_target.store(frame_sequence, .release);
            threading.mtx_pool.unlock();
        }
        threading.cv_pool.broadcast();

        physics_pipeline.physicsTriggerAfterTl(pp);

        const raster_phase_start = platform.perfCounter();
        const RasterDonePred = struct {
            fn pred(_: void) bool {
                return threading.raster_pass.load(.acquire) >= @as(i32, @intCast(threading.RASTER_PASS_COUNT));
            }
        };
        threading.waitForMainThreadPredicate({}, RasterDonePred.pred);
        const fixed_point = do_raster and ctx.raster_shared[raster_buf_idx].fixed_point;
        const depth_view: draw.DepthView = if (fixed_point) .{ .linear = .{
            .depth = ctx.fixed_depth_buffer.items.ptr,
            .p22 = ctx.projection_buffers[raster_buf_idx].m[2][2],
            .p23 = ctx.projection_buffers[raster_buf_idx].m[2][3],
            .scale = raster_fixed.FIXED_DEPTH_SCALE,
        } } else .{ .ndc = ctx.depth_buffer.items.ptr };
        if (do_raster and ctx.raster_shared[raster_buf_idx].use_spotlight) {
            draw.drawSpotlightLuminaire(pixels, pitch, depth_view, ctx.screen_width, ctx.screen_height, fb.format.?, &ctx.projection_buffers[raster_buf_idx], ctx.raster_shared[raster_buf_idx].light_pos);
        }
        const raster_phase_end = platform.perfCounter();

        {
            const overlay_view = if (do_raster) ctx.view_matrix_buffers[raster_buf_idx] else view_matrix;
            const overlay_proj = if (do_raster) ctx.projection_buffers[raster_buf_idx] else projection;
            const overlay_time = if (do_raster) ctx.time_buffers[raster_buf_idx] else time;
            const bb = ctx.box_half;
            var corners = [8]Vec4{
                Vec4.init(-bb, -bb, -bb, 1), Vec4.init(bb, -bb, -bb, 1), Vec4.init(bb, bb, -bb, 1), Vec4.init(-bb, bb, -bb, 1),
                Vec4.init(-bb, -bb, bb, 1),  Vec4.init(bb, -bb, bb, 1),  Vec4.init(bb, bb, bb, 1),  Vec4.init(-bb, bb, bb, 1),
            };
            const box_rot = jolt.Quat.sEulerAngles(jolt.Vec3.init(overlay_time * 0.8, overlay_time * 0.6, overlay_time * 0.4));
            for (&corners) |*corner| {
                const rp = box_rot.rotate(jolt.Vec3.init(corner.x, corner.y, corner.z));
                corner.* = Vec4.init(rp.x, rp.y, rp.z, 1);
            }
            var sx: [8]i32 = undefined;
            var sy: [8]i32 = undefined;
            var sz: [8]f32 = undefined;
            var invw: [8]f32 = undefined;
            var eye_corners: [8]Vec3 = undefined;
            var visible: [8]bool = undefined;
            for (0..8) |i| {
                const eye = overlay_view.mulVec4(corners[i]);
                eye_corners[i] = eye.head3();
                const clipc = overlay_proj.mulVec4(eye);
                if (clipc.w > 0.1) {
                    const inv_w = 1.0 / clipc.w;
                    sx[i] = @intFromFloat((clipc.x * inv_w + 1.0) * 0.5 * @as(f32, @floatFromInt(ctx.screen_width)));
                    sy[i] = @intFromFloat((1.0 - clipc.y * inv_w) * 0.5 * @as(f32, @floatFromInt(ctx.screen_height)));
                    sz[i] = clipc.z * inv_w;
                    invw[i] = inv_w;
                    visible[i] = true;
                } else {
                    visible[i] = false;
                }
            }
            const edges = [12][2]usize{ .{ 0, 1 }, .{ 1, 2 }, .{ 2, 3 }, .{ 3, 0 }, .{ 4, 5 }, .{ 5, 6 }, .{ 6, 7 }, .{ 7, 4 }, .{ 0, 4 }, .{ 1, 5 }, .{ 2, 6 }, .{ 3, 7 } };
            for (edges) |e| {
                const a = e[0];
                const b2 = e[1];
                if (visible[a] and visible[b2]) {
                    if (do_raster) {
                        const rs = &ctx.raster_shared[raster_buf_idx];
                        draw.drawLitShadowedLineDepth(pixels, pitch, depth_view, sx[a], sy[a], sz[a], eye_corners[a], invw[a], sx[b2], sy[b2], sz[b2], eye_corners[b2], invw[b2], ctx.screen_width, ctx.screen_height, fb.format.?, rs.shadow_depth, rs.shadow_size, rs.light_pos, rs.spot_dir, rs.use_spotlight, rs.spot_inner_cos, rs.spot_outer_cos, &ctx.shadow_matrix_buffers[raster_buf_idx]);
                    } else {
                        const wire_color = pixel.packRgbFast(fb.format.?, 255, 255, 0);
                        draw.drawLineDepth(pixels, pitch, depth_view, sx[a], sy[a], sz[a], sx[b2], sy[b2], sz[b2], wire_color, ctx.screen_width, ctx.screen_height);
                    }
                }
            }
        }

        ctx.fps_counter.draw(pixels, pitch, fb_w, fb.format.?);
        {
            var label_buf: [32]u8 = undefined;
            const label = std.fmt.bufPrint(&label_buf, "ZIG {d}/{d} {s}", .{ pool_active, k_eff, if (fixed_point) "i16" else "f32" }) catch "";
            pixel.drawText(pixels, pitch, 20, 20, label, 255, 255, 255, fb.format.?);
        }

        const draw_end_ts = platform.perfCounter();

        if (trace_mode and !paused and ctx.profiler.enabled.load(.monotonic)) {
            const prev_blit_start = ctx.profiler.present_history[0].start_ts;
            if (trace_skip_next) {
                trace_skip_next = false;
            } else if (prev_blit_start != 0) {
                const delta_ms = threading.perfMs(prev_blit_start, draw_end_ts);
                if (trace_ring_count >= trace_window_size) {
                    const avg_ms = trace_ring_sum * (1.0 / @as(f64, @floatFromInt(trace_window_size)));
                    if (delta_ms > 1.3 * avg_ms) {
                        paused = true;
                        profiler_unfreeze = false;
                    }
                }
                if (!paused) {
                    if (trace_ring_count >= trace_window_size) trace_ring_sum -= trace_ring[trace_ring_head];
                    trace_ring[trace_ring_head] = delta_ms;
                    trace_ring_sum += delta_ms;
                    trace_ring_head = (trace_ring_head + 1) % trace_window_size;
                    if (trace_ring_count < trace_window_size) trace_ring_count += 1;
                }
            }
        }

        profiler_mod.threadProfilerDraw(ctx.profiler, pixels, pitch, ctx.screen_width, ctx.screen_height, fb.format, draw_end_ts);

        const present_start_ts = platform.perfCounter();
        platform.present();
        const present_end_ts = platform.perfCounter();
        {
            const prof = ctx.profiler;
            if (!prof.frozen.load(.monotonic)) {
                prof.present_history[1] = prof.present_history[0];
                prof.present_history[0].start_ts = present_start_ts;
                prof.present_history[0].end_ts = present_end_ts;
            }
        }

        {
            const expected_workers = pool_active;
            const tl_wait_start = platform.perfCounter();
            const PoolDonePred = struct {
                fn pred(exp: i32) bool {
                    return threading.pool_workers_done.load(.acquire) >= exp;
                }
            };
            threading.waitForMainThreadPredicate(expected_workers, PoolDonePred.pred);
            const tl_wait_end = platform.perfCounter();
            if (tp.enabled) tp.tl_tail_wait_ms_this_variant += threading.perfMs(tl_wait_start, tl_wait_end);
        }
        if (tp.enabled and do_raster) tp.raster_ms_this_variant += threading.perfMs(raster_phase_start, raster_phase_end);

        mergeTlGlobals(ctx, tl_buf_idx);

        if ((frame_num & 0xff) == 0) periodicCapacityShrink(ctx);

        frame_num += 1;
        frame_sequence += 1;

        const current_time = platform.ticksMs();
        _ = ctx.fps_counter.tick(current_time);

        if (tp.enabled) {
            tp.frames_this_variant += 1;
            if (tp.frames_this_variant >= tp.frames_per_variant) {
                threadperfAdvanceVariant(ctx, &sim_time, &frame_num, &last_physics_time, &running);
            }
        }
    }

    threadperfWritePartialAtExit(ctx);
}

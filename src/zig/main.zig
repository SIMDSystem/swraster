// main — software rasterizer entry point: brings up platform, scene, physics,
// and IPC buffers, spawns the worker pool + physics thread, runs the render loop.

const std = @import("std");
const builtin = @import("builtin");
const la = @import("linalg.zig");
const config = @import("render_config.zig");
const platform = @import("platform.zig");
const pixel = @import("pixel.zig");
const tex = @import("texture.zig");
const geom = @import("geometry.zig");
const threading = @import("threading.zig");
const raster_fixed = @import("raster_fixed.zig");
const buffers = @import("render_buffers.zig");
const physics_setup = @import("physics_setup.zig");
const physics_pipeline = @import("physics_pipeline.zig");
const renderer_context = @import("renderer_context.zig");
const scene = @import("scene.zig");
const fps = @import("fps.zig");
const profiler_mod = @import("thread_profiler.zig");
const pool_worker = @import("pool_worker.zig");
const render_loop = @import("render_loop.zig");
const cull = @import("cull.zig");
const jolt = @import("jolt.zig");
const thread = @import("thread.zig");
const dbg = @import("dbg.zig");

const Surface = platform.Surface;
const PackedTexture = tex.PackedTexture;
const RenderVertexList = geom.RenderVertexList;
const FaceList = geom.FaceList;
const ShadowDepth = config.ShadowDepth;

const is_mac = builtin.target.os.tag == .macos;
const is_win = builtin.target.os.tag == .windows;
const is_linux = builtin.target.os.tag == .linux;
const is_web = builtin.target.os.tag == .emscripten;

// Default panic/log pull in std.Io.Threaded + WasmAllocator, which don't
// compile for multithreaded wasm32-emscripten; route to the console instead.
extern fn emscripten_console_error(str: [*:0]const u8) void;

fn webPanic(msg: []const u8, _: ?usize) noreturn {
    var buf: [1024]u8 = undefined;
    const s = std.fmt.bufPrintZ(&buf, "PANIC: {s}", .{msg}) catch "PANIC";
    emscripten_console_error(s.ptr);
    @trap();
}

fn webLogFn(
    comptime level: std.log.Level,
    comptime scope: @TypeOf(.enum_literal),
    comptime fmt: []const u8,
    args: anytype,
) void {
    _ = scope;
    dbg.print("[" ++ comptime level.asText() ++ "] " ++ fmt ++ "\n", args);
}

pub const panic = if (is_web)
    std.debug.FullPanic(webPanic)
else
    std.debug.FullPanic(std.debug.defaultPanic);

pub const std_options: std.Options = .{
    .logFn = if (is_web) webLogFn else std.log.defaultLog,
};

// The running executable's path, to find the .app bundle Resources / assets/.
extern fn _NSGetExecutablePath(buf: [*]u8, bufsize: *u32) c_int;
// Windows: ANSI, matching the libc fopen the loader opens paths with.
extern "kernel32" fn GetModuleFileNameA(?*anyopaque, [*]u8, u32) callconv(.c) u32;
// Linux: /proc/self/exe.
extern fn readlink([*:0]const u8, [*]u8, usize) isize;

fn tryLoad(alloc: std.mem.Allocator, comptime fmt: []const u8, args: anytype) ?*Surface {
    const path = std.fmt.allocPrintSentinel(alloc, fmt, args, 0) catch return null;
    defer alloc.free(path);
    return platform.loadBmp(path.ptr);
}

/// Path of the running executable (CWD-independent asset lookup); null on web.
fn executablePath(buf: []u8) ?[]const u8 {
    if (is_mac) {
        var size: u32 = @intCast(buf.len);
        if (_NSGetExecutablePath(buf.ptr, &size) != 0) return null;
        return std.mem.sliceTo(buf, 0);
    } else if (is_win) {
        const n = GetModuleFileNameA(null, buf.ptr, @intCast(buf.len));
        if (n == 0 or n >= buf.len) return null;
        return buf[0..n];
    } else if (is_linux) {
        const n = readlink("/proc/self/exe", buf.ptr, buf.len - 1);
        if (n <= 0) return null;
        return buf[0..@intCast(n)];
    } else {
        return null;
    }
}

fn loadTexture(basename: [:0]const u8) ?*Surface {
    const alloc = std.heap.c_allocator;
    var buf: [4096]u8 = undefined;
    if (executablePath(&buf)) |exe| {
        // Inside a .app bundle: Contents/Resources.
        if (std.mem.indexOf(u8, exe, ".app/Contents/MacOS/")) |pos| {
            if (tryLoad(alloc, "{s}.app/Contents/Resources/{s}", .{ exe[0..pos], basename })) |s| return s;
        }
        // Else walk up from the exe dir looking for assets/ (CWD-independent).
        if (std.fs.path.dirname(exe)) |exe_dir| {
            if (tryLoad(alloc, "{s}/assets/{s}", .{ exe_dir, basename })) |s| return s;
            if (tryLoad(alloc, "{s}/../assets/{s}", .{ exe_dir, basename })) |s| return s;
            if (tryLoad(alloc, "{s}/../../assets/{s}", .{ exe_dir, basename })) |s| return s;
            if (tryLoad(alloc, "{s}/../../../assets/{s}", .{ exe_dir, basename })) |s| return s;
            if (tryLoad(alloc, "{s}/../../../../assets/{s}", .{ exe_dir, basename })) |s| return s;
            if (tryLoad(alloc, "{s}/../../../../../assets/{s}", .{ exe_dir, basename })) |s| return s;
            if (tryLoad(alloc, "{s}/../Resources/{s}", .{ exe_dir, basename })) |s| return s;
        }
    }
    {
        const path = std.fmt.allocPrintSentinel(alloc, "../Resources/{s}", .{basename}, 0) catch return null;
        defer alloc.free(path);
        if (platform.loadBmp(path.ptr)) |s| return s;
    }
    {
        const path = std.fmt.allocPrintSentinel(alloc, "assets/{s}", .{basename}, 0) catch return null;
        defer alloc.free(path);
        if (platform.loadBmp(path.ptr)) |s| return s;
    }
    return platform.loadBmp(basename.ptr);
}

pub fn main(init: std.process.Init.Minimal) !void {
    const alloc = std.heap.c_allocator;

    // ----- 1. Threadperf config / log -----
    threading.initThreadCounts();
    const args = try init.args.toSlice(alloc);
    defer alloc.free(args);
    for (args) |arg| {
        if (std.mem.eql(u8, arg, "--float32")) threading.raster_fixed_point.store(false, .monotonic);
    }
    var thread_perf = threading.makeThreadPerfSearch(args);
    threading.active_tl_job_thread_count = config.NUM_TL_THREADS;
    threading.active_raster_job_thread_count = config.NUM_RASTER_THREADS;
    if (thread_perf.enabled and thread_perf.variants.items.len > 0) {
        config.NUM_TL_THREADS = thread_perf.variants.items[0].tl_threads;
        config.NUM_RASTER_THREADS = thread_perf.variants.items[0].raster_threads;
        threading.active_tl_job_thread_count = config.NUM_TL_THREADS;
        threading.active_raster_job_thread_count = config.NUM_RASTER_THREADS;
        thread_perf.log = std.c.fopen("threaadperf.log", "wb") orelse {
            dbg.print("Failed to open threaadperf.log for writing\n", .{});
            return error.ThreadPerfLogOpenFailed;
        };
        const log = thread_perf.log.?;
        if (std.fmt.allocPrint(alloc, "threadperf frames_per_variant={d} variants={d} launched_tl={d} launched_raster={d} tl_range={d}-{d} raster_range={d}-{d}\n", .{ thread_perf.frames_per_variant, thread_perf.variants.items.len, thread_perf.launched_tl_threads, thread_perf.launched_raster_threads, thread_perf.min_tl_threads, thread_perf.max_tl_threads, thread_perf.min_raster_threads, thread_perf.max_raster_threads })) |hdr1| {
            defer alloc.free(hdr1);
            _ = std.c.fwrite(hdr1.ptr, 1, hdr1.len, log);
        } else |_| {}
        const hdr2 = "variant tl_threads raster_threads frames elapsed_ms avg_ms fps avg_physics_wall_ms avg_physics_cpu_ms avg_physics_update_wall_ms avg_physics_sync_wall_ms avg_raster_ms avg_tl_tail_wait_ms total_frames total_elapsed_ms total_avg_ms\n";
        _ = std.c.fwrite(hdr2, 1, hdr2.len, log);
    }

    // ----- 2. Platform / window -----
    if (!platform.init(1280, 1024, "swraster")) {
        dbg.print("Platform::Init failed\n", .{});
        return error.PlatformInitFailed;
    }
    const fb = platform.getFramebuffer().?;

    // ----- 3. Textures -----
    const surface_baboon = loadTexture("baboon.bmp");
    const surface_lenna = loadTexture("lenna.bmp");
    const surface_tiles = loadTexture("tiles.bmp");
    const texture_baboon = tex.makePackedTexture(alloc, surface_baboon);
    const texture_lenna = tex.makePackedTexture(alloc, surface_lenna);
    const texture_tiles = tex.makePackedTexture(alloc, surface_tiles);
    if (surface_baboon) |s| platform.freeSurface(s);
    if (surface_lenna) |s| platform.freeSurface(s);
    if (surface_tiles) |s| platform.freeSurface(s);

    // ----- 4. Geometry -----
    var cube_vertices: RenderVertexList = .empty;
    var sphere_vertices: RenderVertexList = .empty;
    var torus_vertices: RenderVertexList = .empty;
    var teapot_vertices: RenderVertexList = .empty;
    var smallball_vertices: RenderVertexList = .empty;
    var ground_vertices: RenderVertexList = .empty;
    var lamp_vertices: RenderVertexList = .empty;
    var cube_faces: FaceList = .empty;
    var sphere_faces: FaceList = .empty;
    var torus_faces: FaceList = .empty;
    var teapot_faces: FaceList = .empty;
    var smallball_faces: FaceList = .empty;
    var ground_faces: FaceList = .empty;
    var lamp_faces: FaceList = .empty;
    geom.generateCube(&cube_vertices, &cube_faces);
    geom.generateSphere(1.3, 16, 16, &sphere_vertices, &sphere_faces);
    geom.generateTorus(1.0, 0.4, 32, 10, &torus_vertices, &torus_faces);
    geom.generateTeapot(&teapot_vertices, &teapot_faces);
    geom.generateSphere(0.3, 8, 6, &smallball_vertices, &smallball_faces);
    geom.generateSpotlightHousing(0.5, 20, 12, 35.0, &lamp_vertices, &lamp_faces);

    const box_half: f32 = 6.0;
    const wall_thick: f32 = 1.0;
    const ground_y: f32 = -(@sqrt(3.0) * box_half + wall_thick + 0.5);
    const ground_half: f32 = 48.0;
    scene.buildGroundGeometry(ground_half, &ground_vertices, &ground_faces);

    // Indexed by @intFromEnum(scene.InstanceType): cube=0 .. lamp=6.
    const meshes = [7]renderer_context.MeshRef{
        .{ .vertices = &cube_vertices, .faces = &cube_faces, .bound_radius = scene.computeBoundRadius(&cube_vertices) },
        .{ .vertices = &sphere_vertices, .faces = &sphere_faces, .bound_radius = scene.computeBoundRadius(&sphere_vertices) },
        .{ .vertices = &torus_vertices, .faces = &torus_faces, .bound_radius = scene.computeBoundRadius(&torus_vertices) },
        .{ .vertices = &teapot_vertices, .faces = &teapot_faces, .bound_radius = scene.computeBoundRadius(&teapot_vertices) },
        .{ .vertices = &smallball_vertices, .faces = &smallball_faces, .bound_radius = scene.computeBoundRadius(&smallball_vertices) },
        .{ .vertices = &ground_vertices, .faces = &ground_faces, .bound_radius = scene.computeBoundRadius(&ground_vertices) },
        .{ .vertices = &lamp_vertices, .faces = &lamp_faces, .bound_radius = scene.computeBoundRadius(&lamp_vertices) },
    };

    // ----- 5. Jolt physics + scene -----
    physics_setup.registerJoltCallbacks();
    var jolt_scope = physics_setup.JoltScope.init();
    defer jolt_scope.deinit();

    const temp_allocator = jolt.jph_temp_allocator_create(64 * 1024 * 1024).?;
    defer jolt.jph_temp_allocator_destroy(temp_allocator);
    const job_system = jolt.jph_job_system_create(physics_setup.JOLT_MAX_PHYSICS_JOBS, physics_setup.JOLT_MAX_PHYSICS_BARRIERS, threading.JOLT_WORKER_THREADS).?;
    defer jolt.jph_job_system_destroy(job_system);
    const physics_system = jolt.jph_physics_system_create(2048, 0, 65536, 16384).?;
    defer jolt.jph_physics_system_destroy(physics_system);
    const body_interface = jolt.jph_physics_system_get_body_interface(physics_system).?;
    dbg.print("Jolt: Physics Initialized\n", .{});

    var walls: std.ArrayList(scene.WallData) = .empty;
    scene.buildTumblingWalls(body_interface, box_half, wall_thick, 0.9, &walls);
    dbg.print("Jolt: Tumbling container box created\n", .{});

    const torus_shape = scene.buildTorusCompoundShape(1.0, 0.36, 12, 0.2).?;
    const teapot_shape = scene.buildTeapotCompoundShape(0.5, 8).?;

    var instances: std.ArrayList(scene.CubeInstance) = .empty;
    scene.populateSceneInstances(body_interface, texture_baboon, texture_lenna, texture_baboon, texture_lenna, texture_tiles, torus_shape, teapot_shape, ground_y, &instances);
    dbg.print("Jolt: Created {d} physics bodies\n", .{instances.items.len});
    jolt.jph_physics_system_optimize_broadphase(physics_system);

    var lamp_instance_index: i32 = -1;
    if (config.USE_SPOTLIGHT) {
        var lamp = scene.CubeInstance{};
        lamp.qw = 1.0;
        lamp.texture = null;
        lamp.type = .lamp;
        lamp.color_r = 0.85;
        lamp.color_g = 0.85;
        lamp.color_b = 0.90;
        lamp.shadow_screendoor_mask = -1;
        lamp.body_id = .{};
        lamp_instance_index = @intCast(instances.items.len);
        try instances.append(alloc, lamp);
    }

    var initial_instance_states = scene.captureInitialInstanceStates(&instances, body_interface);

    // ----- 6. Physics pipeline + initial pose snapshot -----
    var physics = physics_pipeline.PhysicsPipeline{};
    physics.system = physics_system;
    physics.body_interface = body_interface;
    physics.temp_allocator = temp_allocator;
    physics.job_system = job_system;
    physics.instances = &instances;
    physics.walls = &walls;
    physics.pose_snapshots[0].poses = .empty;
    physics.pose_snapshots[1].poses = .empty;
    for (&physics.pose_snapshots) |*snapshot| {
        scene.writeInstancePoseSnapshot(snapshot, &instances, 0.0, 0);
    }

    var profiler = profiler_mod.ThreadProfiler{};
    physics.profiler = &profiler;

    // ----- 7. IPC double-buffers and per-frame staging ring -----
    const nb: usize = @intCast(config.NUM_TILE_BINS);
    var opaque_buffers: [2]buffers.TriangleBuffer = undefined;
    var trans_buffers: [2]buffers.TriangleBuffer = undefined;
    var shadow_buffers: [2]buffers.TriangleBuffer = undefined;
    var opaque_strip_buffers: [2]buffers.StripTriangleBuffer = undefined;
    var trans_strip_buffers: [2]buffers.StripTriangleBuffer = undefined;
    var shadow_strip_buffers: [2]buffers.StripTriangleBuffer = undefined;
    for (0..2) |b| {
        opaque_buffers[b] = .{ .triangles = .empty, .count = 0 };
        trans_buffers[b] = .{ .triangles = .empty, .count = 0 };
        shadow_buffers[b] = .{ .triangles = .empty, .count = 0 };
        try opaque_buffers[b].triangles.appendNTimes(alloc, .{}, 100000);
        try trans_buffers[b].triangles.appendNTimes(alloc, .{}, 100000);
        try shadow_buffers[b].triangles.appendNTimes(alloc, .{}, 200000);

        opaque_strip_buffers[b] = .{ .bins = try alloc.alloc(buffers.TriRefList, nb) };
        trans_strip_buffers[b] = .{ .bins = try alloc.alloc(buffers.TriRefList, nb) };
        shadow_strip_buffers[b] = .{ .bins = try alloc.alloc(buffers.TriRefList, nb) };
        for (0..nb) |s| {
            opaque_strip_buffers[b].bins[s] = .empty;
            trans_strip_buffers[b].bins[s] = .empty;
            shadow_strip_buffers[b].bins[s] = .empty;
            try opaque_strip_buffers[b].bins[s].ensureTotalCapacity(alloc, 512);
            try trans_strip_buffers[b].bins[s].ensureTotalCapacity(alloc, 128);
            try shadow_strip_buffers[b].bins[s].ensureTotalCapacity(alloc, 512);
        }
    }

    var shadow_box_buffers: [2]buffers.ShadowBoxBuffer = .{ .{}, .{} };
    var cone_buffers: [2]buffers.LuminaireConeBuffer = undefined;
    for (0..2) |b| {
        cone_buffers[b] = .{ .tris = .empty, .valid = false };
        try cone_buffers[b].tris.ensureTotalCapacity(alloc, @intCast(config.LUMINAIRE_CONE_SEGMENTS));
    }
    var light_dir_buffers: [2]la.Vec3 = .{ .{}, .{} };
    var light_pos_buffers: [2]la.Vec3 = .{ .{}, .{} };
    var spot_dir_buffers: [2]la.Vec3 = .{ .{}, .{} };
    var view_matrix_buffers: [2]la.Mat4 = .{ .{}, .{} };
    var projection_buffers: [2]la.Mat4 = .{ .{}, .{} };
    var shadow_matrix_buffers: [2]la.Mat4 = .{ .{}, .{} };
    var time_buffers: [2]f32 = .{ 0.0, 0.0 };

    const launched_tl_threads: i32 = if (thread_perf.enabled) thread_perf.launched_tl_threads else config.NUM_TL_THREADS;
    const launched_raster_threads: i32 = if (thread_perf.enabled) thread_perf.launched_raster_threads else config.NUM_RASTER_THREADS;

    var tl_shared = buffers.TLSharedData{};
    var triangle_pools: [2][]buffers.TrianglePool = undefined;
    for (&triangle_pools) |*pools| {
        pools.* = try alloc.alloc(buffers.TrianglePool, @intCast(launched_tl_threads));
        for (pools.*) |*pool| {
            pool.* = .{};
            try pool.rgb.ensureTotalCapacity(alloc, 4096);
            try pool.shadow.ensureTotalCapacity(alloc, 4096);
        }
    }
    var tl_thread_outputs: std.ArrayList(buffers.TLThreadOutput) = .empty;
    for (0..@intCast(launched_tl_threads)) |_| {
        var out = buffers.TLThreadOutput{
            .opaque_list = .empty,
            .trans = .empty,
            .shadow = .empty,
            .opaque_bins = try alloc.alloc(buffers.TriRefList, nb),
            .trans_bins = try alloc.alloc(buffers.TriRefList, nb),
            .shadow_bins = try alloc.alloc(buffers.TriRefList, nb),
            .merge_scratch = .empty,
            .eye_scratch = .empty,
            .clip_scratch = .empty,
        };
        try out.opaque_list.ensureTotalCapacity(alloc, 1000);
        try out.trans.ensureTotalCapacity(alloc, 1000);
        try out.shadow.ensureTotalCapacity(alloc, 1000);
        try out.merge_scratch.ensureTotalCapacity(alloc, 2000);
        for (0..nb) |s| {
            out.opaque_bins[s] = .empty;
            out.trans_bins[s] = .empty;
            out.shadow_bins[s] = .empty;
            try out.opaque_bins[s].ensureTotalCapacity(alloc, 256);
            try out.trans_bins[s].ensureTotalCapacity(alloc, 96);
            try out.shadow_bins[s].ensureTotalCapacity(alloc, 256);
        }
        try tl_thread_outputs.append(alloc, out);
    }
    var raster_shared: [2]buffers.RasterSharedData = .{ .{}, .{} };

    const screen_width: i32 = @intCast(fb.w);
    const screen_height: i32 = @intCast(fb.h);
    var depth_buffer: std.ArrayList(f32) = .empty;
    var normal_buffer: std.ArrayList(f32) = .empty;
    var linear_z_buffer: std.ArrayList(f32) = .empty;
    var fixed_depth_buffer: std.ArrayList(u16) = .empty;
    var fixed_normal_buffer: std.ArrayList(i16) = .empty;
    try depth_buffer.appendNTimes(alloc, 0.0, @intCast(screen_width * screen_height));
    try normal_buffer.appendNTimes(alloc, 0.0, @intCast(screen_width * screen_height * 3));
    try linear_z_buffer.appendNTimes(alloc, 0.0, @intCast(screen_width * screen_height));
    try fixed_depth_buffer.appendNTimes(alloc, raster_fixed.FIXED_DEPTH_SKY, @intCast(screen_width * screen_height));
    try fixed_normal_buffer.appendNTimes(alloc, 0, @intCast(screen_width * screen_height * 3));
    var shadow_depth_buffers: [2]std.ArrayList(ShadowDepth) = .{ .empty, .empty };
    for (&shadow_depth_buffers) |*buf| {
        try buf.appendNTimes(alloc, 0, @intCast(config.SHADOW_MAP_SIZE * config.SHADOW_MAP_SIZE));
    }

    var instance_depths: std.ArrayList(buffers.InstanceDepth) = .empty;
    try instance_depths.ensureTotalCapacity(alloc, instances.items.len);
    var occluders_eye: std.ArrayList(cull.OccluderEye) = .empty;
    try occluders_eye.ensureTotalCapacity(alloc, instances.items.len);

    var fps_counter = fps.FpsCounter{};

    // ----- 8. RendererContext -----
    var ctx = renderer_context.RendererContext{
        .fb = fb,
        .screen_width = screen_width,
        .screen_height = screen_height,

        .meshes = meshes,
        .lamp_instance_index = lamp_instance_index,

        .instances = &instances,
        .initial_instance_states = &initial_instance_states,
        .walls = &walls,
        .box_half = box_half,
        .wall_thick = wall_thick,
        .ground_y = ground_y,
        .ground_half = ground_half,

        .opaque_buffers = &opaque_buffers,
        .trans_buffers = &trans_buffers,
        .shadow_buffers = &shadow_buffers,
        .opaque_strip_buffers = &opaque_strip_buffers,
        .trans_strip_buffers = &trans_strip_buffers,
        .shadow_strip_buffers = &shadow_strip_buffers,
        .triangle_pools = &triangle_pools,
        .cone_buffers = &cone_buffers,

        .shadow_box_buffers = &shadow_box_buffers,
        .light_dir_buffers = &light_dir_buffers,
        .light_pos_buffers = &light_pos_buffers,
        .spot_dir_buffers = &spot_dir_buffers,
        .view_matrix_buffers = &view_matrix_buffers,
        .projection_buffers = &projection_buffers,
        .shadow_matrix_buffers = &shadow_matrix_buffers,
        .time_buffers = &time_buffers,
        .shadow_depth_buffers = &shadow_depth_buffers,
        .depth_buffer = &depth_buffer,
        .normal_buffer = &normal_buffer,
        .linear_z_buffer = &linear_z_buffer,
        .fixed_depth_buffer = &fixed_depth_buffer,
        .fixed_normal_buffer = &fixed_normal_buffer,

        .tl_shared = &tl_shared,
        .tl_thread_outputs = &tl_thread_outputs,
        .launched_tl_threads = launched_tl_threads,
        .raster_shared = &raster_shared,
        .launched_raster_threads = launched_raster_threads,

        .instance_depths = &instance_depths,
        .occluders_eye = &occluders_eye,

        .physics = &physics,
        .thread_perf = &thread_perf,
        .fps_counter = &fps_counter,
        .profiler = &profiler,
    };

    profiler_mod.threadProfilerInit(&profiler, launched_tl_threads, launched_raster_threads);

    // ----- 9. Spawn workers -----
    var pool_workers: std.ArrayList(thread.Handle) = .empty;
    defer pool_workers.deinit(alloc);
    {
        var i: i32 = 0;
        while (i < launched_raster_threads) : (i += 1) {
            const t = try thread.spawn(pool_worker.poolWorkerMain, .{ i, &ctx });
            try pool_workers.append(alloc, t);
        }
    }
    const physics_worker = try thread.spawn(physics_pipeline.physicsWorkerThread, .{&physics});

    // ----- 10. Run -----
    render_loop.runRenderLoop(&ctx);

    // ----- 11. Shutdown -----
    threading.pool_threads_running.store(false, .monotonic);
    {
        threading.mtx_pool.lock();
        threading.cv_pool.broadcast();
        threading.mtx_pool.unlock();
    }
    for (pool_workers.items) |t| t.join();

    physics_pipeline.physicsRequestShutdown(&physics);
    physics_worker.join();

    platform.shutdown();
}

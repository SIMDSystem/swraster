// swraster entry point: bring up the platform, build the scene, spawn the
// worker pool + physics thread, then run the render loop and tear down.

#include <cstring>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cmath>
#include <memory>
#include <thread>
#include <vector>

#include <Eigen/Dense>

#include <Jolt/Jolt.h>
#include <Jolt/Core/TempAllocator.h>
#include <Jolt/Core/JobSystemThreadPool.h>
#include <Jolt/Physics/PhysicsSettings.h>
#include <Jolt/Physics/PhysicsSystem.h>

#include "platform.h"
#include "render_config.h"
#include "pixel.h"
#include "texture.h"
#include "geometry.h"
#include "threading.h"
#include "render_buffers.h"
#include "physics_setup.h"
#include "physics_pipeline.h"
#include "renderer_context.h"
#include "scene.h"
#include "fps.h"
#include "thread_profiler.h"
#include "pool_worker.h"
#include "render_loop.h"

#if defined(__APPLE__) && !defined(__EMSCRIPTEN__)
#include <mach-o/dyld.h>
#include <limits.h>
#include <pthread.h>
#endif
#if defined(_WIN32) && !defined(__EMSCRIPTEN__)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>   // GetModuleFileNameA
#endif
#if defined(__linux__) && !defined(__EMSCRIPTEN__)
#include <unistd.h>    // readlink
#endif

using namespace JPH;
using namespace Eigen;

#if defined(__APPLE__) && !defined(__EMSCRIPTEN__)
static inline void set_physics_qos() {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
}
#else
static inline void set_physics_qos() {}
#endif

// Absolute, '/'-separated path of the running executable, so asset lookup is
// CWD-independent (a double-clicked exe starts in its own bin/). False on web.
static bool executable_path(char* out, size_t cap) {
#if defined(__APPLE__) && !defined(__EMSCRIPTEN__)
    char raw[PATH_MAX];
    uint32_t size = sizeof(raw);
    if (cap < PATH_MAX || _NSGetExecutablePath(raw, &size) != 0) return false;
    return realpath(raw, out) != nullptr;
#elif defined(_WIN32) && !defined(__EMSCRIPTEN__)
    DWORD n = GetModuleFileNameA(nullptr, out, (DWORD)cap);
    if (n == 0 || n >= cap) return false;
    for (char* p = out; *p; ++p) if (*p == '\\') *p = '/';
    return true;
#elif defined(__linux__) && !defined(__EMSCRIPTEN__)
    ssize_t n = readlink("/proc/self/exe", out, cap - 1);
    if (n <= 0) return false;
    out[n] = '\0';
    return true;
#else
    (void)out; (void)cap;
    return false;
#endif
}

// Texture loader: bundled .app Resources first, then assets/ near the binary or CWD.
static Surface* load_texture(const char* basename) {
    char exe[4096];
    if (executable_path(exe, sizeof(exe))) {
        char* macos_pos = strstr(exe, ".app/Contents/MacOS/");
        if (macos_pos) {
            *macos_pos = '\0';
            char texture_path[4096];
            snprintf(texture_path, sizeof(texture_path), "%s.app/Contents/Resources/%s", exe, basename);
            Surface* s = Platform::LoadBMP(texture_path);
            if (s) return s;
        }
        // Walk up from the binary (<repo>/build/<platform>/<lang>/bin/raster) for assets/.
        if (char* slash = strrchr(exe, '/')) {
            *slash = '\0';
            static const char* rels[] = {
                "/assets/", "/../assets/", "/../../assets/",
                "/../../../assets/", "/../../../../assets/",
                "/../../../../../assets/", "/../Resources/",
            };
            for (const char* rel : rels) {
                char texture_path[4096];
                snprintf(texture_path, sizeof(texture_path), "%s%s%s", exe, rel, basename);
                if (Surface* s = Platform::LoadBMP(texture_path)) return s;
            }
        }
    }
    char path[256];
    snprintf(path, sizeof(path), "../Resources/%s", basename);
    if (Surface* s = Platform::LoadBMP(path)) return s;
    // Command-line runs from the repo root: assets live in assets/.
    snprintf(path, sizeof(path), "assets/%s", basename);
    if (Surface* s = Platform::LoadBMP(path)) return s;
    return Platform::LoadBMP(basename);
}

int main(int argc, char** argv) {
    // ----- 1. Threadperf config / log -----
    init_thread_counts();
    ThreadPerfSearch thread_perf = make_thread_perf_search(argc, argv);
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--float32") == 0) raster_fixed_point.store(false);
    }
    active_tl_job_thread_count     = NUM_TL_THREADS;
    active_raster_job_thread_count = NUM_RASTER_THREADS;
    if (thread_perf.enabled && !thread_perf.variants.empty()) {
        NUM_TL_THREADS     = thread_perf.variants[0].tl_threads;
        NUM_RASTER_THREADS = thread_perf.variants[0].raster_threads;
        active_tl_job_thread_count     = NUM_TL_THREADS;
        active_raster_job_thread_count = NUM_RASTER_THREADS;
        thread_perf.log = fopen("threaadperf.log", "w");
        if (!thread_perf.log) {
            fprintf(stderr, "Failed to open threaadperf.log for writing\n");
            return 1;
        }
        fprintf(thread_perf.log,
                "threadperf frames_per_variant=%d variants=%zu launched_tl=%d launched_raster=%d tl_range=%d-%d raster_range=%d-%d\n",
                thread_perf.frames_per_variant, thread_perf.variants.size(),
                thread_perf.launched_tl_threads, thread_perf.launched_raster_threads,
                thread_perf.min_tl_threads, thread_perf.max_tl_threads,
                thread_perf.min_raster_threads, thread_perf.max_raster_threads);
        fprintf(thread_perf.log, "variant tl_threads raster_threads frames elapsed_ms avg_ms fps avg_physics_wall_ms avg_physics_cpu_ms avg_physics_update_wall_ms avg_physics_sync_wall_ms avg_raster_ms avg_tl_tail_wait_ms total_frames total_elapsed_ms total_avg_ms\n");
        fflush(thread_perf.log);
    }

    // ----- 2. Platform / window -----
    if (!Platform::Init(1280, 1024, "swraster")) {
        fprintf(stderr, "Platform::Init failed\n");
        return 1;
    }
    Surface* fb = Platform::GetFramebuffer();

    // ----- 3. Textures -----
    Surface* surface_baboon = load_texture("baboon.bmp");
    Surface* surface_lenna  = load_texture("lenna.bmp");
    Surface* surface_tiles  = load_texture("tiles.bmp");
    std::unique_ptr<PackedTexture> texture_baboon = make_packed_texture(surface_baboon);
    std::unique_ptr<PackedTexture> texture_lenna  = make_packed_texture(surface_lenna);
    std::unique_ptr<PackedTexture> texture_tiles  = make_packed_texture(surface_tiles);
    if (surface_baboon) Platform::FreeSurface(surface_baboon);
    if (surface_lenna)  Platform::FreeSurface(surface_lenna);
    if (surface_tiles)  Platform::FreeSurface(surface_tiles);

    // ----- 4. Geometry -----
    RenderVertexList cube_vertices, sphere_vertices, torus_vertices, teapot_vertices, smallball_vertices, ground_vertices, lamp_vertices;
    std::vector<Face>  cube_faces,    sphere_faces,    torus_faces,    teapot_faces,    smallball_faces,    ground_faces,    lamp_faces;
    generate_cube  (cube_vertices,   cube_faces);
    generate_sphere(1.3f, 16, 16,    sphere_vertices, sphere_faces);
    generate_torus (1.0f, 0.4f, 32, 10, torus_vertices, torus_faces);
    generate_teapot(teapot_vertices, teapot_faces);
    generate_sphere(0.3f, 8, 6,      smallball_vertices, smallball_faces);
    generate_spotlight_housing(0.5f, 20, 12, 35.0f, lamp_vertices, lamp_faces);

    const float box_half   = 6.0f;
    const float wall_thick = 1.0f;
    const float ground_y   = -(sqrtf(3.0f) * box_half + wall_thick + 0.5f);
    const float ground_half = 48.0f;
    build_ground_geometry(ground_half, ground_vertices, ground_faces);

    const float cube_bound_radius      = compute_bound_radius(cube_vertices);
    const float sphere_bound_radius    = compute_bound_radius(sphere_vertices);
    const float torus_bound_radius     = compute_bound_radius(torus_vertices);
    const float teapot_bound_radius    = compute_bound_radius(teapot_vertices);
    const float smallball_bound_radius = compute_bound_radius(smallball_vertices);
    const float ground_bound_radius    = compute_bound_radius(ground_vertices);
    const float lamp_bound_radius      = compute_bound_radius(lamp_vertices);

    // ----- 5. Jolt physics + scene -----
    register_jolt_callbacks();
    JoltScope jolt_scope;
    
    constexpr JPH::uint cMaxBodies             = 2048;
    constexpr JPH::uint cNumBodyMutexes        = 0;
    constexpr JPH::uint cMaxBodyPairs          = 65536;
    constexpr JPH::uint cMaxContactConstraints = 16384;

    BPLayerInterfaceImpl              broad_phase_layer_interface;
    ObjectVsBroadPhaseLayerFilterImpl object_vs_broadphase_layer_filter;
    ObjectLayerPairFilterImpl         object_vs_object_layer_filter;

    // Declared before JobSystem so scope-unwind destroys PhysicsSystem after it.
    TempAllocatorImplWithMallocFallback temp_allocator(64 * 1024 * 1024);
    PhysicsSystem       physics_system;
    JobSystemThreadPool job_system;
    job_system.SetThreadInitFunction([](int) { set_physics_qos(); });
    job_system.Init(JOLT_MAX_PHYSICS_JOBS, JOLT_MAX_PHYSICS_BARRIERS, JOLT_WORKER_THREADS);
    physics_system.Init(cMaxBodies, cNumBodyMutexes, cMaxBodyPairs, cMaxContactConstraints,
                        broad_phase_layer_interface, object_vs_broadphase_layer_filter, object_vs_object_layer_filter);
    BodyInterface& body_interface = physics_system.GetBodyInterface();
    printf("Jolt: Physics Initialized\n");
    
    std::vector<WallData> walls;
    build_tumbling_walls(body_interface, box_half, wall_thick, /*bounce=*/0.9f, walls);
    printf("Jolt: Tumbling container box created\n");
    
    ShapeRefC torus_shape  = build_torus_compound_shape(1.0f, 0.36f, 12, 0.2f);
    ShapeRefC teapot_shape = build_teapot_compound_shape(0.5f, 8);

    std::vector<CubeInstance> instances;
    instances.reserve(441);
    populate_scene_instances(body_interface,
                             texture_baboon.get(), texture_lenna.get(),
                             texture_baboon.get(), texture_lenna.get(),
                             texture_tiles.get(),
                             torus_shape.GetPtr(), teapot_shape.GetPtr(),
                             ground_y, instances);
    printf("Jolt: Created %zu physics bodies\n", instances.size());
    physics_system.OptimizeBroadPhase();

    // Render-only spotlight housing (no body); pose injected each frame. Added
    // before the pose-snapshot init so the pose arrays include it.
    int lamp_instance_index = -1;
    if (USE_SPOTLIGHT) {
        CubeInstance lamp;
        lamp.tx = 0.0f; lamp.ty = 0.0f; lamp.tz = 0.0f;
        lamp.rot_speed_x = lamp.rot_speed_y = lamp.rot_speed_z = 0.0f;
        lamp.qx = lamp.qy = lamp.qz = 0.0f; lamp.qw = 1.0f;
        lamp.texture = nullptr;
        lamp.type = 6;
        lamp.color_r = 0.85f; lamp.color_g = 0.85f; lamp.color_b = 0.90f;
        lamp.shadow_screendoor_mask = -1;
        lamp.body_id = JPH::BodyID();
        lamp_instance_index = (int)instances.size();
        instances.push_back(lamp);
    }

    std::vector<InitialInstanceState> initial_instance_states =
        capture_initial_instance_states(instances, body_interface);

    // ----- 6. Physics pipeline + initial pose snapshot -----
    PhysicsPipeline physics;
    physics.system         = &physics_system;
    physics.body_interface = &body_interface;
    physics.temp_allocator = &temp_allocator;
    physics.job_system     = &job_system;
    physics.instances      = &instances;
    physics.walls          = &walls;
    for (auto& snapshot : physics.pose_snapshots) {
        write_instance_pose_snapshot(snapshot, instances, 0.0f, 0);
    }

    ThreadProfiler profiler;
    physics.profiler = &profiler;

    // ----- 7. IPC double-buffers and per-frame staging ring -----
    TriangleBuffer       opaque_buffers[2];
    TriangleBuffer       trans_buffers[2];
    TriangleBuffer       shadow_buffers[2];
    StripTriangleBuffer  opaque_strip_buffers[2];
    StripTriangleBuffer  trans_strip_buffers[2];
    StripTriangleBuffer  shadow_strip_buffers[2];
    opaque_buffers[0].triangles.resize(100000); opaque_buffers[1].triangles.resize(100000);
    trans_buffers [0].triangles.resize(100000); trans_buffers [1].triangles.resize(100000);
    shadow_buffers[0].triangles.resize(200000); shadow_buffers[1].triangles.resize(200000);
    for (int b = 0; b < 2; b++) {
        opaque_strip_buffers[b].bins.resize(NUM_TILE_BINS);
        trans_strip_buffers [b].bins.resize(NUM_TILE_BINS);
        shadow_strip_buffers[b].bins.resize(NUM_TILE_BINS);
        // Pre-reserve bins so early frames don't realloc under T&L bin merge.
        for (int s = 0; s < NUM_TILE_BINS; s++) {
            opaque_strip_buffers[b].bins[s].reserve(512);
            trans_strip_buffers [b].bins[s].reserve(128);
            shadow_strip_buffers[b].bins[s].reserve(512);
        }
    }

    ShadowBoxBuffer shadow_box_buffers[2];
    LuminaireConeBuffer cone_buffers[2];
    for (int b = 0; b < 2; b++) {
        // Pre-reserve so the first cone build doesn't allocate inside T&L timing.
        cone_buffers[b].tris.reserve(LUMINAIRE_CONE_SEGMENTS);
        cone_buffers[b].valid = false;
    }
    Vector3f light_dir_buffers[2], light_pos_buffers[2], spot_dir_buffers[2];
    Matrix4f view_matrix_buffers[2], projection_buffers[2], shadow_matrix_buffers[2];
    float    time_buffers[2] = {0.0f, 0.0f};

    int launched_tl_threads     = thread_perf.enabled ? thread_perf.launched_tl_threads     : NUM_TL_THREADS;
    int launched_raster_threads = thread_perf.enabled ? thread_perf.launched_raster_threads : NUM_RASTER_THREADS;

    TLSharedData tl_shared;
    std::vector<TLThreadOutput> tl_thread_outputs(launched_tl_threads);
    std::vector<TrianglePool> triangle_pools[2];
    for (auto& pools : triangle_pools) {
        pools.resize(launched_tl_threads);
        for (auto& pool : pools) {
            pool.rgb.reserve(4096);
            pool.shadow.reserve(4096);
        }
    }
    for (auto& out : tl_thread_outputs) {
        out.opaque.reserve(1000);
        out.trans .reserve(1000);
        out.shadow.reserve(1000);
        out.opaque_bins.resize(NUM_TILE_BINS);
        out.trans_bins .resize(NUM_TILE_BINS);
        out.shadow_bins.resize(NUM_TILE_BINS);
        // Pre-reserve per-worker bins so hot scenes don't grow-and-realloc.
        for (int s = 0; s < NUM_TILE_BINS; s++) {
            out.opaque_bins[s].reserve(256);
            out.trans_bins [s].reserve(96);
            out.shadow_bins[s].reserve(256);
        }
    }
    RasterSharedData raster_shared[2];

    int screen_width  = fb->w;
    int screen_height = fb->h;
    std::vector<float> depth_buffer((size_t)screen_width * (size_t)screen_height);
    std::vector<float> normal_buffer((size_t)screen_width * (size_t)screen_height * 3);
    std::vector<float> linear_z_buffer((size_t)screen_width * (size_t)screen_height);
    std::vector<uint16_t> fixed_depth_buffer((size_t)screen_width * (size_t)screen_height, FIXED_DEPTH_SKY);
    std::vector<int16_t> fixed_normal_buffer((size_t)screen_width * (size_t)screen_height * 3);
    std::vector<ShadowDepth> shadow_depth_buffers[2];
    shadow_depth_buffers[0].resize(SHADOW_MAP_SIZE * SHADOW_MAP_SIZE);
    shadow_depth_buffers[1].resize(SHADOW_MAP_SIZE * SHADOW_MAP_SIZE);

    std::vector<std::pair<float, size_t>> instance_depths;
    instance_depths.reserve(instances.size());
    // Per-frame eye-space occluders; reserve an upper bound so the build never reallocates.
    std::vector<OccluderEye> occluders_eye;
    occluders_eye.reserve(instances.size());

    FpsCounter fps_counter;

    // ----- 8. RendererContext: hand all of the above to workers / loop -----
    RendererContext ctx;
    ctx.fb              = fb;
    ctx.screen_width    = screen_width;
    ctx.screen_height   = screen_height;

    ctx.cube_vertices      = &cube_vertices;      ctx.cube_faces      = &cube_faces;
    ctx.sphere_vertices    = &sphere_vertices;    ctx.sphere_faces    = &sphere_faces;
    ctx.torus_vertices     = &torus_vertices;     ctx.torus_faces     = &torus_faces;
    ctx.teapot_vertices    = &teapot_vertices;    ctx.teapot_faces    = &teapot_faces;
    ctx.smallball_vertices = &smallball_vertices; ctx.smallball_faces = &smallball_faces;
    ctx.ground_vertices    = &ground_vertices;    ctx.ground_faces    = &ground_faces;
    ctx.lamp_vertices      = &lamp_vertices;      ctx.lamp_faces      = &lamp_faces;

    ctx.cube_bound_radius      = cube_bound_radius;
    ctx.sphere_bound_radius    = sphere_bound_radius;
    ctx.torus_bound_radius     = torus_bound_radius;
    ctx.teapot_bound_radius    = teapot_bound_radius;
    ctx.smallball_bound_radius = smallball_bound_radius;
    ctx.ground_bound_radius    = ground_bound_radius;
    ctx.lamp_bound_radius      = lamp_bound_radius;
    ctx.lamp_instance_index    = lamp_instance_index;

    ctx.instances               = &instances;
    ctx.initial_instance_states = &initial_instance_states;
    ctx.walls                   = &walls;
    ctx.box_half      = box_half;
    ctx.wall_thick    = wall_thick;
    ctx.ground_y      = ground_y;
    ctx.ground_half   = ground_half;

    ctx.opaque_buffers       = opaque_buffers;
    ctx.trans_buffers        = trans_buffers;
    ctx.shadow_buffers       = shadow_buffers;
    ctx.opaque_strip_buffers = opaque_strip_buffers;
    ctx.trans_strip_buffers  = trans_strip_buffers;
    ctx.shadow_strip_buffers = shadow_strip_buffers;
    ctx.triangle_pools       = triangle_pools;
    ctx.cone_buffers         = cone_buffers;

    ctx.shadow_box_buffers    = shadow_box_buffers;
    ctx.light_dir_buffers     = light_dir_buffers;
    ctx.light_pos_buffers     = light_pos_buffers;
    ctx.spot_dir_buffers      = spot_dir_buffers;
    ctx.view_matrix_buffers   = view_matrix_buffers;
    ctx.projection_buffers    = projection_buffers;
    ctx.shadow_matrix_buffers = shadow_matrix_buffers;
    ctx.time_buffers          = time_buffers;
    ctx.shadow_depth_buffers  = shadow_depth_buffers;
    ctx.depth_buffer          = &depth_buffer;
    ctx.normal_buffer         = &normal_buffer;
    ctx.linear_z_buffer       = &linear_z_buffer;
    ctx.fixed_depth_buffer    = &fixed_depth_buffer;
    ctx.fixed_normal_buffer   = &fixed_normal_buffer;

    ctx.tl_shared              = &tl_shared;
    ctx.tl_thread_outputs      = &tl_thread_outputs;
    ctx.launched_tl_threads    = launched_tl_threads;
    ctx.raster_shared          = raster_shared;
    ctx.launched_raster_threads = launched_raster_threads;

    ctx.instance_depths  = &instance_depths;
    ctx.occluders_eye    = &occluders_eye;

    ctx.physics      = &physics;
    ctx.thread_perf  = &thread_perf;
    ctx.fps_counter  = &fps_counter;
    ctx.profiler     = &profiler;

    thread_profiler_init(profiler, launched_tl_threads, launched_raster_threads);

    // ----- 9. Spawn workers -----
    int pool_size = launched_raster_threads;
    std::vector<std::thread> pool_workers;
    pool_workers.reserve(pool_size);
    for (int i = 0; i < pool_size; i++) {
        pool_workers.emplace_back(pool_worker_main, i, std::ref(ctx));
    }
    std::thread physics_worker(physics_worker_thread, std::ref(physics));

    // ----- 10. Run -----
    run_render_loop(ctx);

    // ----- 11. Shutdown -----
    pool_threads_running.store(false);
    { std::lock_guard<std::mutex> lock(mtx_pool); cv_pool.notify_all(); }
    for (auto& t : pool_workers) if (t.joinable()) t.join();

    physics_request_shutdown(physics);
    if (physics_worker.joinable()) physics_worker.join();

    Platform::Shutdown();
    return 0;
}

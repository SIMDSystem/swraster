// render_buffers — per-frame IPC buffers between T&L workers, raster workers,
// and main. POD only.

const std = @import("std");
const la = @import("linalg.zig");
const platform = @import("platform.zig");
const config = @import("render_config.zig");
const geom = @import("geometry.zig");
const clip = @import("clip.zig");
const cull = @import("cull.zig");
const draw = @import("draw.zig");
const shadow = @import("shadow.zig");
const tex = @import("texture.zig");
const scene = @import("scene.zig");
const renderer_context = @import("renderer_context.zig");
const raster_fixed = @import("raster_fixed.zig");

const Vec3 = la.Vec3;
const Mat4 = la.Mat4;
const PixelFormat = platform.PixelFormat;
const VertexVaryings = clip.VertexVaryings;
const RasterTriangleSetup = draw.RasterTriangleSetup;
const PackedTexture = tex.PackedTexture;
const RenderVertexList = geom.RenderVertexList;
const Face = geom.Face;
const ShadowVertex = shadow.ShadowVertex;
const ShadowDepth = config.ShadowDepth;
const OccluderEye = cull.OccluderEye;
const MeshRef = renderer_context.MeshRef;

pub const RenderTriangle = struct {
    v0: VertexVaryings = .{},
    v1: VertexVaryings = .{},
    v2: VertexVaryings = .{},
    rgb_setup: RasterTriangleSetup = .{},
    texture: ?*const PackedTexture = null,
    debug_unlit_red: bool = false,
};

// One shadow-map triangle, already divided through to shadow-map pixels.
pub const ShadowTriangle = struct {
    v0: ShadowVertex,
    v1: ShadowVertex,
    v2: ShadowVertex,
    screendoor_mask: i32, // -1 = solid, 0..7 = 4x4 50% mask
};

// Triangles written once by one T&L worker and read in place by raster. Cache-line
// aligned: every append writes the list lengths, which neighbours must not share.
pub const TrianglePool = struct {
    rgb: std.ArrayList(RenderTriangle) align(64) = .empty,
    shadow: std.ArrayList(ShadowTriangle) = .empty,
};

// What the bins, sorts and merges move instead of the triangle: sort key plus
// (worker, index) into that worker's TrianglePool.
pub const TriRef = struct {
    sort_z: f32 = 0,
    id: u32 = 0,

    const INDEX_BITS = 22;

    pub inline fn init(sort_z: f32, worker_id: i32, idx: usize) TriRef {
        return .{ .sort_z = sort_z, .id = (@as(u32, @intCast(worker_id)) << INDEX_BITS) | @as(u32, @intCast(idx)) };
    }
    pub inline fn worker(self: TriRef) usize {
        return self.id >> INDEX_BITS;
    }
    pub inline fn index(self: TriRef) usize {
        return self.id & ((1 << INDEX_BITS) - 1);
    }
    pub fn frontToBack(_: void, a: TriRef, b: TriRef) bool {
        return a.sort_z < b.sort_z;
    }
    pub fn backToFront(_: void, a: TriRef, b: TriRef) bool {
        return a.sort_z > b.sort_z;
    }
};

pub const TriRefList = std.ArrayList(TriRef);

pub const TriangleBuffer = struct {
    triangles: TriRefList = undefined,
    count: usize = 0,
};

pub const StripTriangleBuffer = struct {
    bins: []TriRefList = &.{},
};

pub const ShadowBoxBuffer = struct {
    vertices: [8]ShadowVertex = [_]ShadowVertex{.{}} ** 8,
    visible: [8]bool = [_]bool{false} ** 8,
};

pub const LuminaireConeTri = struct {
    v0: VertexVaryings = .{},
    v1: VertexVaryings = .{},
    v2: VertexVaryings = .{},
};

pub const LuminaireConeBuffer = struct {
    tris: std.ArrayList(LuminaireConeTri) = undefined,
    valid: bool = false,
};

pub const InstancePose = struct {
    tx: f32,
    ty: f32,
    tz: f32,
    qx: f32,
    qy: f32,
    qz: f32,
    qw: f32,
};

pub const PoseSnapshot = struct {
    poses: std.ArrayList(InstancePose) = undefined,
    sim_time: f32 = 0.0,
    sequence: u64 = 0,
};

pub const InstanceDepth = struct {
    depth: f32,
    index: usize,
};

pub const TLSharedData = struct {
    instances: ?*const std.ArrayList(scene.CubeInstance) = null,
    sorted_instances: ?*const std.ArrayList(InstanceDepth) = null,
    // Per-frame republished copy of RendererContext.meshes.
    meshes: [7]MeshRef = undefined,
    opaque_triangles: ?*TriRefList = null,
    trans_triangles: ?*TriRefList = null,
    shadow_triangles: ?*TriRefList = null,
    opaque_strip_triangles: ?*StripTriangleBuffer = null,
    trans_strip_triangles: ?*StripTriangleBuffer = null,
    shadow_strip_triangles: ?*StripTriangleBuffer = null,
    projection: Mat4 = .{},
    view_matrix: Mat4 = .{},
    shadow_matrix: Mat4 = .{},
    shadow_view_matrix: Mat4 = .{},
    light_dir: Vec3 = .{},
    light_pos: Vec3 = .{},
    spot_dir: Vec3 = .{},
    use_spotlight: bool = false,
    spot_inner_cos: f32 = 0,
    spot_outer_cos: f32 = 0,
    shadow_near: f32 = 0,
    shadow_far: f32 = 0,
    camera_aspect: f32 = 0,
    camera_tan_half_fov_y: f32 = 0,
    camera_far: f32 = 0,
    time: f32 = 0,
    screen_width: i32 = 0,
    screen_height: i32 = 0,
    format: ?*PixelFormat = null,
    occluders_eye: ?*const std.ArrayList(OccluderEye) = null,
    pose_snapshot: ?*const PoseSnapshot = null,
    cone_buf_write: ?*LuminaireConeBuffer = null,
};

pub const TLThreadOutput = struct {
    opaque_list: TriRefList = undefined,
    trans: TriRefList = undefined,
    shadow: TriRefList = undefined,
    opaque_bins: []TriRefList = &.{},
    trans_bins: []TriRefList = &.{},
    shadow_bins: []TriRefList = &.{},
    merge_scratch: TriRefList = undefined, // reusable; no contention
    // Per-worker transform scratch, retained across frames to avoid re-alloc.
    eye_scratch: RenderVertexList = undefined,
    clip_scratch: RenderVertexList = undefined,
};

pub const RasterSharedData = struct {
    triangle_pools: []const TrianglePool = &.{}, // indexed by T&L worker; TriRef resolves here
    opaque_triangles: ?*const TriRefList = null,
    trans_triangles: ?*const TriRefList = null,
    shadow_triangles: ?*const TriRefList = null,
    opaque_strip_triangles: ?*const StripTriangleBuffer = null,
    trans_strip_triangles: ?*const StripTriangleBuffer = null,
    shadow_strip_triangles: ?*const StripTriangleBuffer = null,
    opaque_count: usize = 0,
    trans_count: usize = 0,
    shadow_count: usize = 0,
    pixels: ?[*]u8 = null,
    pitch: i32 = 0,
    depth_buffer: ?[*]f32 = null,
    normal_buffer: ?[*]f32 = null,
    linear_z: ?[*]f32 = null,
    screen_width: i32 = 0,
    screen_height: i32 = 0,
    format: ?*PixelFormat = null,
    clear_color: u32 = 0,
    projection: Mat4 = .{},
    light_dir: Vec3 = .{},
    light_pos: Vec3 = .{},
    spot_dir: Vec3 = .{},
    use_spotlight: bool = false,
    spot_inner_cos: f32 = 0,
    spot_outer_cos: f32 = 0,
    shadow_depth: ?[*]const ShadowDepth = null,
    shadow_depth_write: ?[*]ShadowDepth = null,
    shadow_size: i32 = 0,
    shadow_box: ?*const ShadowBoxBuffer = null,
    depth_write_enabled: bool = false,
    frame_index: u32 = 0,
    cone_buf_read: ?*const LuminaireConeBuffer = null,
    // int16 back end instead of float32 for every raster pass of this frame. Set
    // once at publish: the two paths keep separate depth and normal buffers.
    fixed_point: bool = false,
    fixed: raster_fixed.FixedTarget = undefined,
    fixed_light: raster_fixed.FixedLighting = undefined,
};

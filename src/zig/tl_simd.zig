// tl_simd — SIMD kernels of the T&L stage: vertex transform, triangle culling,
// raster setup and sphere occlusion. Each handles one vertex, triangle or sphere
// per lane, 8 at a time with AVX2 and 4 with NEON / wasm.

const std = @import("std");
const builtin = @import("builtin");
const la = @import("linalg.zig");
const config = @import("render_config.zig");
const geom = @import("geometry.zig");
const clip = @import("clip.zig");
const cull = @import("cull.zig");
const draw = @import("draw.zig");
const shadow = @import("shadow.zig");
const buffers = @import("render_buffers.zig");
const PackedTexture = @import("texture.zig").PackedTexture;

const Mesh = geom.Mesh;
const TriangleIndices = geom.TriangleIndices;
const VertexVaryings = clip.VertexVaryings;
const ShadowVertex = shadow.ShadowVertex;
const RasterTriangleSetup = draw.RasterTriangleSetup;
const TLSharedData = buffers.TLSharedData;
const SHADOW_MAP_SIZE = config.SHADOW_MAP_SIZE;

const has_avx2 = builtin.cpu.arch == .x86_64 and builtin.cpu.has(.x86, .avx2);
pub const LANES = if (has_avx2) 8 else 4;
const F = @Vector(LANES, f32);
const I = @Vector(LANES, i32);
const M = @Vector(LANES, bool);
const Bits = @Int(.unsigned, LANES);
const F4 = @Vector(4, f32);

comptime {
    // Kernels store whole vectors past the last element.
    std.debug.assert(LANES <= buffers.FRAME_ARRAY_SLACK);
}

inline fn set(v: f32) F {
    return @splat(v);
}
inline fn seti(v: i32) I {
    return @splat(v);
}
const zero: F = @splat(0.0);
const one: F = @splat(1.0);

inline fn mulAdd(a: F, b: F, c: F) F {
    return la.mulAdd(F, a, b, c);
}
// a * b - c * d
inline fn diffOfProducts(a: F, b: F, c: F, d: F) F {
    @setFloatMode(.optimized);
    return mulAdd(a, b, -(c * d));
}
// Lanes that matter are never NaN: elsewhere than on NEON the select form is one
// instruction where @min / @max take several.
inline fn min(a: F, b: F) F {
    if (comptime builtin.cpu.arch == .aarch64) return @min(a, b);
    return @select(f32, a < b, a, b);
}
inline fn max(a: F, b: F) F {
    if (comptime builtin.cpu.arch == .aarch64) return @max(a, b);
    return @select(f32, a > b, a, b);
}
inline fn min3(a: F, b: F, c: F) F {
    return min(a, min(b, c));
}
inline fn max3(a: F, b: F, c: F) F {
    return max(a, max(b, c));
}
inline fn toFloat(v: I) F {
    return @floatFromInt(v);
}
// Truncates; the clamp keeps every lane convertible, the ones about to be rejected too.
inline fn clampToInt(v: F, lo: f32, hi: f32) I {
    return @intFromFloat(min(max(v, set(lo)), set(hi)));
}
inline fn both(a: M, b: M) M {
    return @select(bool, a, b, @as(M, @splat(false)));
}
inline fn either(a: M, b: M) M {
    return @select(bool, a, @as(M, @splat(true)), b);
}
inline fn maskBits(m: M) Bits {
    return @bitCast(m);
}
// Lanes that exist when `count - i` elements are left.
inline fn validBits(count: usize, i: usize) Bits {
    const left = count - i;
    return if (left >= LANES) ~@as(Bits, 0) else (@as(Bits, 1) << @intCast(left)) - 1;
}

const V3 = struct {
    x: F,
    y: F,
    z: F,

    inline fn splat(v: la.Vec3) V3 {
        return .{ .x = set(v.x), .y = set(v.y), .z = set(v.z) };
    }
    inline fn sub(a: V3, b: V3) V3 {
        @setFloatMode(.optimized);
        return .{ .x = a.x - b.x, .y = a.y - b.y, .z = a.z - b.z };
    }
    inline fn scale(a: V3, s: F) V3 {
        @setFloatMode(.optimized);
        return .{ .x = a.x * s, .y = a.y * s, .z = a.z * s };
    }
    inline fn dot(a: V3, b: V3) F {
        @setFloatMode(.optimized);
        return mulAdd(a.x, b.x, mulAdd(a.y, b.y, a.z * b.z));
    }
    inline fn cross(a: V3, b: V3) V3 {
        @setFloatMode(.optimized);
        return .{
            .x = diffOfProducts(a.y, b.z, a.z, b.y),
            .y = diffOfProducts(a.z, b.x, a.x, b.z),
            .z = diffOfProducts(a.x, b.y, a.y, b.x),
        };
    }
};

// One matrix row; `point` includes the translation, `direction` does not.
const Row = struct {
    x: F,
    y: F,
    z: F,
    w: F,

    inline fn init(m: *const la.Mat4, r: usize) Row {
        @setFloatMode(.optimized);
        return .{ .x = set(m.m[r][0]), .y = set(m.m[r][1]), .z = set(m.m[r][2]), .w = set(m.m[r][3]) };
    }
    inline fn point(r: Row, p: V3) F {
        @setFloatMode(.optimized);
        return mulAdd(r.x, p.x, mulAdd(r.y, p.y, mulAdd(r.z, p.z, r.w)));
    }
    inline fn direction(r: Row, p: V3) F {
        @setFloatMode(.optimized);
        return mulAdd(r.x, p.x, mulAdd(r.y, p.y, r.z * p.z));
    }
};

// ---- Four floats per element <-> four vectors ----
const Quad = [4]F;

// Interleave the lower or upper pairs of each 128-bit half.
fn interleaveMask(comptime high: bool) @Vector(LANES, i32) {
    var m: [LANES]i32 = undefined;
    for (&m, 0..) |*e, k| {
        const source: i32 = @intCast((k & ~@as(usize, 3)) + (k & 3) / 2 + if (high) 2 else 0);
        e.* = if (k & 1 == 0) source else ~source;
    }
    return m;
}
const lower_mask = interleaveMask(false);
const upper_mask = interleaveMask(true);
inline fn lower(a: F, b: F) F {
    return @shuffle(f32, a, b, lower_mask);
}
inline fn upper(a: F, b: F) F {
    return @shuffle(f32, a, b, upper_mask);
}
// 4x4 transpose within each 128-bit half; its own inverse.
inline fn transpose(q: Quad) Quad {
    const ac0 = lower(q[0], q[2]);
    const ac1 = upper(q[0], q[2]);
    const bd0 = lower(q[1], q[3]);
    const bd1 = upper(q[1], q[3]);
    return .{ lower(ac0, bd0), upper(ac0, bd0), lower(ac1, bd1), upper(ac1, bd1) };
}
// Element `lane` is the float4 at from[lane]. Lanes k and k + 4 share a vector when
// there are 8.
inline fn load4(from: [LANES][*]const f32) Quad {
    var rows: Quad = undefined;
    inline for (&rows, 0..) |*row, k| {
        const lo: F4 = from[k][0..4].*;
        row.* = if (LANES == 8) std.simd.join(lo, @as(F4, from[k + 4][0..4].*)) else lo;
    }
    return transpose(rows);
}
// Writes float4 `lane` of `q` at to[lane], `float_offset` floats in.
inline fn store4(q: Quad, to: anytype, comptime float_offset: usize) void {
    const T = std.meta.Child(@TypeOf(to));
    comptime std.debug.assert(@sizeOf(T) % @sizeOf(f32) == 0 and @typeInfo(T).@"struct".layout == .@"extern");
    const base: [*]f32 = @ptrCast(to);
    const stride = @sizeOf(T) / @sizeOf(f32);
    const rows = transpose(q);
    inline for (rows, 0..) |row, k| {
        base[k * stride + float_offset ..][0..4].* = @as(F4, @shuffle(f32, row, undefined, [4]i32{ 0, 1, 2, 3 }));
        if (LANES == 8) base[(k + 4) * stride + float_offset ..][0..4].* = @as(F4, @shuffle(f32, row, undefined, [4]i32{ 4, 5, 6, 7 }));
    }
}
// Corner `c` of LANES triangles from `i`, repeating the last one past the end. Reads
// the first four floats of each vertex.
inline fn loadCorner(tris: []const TriangleIndices, i: usize, comptime c: usize, vertices: anytype) Quad {
    var from: [LANES][*]const f32 = undefined;
    inline for (&from, 0..) |*p, k| p.* = @ptrCast(&vertices[tris[@min(i + k, tris.len - 1)][c]]);
    return load4(from);
}

// ---- Vertices ----
const OUTSIDE_NEAR = 1; // in front of the camera near plane
const OUTSIDE_SHADOW_NEAR = 2; // in front of the spotlight's
const OUTSIDE_CONE = 4; // outside the spotlight's outer cone

pub const EyeVertex = extern struct { x: f32, y: f32, z: f32, flags: i32 };

inline fn flag(m: M, bit: i32) I {
    return @select(i32, m, seti(bit), seti(0));
}

// Transform every vertex of `mesh` once. Always writes `eye`; writes `varyings` when
// the instance is on camera and `shadow_out` when it can cast a shadow. Vertices in
// front of a near plane hold garbage there: their flag sends triangles to the clipper.
pub fn transformVertices(mesh: *const Mesh, model_view: *const la.Mat4, tl: *const TLSharedData, tint: ?la.Vec3, eye: [*]EyeVertex, varyings: ?[*]VertexVaryings, shadow_out: ?[*]ShadowVertex) void {
    @setFloatMode(.optimized);
    const mv = [3]Row{ Row.init(model_view, 0), Row.init(model_view, 1), Row.init(model_view, 2) };
    const pr = [4]Row{ Row.init(&tl.projection, 0), Row.init(&tl.projection, 1), Row.init(&tl.projection, 2), Row.init(&tl.projection, 3) };
    const sh = [4]Row{ Row.init(&tl.shadow_matrix, 0), Row.init(&tl.shadow_matrix, 1), Row.init(&tl.shadow_matrix, 2), Row.init(&tl.shadow_matrix, 3) };
    const shadow_view_z = Row.init(&tl.shadow_view_matrix, 2);
    const light_pos = V3.splat(tl.light_pos);
    const spot_dir = V3.splat(tl.spot_dir);
    const half_w = set(0.5 * @as(f32, @floatFromInt(tl.screen_width)));
    const half_h = set(0.5 * @as(f32, @floatFromInt(tl.screen_height)));
    const map_scale = set(SHADOW_MAP_SIZE - 1);
    const outer_cos2 = set(tl.spot_outer_cos * tl.spot_outer_cos);

    var i: usize = 0;
    while (i < mesh.vertex_count) : (i += LANES) {
        const in = struct {
            inline fn f(m: *const Mesh, s: Mesh.Stream, at: usize) F {
                return m.stream(s)[at..][0..LANES].*;
            }
        }.f;
        const p = V3{ .x = in(mesh, .px, i), .y = in(mesh, .py, i), .z = in(mesh, .pz, i) };
        const e = V3{ .x = mv[0].point(p), .y = mv[1].point(p), .z = mv[2].point(p) };
        var flags = flag(e.z + set(config.NEAR_PLANE) > zero, OUTSIDE_NEAR);
        const s = sh[0].point(e);
        const t = sh[1].point(e);
        const r = sh[2].point(e);
        const q = sh[3].point(e);

        if (shadow_out) |out| {
            const inv_q = one / q;
            store4(.{ s * inv_q * map_scale, t * inv_q * map_scale, r * inv_q, zero }, out + i, 0);
            if (tl.use_spotlight) {
                flags |= flag(shadow_view_z.point(e) + set(tl.shadow_near) > zero, OUTSIDE_SHADOW_NEAR);
                const from_light = e.sub(light_pos);
                const along = from_light.dot(spot_dir);
                flags |= flag(either(along <= zero, along * along < outer_cos2 * from_light.dot(from_light)), OUTSIDE_CONE);
            }
        }
        store4(.{ e.x, e.y, e.z, @bitCast(flags) }, eye + i, 0);
        const out = (varyings orelse continue) + i;

        const inv_w = one / pr[3].point(e);
        const src_n = V3{ .x = in(mesh, .nx, i), .y = in(mesh, .ny, i), .z = in(mesh, .nz, i) };
        // The model-view 3x3 is orthonormal, so unit normals stay unit.
        const n = V3{ .x = mv[0].direction(src_n), .y = mv[1].direction(src_n), .z = mv[2].direction(src_n) };
        var color = if (tint) |c| V3.splat(c) else V3{ .x = in(mesh, .r, i), .y = in(mesh, .g, i), .z = in(mesh, .b, i) };
        if (!config.ENABLE_PHONG_SHADING) {
            var l = V3.splat(tl.light_dir);
            var light_scale = one;
            if (tl.use_spotlight) {
                l = light_pos.sub(e);
                const len2 = max(l.dot(l), set(1e-6));
                l = l.scale(one / @sqrt(len2));
                const cone = (-l.dot(spot_dir) - set(tl.spot_outer_cos)) * set(1.0 / (tl.spot_inner_cos - tl.spot_outer_cos));
                light_scale = min(one, max(zero, cone)) * (set(3.5) / mulAdd(set(0.004), len2, one));
            }
            color = color.scale(mulAdd(max(zero, n.dot(l)) * set(0.8), light_scale, set(0.35)));
        }
        comptime std.debug.assert(@sizeOf(VertexVaryings) == 20 * @sizeOf(f32)); // five groups of four floats
        store4(.{
            mulAdd(pr[0].point(e), inv_w, one) * half_w,
            mulAdd(-pr[1].point(e), inv_w, one) * half_h,
            pr[2].point(e) * inv_w,
            inv_w,
        }, out, 0);
        store4(.{ color.x, color.y, color.z, in(mesh, .a, i) }, out, 4);
        store4(.{ in(mesh, .u, i), in(mesh, .v, i), n.x, n.y }, out, 8);
        store4(.{ n.z, e.x, e.y, e.z }, out, 12);
        store4(.{ s, t, r, q }, out, 16);
    }
}

// ---- Triangle culling ----
// Indices into Mesh.triangles. `clip` lists straddle a near plane.
pub const CullLists = struct {
    camera: std.ArrayList(u32) = .empty,
    camera_clip: std.ArrayList(u32) = .empty,
    shadow: std.ArrayList(u32) = .empty,
    shadow_clip: std.ArrayList(u32) = .empty,

    // Room for `count` in every list, so appends need no check.
    fn reset(self: *CullLists, count: usize) void {
        inline for (.{ &self.camera, &self.camera_clip, &self.shadow, &self.shadow_clip }) |list| {
            list.clearRetainingCapacity();
            list.ensureTotalCapacity(std.heap.c_allocator, count) catch @panic("OOM");
        }
    }
};

inline fn appendBits(list: *std.ArrayList(u32), i: usize, lanes: Bits) void {
    var bits = lanes;
    while (bits != 0) : (bits &= bits - 1) list.appendAssumeCapacity(@intCast(i + @ctz(bits)));
}
inline fn bitsOf(flags: I, bit: i32) Bits {
    return maskBits((flags & seti(bit)) != seti(0));
}

// Lit side for the camera, unlit side for the shadow map (which avoids acne).
pub fn cullTriangles(mesh: *const Mesh, eye: [*]const EyeVertex, tl: *const TLSharedData, camera: bool, shadows: bool, cone_cull: bool, lists: *CullLists) void {
    @setFloatMode(.optimized);
    const tris = mesh.triangles;
    lists.reset(tris.len);
    const light = V3.splat(if (tl.use_spotlight) tl.light_pos else tl.light_dir);
    var i: usize = 0;
    while (i < tris.len) : (i += LANES) {
        const q0 = loadCorner(tris, i, 0, eye);
        const q1 = loadCorner(tris, i, 1, eye);
        const q2 = loadCorner(tris, i, 2, eye);
        const p0 = V3{ .x = q0[0], .y = q0[1], .z = q0[2] };
        const p1 = V3{ .x = q1[0], .y = q1[1], .z = q1[2] };
        const p2 = V3{ .x = q2[0], .y = q2[1], .z = q2[2] };
        const n = p1.sub(p0).cross(p2.sub(p0));
        const f0: I = @bitCast(q0[3]);
        const f1: I = @bitCast(q1[3]);
        const f2: I = @bitCast(q2[3]);
        const any = f0 | f1 | f2;
        const all = f0 & f1 & f2;
        const valid = validBits(tris.len, i);
        if (camera) {
            const clipped = bitsOf(any, OUTSIDE_NEAR);
            appendBits(&lists.camera, i, valid & maskBits(n.dot(p0) <= zero) & ~clipped);
            appendBits(&lists.camera_clip, i, valid & clipped & ~bitsOf(all, OUTSIDE_NEAR));
        }
        if (shadows) {
            var casts = valid & maskBits(n.dot(if (tl.use_spotlight) light.sub(p0) else light) < zero);
            if (cone_cull) casts &= ~bitsOf(all, OUTSIDE_CONE);
            const clipped = bitsOf(any, OUTSIDE_SHADOW_NEAR);
            appendBits(&lists.shadow, i, casts & ~clipped);
            appendBits(&lists.shadow_clip, i, casts & clipped & ~bitsOf(all, OUTSIDE_SHADOW_NEAR));
        }
    }
}

// ---- Tiles ----
pub const TileRange = struct { first_col: i32, last_col: i32, first_strip: i32, last_strip: i32 };

const TileRanges = struct {
    first_col: [LANES]i32,
    last_col: [LANES]i32,
    first_strip: [LANES]i32,
    last_strip: [LANES]i32,

    // From inclusive pixel bounds already clamped to the surface. The operands are
    // small integers, so the rounded quotient never reaches the next integer.
    inline fn init(x_min: I, x_max: I, y_min: I, y_max: I, width: i32, height: i32) TileRanges {
        @setFloatMode(.optimized);
        const tile = struct {
            inline fn f(v: I, splits: i32, extent: i32) I {
                return @intFromFloat(toFloat(v * seti(splits)) / set(@floatFromInt(extent)));
            }
        }.f;
        return .{
            .first_col = tile(x_min, config.TILE_X_SPLITS, width),
            .last_col = tile(x_max, config.TILE_X_SPLITS, width),
            .first_strip = tile(y_min, config.NUM_STRIPS, height),
            .last_strip = tile(y_max, config.NUM_STRIPS, height),
        };
    }
    inline fn at(self: *const TileRanges, k: usize) TileRange {
        return .{ .first_col = self.first_col[k], .last_col = self.last_col[k], .first_strip = self.first_strip[k], .last_strip = self.last_strip[k] };
    }
};

// True where [lo, hi] contains a pixel centre, with room for the fixed-point raster's
// snap to 1/64 px. Slivers between centres never draw.
inline fn spansCenter(lo: F, hi: F) M {
    @setFloatMode(.optimized);
    return @ceil(lo - set(0.5 + 1.0 / 64.0)) <= @floor(hi - set(0.5 - 1.0 / 64.0));
}

// ---- Raster setup ----
pub const Material = struct {
    texture: ?*const PackedTexture = null,
    is_opaque: bool = true,
    debug_unlit_red: bool = false,
};

// Appends the triangles that can touch a pixel to `out` and calls
// sink.emit(index in out, mean z, tiles) for each.
pub inline fn setupTriangles(tris: []const TriangleIndices, vertices: [*]const VertexVaryings, material: Material, width: i32, height: i32, out: *buffers.FrameArray(buffers.RenderTriangle), sink: anytype) void {
    @setFloatMode(.optimized);
    const half = set(0.5);
    const w: f32 = @floatFromInt(width);
    const h: f32 = @floatFromInt(height);
    var dst = out.grow(tris.len);
    var i: usize = 0;
    while (i < tris.len) : (i += LANES) {
        const v0 = loadCorner(tris, i, 0, vertices);
        const v1 = loadCorner(tris, i, 1, vertices);
        const v2 = loadCorner(tris, i, 2, vertices);
        const x_lo = min3(v0[0], v1[0], v2[0]);
        const x_hi = max3(v0[0], v1[0], v2[0]);
        const y_lo = min3(v0[1], v1[1], v2[1]);
        const y_hi = max3(v0[1], v1[1], v2[1]);
        const x_min = clampToInt(x_lo, 0, w);
        const x_max = clampToInt(x_hi, -1, w - 1);
        const y_min = clampToInt(y_lo, 0, h);
        const y_max = clampToInt(y_hi, -1, h - 1);
        // Edge functions w0:v1->v2, w1:v2->v0, w2:v0->v1; A=dw/dx, B=dw/dy.
        const A0 = v2[1] - v1[1];
        const B0 = v1[0] - v2[0];
        const A1 = v0[1] - v2[1];
        const B1 = v2[0] - v0[0];
        const A2 = v1[1] - v0[1];
        const B2 = v0[0] - v1[0];
        // Signed: the fixed-point back end divides by it.
        const area = diffOfProducts(A1, B2, A2, B1);

        var keep = both(@abs(area) >= set(0.0001), both(spansCenter(x_lo, x_hi), spansCenter(y_lo, y_hi)));
        keep = both(keep, both(x_min <= x_max, y_min <= y_max));
        var bits = maskBits(keep) & validBits(tris.len, i);
        if (bits == 0) continue;

        // Edge constants anchored at the pixel centre and computed once per triangle,
        // so every tile sees identical edge values (watertight shared edges).
        const edgeConstant = struct {
            inline fn f(A: F, B: F, v: Quad, c: F) F {
                return mulAdd(A, c - v[0], B * (c - v[1]));
            }
        }.f;
        const K0 = edgeConstant(A0, B0, v2, half);
        const K1 = edgeConstant(A1, B1, v0, half);
        const K2 = edgeConstant(A2, B2, v1, half);
        const invw_max = max3(v0[3], v1[3], v2[3]);
        const invw_min = min3(v0[3], v1[3], v2[3]);
        const span = (invw_max - invw_min) / max(invw_max, set(0.000001));
        const extent = max(toFloat(x_max - x_min), toFloat(y_max - y_min));
        const perspective = flag(span * extent > set(config.NORMAL_PERSPECTIVE_THRESHOLD), 1);

        comptime std.debug.assert(@sizeOf(RasterTriangleSetup) == 16 * @sizeOf(f32)); // four groups of four words
        var setups: [LANES]RasterTriangleSetup = undefined;
        const to: [*]RasterTriangleSetup = &setups;
        store4(.{ @bitCast(x_min), @bitCast(x_max), @bitCast(y_min), @bitCast(y_max) }, to, 0);
        store4(.{ area, A0, B0, A1 }, to, 4);
        store4(.{ B1, A2, B2, K0 }, to, 8);
        store4(.{ K1, K2, @bitCast(perspective), @bitCast(seti(@intFromBool(material.is_opaque))) }, to, 12);
        const mean_z: [LANES]f32 = (v0[2] + v1[2] + v2[2]) * set(1.0 / 3.0);
        const tiles = TileRanges.init(x_min, x_max, y_min, y_max, width, height);
        while (bits != 0) : (bits &= bits - 1) {
            const k: usize = @ctz(bits);
            dst[0] = .{ .setup = setups[k], .indices = tris[i + k], .texture = material.texture, .debug_unlit_red = material.debug_unlit_red };
            dst += 1;
            sink.emit(out.count, mean_z[k], tiles.at(k));
            out.count += 1;
        }
    }
}

// The shadow map's counterpart: its rasterizer needs no setup, only bounds and tiles.
pub inline fn setupShadowTriangles(tris: []const TriangleIndices, vertices: [*]const ShadowVertex, screendoor_mask: i32, out: *buffers.FrameArray(buffers.ShadowTriangle), sink: anytype) void {
    @setFloatMode(.optimized);
    const last: f32 = SHADOW_MAP_SIZE - 1;
    var dst = out.grow(tris.len);
    var i: usize = 0;
    while (i < tris.len) : (i += LANES) {
        const v0 = loadCorner(tris, i, 0, vertices);
        const v1 = loadCorner(tris, i, 1, vertices);
        const v2 = loadCorner(tris, i, 2, vertices);
        const x_lo = min3(v0[0], v1[0], v2[0]);
        const x_hi = max3(v0[0], v1[0], v2[0]);
        const y_lo = min3(v0[1], v1[1], v2[1]);
        const y_hi = max3(v0[1], v1[1], v2[1]);
        const x_min = @floor(x_lo);
        const x_max = @ceil(x_hi);
        const y_min = @floor(y_lo);
        const y_max = @ceil(y_hi);
        const on_map = both(both(x_max >= zero, x_min <= set(last)), both(y_max >= zero, y_min <= set(last)));
        const drawable = both(spansCenter(x_lo, x_hi), spansCenter(y_lo, y_hi));
        var bits = maskBits(both(on_map, drawable)) & validBits(tris.len, i);
        if (bits == 0) continue;
        const mean_z: [LANES]f32 = (v0[2] + v1[2] + v2[2]) * set(1.0 / 3.0);
        const tiles = TileRanges.init(clampToInt(x_min, 0, last), clampToInt(x_max, 0, last), clampToInt(y_min, 0, last), clampToInt(y_max, 0, last), SHADOW_MAP_SIZE, SHADOW_MAP_SIZE);
        while (bits != 0) : (bits &= bits - 1) {
            const k: usize = @ctz(bits);
            dst[0] = .{ .indices = tris[i + k], .screendoor_mask = screendoor_mask };
            dst += 1;
            sink.emit(out.count, mean_z[k], tiles.at(k));
            out.count += 1;
        }
    }
}

// ---- Occlusion ----
inline fn loadOccluders(occluders: []const cull.OccluderEye, i: usize) struct { center: V3, radius: F } {
    comptime std.debug.assert(@sizeOf(cull.OccluderEye) == 4 * @sizeOf(f32));
    var from: [LANES][*]const f32 = undefined;
    inline for (&from, 0..) |*p, k| p.* = @ptrCast(&occluders[@min(i + k, occluders.len - 1)]);
    const o = load4(from);
    return .{ .center = .{ .x = o[0], .y = o[1], .z = o[2] }, .radius = o[3] };
}

// Is a sphere at `p` fully hidden behind any occluder, seen from the point `viewer`?
// With A and B the half-angles of occluder and sphere, hidden means the angle between
// their centres is at most A - 2B; sin and cos of both follow from the radii.
pub fn occludedFromPoint(viewer: la.Vec3, p: la.Vec3, p_radius: f32, occluders: []const cull.OccluderEye) bool {
    @setFloatMode(.optimized);
    const to_p = p.sub(viewer);
    const p_dist2 = to_p.squaredNorm();
    const p_dist = @sqrt(p_dist2);
    const sin_b = @min(0.999, p_radius / p_dist);
    const cos_2b = 1.0 - 2.0 * sin_b * sin_b;
    const sin_2b = 2.0 * sin_b * @sqrt(1.0 - sin_b * sin_b);
    if (cos_2b <= 0.0) return false;
    const eye = V3.splat(viewer);
    const to_pv = V3.splat(to_p);
    var i: usize = 0;
    while (i < occluders.len) : (i += LANES) {
        const o = loadOccluders(occluders, i);
        const to_occ = o.center.sub(eye);
        const dist2 = to_occ.dot(to_occ);
        const dist = @sqrt(dist2);
        const sin_a = min(set(0.999), o.radius / dist);
        const cos_a = @sqrt(mulAdd(-sin_a, sin_a, one));
        const cos_limit = mulAdd(cos_a, set(cos_2b), sin_a * set(sin_2b));
        const in_front = both(dist2 > set(0.000001), dist2 < set(p_dist2));
        const covered = to_occ.dot(to_pv) >= cos_limit * (dist * set(p_dist));
        if (@reduce(.Or, both(in_front, both(sin_a > set(sin_2b), covered)))) return true;
    }
    return false;
}

// The same for a directional light: inside the cylinder an occluder casts along -light_dir?
pub fn occludedFromDirection(light_dir: la.Vec3, p: la.Vec3, p_radius: f32, occluders: []const cull.OccluderEye) bool {
    @setFloatMode(.optimized);
    const pv = V3.splat(p);
    const axis = V3.splat(light_dir);
    var i: usize = 0;
    while (i < occluders.len) : (i += LANES) {
        const o = loadOccluders(occluders, i);
        const to_occ = o.center.sub(pv);
        const behind = to_occ.dot(axis);
        const reach = o.radius + set(p_radius);
        const inside = mulAdd(-behind, behind, to_occ.dot(to_occ)) <= reach * reach;
        if (@reduce(.Or, both(behind > set(p_radius), inside))) return true;
    }
    return false;
}

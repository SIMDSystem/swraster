// raster_fixed — 16-bit fixed-point raster back end: the int16 twin of the
// float32 path in draw.zig, selected per frame by RasterSharedData.fixed_point.
//
// The float -> int16 handoff is the corners of small pixel blocks (8x8, split to
// 4x8 / 8x4 / 8x2 where perspective is steep), or the vertices of small
// triangles. Float evaluates the perspective divide and the light vectors
// exactly there, each value is converted once, and everything in between
// (coverage, interpolation, texture filtering, shadow filtering, Phong,
// blending, depth) is int16.

const std = @import("std");
const la = @import("linalg.zig");
const config = @import("render_config.zig");
const platform = @import("platform.zig");
const clip = @import("clip.zig");
const draw = @import("draw.zig");
const tex = @import("texture.zig");
const buffers = @import("render_buffers.zig");
const ShadowVertex = @import("shadow.zig").ShadowVertex;
const simd = @import("fixed_simd.zig");

const Vec3 = la.Vec3;
const VertexVaryings = clip.VertexVaryings;
const RasterTriangleSetup = draw.RasterTriangleSetup;
const ShadowDepth = config.ShadowDepth;
const V = simd.V;
const V32 = simd.V32;
const F4 = simd.F4;
const zero = simd.zero;
const LANES = simd.LANES;
const BLOCK_W = simd.BLOCK_W;
const BLOCK_H = simd.BLOCK_H;
const VEC_ROWS = simd.VEC_ROWS;
const mulq15 = simd.mulq15;
const set16 = simd.set16;
const shl = simd.shl;
const shr = simd.shr;

// Linear eye depth in the 16-bit depth buffer; 0xffff is background. Doubles as
// the SSAO depth source, so there is no separate linear-Z buffer.
pub const FIXED_DEPTH_SCALE: f32 = 65535.0 / 204.8; // 320 steps per unit
pub const FIXED_DEPTH_SKY: u16 = 0xffff;
pub const FIXED_NORMAL_ONE = 32764; // G-buffer normals, ~Q15

// Inclusive pixel bounds.
pub const Rect = struct {
    x_min: i32,
    x_max: i32,
    y_min: i32,
    y_max: i32,

    fn clipped(self: Rect, x_min: i32, x_max: i32, y_min: i32, y_max: i32) ?Rect {
        const r = Rect{
            .x_min = @max(self.x_min, x_min),
            .x_max = @min(self.x_max, x_max),
            .y_min = @max(self.y_min, y_min),
            .y_max = @min(self.y_max, y_max),
        };
        return if (r.x_min > r.x_max or r.y_min > r.y_max) null else r;
    }
};

// Render targets owned by the fixed path.
pub const FixedTarget = struct {
    pixels: [*]u8,
    pitch: i32,
    depth: [*]u16, // linear eye depth, width * height
    normal: [*]i16, // nx, ny, nz planes, each width * height
    width: i32,
    height: i32,
    format: *const platform.PixelFormat,

    pub inline fn index(self: *const FixedTarget, x: i32, y: i32) usize {
        return @intCast(y * self.width + x);
    }
    pub inline fn planeSize(self: *const FixedTarget) usize {
        return @intCast(self.width * self.height);
    }
    pub inline fn pixelRow(self: *const FixedTarget, x: i32, y: i32) [*]u32 {
        const row: [*]u32 = @ptrCast(@alignCast(self.pixels + @as(usize, @intCast(y * self.pitch))));
        return row + @as(usize, @intCast(x));
    }
};

pub const FixedLighting = struct {
    light_dir: Vec3,
    light_pos: Vec3,
    spot_dir: Vec3,
    use_spotlight: bool,
    spot_inner_cos: f32,
    spot_outer_cos: f32,
    shadow_depth: ?[*]const ShadowDepth,
    shadow_size: i32,
};

// ---- Formats ----
// 1/64 pixel vertex snapping. Edge values step by whole pixels, so the low six
// bits never change inside a triangle and drop out exactly (see EdgeSetup).
const SUBPIXEL_BITS = 6;
const SUBPIXEL = 1 << SUBPIXEL_BITS;
const Q15 = 32767.0;
const Q14 = 16383.0;
const Q13 = 8192.0;
const Q12 = 4096.0;
const NORMAL = FIXED_NORMAL_ONE / 4; // room for extrapolated corners
const TEXEL = 256.0; // 8.8, relative to a per-block base texel
// Split a block when 1/w changes by more than this fraction across it. The
// affine error is about a quarter of the change, so 2.5% of a block's texel span.
const MAX_W_CHANGE = 0.10;

// ---- Lane tables ----
// Row / 8, row / 4, row / 2 in Q15, for a whole block.
const row_fraction: [3][BLOCK_H * BLOCK_W]i16 = blk: {
    var t: [3][BLOCK_H * BLOCK_W]i16 = undefined;
    for (&t, 0..) |*block, s| {
        for (block, 0..) |*e, i| e.* = ((i / BLOCK_W) & ((8 >> s) - 1)) * (4096 << s);
    }
    break :blk t;
};
// Shadow screendoor, -1 = hole; index [mask][y & 3][(x & 3) + i].
const stipple: [8][4][BLOCK_W + 3]i16 = blk: {
    @setEvalBranchQuota(10000);
    const masks = [8]u16{ 0xA5A5, 0x5A5A, 0x5555, 0xAAAA, 0x0F0F, 0xF0F0, 0x3C3C, 0xC3C3 };
    var t: [8][4][BLOCK_W + 3]i16 = undefined;
    for (&t, masks) |*rows, mask| {
        for (rows, 0..) |*row, y| {
            for (row, 0..) |*e, x| e.* = if ((mask >> (y * 4 + (x & 3))) & 1 != 0) 0 else -1;
        }
    }
    break :blk t;
};

// ---- Interpolated values ----
// Perspective-correct attributes, named after the VertexVaryings fields.
const Attr = enum { r, g, b, a, u, v, nx, ny, nz, ex, ey, ez, ss, st, sr, sq };
const ATTR_COUNT = std.enums.values(Attr).len;
const AttrPoints = std.EnumArray(Attr, F4); // each attribute at the four handoff points

inline fn vertexAttrs(v: *const VertexVaryings) @Vector(ATTR_COUNT, f32) {
    var out: @Vector(ATTR_COUNT, f32) = undefined;
    inline for (comptime std.enums.values(Attr)) |k| out[@intFromEnum(k)] = @field(v, @tagName(k));
    return out;
}

// int16 values at the four handoff points: block corners (0,0) (1,0) (0,1) (1,1),
// or the three triangle vertices (fourth lane unused).
const Points = @Vector(4, i16);

// Interpolators from the handoff points to a vector of pixels. Both are exact at
// the points and round once per multiply.
//
// Block: a bilinear patch. `a` is the block's first row, `b` the change one block
// height down. One multiply + add per vector.
const BlockLerp = struct {
    fx: V, // column / span, Q15
    fy: V, // row / span, Q15; reloaded per vector

    const Value = struct { a: V, b: V };
    inline fn make(self: *const BlockLerp, c: Points) Value {
        const c00 = set16(c[0]);
        const c01 = set16(c[2]);
        const top = c00 +% mulq15(set16(c[1]) -% c00, self.fx);
        const bot = c01 +% mulq15(set16(c[3]) -% c01, self.fx);
        return .{ .a = top, .b = bot -% top };
    }
    inline fn at(self: *const BlockLerp, v: Value) V {
        return v.a +% mulq15(v.b, self.fy);
    }
};
// Triangle: barycentric blend of the three vertices. Covered pixels never leave
// the vertices' range, so slivers and tiny triangles need no extrapolation.
const TriLerp = struct {
    b1: V, // barycentrics of v1 and v2, Q15; recomputed per vector
    b2: V,

    const Value = struct { a: V, d1: V, d2: V };
    inline fn make(_: *const TriLerp, c: Points) Value {
        const a = set16(c[0]);
        return .{ .a = a, .d1 = set16(c[1]) -% a, .d2 = set16(c[2]) -% a };
    }
    inline fn at(self: *const TriLerp, v: Value) V {
        return v.a +% mulq15(v.d1, self.b1) +% mulq15(v.d2, self.b2);
    }
};

inline fn splat4(v: f32) F4 {
    return @splat(v);
}
inline fn clamp4(v: F4, lo: f32, hi: f32) F4 {
    return draw.min4(draw.max4(v, splat4(lo)), splat4(hi));
}
inline fn dot4(a: [3]F4, b: [3]F4) F4 {
    @setFloatMode(.optimized);
    return la.mulAdd(F4, a[2], b[2], la.mulAdd(F4, a[1], b[1], a[0] * b[0]));
}
inline fn splatVec3(v: Vec3) [3]F4 {
    return .{ splat4(v.x), splat4(v.y), splat4(v.z) };
}
inline fn rsqrt4(v: F4) F4 {
    @setFloatMode(.optimized); // reciprocal square root estimate + one Newton step
    return splat4(1.0) / @sqrt(v);
}

// The handoff: two values at four points -> int16, clamped so corners
// extrapolated past a triangle saturate instead of wrapping.
inline fn convertPair(a: F4, b: F4, lo: f32, hi: f32) struct { Points, Points } {
    @setFloatMode(.optimized);
    const half = splat4(0.5);
    const ia: @Vector(4, i32) = @intFromFloat(@floor(clamp4(a, lo, hi) + half));
    const ib: @Vector(4, i32) = @intFromFloat(@floor(clamp4(b, lo, hi) + half));
    return .{ @intCast(ia), @intCast(ib) };
}
// Same for values that use the full unsigned range.
inline fn convertU16(a: F4) Points {
    @setFloatMode(.optimized);
    const i: @Vector(4, i32) = @intFromFloat(clamp4(a, 0.0, 65535.0) + splat4(0.5));
    return @truncate(i);
}

// ---- Coverage ----
// Exact integer edge functions with a top-left rule. In 1/64 pixel units
// E = a*dx + b*dy steps by multiples of 64 per pixel, so floor(E / 64) keeps the
// sign of every pixel and steps by plain a, b.
const EdgeSetup = struct {
    a: [3]i64,
    b: [3]i64,
    c: [3]i64,
    area: i64,

    // v0..v2: any vertex type with x, y in pixels. Null when the area is zero.
    fn init(v0: anytype, v1: @TypeOf(v0), v2: @TypeOf(v0)) ?EdgeSetup {
        const X = [3]i64{ simd.roundInt(v0.x * SUBPIXEL), simd.roundInt(v1.x * SUBPIXEL), simd.roundInt(v2.x * SUBPIXEL) };
        const Y = [3]i64{ simd.roundInt(v0.y * SUBPIXEL), simd.roundInt(v1.y * SUBPIXEL), simd.roundInt(v2.y * SUBPIXEL) };
        const area = (X[1] - X[0]) * (Y[2] - Y[0]) - (Y[1] - Y[0]) * (X[2] - X[0]);
        if (area == 0) return null;
        var e: EdgeSetup = undefined;
        e.area = if (area > 0) area else -area;
        inline for (0..3) |i| {
            const p = (i + 1) % 3;
            const q = (i + 2) % 3;
            var a = Y[q] - Y[p];
            var b = X[p] - X[q];
            if (area > 0) { // inside is E >= 0 for both windings
                a = -a;
                b = -b;
            }
            const top_left = a > 0 or (a == 0 and b > 0);
            const c = a * (SUBPIXEL / 2 - X[q]) + b * (SUBPIXEL / 2 - Y[q]) - @intFromBool(!top_left);
            e.a[i] = a;
            e.b[i] = b;
            e.c[i] = c >> SUBPIXEL_BITS;
        }
        return e;
    }

    inline fn at(e: *const EdgeSetup, i: usize, x: i32, y: i32) i64 {
        return e.c[i] + e.a[i] * x + e.b[i] * y;
    }
};

// Sign vectors for one 8-wide block. Edges the block lies wholly inside become
// zero, so whatever is left crosses the block and is bounded by its own swing;
// past int16 (edges over ~70 px) coverage is evaluated per pixel instead.
const Coverage = struct {
    row: [3]V,
    step: [3]V,
    wide: bool,

    // False when the whole block is outside.
    inline fn begin(self: *Coverage, e: *const EdgeSetup, bx: i32, by: i32, rows: i32) bool {
        self.wide = false;
        inline for (0..3) |i| {
            const a = e.a[i];
            const b = e.b[i];
            const c = e.at(i, bx, by);
            const across = a * (BLOCK_W - 1);
            const down = b * (rows - 1);
            if (c + @max(across, 0) + @max(down, 0) < 0) return false;
            if (c + @min(across, 0) + @min(down, 0) >= 0) {
                self.row[i] = zero;
                self.step[i] = zero;
            } else {
                if (@abs(across) + @abs(b) * BLOCK_H > 32767) self.wide = true;
                self.row[i] = edgeRow(e, i, bx, by);
                self.step[i] = set16(b * VEC_ROWS);
            }
        }
        return true;
    }
    // -1 where the pixel is outside; call once per vector, top to bottom.
    inline fn next(self: *Coverage, e: *const EdgeSetup, x: i32, y: i32) V {
        if (self.wide) return outsideWide(e, x, y);
        const sign = self.row[0] | self.row[1] | self.row[2];
        inline for (0..3) |i| self.row[i] +%= self.step[i];
        return simd.signMask(sign);
    }
    fn outsideWide(e: *const EdgeSetup, x: i32, y: i32) V {
        var out: [LANES]i16 = undefined;
        for (&out, 0..) |*lane, i| {
            const px = x + @as(i32, @intCast(i % BLOCK_W));
            const py = y + @as(i32, @intCast(i / BLOCK_W));
            lane.* = if (e.at(0, px, py) | e.at(1, px, py) | e.at(2, px, py) < 0) -1 else 0;
        }
        return out;
    }
};
// One edge function over the vector at (x, y); wraps where it leaves int16.
inline fn edgeRow(e: *const EdgeSetup, i: usize, x: i32, y: i32) V {
    return simd.cols *% set16(e.a[i]) +% set16(e.at(i, x, y)) +% (simd.odd_row & set16(e.b[i]));
}

// Barycentrics of v1 and v2 for triangles whose doubled area fits int16: E / area,
// as a shift up to 15 bits and one Q15 multiply. Wraps outside the triangle.
const Barycentrics = struct {
    e1: V = undefined,
    e2: V = undefined,
    s1: V,
    s2: V,
    shift: V,
    scale: V,

    // At least one, so slivers that round to nothing still divide.
    fn wholeArea(e: *const EdgeSetup) i64 {
        return @max(1, e.area >> SUBPIXEL_BITS);
    }
    fn fits(e: *const EdgeSetup) bool {
        return wholeArea(e) < 32000;
    }
    fn init(e: *const EdgeSetup) Barycentrics {
        const area = wholeArea(e);
        var up: u5 = 0;
        while (up < 14 and area << (up + 1) < 32768) up += 1;
        return .{
            .s1 = set16(e.b[1] * VEC_ROWS),
            .s2 = set16(e.b[2] * VEC_ROWS),
            .shift = set16(@as(i64, 1) << up),
            .scale = set16(@divTrunc(1 << 29, area << up) - 1),
        };
    }
    inline fn begin(self: *Barycentrics, e: *const EdgeSetup, bx: i32, by: i32) void {
        self.e1 = edgeRow(e, 1, bx, by);
        self.e2 = edgeRow(e, 2, bx, by);
    }
    // The current vector's weights; steps to the next.
    inline fn next(self: *Barycentrics) TriLerp {
        const lerp = TriLerp{ .b1 = self.ratio(self.e1), .b2 = self.ratio(self.e2) };
        self.e1 +%= self.s1;
        self.e2 +%= self.s2;
        return lerp;
    }
    inline fn ratio(self: *const Barycentrics, e: V) V {
        const b = mulq15(simd.max(e, zero) *% self.shift, self.scale);
        return b +| b;
    }
};

// Columns of the 8-wide block at `bx` that an earlier block already drew.
inline fn drawnColumns(skip: i32) V {
    return simd.gt(set16(skip), simd.cols);
}

// ---- Texture ----
// Bilinear filter for the live lanes: r, g, b in Q8.7. Texel channels stay in the
// classic 0x00RR00BB / 0x00GG layout, so one int16 lerp filters two channels.
inline fn sampleBilinear(level: *const tex.PackedTextureLevel, u: V, v: V, base_u: i32, base_v: i32, live: u32) [3]V {
    var top: [LANES]u64 = undefined;
    var bot: [LANES]u64 = undefined;
    const tx: [LANES]i16 = shr(u, 8) +% set16(base_u);
    const ty: [LANES]i16 = shr(v, 8) +% set16(base_v);
    const stride = level.w + 1;
    const xm = level.w - 1;
    const ym = level.h - 1;
    var m = live;
    while (m != 0) : (m &= m - 1) {
        const k = @ctz(m);
        const x = tx[k] & xm;
        const y: i32 = ty[k];
        top[k] = @bitCast(level.rgb_wrap[@intCast((y & ym) * stride + x)..][0..2].*);
        bot[k] = @bitCast(level.rgb_wrap[@intCast(((y + 1) & ym) * stride + x)..][0..2].*);
    }
    const t: [4]V32 = @bitCast(top);
    const b: [4]V32 = @bitCast(bot);
    const byte = set16(0xff);
    const fu = shl(u & byte, 7);
    const fv = shl(v & byte, 7);
    var rb: [2]V = undefined;
    var ga: [2]V = undefined;
    inline for (0..2) |half| {
        const c00 = simd.evens(t[2 * half], t[2 * half + 1]);
        const c10 = simd.odds(t[2 * half], t[2 * half + 1]);
        const c01 = simd.evens(b[2 * half], b[2 * half + 1]);
        const c11 = simd.odds(b[2 * half], b[2 * half + 1]);
        const wu = if (half == 0) simd.interleaveLower(fu, fu) else simd.interleaveUpper(fu, fu);
        const wv = if (half == 0) simd.interleaveLower(fv, fv) else simd.interleaveUpper(fv, fv);
        rb[half] = lerp16(lerp16(redBlue(c00), redBlue(c10), wu), lerp16(redBlue(c01), redBlue(c11), wu), wv);
        ga[half] = lerp16(lerp16(green(c00), green(c10), wu), lerp16(green(c01), green(c11), wu), wv);
    }
    return .{ simd.odds(rb[0], rb[1]), simd.evens(ga[0], ga[1]), simd.evens(rb[0], rb[1]) };
}
inline fn lerp16(a: V, b: V, t: V) V {
    return a +% mulq15(b -% a, t);
}
inline fn redBlue(c: V32) V {
    return shl(@as(V, @bitCast(c & @as(V32, @splat(0x00ff00ff)))), 7);
}
inline fn green(c: V32) V {
    return @bitCast(shr(@as(simd.U, @bitCast(c & @as(V32, @splat(0xff00ff00)))), 1));
}

// ---- Shadow ----
// The 3x3 PCF of sampleShadowCompareBilinear. `s`, `t` are 8.8 texels with the
// half-texel offset already applied, `recv` is the biased receiver depth.
// Returns visibility in Q15.
inline fn sampleShadow(map: [*]const ShadowDepth, size: i32, s: V, t: V, recv: V, base_s: i32, base_t: i32, live: u32) V {
    var rows: [3][LANES]u64 = undefined;
    const last = set16(size - 4);
    const sx: [LANES]i16 = simd.min(simd.max(shr(s, 8) +% set16(base_s), zero), last);
    const sy: [LANES]i16 = simd.min(simd.max(shr(t, 8) +% set16(base_t), zero), last);
    const stride: usize = @intCast(size);
    var m = live;
    while (m != 0) : (m &= m - 1) {
        const k = @ctz(m);
        const p = map + @as(usize, @intCast(sy[k])) * stride + @as(usize, @intCast(sx[k]));
        inline for (0..3) |r| rows[r][k] = @bitCast(p[r * stride ..][0..4].*);
    }
    const one = set16(8191);
    const byte = set16(0xff);
    const cw2 = shl(s & byte, 5);
    const cw0 = one -% cw2;
    const rw2 = shl(t & byte, 7);
    const rw0 = set16(32767) -% rw2;
    var sum: [3]V = undefined;
    inline for (0..3) |r| {
        const q: [4]V = @bitCast(rows[r]);
        const e0 = simd.evens(q[0], q[1]);
        const e1 = simd.evens(q[2], q[3]);
        const c0 = simd.evens(e0, e1);
        const c1 = simd.evens(simd.odds(q[0], q[1]), simd.odds(q[2], q[3]));
        const c2 = simd.odds(e0, e1);
        sum[r] = (simd.leU16(recv, c0) & cw0) +% (simd.leU16(recv, c1) & one) +% (simd.leU16(recv, c2) & cw2);
    }
    return mulq15(sum[0], rw0) +% sum[1] +% mulq15(sum[2], rw2);
}

// ---- Per-triangle state ----
const Draw = struct {
    target: *const FixedTarget,
    light: *const FixedLighting,
    fp: draw.TextureFootprint = undefined, // when textured
    tap_u: [4]i16 = undefined, // first fp.taps, when more than one
    tap_v: [4]i16 = undefined,
    textured: bool,
    blend: bool,
    has_shadow: bool,
    depth_write: bool,
    swap_rb: bool,
};

// ---- The handoff ----
// Everything the int16 shader needs at the handoff points. Light and half vectors
// are normalized here, in float, and only interpolated afterwards.
const Handoff = struct {
    rgb: [3]Points,
    a: Points,
    u: Points,
    v: Points,
    n: [3]Points,
    l: [3]Points,
    h: [3]Points,
    cone: Points,
    atten: Points,
    s: Points,
    t: Points,
    recv: Points,
    base_u: i32,
    base_v: i32,
    base_s: i32,
    base_t: i32,
    lit: bool,

    // Coordinates are rebased to the first point's texel, so 8.8 spans any
    // texture size and any amount of wrapping.
    inline fn rebase(a: F4, base: *i32) F4 {
        @setFloatMode(.optimized);
        const f = @floor(a[0]);
        base.* = @intFromFloat(f);
        return (a - splat4(f)) * splat4(TEXEL);
    }

    // `at` holds the vertex attributes at the points (perspective already divided out).
    fn convert(out: *Handoff, dr: *const Draw, at: *const AttrPoints) void {
        @setFloatMode(.optimized);
        const half = splat4(0.5);
        const one = splat4(1.0);
        const n = [3]F4{ at.get(.nx), at.get(.ny), at.get(.nz) };
        out.rgb[0], out.rgb[1] = convertPair(at.get(.r) * splat4(Q15), at.get(.g) * splat4(Q15), 0.0, Q15);
        out.rgb[2], out.a = convertPair(at.get(.b) * splat4(Q15), at.get(.a) * splat4(Q15), 0.0, Q15);
        out.n[0], out.n[1] = convertPair(n[0] * splat4(NORMAL), n[1] * splat4(NORMAL), -16383.0, 16383.0);
        out.n[2], _ = convertPair(n[2] * splat4(NORMAL), half, -16383.0, 16383.0);
        if (dr.textured) {
            const u = rebase(at.get(.u) * splat4(@floatFromInt(dr.fp.level.w)) - half, &out.base_u);
            const v = rebase(at.get(.v) * splat4(@floatFromInt(dr.fp.level.h)) - half, &out.base_v);
            out.u, out.v = convertPair(u, v, -16383.0, 16383.0);
        }
        out.lit = false;
        if (!config.ENABLE_PHONG_SHADING) return;

        const light = dr.light;
        const tiny = splat4(1e-12);
        const eye = [3]F4{ at.get(.ex), at.get(.ey), at.get(.ez) };
        var l = splatVec3(light.light_dir);
        var cone = one;
        var atten = one;
        if (light.use_spotlight) {
            const pos = splatVec3(light.light_pos);
            inline for (0..3) |i| l[i] = pos[i] - eye[i];
            const l2 = dot4(l, l);
            const il = rsqrt4(draw.max4(l2, tiny));
            inline for (0..3) |i| l[i] *= il;
            const toward = dot4(l, splatVec3(light.spot_dir.neg()));
            cone = (toward - splat4(light.spot_outer_cos)) * splat4(1.0 / (light.spot_inner_cos - light.spot_outer_cos));
            atten = splat4(3.5) / (one + splat4(0.004) * l2);
        }
        // Wholly outside the cone or facing away: no shadow map, half vector or specular.
        const none = splat4(0.0);
        if (!@reduce(.Or, cone > none) or !@reduce(.Or, dot4(n, l) > none)) return;
        out.lit = true;

        const iv = rsqrt4(draw.max4(dot4(eye, eye), tiny)); // eye at origin
        var h: [3]F4 = undefined;
        inline for (0..3) |i| h[i] = l[i] - eye[i] * iv;
        const ih = rsqrt4(draw.max4(dot4(h, h), tiny)) * splat4(Q14);
        inline for (0..3) |i| {
            out.l[i], out.h[i] = convertPair(l[i] * splat4(Q14), h[i] * ih, -Q14, Q14);
        }
        out.cone, out.atten = convertPair(draw.min4(cone, splat4(3.9)) * splat4(Q12), atten * splat4(Q13), -16383.0, 32767.0);
        if (dr.has_shadow) {
            const size1 = splat4(@floatFromInt(light.shadow_size - 1));
            const iq = one / draw.max4(at.get(.sq), splat4(1e-6));
            const s = rebase(at.get(.ss) * iq * size1 - half, &out.base_s);
            const t = rebase(at.get(.st) * iq * size1 - half, &out.base_t);
            out.s, out.t = convertPair(s, t, -16383.0, 16383.0);
            // Receiver bias is subtracted once here instead of added to nine map
            // samples per pixel.
            out.recv = convertU16(at.get(.sr) * iq * splat4(65535.0) - splat4(@floatFromInt(config.SHADOW_DEPTH_BIAS_U16)));
        }
    }
};

// ---- int16 shading ----
// Interpolant values for one block or triangle, then one vector at a time.
fn Interpolants(comptime Lerp: type) type {
    return struct {
        rgb: [3]Lerp.Value,
        a: Lerp.Value,
        u: Lerp.Value,
        v: Lerp.Value,
        n: [3]Lerp.Value,
        l: [3]Lerp.Value,
        h: [3]Lerp.Value,
        cone: Lerp.Value,
        atten: Lerp.Value,
        s: Lerp.Value,
        t: Lerp.Value,
        recv: Lerp.Value,

        inline fn load(self: *@This(), lerp: *const Lerp, dr: *const Draw, h: *const Handoff) void {
            inline for (0..3) |i| self.rgb[i] = lerp.make(h.rgb[i]);
            inline for (0..3) |i| self.n[i] = lerp.make(h.n[i]);
            if (dr.blend) self.a = lerp.make(h.a);
            if (dr.textured) {
                self.u = lerp.make(h.u);
                self.v = lerp.make(h.v);
            }
            if (!h.lit) return;
            inline for (0..3) |i| self.l[i] = lerp.make(h.l[i]);
            inline for (0..3) |i| self.h[i] = lerp.make(h.h[i]);
            self.cone = lerp.make(h.cone);
            self.atten = lerp.make(h.atten);
            if (dr.has_shadow) {
                self.s = lerp.make(h.s);
                self.t = lerp.make(h.t);
                self.recv = lerp.make(h.recv);
            }
        }
    };
}

// One vector of pixels that passed coverage and the depth test.
const Pixels = struct {
    z: V,
    live: V,
    bits: u32, // laneBits(live)
    x: i32,
    y: i32,
    both: bool, // the vector's second row exists

    // Null when no lane is live.
    inline fn init(t: *const FixedTarget, dead: V, z: V, x: i32, y: i32, both: bool) ?Pixels {
        const p: [*]const i16 = @ptrCast(t.depth + t.index(x, y));
        const old = simd.load16(p, if (both) p + @as(usize, @intCast(t.width)) else p);
        const hidden = simd.leU16(old, z);
        const live = ~(dead | hidden | if (both) zero else simd.odd_row);
        const bits = simd.laneBits(live);
        return if (bits == 0) null else .{ .z = z, .live = live, .bits = bits, .x = x, .y = y, .both = both };
    }
};

inline fn dot16(a: [3]V, b: [3]V) V {
    return mulq15(a[0], b[0]) +| mulq15(a[1], b[1]) +| mulq15(a[2], b[2]);
}

inline fn shadeVector(comptime Lerp: type, dr: *const Draw, h: *const Handoff, lerp: *const Lerp, sf: *const Interpolants(Lerp), px: Pixels) void {
    const target = dr.target;

    // Albedo, Q8.7.
    var c: [3]V = @splat(set16(255 << 7));
    if (dr.textured) {
        const u = lerp.at(sf.u);
        const v = lerp.at(sf.v);
        if (dr.fp.taps <= 1) {
            c = sampleBilinear(dr.fp.level, u, v, h.base_u, h.base_v, px.bits);
        } else {
            const taps: usize = @intCast(dr.fp.taps);
            const share = set16(@divTrunc(32768 + @divTrunc(dr.fp.taps, 2), dr.fp.taps));
            c = @splat(zero);
            for (dr.tap_u[0..taps], dr.tap_v[0..taps]) |du, dv| {
                const s = sampleBilinear(dr.fp.level, u +% set16(du), v +% set16(dv), h.base_u, h.base_v, px.bits);
                inline for (0..3) |i| c[i] +%= mulq15(s[i], share);
            }
        }
    }
    inline for (0..3) |i| c[i] = mulq15(c[i], lerp.at(sf.rgb[i]));

    // Unit normal, Q15. Interpolated length falls short of one, and x^48 magnifies
    // that, so renormalize: 1/sqrt(1-e) = 1 + e/2 + 3e^2/8 + 5e^3/16.
    var n: [3]V = @splat(zero);
    if (h.lit or dr.depth_write) {
        inline for (0..3) |i| n[i] = shl(lerp.at(sf.n[i]), 2);
        const e = simd.max(set16(FIXED_NORMAL_ONE) -% dot16(n, n), zero);
        var k = set16(12288) +% mulq15(e, set16(10240));
        k = mulq15(e, set16(16384) +% mulq15(e, k));
        inline for (0..3) |i| n[i] +|= mulq15(n[i], k);
    }

    // Phong. Light scale and diffuse are Q13 (they reach 3.5); colour leaves as
    // Q10.5 so specular can overshoot 255 before the clamp.
    var diffuse = set16(@intFromFloat(0.35 * Q13));
    var spec = zero;
    if (h.lit) {
        const cone = simd.min(simd.max(lerp.at(sf.cone), zero), set16(Q12 - 1));
        var scale = mulq15(shl(cone, 3), lerp.at(sf.atten));
        var ndotl = simd.max(dot16(n, .{ lerp.at(sf.l[0]), lerp.at(sf.l[1]), lerp.at(sf.l[2]) }), zero); // Q14
        if (dr.has_shadow) {
            const need = simd.laneBits(px.live & simd.gt(scale, zero) & simd.gt(ndotl, zero));
            if (need != 0) {
                scale = mulq15(scale, sampleShadow(dr.light.shadow_depth.?, dr.light.shadow_size, lerp.at(sf.s), lerp.at(sf.t), lerp.at(sf.recv), h.base_s, h.base_t, need));
            }
        }
        ndotl = ndotl +| ndotl; // Q15
        diffuse +%= mulq15(mulq15(ndotl, scale), set16(@intFromFloat(0.8 * Q15)));
        var sd = simd.max(dot16(n, .{ lerp.at(sf.h[0]), lerp.at(sf.h[1]), lerp.at(sf.h[2]) }), zero);
        sd = sd +| sd;
        const sd2 = mulq15(sd, sd);
        const sd4 = mulq15(sd2, sd2);
        const sd8 = mulq15(sd4, sd4);
        const sd16 = mulq15(sd8, sd8);
        const sd32 = mulq15(sd16, sd16);
        // 150 * scale in Q10.5: 150 * 32 * 2^15 / 2^13 = 19200.
        spec = mulq15(mulq15(sd32, sd16), mulq15(scale, set16(19200))) & simd.gt(ndotl, zero);
    }
    inline for (0..3) |i| c[i] = simd.min(mulq15(c[i], diffuse) +| spec, set16(255 << 5));

    // Blend and write.
    const row0 = target.pixelRow(px.x, px.y);
    const row1 = if (px.both) row0 + @as(usize, @intCast(@divTrunc(target.pitch, 4))) else row0;
    const pix = [2][*]u32{ row0, simd.upperHalf(row0, row1) };
    const old = [2]V{ @bitCast(pix[0][0 .. LANES / 2].*), @bitCast(pix[1][0 .. LANES / 2].*) };
    if (dr.blend) {
        const byte = set16(0xff);
        const gb = simd.evens(old[0], old[1]);
        var dst = [3]V{ simd.odds(old[0], old[1]) & byte, shr(gb, 8) & byte, gb & byte };
        if (dr.swap_rb) std.mem.swap(V, &dst[0], &dst[2]);
        const a = lerp.at(sf.a);
        inline for (0..3) |i| c[i] = lerp16(shl(dst[i], 5), c[i], a);
    }
    inline for (0..3) |i| c[i] = shr(c[i], 5);
    if (dr.swap_rb) std.mem.swap(V, &c[0], &c[2]);
    const lo = c[2] | shl(c[1], 8);
    const hi = c[0] | set16(0xff00);
    pix[0][0 .. LANES / 2].* = @bitCast(simd.select(simd.interleaveLower(px.live, px.live), simd.interleaveLower(lo, hi), old[0]));
    if (px.both) pix[1][0 .. LANES / 2].* = @bitCast(simd.select(simd.interleaveUpper(px.live, px.live), simd.interleaveUpper(lo, hi), old[1]));

    if (dr.depth_write) {
        const at = target.index(px.x, px.y);
        const at1 = if (px.both) at + @as(usize, @intCast(target.width)) else at;
        const depth: [*]i16 = @ptrCast(target.depth);
        simd.blend16(px.live, px.z, depth + at, depth + at1, px.both);
        inline for (0..3) |i| {
            const plane = target.normal + i * target.planeSize();
            simd.blend16(px.live, n[i], plane + at, plane + at1, px.both);
        }
    }
}

// ---- Block walker ----
// Visits every block with visible pixels, then each vector with live lanes:
//     while (walk.nextBlock()) while (walk.nextPixels()) |px| ...
// Attribute planes are premultiplied by 1/w and anchored at v0. Gradients come
// from differences, so nothing cancels far from the origin.
const BlockWalker = struct {
    target: *const FixedTarget,
    edges: *const EdgeSetup,
    rect: Rect,
    x_tile_max: i32,
    // Planes: value at v0, change per pixel. `q` is 1/w itself.
    base: [ATTR_COUNT]f32,
    dx: [ATTR_COUNT]f32,
    dy: [ATTR_COUNT]f32,
    x0: f32,
    y0: f32,
    q0: f32,
    qx: f32,
    qy: f32,
    q_least: f32,
    // Current row of blocks.
    by: i32,
    bh: i32 = 0,
    split: usize = undefined,
    rows: i32 = undefined,
    narrow: bool = undefined,
    oy: f32 = undefined, // block origin relative to v0
    // Current block.
    first: i32,
    bx: i32 = undefined,
    j: i32 = undefined,
    ox: f32 = undefined,
    cx: F4 = undefined, // corner offsets, and 1 / (1/w) at each corner
    cy: F4 = undefined,
    w: F4 = undefined,
    cov: Coverage = undefined,
    col_dead: V = undefined,
    lerp: BlockLerp = undefined,
    depth: BlockLerp.Value = undefined,

    inline fn init(target: *const FixedTarget, edges: *const EdgeSetup, v0: *const VertexVaryings, v1: *const VertexVaryings, v2: *const VertexVaryings, setup: *const RasterTriangleSetup, rect: Rect, x_tile_max: i32) BlockWalker {
        const inv_area = -1.0 / setup.area;
        const gx1 = setup.A1 * inv_area;
        const gy1 = setup.B1 * inv_area;
        const gx2 = setup.A2 * inv_area;
        const gy2 = setup.B2 * inv_area;
        const All = @Vector(ATTR_COUNT, f32);
        const a0 = vertexAttrs(v0) * @as(All, @splat(v0.inv_w));
        const d1 = vertexAttrs(v1) * @as(All, @splat(v1.inv_w)) - a0;
        const d2 = vertexAttrs(v2) * @as(All, @splat(v2.inv_w)) - a0;
        return .{
            .target = target,
            .edges = edges,
            .rect = rect,
            .x_tile_max = x_tile_max,
            .base = a0,
            .dx = d1 * @as(All, @splat(gx1)) + d2 * @as(All, @splat(gx2)),
            .dy = d1 * @as(All, @splat(gy1)) + d2 * @as(All, @splat(gy2)),
            .x0 = v0.x,
            .y0 = v0.y,
            .q0 = v0.inv_w,
            .qx = (v1.inv_w - v0.inv_w) * gx1 + (v2.inv_w - v0.inv_w) * gx2,
            .qy = (v1.inv_w - v0.inv_w) * gy1 + (v2.inv_w - v0.inv_w) * gy2,
            .q_least = @min(v0.inv_w, v1.inv_w, v2.inv_w),
            .by = rect.y_min,
            .first = rect.x_max + 1,
        };
    }

    // Block height for this row of blocks, from how fast 1/w changes.
    fn beginRow(self: *BlockWalker) void {
        @setFloatMode(.optimized);
        const r = &self.rect;
        self.oy = @as(f32, @floatFromInt(self.by)) + 0.5 - self.y0;
        const q_row = self.q0 + self.qy * self.oy;
        const q_left = q_row + self.qx * (@as(f32, @floatFromInt(r.x_min)) + 0.5 - self.x0);
        const q_right = q_row + self.qx * (@as(f32, @floatFromInt(r.x_max)) + 0.5 - self.x0);
        const limit = MAX_W_CHANGE * @max(self.q_least, @min(q_left, q_right));
        self.bh = BLOCK_H;
        self.split = 0;
        while (self.split < 2 and (@abs(self.qy) * @as(f32, @floatFromInt(self.bh)) > limit or r.y_max - self.by < self.bh >> 1)) {
            self.bh >>= 1;
            self.split += 1;
        }
        self.rows = @min(self.bh, r.y_max - self.by + 1);
        self.narrow = @abs(self.qx) * BLOCK_W > limit;
        self.first = r.x_min;
    }

    inline fn nextBlock(self: *BlockWalker) bool {
        @setFloatMode(.optimized);
        while (true) {
            if (self.first > self.rect.x_max) {
                self.by += self.bh;
                if (self.by > self.rect.y_max) return false;
                self.beginRow();
            }
            const first = self.first;
            const span: i32 = if (self.narrow or self.rect.x_max - first < 4) 4 else 8;
            self.first += span;
            // Keep all 8 columns inside the tile: its neighbours belong to other
            // workers.
            self.bx = @min(first, self.x_tile_max - (BLOCK_W - 1));
            if (!self.cov.begin(self.edges, self.bx, self.by, self.rows)) continue;
            const skip = first - self.bx;
            const col = simd.cols -% set16(skip);
            self.col_dead = drawnColumns(skip) | simd.gt(col, set16(span - 1));
            self.lerp.fx = if (span == 8) shl(col, 12) else shl(col, 13);

            self.ox = @as(f32, @floatFromInt(first)) + 0.5 - self.x0;
            self.cx = F4{ 0, 1, 0, 1 } * splat4(@floatFromInt(span));
            self.cy = F4{ 0, 0, 1, 1 } * splat4(@floatFromInt(self.bh));
            self.w = splat4(1.0) / draw.max4(self.plane(self.q0, self.qx, self.qy), splat4(0.5 * self.q_least));
            self.depth = self.lerp.make(convertU16(self.w * splat4(FIXED_DEPTH_SCALE)));
            self.j = 0;
            return true;
        }
    }

    inline fn nextPixels(self: *BlockWalker) ?Pixels {
        while (self.j < self.rows) {
            const j = self.j;
            const y = self.by + j;
            self.j += VEC_ROWS;
            const dead = self.cov.next(self.edges, self.bx, y) | self.col_dead;
            self.lerp.fy = row_fraction[self.split][@intCast(j * BLOCK_W)..][0..LANES].*;
            const both = VEC_ROWS == 1 or j + 1 < self.rows;
            if (Pixels.init(self.target, dead, self.lerp.at(self.depth), self.bx, y, both)) |px| return px;
        }
        return null;
    }

    inline fn plane(self: *const BlockWalker, base: f32, dx: f32, dy: f32) F4 {
        @setFloatMode(.optimized);
        const origin = splat4(base + dx * self.ox + dy * self.oy);
        return la.mulAdd(F4, splat4(dx), self.cx, la.mulAdd(F4, splat4(dy), self.cy, origin));
    }
    // An attribute at the current block's corners.
    inline fn attr(self: *const BlockWalker, comptime k: Attr) F4 {
        @setFloatMode(.optimized);
        const i = @intFromEnum(k);
        return self.plane(self.base[i], self.dx[i], self.dy[i]) * self.w;
    }
};

// Lit triangle, clipped to an inclusive tile rect at least 8 pixels wide.
pub fn drawTriangleFixed(target: *const FixedTarget, light: *const FixedLighting, v0: *const VertexVaryings, v1: *const VertexVaryings, v2: *const VertexVaryings, setup: *const RasterTriangleSetup, texture: ?*const tex.PackedTexture, tile: Rect, depth_write: bool) void {
    @setFloatMode(.optimized);
    const r = tile.clipped(setup.x_min, setup.x_max, setup.y_min, setup.y_max) orelse return;
    const edges = EdgeSetup.init(v0, v1, v2) orelse return;

    var dr = Draw{
        .target = target,
        .light = light,
        .textured = texture != null and texture.?.levels.len != 0,
        .blend = setup.is_opaque == 0,
        .has_shadow = light.shadow_depth != null and light.shadow_size > 0,
        .depth_write = depth_write,
        .swap_rb = target.format.Rshift == 0, // web canvas order
    };
    if (dr.textured) {
        dr.fp = draw.selectTextureFootprint(texture.?, setup, v0, v1, v2, r.x_min, r.x_max, r.y_min, r.y_max);
        const taps: f32 = @floatFromInt(dr.fp.taps);
        if (dr.fp.taps > 1) for (0..@intCast(dr.fp.taps)) |i| {
            const t = (@as(f32, @floatFromInt(i)) + 0.5) / taps - 0.5;
            dr.tap_u[i] = @truncate(simd.roundInt(dr.fp.axis_u * t * @as(f32, @floatFromInt(dr.fp.level.w)) * TEXEL));
            dr.tap_v[i] = @truncate(simd.roundInt(dr.fp.axis_v * t * @as(f32, @floatFromInt(dr.fp.level.h)) * TEXEL));
        };
    }

    // Small triangles hand off at the vertices. That needs the edge values
    // themselves in int16 (area under 256 px) and little enough perspective that
    // a linear blend is as good as a divided one.
    const q_least = @min(v0.inv_w, v1.inv_w, v2.inv_w);
    const q_most = @max(v0.inv_w, v1.inv_w, v2.inv_w);
    if (Barycentrics.fits(&edges) and q_most <= q_least * (1.0 + MAX_W_CHANGE)) {
        drawSmallTriangle(&dr, &edges, v0, v1, v2, r, tile.x_max);
    } else {
        drawLargeTriangle(&dr, &edges, v0, v1, v2, setup, r, tile.x_max);
    }
}

fn drawSmallTriangle(dr: *const Draw, edges: *const EdgeSetup, v0: *const VertexVaryings, v1: *const VertexVaryings, v2: *const VertexVaryings, r: Rect, x_tile_max: i32) void {
    @setFloatMode(.optimized);
    var h: Handoff = undefined;
    var sf: Interpolants(TriLerp) = undefined;
    var loaded = false;
    var bary = Barycentrics.init(edges);
    var lerp: TriLerp = undefined;
    const depth = lerp.make(convertU16(splat4(FIXED_DEPTH_SCALE) / F4{ v0.inv_w, v1.inv_w, v2.inv_w, v2.inv_w }));

    var by = r.y_min;
    while (by <= r.y_max) : (by += BLOCK_H) {
        const rows = @min(BLOCK_H, r.y_max - by + 1);
        var first = r.x_min;
        while (first <= r.x_max) : (first += BLOCK_W) {
            const bx = @min(first, x_tile_max - (BLOCK_W - 1));
            var cov: Coverage = undefined;
            if (!cov.begin(edges, bx, by, rows)) continue;
            const col_dead = drawnColumns(first - bx);
            bary.begin(edges, bx, by);
            var j: i32 = 0;
            while (j < rows) : (j += VEC_ROWS) {
                const dead = cov.next(edges, bx, by + j) | col_dead;
                lerp = bary.next();
                const both = VEC_ROWS == 1 or j + 1 < rows;
                const px = Pixels.init(dr.target, dead, lerp.at(depth), bx, by + j, both) orelse continue;
                if (!loaded) {
                    var at: AttrPoints = undefined;
                    inline for (comptime std.enums.values(Attr)) |k| {
                        const f = @tagName(k);
                        at.set(k, .{ @field(v0, f), @field(v1, f), @field(v2, f), @field(v2, f) });
                    }
                    h.convert(dr, &at);
                    sf.load(&lerp, dr, &h);
                    loaded = true;
                }
                shadeVector(TriLerp, dr, &h, &lerp, &sf, px);
            }
        }
    }
}

// Hands off at block corners.
fn drawLargeTriangle(dr: *const Draw, edges: *const EdgeSetup, v0: *const VertexVaryings, v1: *const VertexVaryings, v2: *const VertexVaryings, setup: *const RasterTriangleSetup, r: Rect, x_tile_max: i32) void {
    @setFloatMode(.optimized);
    var h: Handoff = undefined;
    var sf: Interpolants(BlockLerp) = undefined;
    var walk = BlockWalker.init(dr.target, edges, v0, v1, v2, setup, r, x_tile_max);
    while (walk.nextBlock()) {
        var loaded = false;
        while (walk.nextPixels()) |px| {
            if (!loaded) {
                var at: AttrPoints = undefined;
                inline for (comptime std.enums.values(Attr)) |k| at.set(k, walk.attr(k));
                h.convert(dr, &at);
                sf.load(&walk.lerp, dr, &h);
                loaded = true;
            }
            shadeVector(BlockLerp, dr, &h, &walk.lerp, &sf, px);
        }
    }
}

// Volumetric spotlight cone, added over the lit image; depth-tested, no depth write.
pub fn drawConeFixed(target: *const FixedTarget, cone: *const buffers.LuminaireConeBuffer, light_pos: Vec3, spot_dir: Vec3, tile: Rect) void {
    @setFloatMode(.optimized);
    const pos = splatVec3(light_pos);
    const axis = splatVec3(spot_dir.normalized());
    const keep: V32 = @splat(target.format.Rmask | target.format.Gmask | target.format.Bmask);
    for (cone.tris.slice()) |*tri| {
        const setup = &tri.setup;
        const corner = tri.corners(cone.vertices.ptr());
        const r = tile.clipped(setup.x_min, setup.x_max, setup.y_min, setup.y_max) orelse continue;
        const edges = EdgeSetup.init(corner[0], corner[1], corner[2]) orelse continue;
        var walk = BlockWalker.init(target, &edges, corner[0], corner[1], corner[2], setup, r, tile.x_max);
        while (walk.nextBlock()) {
            var glow: BlockLerp.Value = undefined;
            var loaded = false;
            while (walk.nextPixels()) |px| {
                if (!loaded) {
                    glow = walk.lerp.make(coneGlow(&walk, pos, axis));
                    loaded = true;
                }
                // Same add on every channel: replicate to bytes, saturate.
                var v = shr(simd.max(walk.lerp.at(glow), zero), 5) & px.live;
                v |= shl(v, 8);
                const row0 = target.pixelRow(px.x, px.y);
                const row1 = if (px.both) row0 + @as(usize, @intCast(@divTrunc(target.pitch, 4))) else row0;
                addBytes(row0, simd.interleaveLower(v, v), keep);
                if (px.both) addBytes(simd.upperHalf(row0, row1), simd.interleaveUpper(v, v), keep);
            }
        }
    }
}

// Brightness is smooth, so the whole falloff is evaluated at the corners and only
// its result (Q10.5) is interpolated.
inline fn coneGlow(walk: *const BlockWalker, pos: [3]F4, axis: [3]F4) Points {
    @setFloatMode(.optimized);
    const cone_len = 4.5;
    const n = [3]F4{ walk.attr(.nx), walk.attr(.ny), walk.attr(.nz) };
    const p = [3]F4{ walk.attr(.ex), walk.attr(.ey), walk.attr(.ez) };
    const along = clamp4(dot4(.{ p[0] - pos[0], p[1] - pos[1], p[2] - pos[2] }, axis) / splat4(cone_len), 0.0, 1.0);
    const len2 = draw.max4(dot4(n, n) * dot4(p, p), splat4(1e-12));
    const edge = draw.min4(splat4(1.0), @abs(dot4(n, p)) / (@sqrt(len2) * splat4(0.45)));
    const falloff = splat4(0.5) + splat4(0.5) * @cos(splat4(std.math.pi) * along);
    const glow = splat4(255.0 * 32.0 * 0.22) * falloff * edge * edge * (splat4(3.0) - splat4(2.0) * edge);
    const out, _ = convertPair(glow, glow, 0.0, 16383.0);
    return out;
}

inline fn addBytes(p: [*]u32, v: V, keep: V32) void {
    const Bytes = @Vector(LANES * 2, u8);
    const add: Bytes = @bitCast(@as(V32, @bitCast(v)) & keep);
    p[0 .. LANES / 2].* = @bitCast(@as(Bytes, @bitCast(p[0 .. LANES / 2].*)) +| add);
}

// ---- Shadow map ----
// Twin of drawShadowTriangleStrip; both write the same 16-bit shadow map.
pub fn drawShadowTriangleFixed(shadow_depth: [*]ShadowDepth, shadow_size: i32, v0: *const ShadowVertex, v1: *const ShadowVertex, v2: *const ShadowVertex, tile: Rect, screendoor_mask: i32) void {
    @setFloatMode(.optimized);
    const r = tile.clipped(
        @intFromFloat(@floor(@min(v0.x, v1.x, v2.x))),
        @intFromFloat(@ceil(@max(v0.x, v1.x, v2.x))),
        @intFromFloat(@floor(@min(v0.y, v1.y, v2.y))),
        @intFromFloat(@ceil(@max(v0.y, v1.y, v2.y))),
    ) orelse return;
    const edges = EdgeSetup.init(v0, v1, v2) orelse return;

    // Depth is linear in screen space here, so either handoff is exact.
    const small = Barycentrics.fits(&edges);
    var tri: TriLerp = undefined;
    var tri_z: TriLerp.Value = undefined;
    var bary: Barycentrics = undefined;
    var zx: f32 = undefined;
    var zy: f32 = undefined;
    if (small) {
        bary = .init(&edges);
        tri_z = tri.make(convertU16(F4{ v0.z, v1.z, v2.z, v2.z } * splat4(65535.0)));
    } else {
        const area = (v1.x - v0.x) * (v2.y - v0.y) - (v1.y - v0.y) * (v2.x - v0.x);
        if (area == 0.0) return;
        const d1 = (v1.z - v0.z) * 65535.0 / area;
        const d2 = (v2.z - v0.z) * 65535.0 / area;
        zx = d1 * (v2.y - v0.y) - d2 * (v1.y - v0.y);
        zy = d2 * (v1.x - v0.x) - d1 * (v2.x - v0.x);
    }

    const stride: usize = @intCast(shadow_size);
    var by = r.y_min;
    while (by <= r.y_max) : (by += BLOCK_H) {
        const rows = @min(BLOCK_H, r.y_max - by + 1);
        var first = r.x_min;
        while (first <= r.x_max) : (first += BLOCK_W) {
            const bx = @min(first, tile.x_max - (BLOCK_W - 1));
            var cov: Coverage = undefined;
            if (!cov.begin(&edges, bx, by, rows)) continue;
            const col_dead = drawnColumns(first - bx);
            var block: BlockLerp = undefined;
            var block_z: BlockLerp.Value = undefined;
            if (small) {
                bary.begin(&edges, bx, by);
            } else {
                const z = v0.z * 65535.0 + zx * (@as(f32, @floatFromInt(bx)) + 0.5 - v0.x) + zy * (@as(f32, @floatFromInt(by)) + 0.5 - v0.y);
                block.fx = shl(simd.cols, 12);
                block_z = block.make(convertU16(splat4(z) + F4{ 0, 8, 0, 8 } * splat4(zx) + F4{ 0, 0, 8, 8 } * splat4(zy)));
            }
            var j: i32 = 0;
            while (j < rows) : (j += VEC_ROWS) {
                const y = by + j;
                var dead = cov.next(&edges, bx, y) | col_dead;
                var z: V = undefined;
                if (small) {
                    tri = bary.next();
                    z = tri.at(tri_z);
                } else {
                    block.fy = row_fraction[0][@intCast(j * BLOCK_W)..][0..LANES].*;
                    z = block.at(block_z);
                }
                if (screendoor_mask >= 0) {
                    const holes = &stipple[@intCast(screendoor_mask & 7)];
                    const x: usize = @intCast(bx & 3);
                    dead |= simd.load16(holes[@intCast(y & 3)][x..].ptr, holes[@intCast((y + 1) & 3)][x..].ptr);
                }
                const both = VEC_ROWS == 1 or j + 1 < rows;
                const row0: [*]i16 = @ptrCast(shadow_depth + @as(usize, @intCast(y)) * stride + @as(usize, @intCast(bx)));
                const row1 = if (both) row0 + stride else row0;
                // Dead lanes become the far value, which the min ignores.
                const nearest = @min(@as(simd.U, @bitCast(simd.load16(row0, row1))), @as(simd.U, @bitCast(z | dead)));
                simd.store16(@bitCast(nearest), row0, row1, both);
            }
        }
    }
}

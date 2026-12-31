// texture — packed RGB textures with software mip chains + bilinear/anisotropic samplers.

const std = @import("std");
const platform = @import("platform.zig");
const pixel = @import("pixel.zig");
const la = @import("linalg.zig");
const Surface = platform.Surface;

pub const PackedTextureLevel = struct {
    w: i32 = 0,
    h: i32 = 0,
    rgb: []u32 = &.{}, // canonical 0x00RRGGBB
    // Same texels with column 0 repeated at the end of each row (stride w + 1), so
    // the fixed-point sampler reads a wrapped pair with one unaligned 64-bit load.
    rgb_wrap: []u32 = &.{},

    fn free(self: PackedTextureLevel, allocator: std.mem.Allocator) void {
        allocator.free(self.rgb);
        allocator.free(self.rgb_wrap);
    }
};

pub const PackedTexture = struct {
    levels: []PackedTextureLevel = &.{},
    allocator: std.mem.Allocator = undefined,

    pub fn deinit(self: *PackedTexture) void {
        for (self.levels) |level| level.free(self.allocator);
        self.allocator.free(self.levels);
    }
};

fn isPowerOfTwo(v: i32) bool {
    return v > 0 and std.math.isPowerOfTwo(v);
}

fn previousPowerOfTwo(v: i32) i32 {
    if (v <= 1) return 1;
    return std.math.floorPowerOfTwo(i32, v);
}

// Null-on-failure wrapper; the error-union builder below handles errdefer cleanup.
pub fn makePackedTexture(allocator: std.mem.Allocator, src: ?*Surface) ?*PackedTexture {
    const s = src orelse return null;
    if (s.pixels == null or s.format == null) return null;
    return buildPackedTexture(allocator, s) catch null;
}

fn buildPackedTexture(allocator: std.mem.Allocator, s: *Surface) !*PackedTexture {
    const fmt = s.format.?;

    const tex = try allocator.create(PackedTexture);
    errdefer allocator.destroy(tex);
    tex.* = .{ .allocator = allocator };

    var levels: std.ArrayList(PackedTextureLevel) = .empty;
    errdefer {
        for (levels.items) |level| level.free(allocator);
        levels.deinit(allocator);
    }

    // Unpack source into canonical 0x00RRGGBB.
    const src_w = s.w;
    const src_h = s.h;
    const src_w_u: usize = @intCast(src_w);
    const source_rgb = try allocator.alloc(u32, src_w_u * @as(usize, @intCast(src_h)));
    const bpp = fmt.BytesPerPixel;
    const bpp_u: usize = @intCast(bpp);
    const pitch: usize = @intCast(s.pitch);
    const base_pixels: [*]const u8 = @ptrCast(s.pixels.?);
    for (0..@intCast(src_h)) |y| {
        const row = base_pixels + y * pitch;
        for (0..src_w_u) |x| {
            const p = row + x * bpp_u;
            var px: u32 = 0;
            if (bpp == 4) {
                px = std.mem.readInt(u32, p[0..4], .little);
            } else if (bpp == 3) {
                px = @as(u32, p[0]) | (@as(u32, p[1]) << 8) | (@as(u32, p[2]) << 16);
            } else if (bpp == 2) {
                px = std.mem.readInt(u16, p[0..2], .little);
            } else {
                px = p[0];
            }
            const c = pixel.unpackRgbFast(px, fmt);
            source_rgb[y * src_w_u + x] = (@as(u32, c.r) << 16) | (@as(u32, c.g) << 8) | c.b;
        }
    }

    // Resample base to nearest power-of-two dims.
    var base = PackedTextureLevel{};
    base.w = if (isPowerOfTwo(src_w)) src_w else previousPowerOfTwo(src_w);
    base.h = if (isPowerOfTwo(src_h)) src_h else previousPowerOfTwo(src_h);
    if (base.w == src_w and base.h == src_h) {
        base.rgb = source_rgb;
    } else {
        errdefer allocator.free(source_rgb);
        base.rgb = try allocator.alloc(u32, @intCast(base.w * base.h));
        var by: i32 = 0;
        while (by < base.h) : (by += 1) {
            const sy = @min(src_h - 1, @as(i32, @intFromFloat((@as(f32, @floatFromInt(by)) + 0.5) * @as(f32, @floatFromInt(src_h)) / @as(f32, @floatFromInt(base.h)))));
            var bx: i32 = 0;
            while (bx < base.w) : (bx += 1) {
                const sx = @min(src_w - 1, @as(i32, @intFromFloat((@as(f32, @floatFromInt(bx)) + 0.5) * @as(f32, @floatFromInt(src_w)) / @as(f32, @floatFromInt(base.w)))));
                base.rgb[@intCast(by * base.w + bx)] = source_rgb[@intCast(sy * src_w + sx)];
            }
        }
        allocator.free(source_rgb);
    }

    {
        errdefer allocator.free(base.rgb);
        try levels.append(allocator, base);
    }

    while (levels.items[levels.items.len - 1].w > 1 or levels.items[levels.items.len - 1].h > 1) {
        const prev = levels.items[levels.items.len - 1];
        var next = PackedTextureLevel{};
        next.w = @max(1, prev.w >> 1);
        next.h = @max(1, prev.h >> 1);
        next.rgb = try allocator.alloc(u32, @intCast(next.w * next.h));
        var ny: i32 = 0;
        while (ny < next.h) : (ny += 1) {
            var nx: i32 = 0;
            while (nx < next.w) : (nx += 1) {
                var r: u32 = 0;
                var g: u32 = 0;
                var b: u32 = 0;
                var count: u32 = 0;
                for (0..2) |oy| {
                    const sy = @min(prev.h - 1, ny * 2 + @as(i32, @intCast(oy)));
                    for (0..2) |ox| {
                        const sx = @min(prev.w - 1, nx * 2 + @as(i32, @intCast(ox)));
                        const c = prev.rgb[@intCast(sy * prev.w + sx)];
                        r += (c >> 16) & 0xff;
                        g += (c >> 8) & 0xff;
                        b += c & 0xff;
                        count += 1;
                    }
                }
                next.rgb[@intCast(ny * next.w + nx)] = ((r / count) << 16) | ((g / count) << 8) | (b / count);
            }
        }
        {
            errdefer allocator.free(next.rgb);
            try levels.append(allocator, next);
        }
    }

    for (levels.items) |*level| {
        const w: usize = @intCast(level.w);
        const h: usize = @intCast(level.h);
        level.rgb_wrap = try allocator.alloc(u32, (w + 1) * h);
        for (0..h) |y| {
            const src = level.rgb[y * w ..][0..w];
            const dst = level.rgb_wrap[y * (w + 1) ..][0 .. w + 1];
            @memcpy(dst[0..w], src);
            dst[w] = src[0];
        }
    }

    tex.levels = try levels.toOwnedSlice(allocator);
    return tex;
}

// One bilinear tap as an *unrounded* RGB vector. Shared by the point and
// anisotropic samplers so the aniso path can accumulate taps in-register
// instead of round-tripping each tap through an integer pack.
pub inline fn sampleTextureBilinearRgb(level: *const PackedTextureLevel, u: f32, v: f32) @Vector(3, f32) {
    // .optimized enables FMA contraction (Zig defaults to strict).
    @setFloatMode(.optimized);
    const fx = u * @as(f32, @floatFromInt(level.w)) - 0.5;
    const fy = v * @as(f32, @floatFromInt(level.h)) - 0.5;
    const x0: i32 = @intFromFloat(@floor(fx));
    const y0: i32 = @intFromFloat(@floor(fy));
    const tx = fx - @as(f32, @floatFromInt(x0));
    const ty = fy - @as(f32, @floatFromInt(y0));
    const x1 = x0 + 1;
    const y1 = y0 + 1;

    const xm = level.w - 1;
    const ym = level.h - 1;
    const c00 = level.rgb[@intCast((y0 & ym) * level.w + (x0 & xm))];
    const c10 = level.rgb[@intCast((y0 & ym) * level.w + (x1 & xm))];
    const c01 = level.rgb[@intCast((y1 & ym) * level.w + (x0 & xm))];
    const c11 = level.rgb[@intCast((y1 & ym) * level.w + (x1 & xm))];

    // One (r,g,b) FMA chain over the 4 texels, not three scalar dot products.
    const s00: @Vector(3, f32) = @splat((1.0 - tx) * (1.0 - ty));
    const s10: @Vector(3, f32) = @splat(tx * (1.0 - ty));
    const s01: @Vector(3, f32) = @splat((1.0 - tx) * ty);
    const s11: @Vector(3, f32) = @splat(tx * ty);

    var acc = unpackRgbF32(c00) * s00;
    acc = la.mulAdd(@Vector(3, f32), unpackRgbF32(c10), s10, acc);
    acc = la.mulAdd(@Vector(3, f32), unpackRgbF32(c01), s01, acc);
    acc = la.mulAdd(@Vector(3, f32), unpackRgbF32(c11), s11, acc);
    return acc;
}

// Round an unrounded RGB vector to a packed 0x00RRGGBB pixel.
pub inline fn packTextureRgb(acc: @Vector(3, f32)) u32 {
    @setFloatMode(.optimized);
    const rounded = acc + @as(@Vector(3, f32), @splat(0.5));
    const r: u32 = @intFromFloat(rounded[0]);
    const g: u32 = @intFromFloat(rounded[1]);
    const b: u32 = @intFromFloat(rounded[2]);
    return (r << 16) | (g << 8) | b;
}

pub inline fn sampleTextureBilinear(level: *const PackedTextureLevel, u: f32, v: f32) u32 {
    return packTextureRgb(sampleTextureBilinearRgb(level, u, v));
}

inline fn unpackRgbF32(c: u32) @Vector(3, f32) {
    @setFloatMode(.optimized);
    return .{
        @floatFromInt((c >> 16) & 0xff),
        @floatFromInt((c >> 8) & 0xff),
        @floatFromInt(c & 0xff),
    };
}

pub inline fn sampleTextureAnisotropic(level: *const PackedTextureLevel, u: f32, v: f32, axis_u: f32, axis_v: f32, taps: i32) u32 {
    @setFloatMode(.optimized);
    if (taps <= 1) return sampleTextureBilinear(level, u, v);
    var acc: @Vector(3, f32) = @splat(0.0);
    var i: i32 = 0;
    while (i < taps) : (i += 1) {
        const t = (@as(f32, @floatFromInt(i)) + 0.5) / @as(f32, @floatFromInt(taps)) - 0.5;
        acc += sampleTextureBilinearRgb(level, u + axis_u * t, v + axis_v * t);
    }
    const inv_taps: @Vector(3, f32) = @splat(1.0 / @as(f32, @floatFromInt(taps)));
    return packTextureRgb(acc * inv_taps);
}

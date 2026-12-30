// ssao_fixed — hemisphere SSAO in int16, one kernel tap at a time across a vector
// of pixels (the float version runs four taps of one pixel at a time). Same
// kernel, radius, bias and falloff as draw.applySsaoStrip; reads the 16-bit
// linear depth buffer.

const std = @import("std");
const draw = @import("draw.zig");
const raster_fixed = @import("raster_fixed.zig");
const simd = @import("fixed_simd.zig");

const FIXED_DEPTH_SCALE = raster_fixed.FIXED_DEPTH_SCALE;
const V = simd.V;
const V32 = simd.V32;
const zero = simd.zero;
const LANES = simd.LANES;
const mulq15 = simd.mulq15;
const set16 = simd.set16;
const shl = simd.shl;
const shr = simd.shr;

const WORLD_RADIUS = 0.7;
const DEPTH_BIAS = 0.03;
const MAX_RADIUS_PX = 16; // keeps reads inside the 3x3 tile neighbourhood
const ONE15 = 32767.0;
const one = set16(32767);

const Tap = struct { x: V, y: V, z: V };
const taps: [draw.kernel_size]Tap = blk: {
    const k = draw.ssao_kernel;
    var t: [draw.kernel_size]Tap = undefined;
    for (&t, k.x, k.y, k.z) |*tap, x, y, z| tap.* = .{
        .x = set16(simd.roundInt(x * ONE15)),
        .y = set16(simd.roundInt(y * ONE15)),
        .z = set16(simd.roundInt(z * ONE15)),
    };
    break :blk t;
};
// Interleaved gradient noise step per column, turns * 2^16.
const noise: V = blk: {
    var t: [LANES]i16 = undefined;
    for (&t, 0..) |*e, i| e.* = @truncate(simd.roundInt(0.06711056 * 65536.0 * @as(f32, i)));
    break :blk t;
};

inline fn negIf(v: V, sign: V) V { // sign: 0 / -1
    return (v ^ sign) -% sign;
}

// sin(pi * x) for x in Q15 [-1, 1): a parabola plus one correction, within 0.1%.
inline fn sinPi(x: V) V {
    var p = mulq15(x, one -% simd.abs(x));
    p = p +| p;
    p = p +| p;
    return p +% mulq15(mulq15(p, simd.abs(p)) -% p, set16(@intFromFloat(0.225 * ONE15)));
}

// 1 / (1 + a) for a in Q15 [0, 1]: linear guess, two Newton steps. Q15 result.
inline fn recipOnePlus(a: V) V {
    const d = set16(16384) +% shr(a, 1); // (1 + a) / 2, Q15
    var y = set16(23130) -% mulq15(d, set16(15420)); // 48/17 - 32/17 d, Q13
    inline for (0..2) |_| y +%= mulq15(y, shl(set16(8192) -% mulq15(d, y), 2));
    return y +| y;
}

// smoothstep(min(1, radius / distance)) without the divide: the curve is convex
// past the radius, so it is the maximum of a few lines. Distance in depth steps,
// result Q14.
inline fn rangeFalloff(dist: V) V {
    const near = simd.min(dist, set16(700));
    const mid = simd.min(dist, set16(1500));
    const far = simd.min(dist, set16(4000));
    var v = set16(25674) -% near *% set16(39);
    v = simd.max(v, set16(15509) -% mid *% set16(16));
    v = simd.max(v, set16(6630) -% mid *% set16(4));
    v = simd.max(v, set16(1901) -% shr(far, 1));
    return simd.min(simd.max(v, zero), set16(16383));
}
comptime {
    const steps = WORLD_RADIUS * FIXED_DEPTH_SCALE;
    if (steps < 223.0 or steps > 225.0) @compileError("rangeFalloff is fitted to a radius of 224 depth steps");
}

inline fn shadePixels(p: [*]u32, ao: V) void {
    const c: V32 = p[0 .. LANES / 2].*;
    const rb = scaleBytes(@bitCast(c & @as(V32, @splat(0x00ff00ff))), ao);
    const g = scaleBytes(@bitCast(shr(c, 8) & @as(V32, @splat(0xff))), ao);
    const alpha = c & @as(V32, @splat(0xff000000));
    p[0 .. LANES / 2].* = @as(V32, @bitCast(rb)) | shl(@as(V32, @bitCast(g)), 8) | alpha;
}
inline fn scaleBytes(v: V, ao: V) V {
    return shr(mulq15(shl(v, 7), ao) +% set16(64), 7);
}

pub fn applySsaoFixed(target: *const raster_fixed.FixedTarget, tile: raster_fixed.Rect, frame_index: u32, proj00: f32, proj11: f32) void {
    const width = target.width;
    const height = target.height;
    const w: f32 = @floatFromInt(width);
    const h: f32 = @floatFromInt(height);
    const focal_y = 0.5 * h * proj11;
    const focal_x = 0.5 * w * proj00;

    // Screen reach is capped at 16 px, so up to `far_depth` the reach is constant
    // and the world radius is a fixed fraction of depth; past it, the reverse.
    const far_depth = WORLD_RADIUS * focal_y / MAX_RADIUS_PX * FIXED_DEPTH_SCALE;
    const far_half = set16(@min(32767, @as(i32, @intFromFloat(far_depth * 0.5))));
    const radius_share = set16(simd.roundInt(2.0 * ONE15 * MAX_RADIUS_PX / focal_y));
    const radius_cap = set16(simd.roundInt(WORLD_RADIUS * FIXED_DEPTH_SCALE));
    var reach_table: [256]i16 = undefined; // Q10 pixels by depth >> 8
    for (&reach_table, 0..) |*reach, i| {
        const depth = @as(f32, @floatFromInt(i)) * 256.0 + 128.0;
        reach.* = @intCast(simd.roundInt(1024.0 * @min(MAX_RADIUS_PX, WORLD_RADIUS * focal_y * FIXED_DEPTH_SCALE / depth)));
    }
    const aspect = set16(@min(32767, simd.roundInt(16384.0 * focal_x / focal_y))); // Q14, ~1

    // View ray per pixel, Q14: eye position = depth * (ray_x, ray_y, -1).
    const ray_dx = 2.0 / (w * proj00);
    const row_reach = 32;
    var row_offset: [2 * row_reach + 1]isize = undefined;
    for (&row_offset, 0..) |*offset, i| offset.* = (@as(isize, @intCast(i)) - row_reach) * width;

    var y = tile.y_min;
    while (y <= tile.y_max) : (y += 1) {
        const ray_y = (1.0 - (@as(f32, @floatFromInt(y)) + 0.5) * 2.0 / h) / proj11;
        const ry = set16(simd.roundInt(ray_y * 16384.0));
        var first = tile.x_min;
        while (first <= tile.x_max) : (first += LANES) {
            const x = @max(0, @min(first, tile.x_max - (LANES - 1)));
            const at = target.index(x, y);
            const depth16: [LANES]u16 = target.depth[at..][0..LANES].*;
            const depth: V = @bitCast(depth16);
            const sky = @select(i16, depth == set16(-1), set16(-1), zero);
            const skip = sky | simd.gt(set16(first - x), simd.lane_index);
            if (simd.laneBits(~skip) == 0) continue;

            const plane = target.planeSize();
            var nx: V = target.normal[at..][0..LANES].*;
            var ny: V = target.normal[plane + at ..][0..LANES].*;
            var nz: V = target.normal[2 * plane + at ..][0..LANES].*;
            var ray: [LANES]i16 = undefined;
            for (&ray, 0..) |*r, i| {
                const px = @as(f32, @floatFromInt(x + @as(i32, @intCast(i)))) + 0.5;
                r.* = @truncate(simd.roundInt((px * ray_dx - 1.0 / proj00) * 16384.0));
            }
            const rx: V = ray;
            // Turn the normal toward the eye.
            const away = simd.signMask(shr(nz, 1) -% (mulq15(nx, rx) +% mulq15(ny, ry)));
            nx = negIf(nx, away);
            ny = negIf(ny, away);
            nz = negIf(nz, away);

            // Orthonormal frame around the normal (Duff et al. 2017), then spun by
            // interleaved gradient noise. One divide, by 1 + |nz|.
            const sign = simd.signMask(nz);
            const inv = recipOnePlus(simd.abs(nz));
            const xy = mulq15(mulq15(nx, ny), inv);
            const t = [3]V{ one -% mulq15(mulq15(nx, nx), inv), -%xy, -%negIf(nx, sign) };
            const b = [3]V{ -%negIf(xy, sign), negIf(one -% mulq15(mulq15(ny, ny), inv), sign), -%ny };

            const phase = 0.06711056 * @as(f32, @floatFromInt(x)) + 0.00583715 * @as(f32, @floatFromInt(y)) + 5.588238 * @as(f32, @floatFromInt(frame_index & 63));
            const n16: simd.U = @bitCast(set16(@intFromFloat((phase - @floor(phase)) * 65535.0)) +% noise);
            // frac(52.98 * n): keep the fraction bits of a 0.16 * 6.10 product.
            const k: simd.U = @splat(54254);
            const turn: V = @bitCast(shr(n16 *% k, 10) | shl(simd.mulHigh(n16, k), 6));
            const sn = sinPi(turn);
            const cs = sinPi(turn +% set16(16384));
            var u: [3]V = undefined;
            var v: [3]V = undefined;
            inline for (0..3) |i| {
                u[i] = mulq15(t[i], cs) +| mulq15(b[i], sn);
                v[i] = mulq15(b[i], cs) -| mulq15(t[i], sn);
            }
            const n = [3]V{ nx, ny, nz };

            // Reach in pixels (Q10) and radius in depth steps.
            const half_depth: V = @bitCast(shr(@as(simd.U, depth16), 1));
            const radius = simd.min(mulq15(half_depth, radius_share), radius_cap);
            var reach = set16(MAX_RADIUS_PX * 1024);
            if (simd.laneBits(~sky & simd.gt(half_depth, far_half)) != 0) {
                var r: [LANES]i16 = undefined;
                for (&r, depth16) |*e, d| e.* = reach_table[d >> 8];
                reach = r;
            }
            const reach_x = shl(mulq15(reach, aspect), 1);
            const flip = set16(0x8000);
            const xs = set16(x) +% simd.lane_index;

            var occluded = zero;
            inline for (taps) |tap| {
                var o: [3]V = undefined;
                inline for (0..3) |i| o[i] = mulq15(u[i], tap.x) +% mulq15(v[i], tap.y) +% mulq15(n[i], tap.z);
                // The radius is under 2% of depth wherever it matters, so the
                // perspective divide reduces to its first-order term, ray * oz.
                var dx = mulq15(shr(o[0], 1) +% mulq15(o[2], rx), reach_x); // Q9
                var dy = -%mulq15(shr(o[1], 1) +% mulq15(o[2], ry), reach);
                dx = shr(dx +% set16(256), 9);
                dy = shr(dy +% set16(256), 9);
                const sx = xs +% dx;
                const sy = set16(y) +% dy;
                const off = simd.signMask(sx | sy) | simd.gt(sx, set16(width - 1)) | simd.gt(sy, set16(height - 1));
                const ix: [LANES]i16 = ~off & dx;
                const iy: [LANES]i16 = ~off & dy;
                var g: [LANES]u16 = undefined;
                inline for (0..LANES) |i| {
                    const offset = row_offset[@intCast(@as(i32, iy[i]) + row_reach)] + ix[i];
                    g[i] = target.depth[@intCast(@as(isize, @intCast(at + i)) + offset)];
                }

                // In front of the sample by more than the bias, and within range.
                const closer = (depth ^ flip) -| (@as(V, @bitCast(g)) ^ flip);
                const limit = mulq15(o[2], radius) +% set16(simd.roundInt(DEPTH_BIAS * FIXED_DEPTH_SCALE));
                const hit = ~(off | simd.gt(limit, closer)) & rangeFalloff(simd.abs(simd.max(closer, set16(-32767))));
                occluded +%= shr(hit, 3); // mean, Q14
            }

            // ao = 1 - 1.25 * mean, no darker than 8%. Skipped lanes keep 1.0,
            // which leaves their pixels unchanged.
            var dark = occluded +| occluded;
            dark = dark +| shr(dark, 2);
            const ao = simd.select(skip, one, simd.max(one -% dark, set16(@intFromFloat(0.08 * ONE15))));
            const row = target.pixelRow(x, y);
            shadePixels(row, simd.interleaveLower(ao, ao));
            shadePixels(row + LANES / 2, simd.interleaveUpper(ao, ao));
        }
    }
}

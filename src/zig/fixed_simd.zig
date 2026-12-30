// fixed_simd — SIMD vocabulary of the 16-bit back end (raster_fixed.zig,
// ssao_fixed.zig). Everything is built on the rounding Q15 multiply and
// saturating adds.

const std = @import("std");
const builtin = @import("builtin");

// ---- Vector shapes ----
// One int16 vector holds 8 pixels of two rows (AVX2) or 8 pixels of one row
// (NEON, wasm), so a block is always 8 columns wide whatever the lane count.
const has_avx2 = builtin.cpu.arch == .x86_64 and builtin.cpu.has(.x86, .avx2);
pub const LANES = if (has_avx2) 16 else 8;
pub const BLOCK_W = 8;
pub const BLOCK_H = 8;
pub const VEC_ROWS = LANES / BLOCK_W;

pub const V = @Vector(LANES, i16);
pub const U = @Vector(LANES, u16);
pub const V32 = @Vector(LANES / 2, u32);
pub const F4 = @Vector(4, f32);

pub const zero: V = @splat(0);
pub const lane_index: V = std.simd.iota(i16, LANES);
pub const cols: V = lane_index & set16(BLOCK_W - 1); // 0..7 per row
pub const odd_row: V = -%(lane_index >> @splat(3)); // -1 on a vector's second row

// ---- Rounding Q15 multiply ----
// LLVM has no generic form that selects the instruction, so name it per target:
// vpmulhrsw, sqrdmulh, i16x8.q15mulr_sat_s.
const x86 = struct {
    extern fn @"llvm.x86.avx2.pmul.hr.sw"(V, V) callconv(.{ .x86_64_sysv = .{} }) V;
};
const arm = struct {
    extern fn @"llvm.aarch64.neon.sqrdmulh.v8i16"(V, V) V;
};
const wasm = struct {
    extern fn @"llvm.wasm.q15mulr.sat.signed"(V, V) V;
};
pub inline fn mulq15(a: V, b: V) V {
    if (has_avx2) return x86.@"llvm.x86.avx2.pmul.hr.sw"(a, b);
    return switch (builtin.cpu.arch) {
        .aarch64 => arm.@"llvm.aarch64.neon.sqrdmulh.v8i16"(a, b),
        .wasm32 => wasm.@"llvm.wasm.q15mulr.sat.signed"(a, b),
        else => @compileError("mulq15: no rounding Q15 multiply for this target"),
    };
}

// ---- Lane arithmetic ----
pub inline fn roundInt(f: f32) i32 {
    return @intFromFloat(f + @as(f32, if (f < 0) -0.5 else 0.5));
}
pub inline fn set16(v: i64) V {
    return @splat(@truncate(v));
}
pub inline fn shl(v: anytype, comptime n: comptime_int) @TypeOf(v) {
    return v << @splat(n);
}
pub inline fn shr(v: anytype, comptime n: comptime_int) @TypeOf(v) {
    return v >> @splat(n);
}
// @min and @max narrow the element type when a bound is known at compile time,
// and later shifts would drop bits: keep these at int16.
pub inline fn min(a: V, b: V) V {
    return @min(a, b);
}
pub inline fn max(a: V, b: V) V {
    return @max(a, b);
}
pub inline fn abs(v: V) V {
    return @bitCast(@abs(v));
}
// high 16 bits of the unsigned product
pub inline fn mulHigh(a: U, b: U) U {
    const Wide = @Vector(LANES, u32);
    return @truncate(shr(@as(Wide, a) * @as(Wide, b), 16));
}

// ---- Masks ----
// Lane masks are int16 vectors of 0 / -1.
pub inline fn signMask(v: V) V {
    return shr(v, 15);
}
pub inline fn select(mask: V, yes: V, no: V) V {
    return (mask & yes) | (~mask & no);
}
pub inline fn gt(a: V, b: V) V {
    return @select(i16, a > b, set16(-1), zero);
}
pub inline fn leU16(a: V, b: V) V {
    return @select(i16, @as(U, @bitCast(a)) <= @as(U, @bitCast(b)), set16(-1), zero);
}
pub inline fn laneBits(mask: V) u32 {
    return @as(@Int(.unsigned, LANES), @bitCast(mask < zero));
}

// ---- Shuffles ----
// Even or odd elements of `lo`, then of `hi`.
pub inline fn evens(lo: anytype, hi: @TypeOf(lo)) @TypeOf(lo) {
    const info = @typeInfo(@TypeOf(lo)).vector;
    return @shuffle(info.child, lo, hi, Masks(info.len).evens);
}
pub inline fn odds(lo: anytype, hi: @TypeOf(lo)) @TypeOf(lo) {
    const info = @typeInfo(@TypeOf(lo)).vector;
    return @shuffle(info.child, lo, hi, Masks(info.len).odds);
}
// a, b, a, b... from the lower or upper half of both vectors.
pub inline fn interleaveLower(a: V, b: V) V {
    return @shuffle(i16, a, b, Masks(LANES).lower);
}
pub inline fn interleaveUpper(a: V, b: V) V {
    return @shuffle(i16, a, b, Masks(LANES).upper);
}
fn Masks(comptime n: comptime_int) type {
    return struct {
        const evens = everySecond(0);
        const odds = everySecond(1);
        const lower = interleave(0);
        const upper = interleave(n / 2);

        // @shuffle selects element i of its second vector with ~i.
        fn everySecond(start: usize) [n]i32 {
            var m: [n]i32 = undefined;
            for (&m, 0..) |*e, i| {
                const k: i32 = @intCast(start + 2 * i);
                e.* = if (k < n) k else ~(k - n);
            }
            return m;
        }
        fn interleave(start: usize) [n]i32 {
            var m: [n]i32 = undefined;
            for (&m, 0..) |*e, i| {
                const k: i32 = @intCast(start + i / 2);
                e.* = if (i % 2 == 0) k else ~k;
            }
            return m;
        }
    };
}

// ---- Pixel rows ----
// Where a vector's upper half lives: the next row (two-row vectors) or columns
// 4..7 of the same row.
pub inline fn upperHalf(row0: anytype, row1: @TypeOf(row0)) @TypeOf(row0) {
    return if (VEC_ROWS == 2) row1 else row0 + 4;
}
pub inline fn load16(row0: [*]const i16, row1: [*]const i16) V {
    if (VEC_ROWS == 1) return row0[0..8].*;
    return @bitCast([2][8]i16{ row0[0..8].*, row1[0..8].* });
}
pub inline fn store16(v: V, row0: [*]i16, row1: [*]i16, both: bool) void {
    const rows: [VEC_ROWS][8]i16 = @bitCast(v);
    row0[0..8].* = rows[0];
    if (VEC_ROWS == 2 and both) row1[0..8].* = rows[1];
}
pub inline fn blend16(mask: V, v: V, row0: [*]i16, row1: [*]i16, both: bool) void {
    store16(select(mask, v, load16(row0, row1)), row0, row1, both);
}

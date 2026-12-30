//! 16-bit fixed-point raster back end: the int16 twin of the float32 path in
//! draw.rs and shadow.rs, selected per frame by `ENABLED`.
//!
//! T&L stays float32. The float -> int16 handoff is the three vertices of a small
//! triangle, or the corners of small pixel blocks (8x8, split to 4x8 / 8x4 / 8x2
//! where perspective is steep) of a large one. Float evaluates the perspective
//! divide and the light vectors exactly at those points, each value is converted
//! once, and everything between them (coverage, interpolation, texture filtering,
//! shadow filtering, Phong, blending, depth) is int16.

use std::f32::consts::PI;
use std::sync::atomic::AtomicBool;

use crate::clip::{VertexVaryings, ATTR_COUNT};
use crate::draw::{self, F32x4, RasterTriangleSetup, TextureFootprint};
use crate::fixed_simd::*;
use crate::linalg::Vec3;
use crate::platform::PixelFormat;
use crate::render_buffers::LuminaireConeBuffer;
use crate::render_config as config;
use crate::shadow::ShadowVertex;
use crate::texture::{PackedTexture, PackedTextureLevel};

/// I-key toggle: int16 raster back end (true) or float32 (false); read once per frame.
pub static ENABLED: AtomicBool = AtomicBool::new(true);

/// Linear eye depth in the 16-bit depth buffer, 320 steps per unit; 0xffff is
/// background. Doubles as the SSAO depth source, so there is no linear-Z buffer.
pub const DEPTH_SCALE: f32 = 65535.0 / 204.8;
pub const DEPTH_SKY: u16 = 0xffff;
/// G-buffer normals, ~Q15.
const NORMAL_ONE: f32 = 32764.0;

/// Render targets of the fixed path.
#[derive(Clone, Copy)]
pub struct FixedTarget {
    pub pixels: *mut u32,
    pub pitch: i32,
    pub depth: *mut u16,  // linear eye depth, width * height
    pub normal: *mut i16, // nx, ny, nz planes, each width * height
    pub width: i32,
    pub height: i32,
    pub format: PixelFormat,
}

pub struct FixedLighting {
    pub light_dir: Vec3,
    pub light_pos: Vec3,
    pub spot_dir: Vec3,
    pub use_spotlight: bool,
    pub spot_inner_cos: f32,
    pub spot_outer_cos: f32,
    pub shadow_depth: *const u16,
    pub shadow_size: i32,
}

/// Inclusive pixel rect. Tiles must be at least 8 pixels wide.
#[derive(Clone, Copy)]
pub struct Rect {
    pub x_min: i32,
    pub x_max: i32,
    pub y_min: i32,
    pub y_max: i32,
}
impl Rect {
    fn clip(&self, x_min: i32, x_max: i32, y_min: i32, y_max: i32) -> Option<Rect> {
        let r = Rect {
            x_min: self.x_min.max(x_min),
            x_max: self.x_max.min(x_max),
            y_min: self.y_min.max(y_min),
            y_max: self.y_max.min(y_max),
        };
        (r.x_min <= r.x_max && r.y_min <= r.y_max).then_some(r)
    }
}

// ---- Formats ----
// 1/64 pixel vertex snapping. Edge values step by whole pixels, so the low six
// bits never change inside a triangle and drop out exactly (see Edges).
const SUBPIXEL_BITS: u32 = 6;
const SUBPIXEL: i64 = 1 << SUBPIXEL_BITS;
const Q15: f32 = 32767.0;
const Q14: f32 = 16383.0;
const Q13: f32 = 8192.0;
const Q12: f32 = 4096.0;
const NORMAL: f32 = NORMAL_ONE / 4.0; // room for extrapolated corners
const TEXEL: f32 = 256.0; // 8.8, relative to a per-block base texel
/// Split a block when 1/w changes by more than this fraction across it. The
/// affine error is about a quarter of the change, so 2.5% of a block's texel span.
const MAX_W_CHANGE: f32 = 0.10;

// ---- Lane tables ----
struct LaneTables {
    col: [i16; LANES],                   // 0..7 per row
    odd_row: [i16; LANES],               // -1 on a vector's second row
    fy: [[i16; BLOCK_H * BLOCK_W]; 3],   // row / 8, row / 4, row / 2, Q15
    stipple: [[[i16; BLOCK_W + 3]; 4]; 8], // shadow screendoor, -1 = hole; [mask][y & 3][x & 3 + i]
}
static LANE_TABLES: LaneTables = {
    const MASKS: [u16; 8] = [0xA5A5, 0x5A5A, 0x5555, 0xAAAA, 0x0F0F, 0xF0F0, 0x3C3C, 0xC3C3];
    let mut t = LaneTables {
        col: [0; LANES],
        odd_row: [0; LANES],
        fy: [[0; BLOCK_H * BLOCK_W]; 3],
        stipple: [[[0; BLOCK_W + 3]; 4]; 8],
    };
    let mut i = 0;
    while i < LANES {
        t.col[i] = (i & 7) as i16;
        t.odd_row[i] = if i >= 8 { -1 } else { 0 };
        i += 1;
    }
    let mut i = 0;
    while i < 3 * BLOCK_H * BLOCK_W {
        let (s, k) = (i / (BLOCK_H * BLOCK_W), i % (BLOCK_H * BLOCK_W));
        t.fy[s][k] = (((k / BLOCK_W) & ((8 >> s) - 1)) * (4096 << s)) as i16;
        i += 1;
    }
    let mut i = 0;
    while i < 8 * 4 * (BLOCK_W + 3) {
        let (m, y, x) = (i / (4 * (BLOCK_W + 3)), i / (BLOCK_W + 3) % 4, i % (BLOCK_W + 3));
        t.stipple[m][y][x] = if (MASKS[m] >> (y * 4 + (x & 3))) & 1 != 0 { 0 } else { -1 };
        i += 1;
    }
    t
};

#[inline(always)]
fn lane_columns() -> (V, V) {
    unsafe { (load(LANE_TABLES.col.as_ptr()), load(LANE_TABLES.odd_row.as_ptr())) }
}

// ---- Interpolation ----
/// Interpolates int16 values from the handoff points to a vector of pixels: block
/// corners (0,0) (1,0) (0,1) (1,1), or the three triangle vertices (fourth value
/// unused). Exact at the points; rounds once per multiply.
trait Lerp: Default {
    type Value: Copy + Default;
    fn make(&self, c: [i16; 4]) -> Self::Value;
    fn at(&self, v: Self::Value) -> V;
}

/// A bilinear patch: the block's first row, and the change one block height down.
/// One multiply + add per vector.
#[derive(Clone, Copy, Default)]
struct BlockLerp {
    fx: V, // column / span, Q15
    fy: V, // row / span, Q15; reloaded per vector
}
impl Lerp for BlockLerp {
    type Value = [V; 2];
    #[inline(always)]
    fn make(&self, c: [i16; 4]) -> [V; 2] {
        let [c00, c10, c01, c11] = c.map(|c| set16(c as i32));
        let top = c00 + mulq15(c10 - c00, self.fx);
        let bottom = c01 + mulq15(c11 - c01, self.fx);
        [top, bottom - top]
    }
    #[inline(always)]
    fn at(&self, [a, b]: [V; 2]) -> V {
        a + mulq15(b, self.fy)
    }
}

/// Barycentric blend of the three vertices. Covered pixels never leave the
/// vertices' range, so slivers and tiny triangles need no extrapolation.
#[derive(Clone, Copy, Default)]
struct TriLerp {
    b1: V, // barycentrics of v1 and v2, Q15; recomputed per vector
    b2: V,
}
impl Lerp for TriLerp {
    type Value = [V; 3];
    #[inline(always)]
    fn make(&self, c: [i16; 4]) -> [V; 3] {
        let [a, b, c, _] = c.map(|c| set16(c as i32));
        [a, b - a, c - a]
    }
    #[inline(always)]
    fn at(&self, [a, d1, d2]: [V; 3]) -> V {
        a + (mulq15(d1, self.b1) + mulq15(d2, self.b2))
    }
}

/// Clamped conversion, so corners extrapolated past a small triangle saturate
/// instead of wrapping.
#[inline(always)]
unsafe fn convert_pair(a: F32x4, b: F32x4, lo: f32, hi: f32) -> [[i16; 4]; 2] {
    unsafe {
        let (lo, hi) = (F32x4::splat(lo), F32x4::splat(hi));
        demote(a.max(lo).min(hi), b.max(lo).min(hi))
    }
}
/// Same for values that use the full unsigned range.
#[inline(always)]
unsafe fn convert_u16(a: F32x4) -> [i16; 4] {
    unsafe {
        let centred = a.max(F32x4::splat(0.0)).min(F32x4::splat(65535.0)) - F32x4::splat(32768.0);
        demote(centred, centred)[0].map(|v| v ^ i16::MIN)
    }
}

// ---- Coverage ----
/// Exact integer edge functions with a top-left rule. In 1/64 pixel units
/// E = a*dx + b*dy steps by multiples of 64 per pixel, so floor(E / 64) keeps the
/// sign of every pixel and steps by plain a, b.
struct Edges {
    a: [i64; 3],
    b: [i64; 3],
    c: [i64; 3],
    area: i64,
}
impl Edges {
    fn new(v: [(f32, f32); 3]) -> Option<Edges> {
        let x = v.map(|v| round_int(v.0 * SUBPIXEL as f32) as i64);
        let y = v.map(|v| round_int(v.1 * SUBPIXEL as f32) as i64);
        let area = (x[1] - x[0]) * (y[2] - y[0]) - (y[1] - y[0]) * (x[2] - x[0]);
        if area == 0 {
            return None;
        }
        let mut e = Edges { a: [0; 3], b: [0; 3], c: [0; 3], area: area.abs() };
        for i in 0..3 {
            let (p, q) = ((i + 1) % 3, (i + 2) % 3);
            let (mut a, mut b) = (y[q] - y[p], x[p] - x[q]);
            if area > 0 {
                (a, b) = (-a, -b); // inside is E >= 0 for both windings
            }
            let top_left = a > 0 || (a == 0 && b > 0);
            let c = a * (SUBPIXEL / 2 - x[q]) + b * (SUBPIXEL / 2 - y[q]) - i64::from(!top_left);
            (e.a[i], e.b[i], e.c[i]) = (a, b, c >> SUBPIXEL_BITS);
        }
        Some(e)
    }
}

/// Sign vectors for one 8-wide block. Edges the block lies wholly inside become
/// zero, so whatever is left crosses the block and is bounded by its own swing;
/// past int16 (edges over ~70 px) the block's coverage is built per pixel instead.
struct Coverage {
    row: [V; 3],
    step: [V; 3],
    wide: Option<[i16; BLOCK_H * BLOCK_W]>, // -1 = outside
}
impl Coverage {
    #[inline(always)]
    fn new(e: &Edges, bx: i32, by: i32, rows: i32, cols: V, odd_row: V) -> Option<Coverage> {
        let (bx, by) = (bx as i64, by as i64);
        let mut cov = Coverage { row: [zero(); 3], step: [zero(); 3], wide: None };
        let mut wide = false;
        for i in 0..3 {
            let (a, b) = (e.a[i], e.b[i]);
            let c = e.c[i] + a * bx + b * by;
            let (across, down) = (a * (BLOCK_W as i64 - 1), b * (rows as i64 - 1));
            if c + across.max(0) + down.max(0) < 0 {
                return None;
            }
            if c + across.min(0) + down.min(0) >= 0 {
                continue;
            }
            wide |= across.abs() + b.abs() * BLOCK_H as i64 > 32767;
            cov.row[i] = mul(cols, set16(a as i32)) + set16(c as i32) + (odd_row & set16(b as i32));
            cov.step[i] = set16(b as i32 * VEC_ROWS as i32);
        }
        if wide {
            cov.wide = Some(std::array::from_fn(|p| {
                let (x, y) = (bx + (p % BLOCK_W) as i64, by + (p / BLOCK_W) as i64);
                let signs = (0..3).fold(0, |s, k| s | (e.c[k] + e.a[k] * x + e.b[k] * y));
                (signs >> 63) as i16
            }));
        }
        Some(cov)
    }
    /// -1 where the pixel is outside; call once per vector, top to bottom.
    #[inline(always)]
    fn next(&mut self, j: i32) -> V {
        if let Some(outside) = &self.wide {
            // SAFETY: j is a whole number of vectors into the block's rows.
            return unsafe { load(outside.as_ptr().add(j as usize * BLOCK_W)) };
        }
        let signs = self.row[0] | self.row[1] | self.row[2];
        for i in 0..3 {
            self.row[i] = self.row[i] + self.step[i];
        }
        sign(signs)
    }
}

/// Barycentrics of v1 and v2 for triangles whose doubled area fits int16: E / area,
/// as a shift up to 15 bits and one Q15 multiply. Wraps outside the triangle.
struct Barycentrics {
    e: [V; 2],
    step: [V; 2],
    shift: V,
    scale: V,
}
impl Barycentrics {
    /// At least one, so slivers that round to nothing still divide.
    fn whole_area(e: &Edges) -> i64 {
        (e.area >> SUBPIXEL_BITS).max(1)
    }
    fn fits(e: &Edges) -> bool {
        Self::whole_area(e) < 32000
    }
    fn new(e: &Edges) -> Barycentrics {
        let area = Self::whole_area(e);
        let mut up = 0;
        while up < 14 && (area << (up + 1)) < 32768 {
            up += 1;
        }
        Barycentrics {
            e: [zero(); 2],
            step: [1, 2].map(|k| set16(e.b[k] as i32 * VEC_ROWS as i32)),
            shift: set16(1 << up),
            scale: set16(((1i64 << 29) / (area << up)) as i32 - 1),
        }
    }
    #[inline(always)]
    fn begin(&mut self, e: &Edges, bx: i32, by: i32, cols: V, odd_row: V) {
        self.e = [1, 2].map(|k| {
            let origin = e.c[k] + e.a[k] * bx as i64 + e.b[k] * by as i64;
            mul(cols, set16(e.a[k] as i32)) + set16(origin as i32) + (odd_row & set16(e.b[k] as i32))
        });
    }
    #[inline(always)]
    fn next(&mut self) -> TriLerp {
        let [b1, b2] = self.e.map(|e| {
            let b = mulq15(mul(max(e, zero()), self.shift), self.scale);
            adds(b, b)
        });
        self.e = [self.e[0] + self.step[0], self.e[1] + self.step[1]];
        TriLerp { b1, b2 }
    }
}

// ---- Texture ----
/// Bilinear filter for the live lanes, r g b in Q8.7. Texel channels stay in the
/// classic 0x00RR00BB / 0x00GG layout, so one int16 lerp filters two channels.
#[inline(always)]
unsafe fn sample_bilinear(level: &PackedTextureLevel, u: V, v: V, base_u: i32, base_v: i32, live: u32) -> [V; 3] {
    unsafe {
        let (mut top, mut bottom) = ([0u64; LANES], [0u64; LANES]);
        let (mut tx, mut ty) = ([0i16; LANES], [0i16; LANES]);
        store(shr::<8>(u) + set16(base_u), tx.as_mut_ptr());
        store(shr::<8>(v) + set16(base_v), ty.as_mut_ptr());
        let texels = level.rgb_wrap.as_ptr();
        let (stride, xm, ym) = (level.w as isize + 1, level.w - 1, level.h - 1);
        let mut m = live;
        while m != 0 {
            let k = (m.trailing_zeros() as usize) % LANES;
            let (x, y) = ((tx[k] as i32 & xm) as isize, ty[k] as i32);
            top[k] = texels.offset((y & ym) as isize * stride + x).cast::<u64>().read_unaligned();
            bottom[k] = texels.offset(((y + 1) & ym) as isize * stride + x).cast::<u64>().read_unaligned();
            m &= m - 1;
        }
        let byte = set16(0xff);
        let (fu, fv) = (shl::<7>(u & byte), shl::<7>(v & byte));
        let lerp = |a: V, b: V, t: V| a + mulq15(b - a, t);
        // Half a vector of texels in, r and b then g of those pixels out.
        let filter = |half: usize, wu: V, wv: V| {
            const N: usize = LANES / 4;
            let read = |p: &[u64; LANES], i: usize| load(p.as_ptr().add((half * 2 + i) * N).cast());
            let (t0, t1) = (read(&top, 0), read(&top, 1));
            let (b0, b1) = (read(&bottom, 0), read(&bottom, 1));
            let (c00, c10) = (even32(t0, t1), odd32(t0, t1));
            let (c01, c11) = (even32(b0, b1), odd32(b0, b1));
            let rb = |c: V| shl::<7>(c & byte);
            let g = |c: V| shl::<7>(shr_u16::<8>(c));
            (
                lerp(lerp(rb(c00), rb(c10), wu), lerp(rb(c01), rb(c11), wu), wv),
                lerp(lerp(g(c00), g(c10), wu), lerp(g(c01), g(c11), wu), wv),
            )
        };
        let (rb0, g0) = filter(0, zip_lo16(fu, fu), zip_lo16(fv, fv));
        let (rb1, g1) = filter(1, zip_hi16(fu, fu), zip_hi16(fv, fv));
        [odd16(rb0, rb1), even16(g0, g1), even16(rb0, rb1)]
    }
}

// ---- Shadow ----
/// The 3x3 PCF of sample_shadow_compare_bilinear_2x2. `s`, `t` are 8.8 texels with
/// the half-texel offset already applied, `recv` is the biased receiver depth.
/// Returns visibility in Q15.
#[inline(always)]
unsafe fn sample_shadow(light: &FixedLighting, s: V, t: V, recv: V, base_s: i32, base_t: i32, live: u32) -> V {
    unsafe {
        let mut rows = [[0u64; LANES]; 3];
        let (mut sx, mut sy) = ([0i16; LANES], [0i16; LANES]);
        let last = set16(light.shadow_size - 4);
        store(min(max(shr::<8>(s) + set16(base_s), zero()), last), sx.as_mut_ptr());
        store(min(max(shr::<8>(t) + set16(base_t), zero()), last), sy.as_mut_ptr());
        let size = light.shadow_size as usize;
        let mut m = live;
        while m != 0 {
            let k = (m.trailing_zeros() as usize) % LANES;
            let p = light.shadow_depth.add(sy[k] as usize * size + sx[k] as usize);
            for (r, row) in rows.iter_mut().enumerate() {
                row[k] = p.add(r * size).cast::<u64>().read_unaligned();
            }
            m &= m - 1;
        }
        let (one, byte) = (set16(8191), set16(0xff));
        let cw2 = shl::<5>(s & byte);
        let cw0 = one - cw2;
        let rw2 = shl::<7>(t & byte);
        let rw0 = set16(32767) - rw2;
        let sum = rows.map(|row| {
            let q: [V; 4] = std::array::from_fn(|i| load(row.as_ptr().add(i * LANES / 4).cast()));
            let (e0, e1) = (even16(q[0], q[1]), even16(q[2], q[3]));
            let (o0, o1) = (odd16(q[0], q[1]), odd16(q[2], q[3]));
            let (c0, c1, c2) = (even16(e0, e1), even16(o0, o1), odd16(e0, e1));
            (le_u16(recv, c0) & cw0) + ((le_u16(recv, c1) & one) + (le_u16(recv, c2) & cw2))
        });
        mulq15(sum[0], rw0) + sum[1] + mulq15(sum[2], rw2)
    }
}

// ---- The handoff ----
struct Draw<'a> {
    target: &'a FixedTarget,
    light: &'a FixedLighting,
    texture: Option<TextureFootprint<'a>>,
    tap_u: [i16; 4],
    tap_v: [i16; 4],
    blend: bool,
    has_shadow: bool,
    depth_write: bool,
    swap_rb: bool,
}

/// Vertex attributes at the handoff points, in VertexVaryings order from `r` on.
type Attrs = [F32x4; ATTR_COUNT];

/// Everything the int16 shader interpolates over one block or triangle.
#[derive(Default)]
struct Surface<L: Lerp> {
    base_u: i32,
    base_v: i32,
    base_s: i32,
    base_t: i32,
    lit: bool,
    r: L::Value,
    g: L::Value,
    b: L::Value,
    a: L::Value,
    u: L::Value,
    v: L::Value,
    nx: L::Value,
    ny: L::Value,
    nz: L::Value,
    lx: L::Value,
    ly: L::Value,
    lz: L::Value,
    hx: L::Value,
    hy: L::Value,
    hz: L::Value,
    cone: L::Value,
    atten: L::Value,
    s: L::Value,
    t: L::Value,
    recv: L::Value,
}

/// Light and half vectors are normalized here, in float, and only interpolated
/// afterwards. `at` has the perspective already divided out.
#[inline(always)]
unsafe fn hand_off<L: Lerp>(dr: &Draw, at: &Attrs, lerp: &L) -> Surface<L> {
    unsafe {
        let f = |v: f32| F32x4::splat(v);
        let pair = |a, b, lo, hi| convert_pair(a, b, lo, hi).map(|c| lerp.make(c));
        // Coordinates are rebased to the first point's texel, so 8.8 spans any
        // texture size and any amount of wrapping.
        let rebase = |a: F32x4| {
            let base = a.to_array()[0].floor();
            ((a - f(base)) * f(TEXEL), base as i32)
        };
        let dot = |ax: F32x4, ay: F32x4, az: F32x4, bx: F32x4, by: F32x4, bz: F32x4| {
            az.mul_add(bz, ay.mul_add(by, ax * bx))
        };
        let [r, g, b, a, u, v, nx, ny, nz, ex, ey, ez, ss, st, sr, sq] = *at;
        let (half, one, tiny) = (f(0.5), f(1.0), f(1e-12));

        let mut sf = Surface::<L>::default();
        [sf.r, sf.g] = pair(r * f(Q15), g * f(Q15), 0.0, Q15);
        [sf.b, sf.a] = pair(b * f(Q15), a * f(Q15), 0.0, Q15);
        [sf.nx, sf.ny] = pair(nx * f(NORMAL), ny * f(NORMAL), -16383.0, 16383.0);
        [sf.nz, _] = pair(nz * f(NORMAL), half, -16383.0, 16383.0);
        if let Some(fp) = &dr.texture {
            let (tu, base_u) = rebase(u * f(fp.level.w as f32) - half);
            let (tv, base_v) = rebase(v * f(fp.level.h as f32) - half);
            (sf.base_u, sf.base_v) = (base_u, base_v);
            [sf.u, sf.v] = pair(tu, tv, -16383.0, 16383.0);
        }
        if !config::ENABLE_PHONG_SHADING {
            return sf;
        }

        let light = dr.light;
        let (mut lx, mut ly, mut lz) = (f(light.light_dir.x), f(light.light_dir.y), f(light.light_dir.z));
        let (mut cone, mut atten) = (one, one);
        if light.use_spotlight {
            (lx, ly, lz) = (f(light.light_pos.x) - ex, f(light.light_pos.y) - ey, f(light.light_pos.z) - ez);
            let l2 = dot(lx, ly, lz, lx, ly, lz);
            let il = l2.max(tiny).rsqrt();
            (lx, ly, lz) = (lx * il, ly * il, lz * il);
            let toward = dot(lx, ly, lz, f(-light.spot_dir.x), f(-light.spot_dir.y), f(-light.spot_dir.z));
            cone = (toward - f(light.spot_outer_cos)) * f(1.0 / (light.spot_inner_cos - light.spot_outer_cos));
            atten = f(3.5) / f(0.004).mul_add(l2, one);
        }
        // Wholly outside the cone or facing away: no shadow map, half vector or specular.
        let ndotl = dot(nx, ny, nz, lx, ly, lz);
        if !cone.gt(f(0.0)).any() || !ndotl.gt(f(0.0)).any() {
            return sf;
        }
        sf.lit = true;

        let iv = dot(ex, ey, ez, ex, ey, ez).max(tiny).rsqrt(); // eye at origin
        let (hx, hy, hz) = (lx - ex * iv, ly - ey * iv, lz - ez * iv);
        let q14 = f(Q14);
        let ih = dot(hx, hy, hz, hx, hy, hz).max(tiny).rsqrt() * q14;
        [sf.lx, sf.ly] = pair(lx * q14, ly * q14, -Q14, Q14);
        [sf.lz, sf.hx] = pair(lz * q14, hx * ih, -Q14, Q14);
        [sf.hy, sf.hz] = pair(hy * ih, hz * ih, -Q14, Q14);
        [sf.cone, sf.atten] = pair(cone.min(f(3.9)) * f(Q12), atten * f(Q13), -16383.0, 32767.0);
        if dr.has_shadow {
            let last = f((light.shadow_size - 1) as f32);
            let iq = one / sq.max(f(1e-6));
            let (s, base_s) = rebase(ss * iq * last - half);
            let (t, base_t) = rebase(st * iq * last - half);
            (sf.base_s, sf.base_t) = (base_s, base_t);
            [sf.s, sf.t] = pair(s, t, -16383.0, 16383.0);
            // Receiver bias is subtracted once here instead of added to nine map
            // samples per pixel.
            sf.recv = lerp.make(convert_u16(sr * iq * f(65535.0) - f(config::SHADOW_DEPTH_BIAS_U16 as f32)));
        }
        sf
    }
}

// ---- int16 shading ----
/// One vector of pixels with at least one live lane; `both` when its second row
/// (if it has one) is inside the rect.
struct Pixels {
    z: V,
    live: V,
    bits: u32,
    x: i32,
    y: i32,
    both: bool,
}
impl Pixels {
    /// Depth-test the lanes not already `dead`.
    #[inline(always)]
    unsafe fn test(target: &FixedTarget, z: V, dead: V, x: i32, y: i32, both: bool) -> Option<Pixels> {
        unsafe {
            let row0 = target.depth.offset(y as isize * target.width as isize + x as isize).cast::<i16>();
            let row1 = if both { row0.add(target.width as usize) } else { row0 };
            let live = andnot(dead | le_u16(load_rows(row0, row1), z), set16(-1));
            let bits = lane_bits(live);
            (bits != 0).then_some(Pixels { z, live, bits, x, y, both })
        }
    }
    #[inline(always)]
    unsafe fn halves(&self, target: &FixedTarget) -> [*mut u32; 2] {
        unsafe {
            let row0 = target.pixels.offset(self.y as isize * target.pitch as isize + self.x as isize);
            halves(row0, if self.both { row0.add(target.pitch as usize) } else { row0 })
        }
    }
}

#[inline(always)]
unsafe fn shade_vector<L: Lerp>(dr: &Draw, sf: &Surface<L>, lerp: &L, px: &Pixels) {
    unsafe {
        let target = dr.target;
        let (live, both) = (px.live, px.both);

        // Albedo, Q8.7.
        let mut tex = [set16(255 << 7); 3];
        if let Some(fp) = &dr.texture {
            let (u, v) = (lerp.at(sf.u), lerp.at(sf.v));
            if fp.taps <= 1 {
                tex = sample_bilinear(fp.level, u, v, sf.base_u, sf.base_v, px.bits);
            } else {
                let share = set16((32768 + fp.taps / 2) / fp.taps);
                tex = [zero(); 3];
                for i in 0..fp.taps as usize {
                    let (tu, tv) = (u + set16(dr.tap_u[i] as i32), v + set16(dr.tap_v[i] as i32));
                    let tap = sample_bilinear(fp.level, tu, tv, sf.base_u, sf.base_v, px.bits);
                    tex = std::array::from_fn(|c| tex[c] + mulq15(tap[c], share));
                }
            }
        }
        let mut rgb = [mulq15(tex[0], lerp.at(sf.r)), mulq15(tex[1], lerp.at(sf.g)), mulq15(tex[2], lerp.at(sf.b))];

        // Unit normal, Q15. Interpolated length falls short of one, and x^48
        // magnifies that, so renormalize: 1/sqrt(1-e) = 1 + e/2 + 3e^2/8 + 5e^3/16.
        let mut n = [zero(); 3];
        if sf.lit || dr.depth_write {
            n = [sf.nx, sf.ny, sf.nz].map(|v| shl::<2>(lerp.at(v)));
            let len2 = adds(adds(mulq15(n[0], n[0]), mulq15(n[1], n[1])), mulq15(n[2], n[2]));
            let e = max(set16(NORMAL_ONE as i32) - len2, zero());
            let k = set16(12288) + mulq15(e, set16(10240));
            let k = mulq15(e, set16(16384) + mulq15(e, k));
            n = n.map(|v| adds(v, mulq15(v, k)));
        }

        // Phong. Light scale and diffuse are Q13 (they reach 3.5); colour leaves as
        // Q10.5 so specular can overshoot 255 before the clamp.
        let mut diffuse = set16((0.35 * Q13) as i32);
        let mut spec = zero();
        if sf.lit {
            // Clamped n . v, Q14.
            let facing = |x, y, z| {
                let d = adds(mulq15(n[0], lerp.at(x)), mulq15(n[1], lerp.at(y)));
                max(adds(d, mulq15(n[2], lerp.at(z))), zero())
            };
            let cone = min(max(lerp.at(sf.cone), zero()), set16(Q12 as i32 - 1));
            let mut scale = mulq15(shl::<3>(cone), lerp.at(sf.atten));
            let ndotl = facing(sf.lx, sf.ly, sf.lz);
            if dr.has_shadow {
                let need = lane_bits(live & gt(scale, zero()) & gt(ndotl, zero()));
                if need != 0 {
                    let (s, t, recv) = (lerp.at(sf.s), lerp.at(sf.t), lerp.at(sf.recv));
                    scale = mulq15(scale, sample_shadow(dr.light, s, t, recv, sf.base_s, sf.base_t, need));
                }
            }
            let ndotl = adds(ndotl, ndotl); // Q15
            diffuse = diffuse + mulq15(mulq15(ndotl, scale), set16((0.8 * Q15) as i32));
            let sd = facing(sf.hx, sf.hy, sf.hz);
            let sd = adds(sd, sd);
            let sd2 = mulq15(sd, sd);
            let sd4 = mulq15(sd2, sd2);
            let sd8 = mulq15(sd4, sd4);
            let sd16 = mulq15(sd8, sd8);
            let sd32 = mulq15(sd16, sd16);
            // 150 * scale in Q10.5: 150 * 32 * 2^15 / 2^13 = 19200.
            spec = mulq15(mulq15(sd32, sd16), mulq15(scale, set16(19200))) & gt(ndotl, zero());
        }
        rgb = rgb.map(|c| min(adds(mulq15(c, diffuse), spec), set16(255 << 5)));

        // Blend and write.
        let pix = px.halves(target);
        let old = pix.map(|p| load(p.cast()));
        if dr.blend {
            let byte = set16(0xff);
            let (rb0, rb1) = (old[0] & byte, old[1] & byte);
            let (mut red, mut blue) = (odd16(rb0, rb1), even16(rb0, rb1));
            if dr.swap_rb {
                (red, blue) = (blue, red);
            }
            let green = even16(shr_u16::<8>(old[0]), shr_u16::<8>(old[1]));
            let a = lerp.at(sf.a);
            let mix = |s: V, d: V| {
                let d = shl::<5>(d);
                d + mulq15(s - d, a)
            };
            rgb = [mix(rgb[0], red), mix(rgb[1], green), mix(rgb[2], blue)];
        }
        let [mut r, g, mut b] = rgb.map(|c| shr::<5>(c));
        if dr.swap_rb {
            (r, b) = (b, r);
        }
        let (lo, hi) = (b | shl::<8>(g), r | set16(0xff00));
        store(select(zip_lo16(live, live), zip_lo16(lo, hi), old[0]), pix[0].cast());
        if both {
            store(select(zip_hi16(live, live), zip_hi16(lo, hi), old[1]), pix[1].cast());
        }

        if dr.depth_write {
            let width = target.width as usize;
            let at = px.y as usize * width + px.x as usize;
            let write = |plane: *mut i16, v: V| {
                let row0 = plane.add(at);
                blend_rows(live, v, row0, if both { row0.add(width) } else { row0 }, both);
            };
            write(target.depth.cast(), px.z);
            for (i, v) in n.into_iter().enumerate() {
                write(target.normal.add(i * width * target.height as usize), v);
            }
        }
    }
}

// ---- Block walker ----
/// Attribute planes premultiplied by 1/w, anchored at v0. Gradients come from
/// differences, so nothing cancels far from the origin.
struct Planes {
    base: [f32; ATTR_COUNT],
    dx: [f32; ATTR_COUNT],
    dy: [f32; ATTR_COUNT],
}
struct BlockCorners<'a> {
    planes: &'a Planes,
    ox: f32, // block origin relative to v0
    oy: f32,
    cx: F32x4, // corner offsets
    cy: F32x4,
    w: F32x4, // 1 / (1/w) at each corner
}
impl BlockCorners<'_> {
    #[inline(always)]
    unsafe fn plane(&self, base: f32, dx: f32, dy: f32) -> F32x4 {
        unsafe {
            let origin = F32x4::splat(base + dx * self.ox + dy * self.oy);
            F32x4::splat(dx).mul_add(self.cx, F32x4::splat(dy).mul_add(self.cy, origin))
        }
    }
    #[inline(always)]
    unsafe fn attrs(&self) -> Attrs {
        let p = self.planes;
        std::array::from_fn(|k| unsafe { self.plane(p.base[k], p.dx[k], p.dy[k]) * self.w })
    }
}

/// Visit every vector with live pixels. `hand_off` runs once per block that has
/// any, and `shade` gets its result with each vector.
#[inline(always)]
unsafe fn walk_blocks<S>(
    target: &FixedTarget,
    edges: &Edges,
    [v0, v1, v2]: [&VertexVaryings; 3],
    setup: &RasterTriangleSetup,
    rect: Rect,
    x_tile_max: i32,
    hand_off: impl Fn(&BlockLerp, &BlockCorners) -> S,
    shade: impl Fn(&S, &BlockLerp, &Pixels),
) {
    unsafe {
        let (cols, odd_row) = lane_columns();
        let inv_area = -1.0 / setup.area;
        let (gx1, gy1) = (setup.a1 * inv_area, setup.b1 * inv_area);
        let (gx2, gy2) = (setup.a2 * inv_area, setup.b2 * inv_area);
        let mut planes = Planes { base: [0.0; ATTR_COUNT], dx: [0.0; ATTR_COUNT], dy: [0.0; ATTR_COUNT] };
        for (i, ((a0, a1), a2)) in v0.attrs().iter().zip(v1.attrs()).zip(v2.attrs()).enumerate() {
            let base = a0 * v0.inv_w;
            let (d1, d2) = (a1 * v1.inv_w - base, a2 * v2.inv_w - base);
            planes.base[i] = base;
            planes.dx[i] = d1 * gx1 + d2 * gx2;
            planes.dy[i] = d1 * gy1 + d2 * gy2;
        }
        let qx = (v1.inv_w - v0.inv_w) * gx1 + (v2.inv_w - v0.inv_w) * gx2;
        let qy = (v1.inv_w - v0.inv_w) * gy1 + (v2.inv_w - v0.inv_w) * gy2;
        let q_least = v0.inv_w.min(v1.inv_w).min(v2.inv_w);

        let mut by = rect.y_min;
        while by <= rect.y_max {
            // Block height for this row of blocks, from how fast 1/w changes.
            let oy = by as f32 + 0.5 - v0.y;
            let q_at = |x: i32| v0.inv_w + qy * oy + qx * (x as f32 + 0.5 - v0.x);
            let limit = MAX_W_CHANGE * q_at(rect.x_min).min(q_at(rect.x_max)).max(q_least);
            let mut split = 0;
            while split < 2 && (qy.abs() * (8 >> split) as f32 > limit || rect.y_max - by < (4 >> split)) {
                split += 1;
            }
            let height = 8 >> split;
            let rows = height.min(rect.y_max - by + 1);
            let narrow = qx.abs() * 8.0 > limit;

            let mut first = rect.x_min;
            while first <= rect.x_max {
                let span = if narrow || rect.x_max - first < 4 { 4 } else { 8 };
                // Keep all 8 columns inside the tile: its neighbours belong to other
                // workers. The columns before `first` were drawn by an earlier block.
                let bx = first.min(x_tile_max - (BLOCK_W as i32 - 1));
                let col = cols - set16(first - bx);
                let ox = first as f32 + 0.5 - v0.x;
                first += span;
                let Some(mut cov) = Coverage::new(edges, bx, by, rows, cols, odd_row) else { continue };
                let col_dead = gt(zero(), col) | gt(col, set16(span - 1));

                let fx = if span == 8 { shl::<12>(col) } else { shl::<13>(col) };
                let mut lerp = BlockLerp { fx, fy: zero() };
                let (right, below) = (span as f32, height as f32);
                let mut corners = BlockCorners {
                    planes: &planes,
                    ox,
                    oy,
                    cx: F32x4::from_array([0.0, right, 0.0, right]),
                    cy: F32x4::from_array([0.0, 0.0, below, below]),
                    w: F32x4::splat(0.0),
                };
                corners.w = F32x4::splat(1.0) / corners.plane(v0.inv_w, qx, qy).max(F32x4::splat(0.5 * q_least));
                let depth = lerp.make(convert_u16(corners.w * F32x4::splat(DEPTH_SCALE)));
                let mut surface = None;
                for j in (0..rows).step_by(VEC_ROWS) {
                    let both = VEC_ROWS == 1 || j + 1 < rows;
                    let mut dead = cov.next(j) | col_dead;
                    if !both {
                        dead = dead | odd_row;
                    }
                    lerp.fy = load(LANE_TABLES.fy[split].as_ptr().add(j as usize * BLOCK_W));
                    if let Some(px) = Pixels::test(target, lerp.at(depth), dead, bx, by + j, both) {
                        shade(surface.get_or_insert_with(|| hand_off(&lerp, &corners)), &lerp, &px);
                    }
                }
            }
            by += height;
        }
    }
}

/// Lit triangle, clipped to a tile.
pub unsafe fn draw_triangle_fixed(
    target: &FixedTarget,
    light: &FixedLighting,
    v0: &VertexVaryings,
    v1: &VertexVaryings,
    v2: &VertexVaryings,
    setup: &RasterTriangleSetup,
    texture: Option<&PackedTexture>,
    tile: Rect,
    depth_write: bool,
) {
    unsafe {
        if !setup.valid {
            return;
        }
        let Some(rect) = tile.clip(setup.x_min, setup.x_max, setup.y_min, setup.y_max) else { return };
        let Some(edges) = Edges::new([v0, v1, v2].map(|v| (v.x, v.y))) else { return };

        let mut dr = Draw {
            target,
            light,
            texture: texture
                .filter(|t| !t.levels.is_empty() && !t.levels[0].rgb.is_empty())
                .map(|t| draw::select_texture_footprint(t, setup, v0, v1, v2, rect.x_min, rect.x_max, rect.y_min, rect.y_max)),
            tap_u: [0; 4],
            tap_v: [0; 4],
            blend: !setup.opaque,
            has_shadow: !light.shadow_depth.is_null() && light.shadow_size > 0,
            depth_write,
            swap_rb: target.format.r_shift == 0, // web canvas order
        };
        if let Some(fp) = dr.texture.as_ref().filter(|fp| fp.taps > 1) {
            for i in 0..fp.taps as usize {
                let t = (i as f32 + 0.5) / fp.taps as f32 - 0.5;
                dr.tap_u[i] = round_int(fp.axis_u * t * fp.level.w as f32 * TEXEL) as i16;
                dr.tap_v[i] = round_int(fp.axis_v * t * fp.level.h as f32 * TEXEL) as i16;
            }
        }

        // ---- Large triangles: hand off at block corners ----
        // Small ones need the edge values themselves in int16 (area under 256 px)
        // and little enough perspective that a linear blend is as good as a
        // divided one.
        let q_least = v0.inv_w.min(v1.inv_w).min(v2.inv_w);
        let q_most = v0.inv_w.max(v1.inv_w).max(v2.inv_w);
        if !Barycentrics::fits(&edges) || q_most > q_least * (1.0 + MAX_W_CHANGE) {
            walk_blocks(
                target, &edges, [v0, v1, v2], setup, rect, tile.x_max,
                |lerp, corners| hand_off(&dr, &corners.attrs(), lerp),
                |surface, lerp, px| shade_vector(&dr, surface, lerp, px),
            );
            return;
        }

        // ---- Small triangles: hand off at the vertices ----
        let (cols, odd_row) = lane_columns();
        let mut bary = Barycentrics::new(&edges);
        let inv_w = F32x4::from_array([v0.inv_w, v1.inv_w, v2.inv_w, v2.inv_w]);
        let depth = TriLerp::default().make(convert_u16(F32x4::splat(DEPTH_SCALE) / inv_w));
        let mut surface = None;
        for by in (rect.y_min..=rect.y_max).step_by(BLOCK_H) {
            let rows = (BLOCK_H as i32).min(rect.y_max - by + 1);
            for first in (rect.x_min..=rect.x_max).step_by(BLOCK_W) {
                let bx = first.min(tile.x_max - (BLOCK_W as i32 - 1));
                let Some(mut cov) = Coverage::new(&edges, bx, by, rows, cols, odd_row) else { continue };
                let col_dead = gt(set16(first - bx), cols);
                bary.begin(&edges, bx, by, cols, odd_row);
                for j in (0..rows).step_by(VEC_ROWS) {
                    let both = VEC_ROWS == 1 || j + 1 < rows;
                    let mut dead = cov.next(j) | col_dead;
                    if !both {
                        dead = dead | odd_row;
                    }
                    let lerp = bary.next();
                    if let Some(px) = Pixels::test(target, lerp.at(depth), dead, bx, by + j, both) {
                        let surface = surface.get_or_insert_with(|| {
                            let (a0, a1, a2) = (v0.attrs(), v1.attrs(), v2.attrs());
                            let at = std::array::from_fn(|k| F32x4::from_array([a0[k], a1[k], a2[k], a2[k]]));
                            hand_off(&dr, &at, &lerp)
                        });
                        shade_vector(&dr, surface, &lerp, &px);
                    }
                }
            }
        }
    }
}

/// Volumetric spotlight cone, added over the lit image; depth-tested, no depth write.
pub unsafe fn draw_cone_fixed(target: &FixedTarget, cone: &LuminaireConeBuffer, light_pos: Vec3, spot_dir: Vec3, tile: Rect) {
    unsafe {
        if !cone.valid {
            return;
        }
        let axis = spot_dir.normalized();
        let rgb_bits = set32(target.format.r_mask | target.format.g_mask | target.format.b_mask);
        for tri in &cone.tris {
            let v = [&tri.v0, &tri.v1, &tri.v2];
            let setup = draw::build_raster_triangle_setup(v[0], v[1], v[2], target.width, target.height);
            if !setup.valid {
                continue;
            }
            let Some(rect) = tile.clip(setup.x_min, setup.x_max, setup.y_min, setup.y_max) else { continue };
            let Some(edges) = Edges::new(v.map(|v| (v.x, v.y))) else { continue };
            walk_blocks(
                target, &edges, v, &setup, rect, tile.x_max,
                |lerp, corners| {
                    // Brightness is smooth, so the whole falloff is evaluated at the
                    // corners and only its result (Q10.5) is interpolated.
                    let [_, _, _, _, _, _, nx, ny, nz, ex, ey, ez, ..] = corners.attrs().map(|a| a.to_array());
                    let glow = std::array::from_fn(|i| {
                        const CONE_LEN: f32 = 4.5;
                        let (n, p) = (Vec3::new(nx[i], ny[i], nz[i]), Vec3::new(ex[i], ey[i], ez[i]));
                        let along = (p.sub(light_pos).dot(axis) / CONE_LEN).clamp(0.0, 1.0);
                        let len2 = (n.squared_norm() * p.squared_norm()).max(1e-12);
                        let edge = (n.dot(p).abs() / (len2.sqrt() * 0.45)).min(1.0);
                        255.0 * 32.0 * 0.22 * (0.5 + 0.5 * (PI * along).cos()) * edge * edge * (3.0 - 2.0 * edge)
                    });
                    let glow = F32x4::from_array(glow);
                    lerp.make(convert_pair(glow, glow, 0.0, 16383.0)[0])
                },
                |glow, lerp, px| {
                    // Same add on every channel: replicate to bytes, saturate.
                    let v = shr::<5>(max(lerp.at(*glow), zero())) & px.live;
                    let v = v | shl::<8>(v);
                    let add_to = |p: *mut u32, twice: V| store(adds_u8(load(p.cast()), twice & rgb_bits), p.cast());
                    let pix = px.halves(target);
                    add_to(pix[0], zip_lo16(v, v));
                    if px.both {
                        add_to(pix[1], zip_hi16(v, v));
                    }
                },
            );
        }
    }
}

// ---- Shadow map ----
/// Twin of draw_shadow_triangle_strip; both write the same 16-bit shadow map.
pub unsafe fn draw_shadow_triangle_fixed(
    shadow_depth: *mut u16,
    shadow_size: i32,
    v0: &ShadowVertex,
    v1: &ShadowVertex,
    v2: &ShadowVertex,
    tile: Rect,
    screendoor_mask: i32,
) {
    unsafe {
        let Some(rect) = tile.clip(
            v0.x.min(v1.x).min(v2.x).floor() as i32,
            v0.x.max(v1.x).max(v2.x).ceil() as i32,
            v0.y.min(v1.y).min(v2.y).floor() as i32,
            v0.y.max(v1.y).max(v2.y).ceil() as i32,
        ) else {
            return;
        };
        let Some(edges) = Edges::new([v0, v1, v2].map(|v| (v.x, v.y))) else { return };

        let (cols, odd_row) = lane_columns();
        // Depth is linear in screen space here, so either handoff is exact.
        let small = Barycentrics::fits(&edges);
        let mut bary = Barycentrics::new(&edges);
        let mut tri_z = Default::default();
        let (mut zx, mut zy) = (0.0, 0.0);
        if small {
            let z = F32x4::from_array([v0.z, v1.z, v2.z, v2.z]);
            tri_z = TriLerp::default().make(convert_u16(z * F32x4::splat(65535.0)));
        } else {
            let area = (v1.x - v0.x) * (v2.y - v0.y) - (v1.y - v0.y) * (v2.x - v0.x);
            if area == 0.0 {
                return;
            }
            let (d1, d2) = ((v1.z - v0.z) * 65535.0 / area, (v2.z - v0.z) * 65535.0 / area);
            zx = d1 * (v2.y - v0.y) - d2 * (v1.y - v0.y);
            zy = d2 * (v1.x - v0.x) - d1 * (v2.x - v0.x);
        }

        for by in (rect.y_min..=rect.y_max).step_by(BLOCK_H) {
            let rows = (BLOCK_H as i32).min(rect.y_max - by + 1);
            for first in (rect.x_min..=rect.x_max).step_by(BLOCK_W) {
                let bx = first.min(tile.x_max - (BLOCK_W as i32 - 1));
                let Some(mut cov) = Coverage::new(&edges, bx, by, rows, cols, odd_row) else { continue };
                let col_dead = gt(set16(first - bx), cols);
                let mut block = BlockLerp { fx: shl::<12>(cols), fy: zero() };
                let mut block_z = Default::default();
                if small {
                    bary.begin(&edges, bx, by, cols, odd_row);
                } else {
                    let z = v0.z * 65535.0 + zx * (bx as f32 + 0.5 - v0.x) + zy * (by as f32 + 0.5 - v0.y);
                    let corners = [z, z + zx * 8.0, z + zy * 8.0, z + (zx + zy) * 8.0];
                    block_z = block.make(convert_u16(F32x4::from_array(corners)));
                }
                for j in (0..rows).step_by(VEC_ROWS) {
                    let both = VEC_ROWS == 1 || j + 1 < rows;
                    let mut dead = cov.next(j) | col_dead;
                    let z = if small {
                        bary.next().at(tri_z)
                    } else {
                        block.fy = load(LANE_TABLES.fy[0].as_ptr().add(j as usize * BLOCK_W));
                        block.at(block_z)
                    };
                    let y = by + j;
                    if screendoor_mask >= 0 {
                        let stipple = &LANE_TABLES.stipple[(screendoor_mask & 7) as usize];
                        let holes = |y: i32| stipple[(y & 3) as usize].as_ptr().add((bx & 3) as usize);
                        dead = dead | load_rows(holes(y), holes(y + 1));
                    }
                    let row0 = shadow_depth.offset(y as isize * shadow_size as isize + bx as isize).cast::<i16>();
                    let row1 = if both { row0.add(shadow_size as usize) } else { row0 };
                    // Dead lanes become the far value, which the min ignores.
                    store_rows(min_u16(load_rows(row0, row1), z | dead), row0, row1, both);
                }
            }
        }
    }
}

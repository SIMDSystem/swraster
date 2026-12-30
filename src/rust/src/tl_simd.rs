//! SIMD kernels of the T&L stage: vertex transform, triangle culling, raster setup
//! and sphere occlusion. Each handles one vertex, triangle or sphere per lane, 8 at a
//! time with AVX2 and 4 with NEON / wasm.

use crate::clip::VertexVaryings;
use crate::cull::OccluderEye;
use crate::draw::RasterTriangleSetup;
use crate::geometry::{Mesh, Stream, TriangleIndices};
use crate::linalg::{Mat4, Vec3};
use crate::render_buffers::{grow, RenderTriangle, ShadowTriangle, TlParams, VECTOR_SLACK};
use crate::render_config as config;
use crate::shadow::ShadowVertex;

use arch::*;

/// One vector of floats. Lane masks are 0 / -1; vertex flags travel in the same type
/// and are only read by `has_bit`.
#[derive(Clone, Copy)]
struct V(Raw);

const LANES: usize = size_of::<V>() / size_of::<f32>();
const ALL_LANES: u32 = (1 << LANES) - 1;
const _: () = assert!(LANES <= VECTOR_SLACK, "kernels store whole vectors past the last element");

/// Operations that map straight onto one intrinsic.
macro_rules! direct {
    ($($name:ident($($arg:ident),*) = $intrinsic:ident;)*) => { $(
        #[inline(always)]
        #[allow(unused_unsafe)]
        pub fn $name($($arg: V),*) -> V {
            // SAFETY: the target feature is enabled for the whole build (cfg on `arch`).
            unsafe { V($intrinsic($($arg.0),*)) }
        }
    )* };
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
mod arch {
    use super::V;
    use std::arch::x86_64::*;

    pub type Raw = __m256;

    direct! {
        add(a, b) = _mm256_add_ps;
        sub(a, b) = _mm256_sub_ps;
        mul(a, b) = _mm256_mul_ps;
        div(a, b) = _mm256_div_ps;
        min(a, b) = _mm256_min_ps;
        max(a, b) = _mm256_max_ps;
        and(a, b) = _mm256_and_ps;
        or(a, b) = _mm256_or_ps;
        sqrt(a) = _mm256_sqrt_ps;
        floor(a) = _mm256_floor_ps;
        ceil(a) = _mm256_ceil_ps;
        mul_add(a, b, c) = _mm256_fmadd_ps;
        mul_sub(a, b, c) = _mm256_fmsub_ps;
        neg_mul_add(a, b, c) = _mm256_fnmadd_ps;
        zip_lo(a, b) = _mm256_unpacklo_ps;
        zip_hi(a, b) = _mm256_unpackhi_ps;
    }
    #[inline(always)]
    pub fn le(a: V, b: V) -> V {
        unsafe { V(_mm256_cmp_ps::<_CMP_LE_OQ>(a.0, b.0)) }
    }
    #[inline(always)]
    pub fn lt(a: V, b: V) -> V {
        unsafe { V(_mm256_cmp_ps::<_CMP_LT_OQ>(a.0, b.0)) }
    }
    #[inline(always)]
    pub fn abs(a: V) -> V {
        unsafe { V(_mm256_andnot_ps(_mm256_set1_ps(-0.0), a.0)) }
    }
    #[inline(always)]
    pub fn trunc(a: V) -> V {
        unsafe { V(_mm256_round_ps::<{ _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC }>(a.0)) }
    }
    /// The same numbers as int32.
    #[inline(always)]
    pub fn to_i32(a: V) -> V {
        unsafe { V(_mm256_castsi256_ps(_mm256_cvttps_epi32(a.0))) }
    }
    /// True where the single bit `bit` is set.
    #[inline(always)]
    pub fn has_bit(a: V, bit: i32) -> V {
        unsafe {
            let bit = _mm256_set1_epi32(bit);
            V(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(a.0), bit), bit)))
        }
    }
    #[inline(always)]
    pub fn set(v: f32) -> V {
        unsafe { V(_mm256_set1_ps(v)) }
    }
    /// One bit per lane of a mask.
    #[inline(always)]
    pub fn lane_bits(mask: V) -> u32 {
        unsafe { _mm256_movemask_ps(mask.0) as u32 }
    }
    #[inline(always)]
    pub unsafe fn load(p: *const f32) -> V {
        unsafe { V(_mm256_loadu_ps(p)) }
    }
    #[inline(always)]
    pub unsafe fn store(v: V, p: *mut f32) {
        unsafe { _mm256_storeu_ps(p, v.0) }
    }
    /// A vector's groups of four floats.
    #[inline(always)]
    pub unsafe fn load_rows(address: impl Fn(usize) -> *const f32, k: usize) -> V {
        unsafe { V(_mm256_loadu2_m128(address(k + 4), address(k))) }
    }
    #[inline(always)]
    pub unsafe fn store_rows(v: V, address: impl Fn(usize) -> *mut f32, k: usize) {
        unsafe { _mm256_storeu2_m128(address(k + 4), address(k), v.0) }
    }
}

#[cfg(target_arch = "aarch64")]
mod arch {
    use super::V;
    use std::arch::aarch64::*;

    pub type Raw = float32x4_t;

    direct! {
        add(a, b) = vaddq_f32;
        sub(a, b) = vsubq_f32;
        mul(a, b) = vmulq_f32;
        div(a, b) = vdivq_f32;
        min(a, b) = vminq_f32;
        max(a, b) = vmaxq_f32;
        sqrt(a) = vsqrtq_f32;
        abs(a) = vabsq_f32;
        floor(a) = vrndmq_f32;
        ceil(a) = vrndpq_f32;
        trunc(a) = vrndq_f32;
        zip_lo(a, b) = vzip1q_f32;
        zip_hi(a, b) = vzip2q_f32;
    }
    #[inline(always)]
    pub fn mul_add(a: V, b: V, c: V) -> V {
        unsafe { V(vfmaq_f32(c.0, a.0, b.0)) }
    }
    #[inline(always)]
    pub fn mul_sub(a: V, b: V, c: V) -> V {
        unsafe { V(vnegq_f32(vfmsq_f32(c.0, a.0, b.0))) }
    }
    #[inline(always)]
    pub fn neg_mul_add(a: V, b: V, c: V) -> V {
        unsafe { V(vfmsq_f32(c.0, a.0, b.0)) }
    }
    #[inline(always)]
    pub fn and(a: V, b: V) -> V {
        unsafe { V(vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(a.0), vreinterpretq_u32_f32(b.0)))) }
    }
    #[inline(always)]
    pub fn or(a: V, b: V) -> V {
        unsafe { V(vreinterpretq_f32_u32(vorrq_u32(vreinterpretq_u32_f32(a.0), vreinterpretq_u32_f32(b.0)))) }
    }
    #[inline(always)]
    pub fn le(a: V, b: V) -> V {
        unsafe { V(vreinterpretq_f32_u32(vcleq_f32(a.0, b.0))) }
    }
    #[inline(always)]
    pub fn lt(a: V, b: V) -> V {
        unsafe { V(vreinterpretq_f32_u32(vcltq_f32(a.0, b.0))) }
    }
    /// The same numbers as int32.
    #[inline(always)]
    pub fn to_i32(a: V) -> V {
        unsafe { V(vreinterpretq_f32_s32(vcvtq_s32_f32(a.0))) }
    }
    /// True where the single bit `bit` is set.
    #[inline(always)]
    pub fn has_bit(a: V, bit: i32) -> V {
        unsafe { V(vreinterpretq_f32_u32(vtstq_s32(vreinterpretq_s32_f32(a.0), vdupq_n_s32(bit)))) }
    }
    #[inline(always)]
    pub fn set(v: f32) -> V {
        unsafe { V(vdupq_n_f32(v)) }
    }
    /// One bit per lane of a mask.
    #[inline(always)]
    pub fn lane_bits(mask: V) -> u32 {
        const BIT: [u32; 4] = [1, 2, 4, 8];
        unsafe { vaddvq_u32(vandq_u32(vreinterpretq_u32_f32(mask.0), vld1q_u32(BIT.as_ptr()))) }
    }
    #[inline(always)]
    pub unsafe fn load(p: *const f32) -> V {
        unsafe { V(vld1q_f32(p)) }
    }
    #[inline(always)]
    pub unsafe fn store(v: V, p: *mut f32) {
        unsafe { vst1q_f32(p, v.0) }
    }
    /// A vector's groups of four floats: just the first here.
    #[inline(always)]
    pub unsafe fn load_rows(address: impl Fn(usize) -> *const f32, k: usize) -> V {
        unsafe { load(address(k)) }
    }
    #[inline(always)]
    pub unsafe fn store_rows(v: V, address: impl Fn(usize) -> *mut f32, k: usize) {
        unsafe { store(v, address(k)) }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod arch {
    use super::V;
    use std::arch::wasm32::*;

    pub type Raw = v128;

    direct! {
        add(a, b) = f32x4_add;
        sub(a, b) = f32x4_sub;
        mul(a, b) = f32x4_mul;
        div(a, b) = f32x4_div;
        min(a, b) = f32x4_min;
        max(a, b) = f32x4_max;
        and(a, b) = v128_and;
        or(a, b) = v128_or;
        sqrt(a) = f32x4_sqrt;
        abs(a) = f32x4_abs;
        floor(a) = f32x4_floor;
        ceil(a) = f32x4_ceil;
        trunc(a) = f32x4_trunc;
        le(a, b) = f32x4_le;
        lt(a, b) = f32x4_lt;
        to_i32(a) = i32x4_trunc_sat_f32x4;
    }
    #[inline(always)]
    pub fn zip_lo(a: V, b: V) -> V {
        V(i32x4_shuffle::<0, 4, 1, 5>(a.0, b.0))
    }
    #[inline(always)]
    pub fn zip_hi(a: V, b: V) -> V {
        V(i32x4_shuffle::<2, 6, 3, 7>(a.0, b.0))
    }
    #[inline(always)]
    pub fn mul_add(a: V, b: V, c: V) -> V {
        a * b + c
    }
    #[inline(always)]
    pub fn mul_sub(a: V, b: V, c: V) -> V {
        a * b - c
    }
    #[inline(always)]
    pub fn neg_mul_add(a: V, b: V, c: V) -> V {
        c - a * b
    }
    /// True where the single bit `bit` is set.
    #[inline(always)]
    pub fn has_bit(a: V, bit: i32) -> V {
        let bit = i32x4_splat(bit);
        V(i32x4_eq(v128_and(a.0, bit), bit))
    }
    #[inline(always)]
    pub fn set(v: f32) -> V {
        V(f32x4_splat(v))
    }
    /// One bit per lane of a mask.
    #[inline(always)]
    pub fn lane_bits(mask: V) -> u32 {
        i32x4_bitmask(mask.0) as u32
    }
    #[inline(always)]
    pub unsafe fn load(p: *const f32) -> V {
        unsafe { V(v128_load(p.cast())) }
    }
    #[inline(always)]
    pub unsafe fn store(v: V, p: *mut f32) {
        unsafe { v128_store(p.cast(), v.0) }
    }
    /// A vector's groups of four floats: just the first here.
    #[inline(always)]
    pub unsafe fn load_rows(address: impl Fn(usize) -> *const f32, k: usize) -> V {
        unsafe { load(address(k)) }
    }
    #[inline(always)]
    pub unsafe fn store_rows(v: V, address: impl Fn(usize) -> *mut f32, k: usize) {
        unsafe { store(v, address(k)) }
    }
}

macro_rules! operators {
    ($($trait:ident::$method:ident = $function:ident;)*) => { $(
        impl std::ops::$trait for V {
            type Output = V;
            #[inline(always)]
            fn $method(self, rhs: V) -> V {
                $function(self, rhs)
            }
        }
    )* };
}
operators! {
    Add::add = add;
    Sub::sub = sub;
    Mul::mul = mul;
    Div::div = div;
    BitAnd::bitand = and;
    BitOr::bitor = or;
}

/// Vertex flags: `bits` in every lane.
#[inline(always)]
fn set_bits(bits: i32) -> V {
    set(f32::from_bits(bits as u32))
}
#[inline(always)]
fn min3(a: V, b: V, c: V) -> V {
    min(a, min(b, c))
}
#[inline(always)]
fn max3(a: V, b: V, c: V) -> V {
    max(a, max(b, c))
}
/// Indices of the set bits, lowest first.
#[inline(always)]
fn each_bit(mut bits: u32) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        let k = (bits != 0).then(|| bits.trailing_zeros() as usize);
        bits &= bits.wrapping_sub(1);
        k
    })
}
/// The lanes holding elements `i..count`.
#[inline(always)]
fn live_lanes(i: usize, count: usize) -> u32 {
    if count - i < LANES { (1 << (count - i)) - 1 } else { ALL_LANES }
}

#[derive(Clone, Copy)]
struct Vec3V {
    x: V,
    y: V,
    z: V,
}
impl Vec3V {
    #[inline(always)]
    fn splat(v: Vec3) -> Vec3V {
        Vec3V { x: set(v.x), y: set(v.y), z: set(v.z) }
    }
    #[inline(always)]
    fn sub(self, b: Vec3V) -> Vec3V {
        Vec3V { x: self.x - b.x, y: self.y - b.y, z: self.z - b.z }
    }
    #[inline(always)]
    fn scale(self, s: V) -> Vec3V {
        Vec3V { x: self.x * s, y: self.y * s, z: self.z * s }
    }
    #[inline(always)]
    fn dot(self, b: Vec3V) -> V {
        mul_add(self.x, b.x, mul_add(self.y, b.y, self.z * b.z))
    }
    #[inline(always)]
    fn cross(self, b: Vec3V) -> Vec3V {
        Vec3V {
            x: mul_sub(self.y, b.z, self.z * b.y),
            y: mul_sub(self.z, b.x, self.x * b.z),
            z: mul_sub(self.x, b.y, self.y * b.x),
        }
    }
}

/// One matrix row; `point` includes the translation, `direction` does not.
#[derive(Clone, Copy)]
struct Row {
    xyz: Vec3V,
    w: V,
}
impl Row {
    #[inline(always)]
    fn new(m: &Mat4, r: usize) -> Row {
        let [x, y, z, w] = m.m[r];
        Row { xyz: Vec3V::splat(Vec3::new(x, y, z)), w: set(w) }
    }
    #[inline(always)]
    fn point(&self, p: Vec3V) -> V {
        mul_add(self.xyz.x, p.x, mul_add(self.xyz.y, p.y, mul_add(self.xyz.z, p.z, self.w)))
    }
    #[inline(always)]
    fn direction(&self, p: Vec3V) -> V {
        self.xyz.dot(p)
    }
}

// ---- Four floats per element <-> four vectors ----
type Quad = [V; 4];

/// 4x4 transpose within each 128-bit half; its own inverse.
#[inline(always)]
fn transpose([a, b, c, d]: Quad) -> Quad {
    let (ac0, ac1) = (zip_lo(a, c), zip_hi(a, c));
    let (bd0, bd1) = (zip_lo(b, d), zip_hi(b, d));
    [zip_lo(ac0, bd0), zip_hi(ac0, bd0), zip_lo(ac1, bd1), zip_hi(ac1, bd1)]
}
/// Element `lane` is the four floats at `address(lane)`.
#[inline(always)]
unsafe fn load4(address: impl Fn(usize) -> *const f32) -> Quad {
    unsafe { transpose([load_rows(&address, 0), load_rows(&address, 1), load_rows(&address, 2), load_rows(&address, 3)]) }
}
/// Write four floats of each of the LANES elements from `first`, starting at float
/// `offset` of the element.
#[inline(always)]
unsafe fn store4<T>(q: Quad, first: *mut T, offset: usize) {
    const { assert!(size_of::<T>() % 16 == 0, "stored in groups of four floats") }
    let address = |k: usize| unsafe { first.add(k).cast::<f32>().add(offset) };
    let [a, b, c, d] = transpose(q);
    unsafe {
        store_rows(a, address, 0);
        store_rows(b, address, 1);
        store_rows(c, address, 2);
        store_rows(d, address, 3);
    }
}

// ---- Vertices ----
/// In front of the camera near plane.
const OUTSIDE_NEAR: i32 = 1;
/// In front of the spotlight's.
const OUTSIDE_SHADOW_NEAR: i32 = 2;
/// Outside the spotlight's outer cone.
const OUTSIDE_CONE: i32 = 4;

#[derive(Clone, Copy, Default)]
#[repr(C)]
pub struct EyeVertex {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    flags: i32,
}

/// Transform every vertex of `mesh` once. Always fills `eye`; appends to `varyings`
/// when the instance is on camera and to `shadow_out` when it can cast a shadow.
/// Vertices in front of a near plane hold garbage there: their flag sends triangles
/// to the clipper.
pub fn transform_vertices(
    mesh: &Mesh,
    model_view: &Mat4,
    tl: &TlParams,
    tint: Option<Vec3>,
    eye: &mut Vec<EyeVertex>,
    varyings: Option<&mut Vec<VertexVaryings>>,
    shadow_out: Option<&mut Vec<ShadowVertex>>,
) {
    let mv: [Row; 3] = std::array::from_fn(|r| Row::new(model_view, r));
    let pr: [Row; 4] = std::array::from_fn(|r| Row::new(&tl.projection, r));
    let sh: [Row; 4] = std::array::from_fn(|r| Row::new(&tl.shadow_matrix, r));
    let shadow_view_z = Row::new(&tl.shadow_view, 2);
    let (light_pos, light_dir, spot_dir) = (Vec3V::splat(tl.light_pos), Vec3V::splat(tl.light_dir), Vec3V::splat(tl.spot_dir));
    let (one, zero) = (set(1.0), set(0.0));
    let (half_w, half_h) = (set(0.5 * tl.screen_width as f32), set(0.5 * tl.screen_height as f32));
    let map_scale = set((config::SHADOW_MAP_SIZE - 1) as f32);
    let outer_cos2 = set(tl.spot_outer_cos * tl.spot_outer_cos);
    let tint = tint.map(Vec3V::splat);
    let count = mesh.vertex_count;

    // SAFETY: streams and `eye` hold `stride` elements, a multiple of 8 covering
    // `count`; `grow` leaves a vector of slack; every element up to `count` is written
    // before set_len.
    unsafe {
        if eye.len() < mesh.stride {
            eye.resize(mesh.stride, EyeVertex::default());
        }
        let eye = eye.as_mut_ptr();
        let varyings = varyings.map(|v| (grow(v, count), v));
        let shadow_out = shadow_out.map(|v| (grow(v, count), v));

        for i in (0..count).step_by(LANES) {
            let read = |s: Stream| load(mesh.stream(s).add(i));
            let p = Vec3V { x: read(Stream::Px), y: read(Stream::Py), z: read(Stream::Pz) };
            let e = Vec3V { x: mv[0].point(p), y: mv[1].point(p), z: mv[2].point(p) };
            let mut flags = lt(zero, e.z + set(config::NEAR_PLANE)) & set_bits(OUTSIDE_NEAR);
            let [s, t, r, q] = [sh[0].point(e), sh[1].point(e), sh[2].point(e), sh[3].point(e)];

            if let Some((out, _)) = &shadow_out {
                let inv_q = one / q;
                store4([s * inv_q * map_scale, t * inv_q * map_scale, r * inv_q, zero], out.add(i), 0);
                if tl.use_spotlight {
                    let in_front = lt(zero, shadow_view_z.point(e) + set(tl.shadow_near));
                    let from_light = e.sub(light_pos);
                    let along = from_light.dot(spot_dir);
                    let off_cone = le(along, zero) | lt(along * along, outer_cos2 * from_light.dot(from_light));
                    flags = flags | (in_front & set_bits(OUTSIDE_SHADOW_NEAR)) | (off_cone & set_bits(OUTSIDE_CONE));
                }
            }
            store4([e.x, e.y, e.z, flags], eye.add(i), 0);

            let Some((out, _)) = &varyings else { continue };
            let inv_w = one / pr[3].point(e);
            let src_n = Vec3V { x: read(Stream::Nx), y: read(Stream::Ny), z: read(Stream::Nz) };
            // The model-view 3x3 is orthonormal, so unit normals stay unit.
            let n = Vec3V { x: mv[0].direction(src_n), y: mv[1].direction(src_n), z: mv[2].direction(src_n) };
            let mut color = match tint {
                Some(tint) => tint,
                None => Vec3V { x: read(Stream::R), y: read(Stream::G), z: read(Stream::B) },
            };
            if !config::ENABLE_PHONG_SHADING {
                let mut l = light_dir;
                let mut light_scale = one;
                if tl.use_spotlight {
                    l = light_pos.sub(e);
                    let len2 = max(l.dot(l), set(1e-6));
                    l = l.scale(one / sqrt(len2));
                    let cone = (zero - l.dot(spot_dir) - set(tl.spot_outer_cos)) * set(1.0 / (tl.spot_inner_cos - tl.spot_outer_cos));
                    light_scale = min(one, max(zero, cone)) * (set(3.5) / mul_add(set(0.004), len2, one));
                }
                color = color.scale(mul_add(max(zero, n.dot(l)) * set(0.8), light_scale, set(0.35)));
            }
            let out = out.add(i);
            const { assert!(size_of::<VertexVaryings>() == 20 * 4, "written as five groups of four floats") }
            store4(
                [
                    mul_add(pr[0].point(e), inv_w, one) * half_w,
                    neg_mul_add(pr[1].point(e), inv_w, one) * half_h,
                    pr[2].point(e) * inv_w,
                    inv_w,
                ],
                out,
                0,
            );
            store4([color.x, color.y, color.z, read(Stream::A)], out, 4);
            store4([read(Stream::U), read(Stream::V), n.x, n.y], out, 8);
            store4([n.z, e.x, e.y, e.z], out, 12);
            store4([s, t, r, q], out, 16);
        }
        if let Some((_, v)) = varyings {
            v.set_len(v.len() + count);
        }
        if let Some((_, v)) = shadow_out {
            v.set_len(v.len() + count);
        }
    }
}

// ---- Triangle culling ----
/// Indices into Mesh::triangles. The `clip` lists straddle a near plane.
#[derive(Default)]
pub struct CullLists {
    pub camera: Vec<u32>,
    pub camera_clip: Vec<u32>,
    pub shadow: Vec<u32>,
    pub shadow_clip: Vec<u32>,
}

/// Lit side for the camera, unlit side for the shadow map (which avoids acne).
pub fn cull_triangles(
    mesh: &Mesh,
    eye: &[EyeVertex],
    tl: &TlParams,
    camera: bool,
    shadow: bool,
    cone_cull: bool,
    lists: &mut CullLists,
) {
    for list in [&mut lists.camera, &mut lists.camera_clip, &mut lists.shadow, &mut lists.shadow_clip] {
        list.clear();
    }
    let light = Vec3V::splat(if tl.use_spotlight { tl.light_pos } else { tl.light_dir });
    let zero = set(0.0);
    let tris = &mesh.triangles[..];
    assert!(eye.len() >= mesh.vertex_count);
    for i in (0..tris.len()).step_by(LANES) {
        // SAFETY: build_mesh only makes indices below vertex_count.
        let corner = |c: usize| unsafe {
            load4(|k| eye.as_ptr().add(tris.get_unchecked((i + k).min(tris.len() - 1)).v[c] as usize).cast())
        };
        let ([x0, y0, z0, f0], [x1, y1, z1, f1], [x2, y2, z2, f2]) = (corner(0), corner(1), corner(2));
        let (p0, p1, p2) = (Vec3V { x: x0, y: y0, z: z0 }, Vec3V { x: x1, y: y1, z: z1 }, Vec3V { x: x2, y: y2, z: z2 });
        let n = p1.sub(p0).cross(p2.sub(p0));
        let any = |bit: i32| lane_bits(has_bit(f0 | f1 | f2, bit));
        let all = |bit: i32| lane_bits(has_bit(f0 & f1 & f2, bit));
        let live = live_lanes(i, tris.len());
        let append = |list: &mut Vec<u32>, bits: u32| list.extend(each_bit(bits & live).map(|k| (i + k) as u32));
        if camera {
            let clipped = any(OUTSIDE_NEAR);
            append(&mut lists.camera, lane_bits(le(n.dot(p0), zero)) & !clipped);
            append(&mut lists.camera_clip, clipped & !all(OUTSIDE_NEAR));
        }
        if shadow {
            let to_light = if tl.use_spotlight { light.sub(p0) } else { light };
            let mut casts = lane_bits(lt(n.dot(to_light), zero));
            if cone_cull {
                casts &= !all(OUTSIDE_CONE);
            }
            let clipped = any(OUTSIDE_SHADOW_NEAR);
            append(&mut lists.shadow, casts & !clipped);
            append(&mut lists.shadow_clip, casts & clipped & !all(OUTSIDE_SHADOW_NEAR));
        }
    }
}

// ---- Tiles ----
#[derive(Clone, Copy)]
pub struct TileRange {
    pub first_col: i32,
    pub last_col: i32,
    pub first_row: i32,
    pub last_row: i32,
}

/// Each lane's tiles, from inclusive whole-pixel bounds already clamped to the surface.
/// The operands are small integers, so the rounded quotient never reaches the next one.
#[inline(always)]
fn tile_ranges([x_min, x_max, y_min, y_max]: Quad, width: i32, height: i32) -> [TileRange; LANES] {
    let tile = |v: V, splits: i32, extent: i32| to_i32(v * set(splits as f32) / set(extent as f32));
    let mut out = [TileRange { first_col: 0, last_col: 0, first_row: 0, last_row: 0 }; LANES];
    let ranges = [
        tile(x_min, config::TILE_X_SPLITS, width),
        tile(x_max, config::TILE_X_SPLITS, width),
        tile(y_min, config::NUM_STRIPS, height),
        tile(y_max, config::NUM_STRIPS, height),
    ];
    // SAFETY: four int32 in each of LANES elements.
    unsafe { store4(ranges, out.as_mut_ptr(), 0) };
    out
}
/// True where [lo, hi] contains a pixel centre, with room for the fixed-point raster's
/// snap to 1/64 px. Slivers between centres never draw.
#[inline(always)]
fn spans_center(lo: V, hi: V) -> V {
    le(ceil(lo - set(0.5 + 1.0 / 64.0)), floor(hi - set(0.5 - 1.0 / 64.0)))
}
#[inline(always)]
fn to_array(v: V) -> [f32; LANES] {
    let mut out = [0.0; LANES];
    // SAFETY: exactly one vector long.
    unsafe { store(v, out.as_mut_ptr()) };
    out
}

// ---- Raster setup ----
/// What every triangle of one instance shares.
#[derive(Clone, Copy)]
pub struct Surface {
    pub texture_id: i32,
    pub opaque: bool,
    pub debug_unlit_red: bool,
    pub width: i32,
    pub height: i32,
}

/// Appends the triangles that can touch a pixel to `out` and calls
/// emit(index in out, mean z, tiles) for each.
#[inline(always)]
pub fn setup_triangles(
    tris: &[TriangleIndices],
    vertices: &[VertexVaryings],
    surface: Surface,
    out: &mut Vec<RenderTriangle>,
    mut emit: impl FnMut(usize, f32, TileRange),
) {
    let Surface { texture_id, opaque, debug_unlit_red, width, height } = surface;
    let (half, zero) = (set(0.5), set(0.0));
    let (last_x, last_y) = (set((width - 1) as f32), set((height - 1) as f32));
    for i in (0..tris.len()).step_by(LANES) {
        let corner = |c: usize| unsafe {
            load4(|k| {
                let v = tris.get_unchecked((i + k).min(tris.len() - 1)).v[c] as usize;
                debug_assert!(v < vertices.len());
                vertices.as_ptr().add(v).cast()
            })
        };
        let ([x0, y0, z0, w0], [x1, y1, z1, w1], [x2, y2, z2, w2]) = (corner(0), corner(1), corner(2));
        let (x_lo, x_hi) = (min3(x0, x1, x2), max3(x0, x1, x2));
        let (y_lo, y_hi) = (min3(y0, y1, y2), max3(y0, y1, y2));
        let (x_min, x_max) = (max(trunc(x_lo), zero), min(trunc(x_hi), last_x));
        let (y_min, y_max) = (max(trunc(y_lo), zero), min(trunc(y_hi), last_y));
        // Edge functions w0:v1->v2, w1:v2->v0, w2:v0->v1; a=dw/dx, b=dw/dy.
        let (a0, b0) = (y2 - y1, x1 - x2);
        let (a1, b1) = (y0 - y2, x2 - x0);
        let (a2, b2) = (y1 - y0, x0 - x1);
        // The int16 back end's plane slopes depend on its sign.
        let area = mul_sub(a1, b2, a2 * b1);

        let keep = le(set(0.0001), abs(area)) & spans_center(x_lo, x_hi) & spans_center(y_lo, y_hi) & le(x_min, x_max) & le(y_min, y_max);
        let bits = lane_bits(keep) & live_lanes(i, tris.len());
        if bits == 0 {
            continue;
        }

        // Edge constants anchored at the pixel centre and computed once per triangle,
        // so every tile sees identical edge values (watertight shared edges).
        let edge_constant = |a: V, b: V, x: V, y: V| mul_add(a, half - x, b * (half - y));
        let k0 = edge_constant(a0, b0, x2, y2);
        let k1 = edge_constant(a1, b1, x0, y0);
        let k2 = edge_constant(a2, b2, x1, y1);
        let (invw_max, invw_min) = (max3(w0, w1, w2), min3(w0, w1, w2));
        let span = (invw_max - invw_min) / max(invw_max, set(0.000001));
        let extent = max(x_max - x_min, y_max - y_min);
        let perspective = lt(set(config::NORMAL_PERSPECTIVE_THRESHOLD), span * extent) & set_bits(1);

        const { assert!(size_of::<RasterTriangleSetup>() == 16 * 4, "written as four groups of four words") }
        let mut setups = [RasterTriangleSetup::default(); LANES];
        // SAFETY: each group is inside its element, of the 16 checked above.
        unsafe {
            let to = setups.as_mut_ptr();
            store4([to_i32(x_min), to_i32(x_max), to_i32(y_min), to_i32(y_max)], to, 0);
            store4([area, a0, b0, a1], to, 4);
            store4([b1, a2, b2, k0], to, 8);
            store4([k1, k2, perspective, set_bits(opaque as i32)], to, 12);
        }
        let mean_z = to_array((z0 + (z1 + z2)) * set(1.0 / 3.0));
        let tiles = tile_ranges([x_min, x_max, y_min, y_max], width, height);
        for k in each_bit(bits) {
            let index = out.len();
            out.push(RenderTriangle { setup: setups[k], indices: tris[i + k], texture_id, debug_unlit_red });
            emit(index, mean_z[k], tiles[k]);
        }
    }
}

/// The shadow map's counterpart: its rasterizer needs no setup, only bounds and tiles.
#[inline(always)]
pub fn setup_shadow_triangles(
    tris: &[TriangleIndices],
    vertices: &[ShadowVertex],
    screendoor_mask: i32,
    out: &mut Vec<ShadowTriangle>,
    mut emit: impl FnMut(usize, f32, TileRange),
) {
    let (zero, last) = (set(0.0), set((config::SHADOW_MAP_SIZE - 1) as f32));
    for i in (0..tris.len()).step_by(LANES) {
        let corner = |c: usize| unsafe {
            load4(|k| {
                let v = tris.get_unchecked((i + k).min(tris.len() - 1)).v[c] as usize;
                debug_assert!(v < vertices.len());
                vertices.as_ptr().add(v).cast()
            })
        };
        let ([x0, y0, z0, _], [x1, y1, z1, _], [x2, y2, z2, _]) = (corner(0), corner(1), corner(2));
        let (x_lo, x_hi) = (min3(x0, x1, x2), max3(x0, x1, x2));
        let (y_lo, y_hi) = (min3(y0, y1, y2), max3(y0, y1, y2));
        let (x_min, x_max, y_min, y_max) = (floor(x_lo), ceil(x_hi), floor(y_lo), ceil(y_hi));
        let on_map = le(zero, x_max) & le(x_min, last) & le(zero, y_max) & le(y_min, last);
        let bits = lane_bits(on_map & spans_center(x_lo, x_hi) & spans_center(y_lo, y_hi)) & live_lanes(i, tris.len());
        if bits == 0 {
            continue;
        }
        let mean_z = to_array((z0 + (z1 + z2)) * set(1.0 / 3.0));
        let tiles = tile_ranges([x_min, x_max, y_min, y_max].map(|v| min(max(v, zero), last)), config::SHADOW_MAP_SIZE, config::SHADOW_MAP_SIZE);
        for k in each_bit(bits) {
            let index = out.len();
            out.push(ShadowTriangle { indices: tris[i + k], screendoor_mask });
            emit(index, mean_z[k], tiles[k]);
        }
    }
}

// ---- Occlusion ----
/// LANES occluders from `i` as centre and radius, the last one repeated past the end.
#[inline(always)]
fn load_occluders(occluders: &[OccluderEye], i: usize) -> (Vec3V, V) {
    const { assert!(size_of::<OccluderEye>() == 4 * 4, "loaded as four floats") }
    // SAFETY: clamped to the slice.
    let [x, y, z, radius] = unsafe { load4(|k| occluders.as_ptr().add((i + k).min(occluders.len() - 1)).cast()) };
    (Vec3V { x, y, z }, radius)
}

/// Is a sphere at `p` fully hidden behind any occluder, seen from the point `viewer`?
/// With A and B the half-angles of occluder and sphere, hidden means the angle between
/// their centres is at most A - 2B; sin and cos of both follow from the radii.
pub fn occluded_from_point(viewer: Vec3, p: Vec3, p_radius: f32, occluders: &[OccluderEye]) -> bool {
    let to_p = p.sub(viewer);
    let p_dist2 = to_p.squared_norm();
    let p_dist = p_dist2.sqrt();
    let sin_b = (p_radius / p_dist).min(0.999);
    let cos_2b = 1.0 - 2.0 * sin_b * sin_b;
    let sin_2b = 2.0 * sin_b * (1.0 - sin_b * sin_b).sqrt();
    if cos_2b <= 0.0 {
        return false;
    }
    let (eye, to_p) = (Vec3V::splat(viewer), Vec3V::splat(to_p));
    (0..occluders.len()).step_by(LANES).any(|i| {
        let (center, radius) = load_occluders(occluders, i);
        let to_occ = center.sub(eye);
        let dist2 = to_occ.dot(to_occ);
        let dist = sqrt(dist2);
        let sin_a = min(set(0.999), radius / dist);
        let cos_a = sqrt(neg_mul_add(sin_a, sin_a, set(1.0)));
        let cos_limit = mul_add(cos_a, set(cos_2b), sin_a * set(sin_2b));
        let nearer = lt(set(0.000001), dist2) & lt(dist2, set(p_dist2));
        let covers = lt(set(sin_2b), sin_a) & le(cos_limit * (dist * set(p_dist)), to_occ.dot(to_p));
        lane_bits(nearer & covers) != 0
    })
}

/// The same for a directional light: inside the cylinder an occluder casts along
/// -light_dir?
pub fn occluded_from_direction(light_dir: Vec3, p: Vec3, p_radius: f32, occluders: &[OccluderEye]) -> bool {
    let (p, axis) = (Vec3V::splat(p), Vec3V::splat(light_dir));
    (0..occluders.len()).step_by(LANES).any(|i| {
        let (center, radius) = load_occluders(occluders, i);
        let to_occ = center.sub(p);
        let behind = to_occ.dot(axis);
        let reach = radius + set(p_radius);
        let inside = le(neg_mul_add(behind, behind, to_occ.dot(to_occ)), reach * reach);
        lane_bits(lt(set(p_radius), behind) & inside) != 0
    })
}

//! Hemisphere SSAO in int16, one kernel tap at a time across a vector of pixels
//! (the float version runs four taps of one pixel at a time). Same kernel, radius,
//! bias and falloff as draw::apply_ssao_strip; reads the 16-bit linear depth buffer.

use crate::draw::{KERNEL_SIZE, SSAO_KERNEL_X, SSAO_KERNEL_Y, SSAO_KERNEL_Z};
use crate::fixed_simd::*;
use crate::raster_fixed::{FixedTarget, Rect, DEPTH_SCALE};

const WORLD_RADIUS: f32 = 0.7;
const DEPTH_BIAS: f32 = 0.03;
const MAX_RADIUS_PX: i32 = 16; // keeps reads inside the 3x3 tile neighbourhood
const Q15: f32 = 32767.0;
// range_falloff is fitted to a radius of 224 depth steps.
const _: () = assert!(WORLD_RADIUS * DEPTH_SCALE > 223.0 && WORLD_RADIUS * DEPTH_SCALE < 225.0);

struct SsaoTables {
    taps: [[i16; 3]; KERNEL_SIZE],
    lane: [i16; LANES],  // 0, 1, 2, ...
    noise: [i16; LANES], // interleaved gradient noise step per column, turns * 2^16
}
static TABLES: SsaoTables = {
    let mut t = SsaoTables { taps: [[0; 3]; KERNEL_SIZE], lane: [0; LANES], noise: [0; LANES] };
    let mut i = 0;
    while i < KERNEL_SIZE {
        t.taps[i] = [
            round_int(SSAO_KERNEL_X[i] * Q15) as i16,
            round_int(SSAO_KERNEL_Y[i] * Q15) as i16,
            round_int(SSAO_KERNEL_Z[i] * Q15) as i16,
        ];
        i += 1;
    }
    let mut i = 0;
    while i < LANES {
        t.lane[i] = i as i16;
        t.noise[i] = round_int(0.06711056 * 65536.0 * i as f32) as i16;
        i += 1;
    }
    t
};

/// Negate where `sign` is -1.
#[inline(always)]
fn neg_if(v: V, sign: V) -> V {
    (v ^ sign) - sign
}
#[inline(always)]
fn neg(v: V) -> V {
    zero() - v
}

/// sin(pi * x) for x in Q15 [-1, 1): a parabola plus one correction, within 0.1%.
#[inline(always)]
fn sin_pi(x: V) -> V {
    let p = mulq15(x, set16(32767) - abs(x));
    let p = adds(p, p);
    let p = adds(p, p);
    p + mulq15(mulq15(p, abs(p)) - p, set16((0.225 * Q15) as i32))
}

/// 1 / (1 + a) for a in Q15 [0, 1]: linear guess, two Newton steps. Q15 result.
#[inline(always)]
fn recip_one_plus(a: V) -> V {
    let d = set16(16384) + shr::<1>(a); // (1 + a) / 2, Q15
    let mut y = set16(23130) - mulq15(d, set16(15420)); // 48/17 - 32/17 d, Q13
    for _ in 0..2 {
        y = y + mulq15(y, shl::<2>(set16(8192) - mulq15(d, y)));
    }
    adds(y, y)
}

/// smoothstep(min(1, radius / distance)) without the divide: the curve is convex
/// past the radius, so it is the maximum of a few lines. Distance in depth steps,
/// result Q14.
#[inline(always)]
fn range_falloff(dist: V) -> V {
    let (near, mid, far) = (min(dist, set16(700)), min(dist, set16(1500)), min(dist, set16(4000)));
    let mut v = set16(25674) - mul(near, set16(39));
    v = max(v, set16(15509) - mul(mid, set16(16)));
    v = max(v, set16(6630) - mul(mid, set16(4)));
    v = max(v, set16(1901) - shr::<1>(far));
    min(max(v, zero()), set16(16383))
}

/// Screen-space ambient occlusion over the fixed G-buffer.
pub unsafe fn apply_ssao_fixed(target: &FixedTarget, tile: Rect, frame_index: u32, proj00: f32, proj11: f32) {
    unsafe {
        let (width, height) = (target.width, target.height);
        let (focal_x, focal_y) = (0.5 * width as f32 * proj00, 0.5 * height as f32 * proj11);
        let (lanes, one) = (load(TABLES.lane.as_ptr()), set16(32767));

        // Screen reach is capped at 16 px, so up to `far_depth` the reach is constant
        // and the world radius is a fixed fraction of depth; past it, the reverse.
        let far_depth = WORLD_RADIUS * focal_y / MAX_RADIUS_PX as f32 * DEPTH_SCALE;
        let radius_share = set16(round_int(2.0 * Q15 * MAX_RADIUS_PX as f32 / focal_y));
        let radius_cap = set16(round_int(WORLD_RADIUS * DEPTH_SCALE));
        // Q10 pixels by depth >> 8.
        let reach_table: [i16; 256] = std::array::from_fn(|i| {
            let reach = WORLD_RADIUS * focal_y * DEPTH_SCALE / (i as f32 * 256.0 + 128.0);
            round_int(1024.0 * reach.min(MAX_RADIUS_PX as f32)) as i16
        });
        let aspect = set16(round_int(16384.0 * focal_x / focal_y).min(32767)); // Q14, ~1

        // View ray per pixel, Q14: eye position = depth * (ray_x, ray_y, -1).
        let ray_dx = 2.0 / (width as f32 * proj00);
        let row_offset: [i32; 65] = std::array::from_fn(|i| (i as i32 - 32) * width);

        for y in tile.y_min..=tile.y_max {
            let ray_y = (1.0 - (y as f32 + 0.5) * 2.0 / height as f32) / proj11;
            let ry = set16(round_int(ray_y * 16384.0));
            for first in (tile.x_min..=tile.x_max).step_by(LANES) {
                let x = first.min(tile.x_max - (LANES as i32 - 1)).max(0);
                let at = y as usize * width as usize + x as usize;
                let zp = target.depth.add(at).cast_const();
                let depth = load(zp.cast());
                let sky = eq(depth, set16(-1));
                let skip = sky | gt(set16(first - x), lanes);
                if lane_bits(skip) == (1 << LANES) - 1 {
                    continue;
                }

                let plane = width as usize * height as usize;
                let [nx, ny, nz] = [0, 1, 2].map(|i| load(target.normal.add(i * plane + at)));
                let ray: [i16; LANES] = std::array::from_fn(|i| {
                    round_int((((x + i as i32) as f32 + 0.5) * ray_dx - 1.0 / proj00) * 16384.0) as i16
                });
                let rx = load(ray.as_ptr());
                // Turn the normal toward the eye.
                let away = sign(shr::<1>(nz) - (mulq15(nx, rx) + mulq15(ny, ry)));
                let [nx, ny, nz] = [nx, ny, nz].map(|n| neg_if(n, away));

                // Orthonormal frame around the normal (Duff et al. 2017), then spun by
                // interleaved gradient noise. One divide, by 1 + |nz|.
                let z_sign = sign(nz);
                let inv = recip_one_plus(abs(nz));
                let xy = mulq15(mulq15(nx, ny), inv);
                let t = [one - mulq15(mulq15(nx, nx), inv), neg(xy), neg(neg_if(nx, z_sign))];
                let b = [neg(neg_if(xy, z_sign)), neg_if(one - mulq15(mulq15(ny, ny), inv), z_sign), neg(ny)];

                let phase = 0.06711056 * x as f32 + 0.00583715 * y as f32 + 5.588238 * (frame_index & 63) as f32;
                let noise = set16(((phase - phase.floor()) * 65535.0) as i32) + load(TABLES.noise.as_ptr());
                // frac(52.98 * n): keep the fraction bits of a 0.16 * 6.10 product.
                let k = set16(54254);
                let turn = shr_u16::<10>(mul(noise, k)) | shl::<6>(mulhi_u16(noise, k));
                let (sn, cs) = (sin_pi(turn), sin_pi(turn + set16(16384)));
                let u: [V; 3] = std::array::from_fn(|i| adds(mulq15(t[i], cs), mulq15(b[i], sn)));
                let v: [V; 3] = std::array::from_fn(|i| subs(mulq15(b[i], cs), mulq15(t[i], sn)));

                // Reach in pixels (Q10) and radius in depth steps.
                let half_depth = shr_u16::<1>(depth);
                let radius = min(mulq15(half_depth, radius_share), radius_cap);
                let mut reach = set16(MAX_RADIUS_PX * 1024);
                let distant = andnot(sky, gt(half_depth, set16(((far_depth * 0.5) as i32).min(32767))));
                if lane_bits(distant) != 0 {
                    let r: [i16; LANES] = std::array::from_fn(|i| reach_table[(*zp.add(i) >> 8) as usize]);
                    reach = load(r.as_ptr());
                }
                let reach_x = shl::<1>(mulq15(reach, aspect));
                let flip = set16(0x8000);
                let signed_depth = depth ^ flip;
                let xs = set16(x) + lanes;

                let mut occluded = zero();
                for tap in &TABLES.taps {
                    let [kx, ky, kz] = tap.map(|k| set16(k as i32));
                    let axis = |i: usize, n: V| mulq15(u[i], kx) + mulq15(v[i], ky) + mulq15(n, kz);
                    let (ox, oy, oz) = (axis(0, nx), axis(1, ny), axis(2, nz));
                    // The radius is under 2% of depth wherever it matters, so the
                    // perspective divide reduces to its first-order term, ray * oz.
                    let dx = mulq15(shr::<1>(ox) + mulq15(oz, rx), reach_x); // Q9
                    let dy = neg(mulq15(shr::<1>(oy) + mulq15(oz, ry), reach));
                    let dx = shr::<9>(dx + set16(256));
                    let dy = shr::<9>(dy + set16(256));
                    let (sx, sy) = (xs + dx, set16(y) + dy);
                    let off = sign(sx | sy) | gt(sx, set16(width - 1)) | gt(sy, set16(height - 1));
                    let (mut ix, mut iy) = ([0i16; LANES], [0i16; LANES]);
                    store(andnot(off, dx), ix.as_mut_ptr());
                    store(andnot(off, dy), iy.as_mut_ptr());
                    let sampled: [u16; LANES] = std::array::from_fn(|i| {
                        // SAFETY: |iy| <= 16 by MAX_RADIUS_PX, and off-screen lanes read themselves.
                        let row = *row_offset.get_unchecked((iy[i] as i32 + 32) as usize);
                        *zp.offset((i as i32 + ix[i] as i32 + row) as isize)
                    });

                    // In front of the sample by more than the bias, and within range.
                    let closer = subs(signed_depth, load(sampled.as_ptr().cast()) ^ flip);
                    let limit = mulq15(oz, radius) + set16(round_int(DEPTH_BIAS * DEPTH_SCALE));
                    let hit = andnot(off | gt(limit, closer), range_falloff(abs(max(closer, set16(-32767)))));
                    occluded = occluded + shr::<3>(hit); // mean, Q14
                }

                // ao = 1 - 1.25 * mean, no darker than 8%. Skipped lanes keep 1.0,
                // which leaves their pixels unchanged.
                let dark = adds(occluded, occluded);
                let dark = adds(dark, shr::<2>(dark));
                let ao = select(skip, one, max(one - dark, set16((0.08 * Q15) as i32)));
                let row = target.pixels.offset(y as isize * target.pitch as isize + x as isize);
                let shade = |p: *mut i16, a: V| {
                    let c = load(p);
                    let scale = |v: V| shr::<7>(mulq15(shl::<7>(v), a) + set16(64));
                    let (rb, g) = (scale(c & set16(0xff)), scale(shr_u16::<8>(c) & set32(0xff)));
                    store(rb | shl::<8>(g) | (c & set32(0xff000000)), p);
                };
                shade(row.cast(), zip_lo16(ao, ao));
                shade(row.add(LANES / 2).cast(), zip_hi16(ao, ao));
            }
        }
    }
}

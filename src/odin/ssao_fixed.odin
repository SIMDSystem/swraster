// ssao_fixed.odin — hemisphere SSAO in int16, one kernel tap at a time across a
// vector of pixels (the float version runs four taps of one pixel at a time).
// Same kernel, radius, bias and falloff as apply_ssao_strip; reads the 16-bit
// linear depth buffer.

package main

import "base:intrinsics"
import "core:simd"

@(private="file") WORLD_RADIUS  :: f32(0.7)
@(private="file") DEPTH_BIAS    :: f32(0.03)
@(private="file") MAX_RADIUS_PX :: 16 // keeps reads inside the 3x3 tile neighbourhood

// range_falloff is fitted to a radius of 224 depth steps.
#assert(WORLD_RADIUS * FIXED_DEPTH_SCALE > 223 && WORLD_RADIUS * FIXED_DEPTH_SCALE < 225)

// ssao_kernel_x4/y4/z4 of draw.odin in Q15, one (x, y, z) per tap.
@(private="file", rodata)
ssao_taps := [8][3]i16{
	{-2240, -1580, 1795}, {133, -2776, 2499}, {-2545, 3472, 2772}, {-6893, 1585, 2256},
	{6907, -8014, 1214}, {14589, -1062, 2231}, {8937, 12372, 12715}, {-12948, 8448, 20724},
}

@(private="file")
neg_if :: #force_inline proc(v, sign: V) -> V { return (v ~ sign) - sign } // sign: 0 / -1

// sin(pi * x) for x in Q15 [-1, 1): a parabola plus one correction, within 0.1%.
@(private="file")
sin_pi :: #force_inline proc(x: V) -> V {
	p := mulq15(x, V(32767) - simd.abs(x))
	p = adds(p, p)
	p = adds(p, p)
	return p + mulq15(mulq15(p, simd.abs(p)) - p, V(7372)) // 0.225
}

// 1 / (1 + a) for a in Q15 [0, 1]: linear guess, two Newton steps. Q15 result.
@(private="file")
recip_one_plus :: #force_inline proc(a: V) -> V {
	d := V(16384) + shr16(a, 1)           // (1 + a) / 2, Q15
	y := V(23130) - mulq15(d, V(15420))   // 48/17 - 32/17 d, Q13
	#unroll for _ in 0 ..< 2 { y += mulq15(y, shl16(V(8192) - mulq15(d, y), 2)) }
	return adds(y, y)
}

// smoothstep(min(1, radius / distance)) without the divide: the curve is convex
// past the radius, so it is the maximum of a few lines. Distance in depth steps,
// result Q14.
@(private="file")
range_falloff :: #force_inline proc(dist: V) -> V {
	near, mid, far := simd.min(dist, V(700)), simd.min(dist, V(1500)), simd.min(dist, V(4000))
	v := V(25674) - near * V(39)
	v = simd.max(v, V(15509) - mid * V(16))
	v = simd.max(v, V(6630) - mid * V(4))
	v = simd.max(v, V(1901) - shr16(far, 1))
	return clamp16(v, V(0), V(16383))
}

// Fractional turn of interleaved gradient noise: frac(52.98 * n) for n in 0.16,
// the fraction bits of a 0.16 * 6.10 product.
@(private="file")
noise_turn :: #force_inline proc(n: V) -> V {
	Wide :: #simd[LANES]u32
	K :: 54254
	nu := transmute(VU)n
	high := VU(simd.shr_masked(Wide(nu) * Wide(K), Wide(16)))
	return transmute(V)(simd.shr_masked(nu * VU(K), VU(10)) | simd.shl_masked(high, VU(6)))
}

@(fast_math=FAST_MATH)
apply_ssao_fixed :: proc(target: ^Fixed_Target, x_tile_min, x_tile_max, y_tile_min, y_tile_max: i32, frame_index: u32, proj00, proj11: f32) {
	width, height := target.width, target.height
	focal_x, focal_y := 0.5 * f32(width) * proj00, 0.5 * f32(height) * proj11
	zero, one, lanes := V(0), V(32767), lane_index()

	// Screen reach is capped at 16 px, so up to `far_depth` the reach is constant
	// and the world radius is a fixed fraction of depth; past it, the reverse.
	far_depth := WORLD_RADIUS * focal_y / MAX_RADIUS_PX * FIXED_DEPTH_SCALE
	far_half := set16(min(32767, i32(far_depth * 0.5)))
	radius_share := set16(round_int(2.0 * Q15 * MAX_RADIUS_PX / focal_y))
	radius_cap := set16(round_int(WORLD_RADIUS * FIXED_DEPTH_SCALE))
	bias := set16(round_int(DEPTH_BIAS * FIXED_DEPTH_SCALE))
	reach_table: [256]i16 = --- // Q10 pixels by depth >> 8
	for &reach, i in reach_table {
		reach = i16(round_int(1024.0 * min(MAX_RADIUS_PX, WORLD_RADIUS * focal_y * FIXED_DEPTH_SCALE / (f32(i) * 256.0 + 128.0))))
	}
	aspect := set16(min(32767, round_int(16384.0 * focal_x / focal_y))) // Q14, ~1

	// View ray per pixel, Q14: eye position = depth * (ray_x, ray_y, -1).
	ray_dx := 2.0 / (f32(width) * proj00)
	noise_step: [LANES]i16 = --- // interleaved gradient noise per column, turns * 2^16
	for &n, i in noise_step { n = i16(round_int(0.06711056 * 65536.0 * f32(i))) }
	row_offset: [2 * 32 + 1]i32 = ---
	for &offset, i in row_offset { offset = (i32(i) - 32) * width }

	for y in y_tile_min ..= y_tile_max {
		ray_y := (1.0 - (f32(y) + 0.5) * 2.0 / f32(height)) / proj11
		ry := set16(round_int(ray_y * 16384.0))
		for first := x_tile_min; first <= x_tile_max; first += LANES {
			x := max(0, min(first, x_tile_max - (LANES - 1)))
			at := int(y) * int(width) + int(x)
			zp := target.depth[at:]
			depth := vload(V, zp)
			sky := transmute(V)simd.lanes_eq(depth, V(-1))
			skip := sky | gt(set16(first - x), lanes)
			if lane_bits(~skip) == 0 do continue

			plane := int(width) * int(height)
			nx, ny, nz := vload(V, target.normal[at:]), vload(V, target.normal[plane + at:]), vload(V, target.normal[2 * plane + at:])
			ray: [LANES]i16 = ---
			for &r, i in ray { r = i16(round_int(((f32(x + i32(i)) + 0.5) * ray_dx - 1.0 / proj00) * 16384.0)) }
			rx := simd.from_array(ray)
			// Turn the normal toward the eye.
			away := sign_mask(shr16(nz, 1) - (mulq15(nx, rx) + mulq15(ny, ry)))
			nx = neg_if(nx, away); ny = neg_if(ny, away); nz = neg_if(nz, away)

			// Orthonormal frame around the normal (Duff et al. 2017), then spun by
			// interleaved gradient noise. One divide, by 1 + |nz|.
			sign := sign_mask(nz)
			inv := recip_one_plus(simd.abs(nz))
			xy := mulq15(mulq15(nx, ny), inv)
			tx, ty, tz := one - mulq15(mulq15(nx, nx), inv), -xy, -neg_if(nx, sign)
			bx, by, bz := -neg_if(xy, sign), neg_if(one - mulq15(mulq15(ny, ny), inv), sign), -ny

			phase := 0.06711056 * f32(x) + 0.00583715 * f32(y) + 5.588238 * f32(frame_index & 63)
			turn := noise_turn(V(i16(u16((phase - fast_floor(phase)) * 65535.0))) + simd.from_array(noise_step))
			sn, cs := sin_pi(turn), sin_pi(turn + V(16384))
			spin :: #force_inline proc(t, b, sn, cs: V) -> (t2, b2: V) {
				return adds(mulq15(t, cs), mulq15(b, sn)), subs(mulq15(b, cs), mulq15(t, sn))
			}
			ux, vx := spin(tx, bx, sn, cs)
			uy, vy := spin(ty, by, sn, cs)
			uz, vz := spin(tz, bz, sn, cs)

			// Reach in pixels (Q10) and radius in depth steps.
			half_depth := transmute(V)simd.shr_masked(transmute(VU)depth, VU(1))
			radius := simd.min(mulq15(half_depth, radius_share), radius_cap)
			reach := V(MAX_RADIUS_PX * 1024)
			if lane_bits(gt(half_depth, far_half) & ~sky) != 0 {
				r: [LANES]i16 = ---
				#unroll for i in 0 ..< LANES { r[i] = reach_table[zp[i] >> 8] }
				reach = simd.from_array(r)
			}
			reach_x := shl16(mulq15(reach, aspect), 1)
			flip := V(-32768)
			signed_depth := depth ~ flip
			xs := set16(x) + lanes

			occluded := zero
			for tap in ssao_taps {
				kx, ky, kz := V(tap.x), V(tap.y), V(tap.z)
				ox := mulq15(ux, kx) + mulq15(vx, ky) + mulq15(nx, kz)
				oy := mulq15(uy, kx) + mulq15(vy, ky) + mulq15(ny, kz)
				oz := mulq15(uz, kx) + mulq15(vz, ky) + mulq15(nz, kz)
				// The radius is under 2% of depth wherever it matters, so the
				// perspective divide reduces to its first-order term, ray * oz.
				dx := mulq15(shr16(ox, 1) + mulq15(oz, rx), reach_x) // Q9
				dy := -mulq15(shr16(oy, 1) + mulq15(oz, ry), reach)
				dx = shr16(dx + V(256), 9)
				dy = shr16(dy + V(256), 9)
				sx, sy := xs + dx, set16(y) + dy
				off := sign_mask(sx | sy) | gt(sx, set16(width - 1)) | gt(sy, set16(height - 1))
				ix, iy := simd.to_array(dx & ~off), simd.to_array(dy & ~off)
				g: [LANES]u16 = ---
				#unroll for i in 0 ..< LANES { g[i] = zp[i32(i) + i32(ix[i]) + row_offset[iy[i] + 32]] }

				// In front of the sample by more than the bias, and within range.
				closer := subs(signed_depth, transmute(V)g ~ flip)
				limit := mulq15(oz, radius) + bias
				hit := range_falloff(simd.abs(simd.max(closer, V(-32767)))) & ~(off | gt(limit, closer))
				occluded += shr16(hit, 3) // mean, Q14
			}

			// ao = 1 - 1.25 * mean, no darker than 8%. Skipped lanes keep 1.0,
			// which leaves their pixels unchanged.
			dark := adds(occluded, occluded)
			dark = adds(dark, shr16(dark, 2))
			ao := simd.select(skip, one, simd.max(one - dark, V(2621))) // 0.08
			@(fast_math=FAST_MATH)
			shade :: #force_inline proc(p: [^]u32, a: V) {
				scale :: #force_inline proc(c: V32, a: V) -> V32 {
					return transmute(V32)shr16(mulq15(shl16(transmute(V)c, 7), a) + V(64), 7)
				}
				c := vload(V32, p)
				rb := scale(c & V32(0x00ff00ff), a)
				g := scale(simd.shr_masked(c, V32(8)) & V32(0xff), a)
				vstore(p, rb | simd.shl_masked(g, V32(8)) | (c & V32(0xff000000)))
			}
			row := ([^]u32)(target.pixels[int(y) * int(target.pitch):])[x:]
			shade(row, interleave_lo(ao, ao))
			shade(row[LANES / 2:], interleave_hi(ao, ao))
		}
	}
}

// raster_fixed.odin — 16-bit fixed-point raster back end: the int16 twin of the
// float32 path in draw.odin, selected per frame by Raster_Shared_Data.fixed_point.
//
// The float -> int16 handoff is the corners of small pixel blocks (8x8, split to
// 4x8 / 8x4 / 8x2 where perspective is steep). Float evaluates the perspective
// divide and the light vectors exactly at the four corners, each value is
// converted once, and everything inside the block (coverage, interpolation,
// texture filtering, shadow filtering, Phong, blending, depth) is int16.

package main

import "base:intrinsics"
import "core:math"
import "core:simd"

// Linear eye depth in the 16-bit depth buffer; 0xffff is background. Doubles as
// the SSAO depth source, so there is no separate linear-Z buffer.
FIXED_DEPTH_SCALE :: f32(65535.0 / 204.8) // 320 steps per unit
FIXED_DEPTH_SKY   :: u16(0xffff)
FIXED_NORMAL_ONE  :: 32764 // G-buffer normals, ~Q15

// Render targets owned by the fixed path.
Fixed_Target :: struct {
	pixels:        [^]u8,
	pitch:         i32,
	depth:         [^]u16, // linear eye depth, width * height
	normal:        [^]i16, // nx, ny, nz planes, each width * height
	width, height: i32,
	format:        ^Pixel_Format,
}

Fixed_Lighting :: struct {
	light_dir, light_pos, spot_dir: Vec3,
	use_spotlight:                  bool,
	spot_inner_cos, spot_outer_cos: f32,
	shadow_depth:                   []Shadow_Depth,
	shadow_size:                    i32,
}

// ---- Formats ----
// 1/64 pixel vertex snapping. Edge values step by whole pixels, so the low six
// bits never change inside a triangle and drop out exactly (see build_edges).
SUBPIXEL_BITS :: 6
SUBPIXEL      :: 1 << SUBPIXEL_BITS
Q15           :: f32(32767)
Q14           :: f32(16383)
Q13           :: f32(8192)
Q12           :: f32(4096)
NORMAL_SCALE  :: f32(FIXED_NORMAL_ONE / 4) // room for extrapolated corners
TEXEL         :: f32(256)                  // 8.8, relative to a per-block base texel
// Split a block when 1/w changes by more than this fraction across it. The
// affine error is about a quarter of the change, so 2.5% of a block's texel span.
MAX_W_CHANGE  :: f32(0.10)

// ---- Interpolated values ----
// Order matches Vertex_Varyings from .r on; the setup loads them as one array.
Attr :: enum { R, G, B, A, U, V, NX, NY, NZ, EX, EY, EZ, SS, ST, SR, SQ }
Attrs :: [Attr]F4
#assert(size_of(Vertex_Varyings) == (4 + len(Attr)) * size_of(f32))

vertex_attrs :: #force_inline proc(v: ^Vertex_Varyings) -> ^[len(Attr)]f32 {
	return (^[len(Attr)]f32)(&v.r)
}

// int16 values at the four handoff points: block corners (0,0) (1,0) (0,1) (1,1),
// or the three triangle vertices (fourth lane unused). Converted in adjacent pairs.
Point :: enum {
	U, V, R, G, B, A, NX, NY, NZ, Pad,
	LX, LY, LZ, HX, HY, HZ, Cone, Atten, S, T, Recv,
}

// Interpolators from the handoff points to a vector of pixels. Both are exact at
// the points and round once per multiply.
//
// Block: a bilinear patch. `a` is the block's first row, `b` the change one block
// height down. One multiply + add per vector.
Block_Lerp :: struct {
	fx: V, // column / span, Q15
	fy: V, // row / span, Q15; advanced per vector
}
Block_Value :: struct { a, b: V }
block_make :: #force_inline proc(l: ^Block_Lerp, c: [4]i16) -> Block_Value {
	c00, c01 := V(c[0]), V(c[2])
	top := c00 + mulq15(V(c[1]) - c00, l.fx)
	bot := c01 + mulq15(V(c[3]) - c01, l.fx)
	return {top, bot - top}
}
block_at :: #force_inline proc(l: ^Block_Lerp, v: ^Block_Value) -> V { return v.a + mulq15(v.b, l.fy) }

// Triangle: barycentric blend of the three vertices. Covered pixels never leave
// the vertices' range, so slivers and tiny triangles need no extrapolation.
Tri_Lerp :: struct { b1, b2: V } // barycentrics of v1 and v2, Q15; recomputed per vector
Tri_Value :: struct { a, d1, d2: V }
tri_make :: #force_inline proc(l: ^Tri_Lerp, c: [4]i16) -> Tri_Value {
	a := V(c[0])
	return {a, V(c[1]) - a, V(c[2]) - a}
}
tri_at :: #force_inline proc(l: ^Tri_Lerp, v: ^Tri_Value) -> V { return v.a + mulq15(v.d1, l.b1) + mulq15(v.d2, l.b2) }

lerp_make :: proc{block_make, tri_make}
lerp_at   :: proc{block_at, tri_at}

// The handoff: two values at four points -> eight int16 at `out`, clamped so
// corners extrapolated past a small triangle saturate instead of wrapping.
@(fast_math=FAST_MATH)
convert_pair :: #force_inline proc(a, b: F4, lo, hi: f32, out: ^[4]i16) {
	ia := transmute(simd.i16x8)simd.i32x4(simd.nearest(min4(max4(a, F4(lo)), F4(hi))))
	ib := transmute(simd.i16x8)simd.i32x4(simd.nearest(min4(max4(b, F4(lo)), F4(hi))))
	vstore(out, simd.shuffle(ia, ib, 0, 2, 4, 6, 8, 10, 12, 14))
}
// Same for one value that uses the full unsigned range.
@(fast_math=FAST_MATH)
convert_u16 :: #force_inline proc(a: F4) -> [4]i16 {
	i := transmute(simd.i16x8)simd.i32x4(simd.nearest(min4(max4(a, F4(0)), F4(65535))))
	return transmute([4]i16)simd.shuffle(i, i, 0, 2, 4, 6)
}

@(private="file")
@(fast_math=FAST_MATH)
rsqrt4 :: #force_inline proc(x: F4) -> F4 {
	e := simd.approx_recip_sqrt(x)
	return e * (F4(1.5) - F4(0.5) * x * e * e)
}
@(private="file")
@(fast_math=FAST_MATH)
dot4 :: #force_inline proc(ax, ay, az, bx, by, bz: F4) -> F4 {
	return fma4(az, bz, fma4(ay, by, ax * bx))
}

// ---- Coverage ----
// Exact integer edge functions with a top-left rule. In 1/64 pixel units
// E = a*dx + b*dy steps by multiples of 64 per pixel, so floor(E / 64) keeps the
// sign of every pixel and steps by plain a, b.
Edge_Setup :: struct {
	a, b, c: [3]i64,
	area:    i64,
}
@(fast_math=FAST_MATH)
build_edges :: proc(v0, v1, v2: ^$Vertex) -> (e: Edge_Setup, ok: bool) {
	x := [3]i64{i64(round_int(v0.x * SUBPIXEL)), i64(round_int(v1.x * SUBPIXEL)), i64(round_int(v2.x * SUBPIXEL))}
	y := [3]i64{i64(round_int(v0.y * SUBPIXEL)), i64(round_int(v1.y * SUBPIXEL)), i64(round_int(v2.y * SUBPIXEL))}
	area := (x[1] - x[0]) * (y[2] - y[0]) - (y[1] - y[0]) * (x[2] - x[0])
	if area == 0 do return
	e.area = abs(area)
	#unroll for i in 0 ..< 3 {
		p, q := (i + 1) % 3, (i + 2) % 3
		a, b := y[q] - y[p], x[p] - x[q]
		if area > 0 { a = -a; b = -b } // inside is E >= 0 for both windings
		top_left := a > 0 || (a == 0 && b > 0)
		c := a * (SUBPIXEL / 2 - x[q]) + b * (SUBPIXEL / 2 - y[q]) - (top_left ? 0 : 1)
		e.a[i] = a; e.b[i] = b; e.c[i] = c >> SUBPIXEL_BITS
	}
	return e, true
}

// Sign vectors for one 8-wide block. Edges the block lies wholly inside become
// zero, so whatever is left crosses the block and is bounded by its own swing;
// past int16 (edges over ~70 px) the block's coverage is built per pixel instead.
Coverage :: struct {
	row, step: [3]V,
	outside:   [BLOCK_H * BLOCK_W]i16,
	wide:      bool,
}
coverage_begin :: #force_inline proc(cov: ^Coverage, e: ^Edge_Setup, bx, by, rows: i32, cols, odd_row: V) -> bool {
	ea, eb, ec: [3]i32
	cov.wide = false
	#unroll for i in 0 ..< 3 {
		a, b := e.a[i], e.b[i]
		c := e.c[i] + a * i64(bx) + b * i64(by)
		across, down := a * (BLOCK_W - 1), b * i64(rows - 1)
		if c + max(across, 0) + max(down, 0) < 0 do return false
		if c + min(across, 0) + min(down, 0) < 0 {
			if abs(across) + abs(b) * BLOCK_H > 32767 do cov.wide = true
			ea[i] = i32(a); eb[i] = i32(b); ec[i] = i32(c)
		}
	}
	if cov.wide {
		for j in 0 ..< i32(BLOCK_H) {
			for i in 0 ..< i32(BLOCK_W) {
				sign: i64
				#unroll for k in 0 ..< 3 {
					sign |= e.c[k] + e.a[k] * i64(bx + i) + e.b[k] * i64(by + j)
				}
				cov.outside[j * BLOCK_W + i] = i16(sign >> 63)
			}
		}
		return true
	}
	#unroll for i in 0 ..< 3 {
		cov.row[i] = cols * set16(ea[i]) + set16(ec[i]) + (odd_row & set16(eb[i]))
		cov.step[i] = set16(eb[i] * VEC_ROWS)
	}
	return true
}
// -1 where the pixel is outside; call once per vector, top to bottom.
coverage_next :: #force_inline proc(cov: ^Coverage, j: i32) -> V {
	if cov.wide do return vload(V, &cov.outside[j * BLOCK_W])
	sign := cov.row[0] | cov.row[1] | cov.row[2]
	#unroll for i in 0 ..< 3 { cov.row[i] += cov.step[i] }
	return sign_mask(sign)
}

// Barycentrics of v1 and v2 for triangles whose doubled area fits int16: E / area,
// as a shift up to 15 bits and one Q15 multiply. Wraps outside the triangle.
Barycentrics :: struct {
	e1, e2, s1, s2, shift, scale: V,
}
// At least one, so slivers that round to nothing still divide.
whole_area :: #force_inline proc(e: ^Edge_Setup) -> i64 { return max(1, e.area >> SUBPIXEL_BITS) }
barycentrics_fit :: #force_inline proc(e: ^Edge_Setup) -> bool { return whole_area(e) < 32000 }
make_barycentrics :: #force_inline proc(e: ^Edge_Setup) -> (b: Barycentrics) {
	area := whole_area(e)
	up: u32 = 0
	for up < 14 && (area << (up + 1)) < 32768 do up += 1
	b.shift = set16(1 << up)
	b.scale = set16(i32((1 << 29) / (area << up)) - 1)
	b.s1 = set16(i32(e.b[1]) * VEC_ROWS)
	b.s2 = set16(i32(e.b[2]) * VEC_ROWS)
	return
}
barycentrics_begin :: #force_inline proc(b: ^Barycentrics, e: ^Edge_Setup, bx, by: i32, cols, odd_row: V) {
	first :: #force_inline proc(e: ^Edge_Setup, $k: int, bx, by: i32, cols, odd_row: V) -> V {
		return cols * set16(i32(e.a[k])) + set16(i32(e.c[k] + e.a[k] * i64(bx) + e.b[k] * i64(by))) + (odd_row & set16(i32(e.b[k])))
	}
	b.e1 = first(e, 1, bx, by, cols, odd_row)
	b.e2 = first(e, 2, bx, by, cols, odd_row)
}
// Barycentrics of the current vector; steps to the next one.
barycentrics_next :: #force_inline proc(b: ^Barycentrics) -> Tri_Lerp {
	r1 := mulq15(simd.max(b.e1, V(0)) * b.shift, b.scale)
	r2 := mulq15(simd.max(b.e2, V(0)) * b.shift, b.scale)
	b.e1 += b.s1
	b.e2 += b.s2
	return {adds(r1, r1), adds(r2, r2)}
}

// -1 where hidden.
@(private="file")
depth_test :: #force_inline proc(t: ^Fixed_Target, z: V, x, y: i32, both: bool) -> V {
	p := ([^]i16)(t.depth)[int(y) * int(t.width) + int(x):]
	return le_u16(load16(p, both ? p[t.width:] : p), z)
}

// ---- Texture ----
// Bilinear filter for the live lanes. Texel channels stay in the classic
// 0x00RR00BB / 0x00GG layout as Q8.7, so one int16 lerp filters two channels.
Rgb16 :: struct { r, g, b: V }

@(private="file")
lerp16 :: #force_inline proc(a, b, t: V) -> V { return a + mulq15(b - a, t) }

@(private="file")
@(fast_math=FAST_MATH)
sample_bilinear :: #force_inline proc(level: ^Packed_Texture_Level, u, v: V, base_u, base_v: i32, live: u32) -> Rgb16 {
	top, bot: [4]V32 = ---, --- // one 64-bit texel pair per lane
	tx := transmute([LANES]i16)(shr16(u, 8) + set16(base_u))
	ty := transmute([LANES]i16)(shr16(v, 8) + set16(base_v))
	texels := raw_data(level.rgb_wrap)
	stride, xm, ym := level.w + 1, level.w - 1, level.h - 1
	for m := live; m != 0; m &= m - 1 {
		k := intrinsics.count_trailing_zeros(m)
		x, y := i32(tx[k]) & xm, i32(ty[k])
		([^]u64)(&top)[k] = vload(u64, &texels[(y & ym) * stride + x])
		([^]u64)(&bot)[k] = vload(u64, &texels[((y + 1) & ym) * stride + x])
	}
	// Red and blue, then green, as Q8.7 int16 pairs.
	rb7 :: #force_inline proc(c: V32) -> V { return shl16(transmute(V)(c & V32(0x00ff00ff)), 7) }
	@(fast_math=FAST_MATH)
	ga7 :: #force_inline proc(c: V32) -> V { return transmute(V)simd.shr_masked(transmute(VU)(c & V32(0xff00ff00)), VU(1)) }
	fu, fv := shl16(u & V(0xff), 7), shl16(v & V(0xff), 7)
	rb, ga: [2]V = ---, ---
	#unroll for half in 0 ..< 2 {
		t0, t1, b0, b1 := top[half * 2], top[half * 2 + 1], bot[half * 2], bot[half * 2 + 1]
		c00, c10 := even32(t0, t1), odd32(t0, t1)
		c01, c11 := even32(b0, b1), odd32(b0, b1)
		wu := half == 0 ? interleave_lo(fu, fu) : interleave_hi(fu, fu)
		wv := half == 0 ? interleave_lo(fv, fv) : interleave_hi(fv, fv)
		rb[half] = lerp16(lerp16(rb7(c00), rb7(c10), wu), lerp16(rb7(c01), rb7(c11), wu), wv)
		ga[half] = lerp16(lerp16(ga7(c00), ga7(c10), wu), lerp16(ga7(c01), ga7(c11), wu), wv)
	}
	return {odd16(rb[0], rb[1]), even16(ga[0], ga[1]), even16(rb[0], rb[1])}
}

// ---- Shadow ----
// The 3x3 PCF of sample_shadow_compare_bilinear_2x2. `s`, `t` are 8.8 texels with
// the half-texel offset already applied, `recv` is the biased receiver depth.
// Returns visibility in Q15.
@(private="file")
sample_shadow :: #force_inline proc(light: ^Fixed_Lighting, s, t, recv: V, base_s, base_t: i32, live: u32) -> V {
	rows: [3][4]V = --- // four 16-bit texels per lane
	last := set16(light.shadow_size - 4)
	sx := transmute([LANES]i16)clamp16(shr16(s, 8) + set16(base_s), V(0), last)
	sy := transmute([LANES]i16)clamp16(shr16(t, 8) + set16(base_t), V(0), last)
	for m := live; m != 0; m &= m - 1 {
		k := intrinsics.count_trailing_zeros(m)
		p := raw_data(light.shadow_depth)[i32(sy[k]) * light.shadow_size + i32(sx[k]):]
		#unroll for r in 0 ..< 3 {
			([^]u64)(&rows[r])[k] = vload(u64, p[i32(r) * light.shadow_size:])
		}
	}
	one := V(8191)
	cw2 := shl16(s & V(0xff), 5)
	cw0 := one - cw2
	rw2 := shl16(t & V(0xff), 7)
	rw0 := V(32767) - rw2
	sum: [3]V = ---
	#unroll for r in 0 ..< 3 {
		q := &rows[r]
		e0, e1 := even16(q[0], q[1]), even16(q[2], q[3])
		o0, o1 := odd16(q[0], q[1]), odd16(q[2], q[3])
		c0, c1, c2 := even16(e0, e1), even16(o0, o1), odd16(e0, e1)
		sum[r] = (le_u16(recv, c0) & cw0) + (le_u16(recv, c1) & one) + (le_u16(recv, c2) & cw2)
	}
	return mulq15(sum[0], rw0) + sum[1] + mulq15(sum[2], rw2)
}

// ---- Per-triangle state ----
Fixed_Draw :: struct {
	target:       ^Fixed_Target,
	light:        ^Fixed_Lighting,
	fp:           Texture_Footprint,
	tap_u, tap_v: [4]i16,
	textured, blend, has_shadow, depth_write, swap_rb: bool,
}

// ---- The handoff ----
// Everything the int16 shader needs at the handoff points. Light and half vectors
// are normalized here, in float, and only interpolated afterwards.
Handoff :: struct {
	c:                              [Point][4]i16,
	base_u, base_v, base_s, base_t: i32,
	lit:                            bool,
}

// Coordinates are rebased to the first point's texel, so 8.8 spans any texture
// size and any amount of wrapping.
@(private="file")
@(fast_math=FAST_MATH)
rebase :: #force_inline proc(a: F4) -> (offset: F4, base: i32) {
	f := fast_floor(simd.extract(a, 0))
	return (a - F4(f)) * F4(TEXEL), i32(f)
}

// `at` holds the vertex attributes at the points (perspective already divided out).
@(private="file")
@(fast_math=FAST_MATH)
convert_points :: proc(dr: ^Fixed_Draw, at: ^Attrs, out: ^Handoff) {
	half, one, tiny := F4(0.5), F4(1), F4(1e-12)
	convert_pair(at[.R] * F4(Q15), at[.G] * F4(Q15), 0, Q15, &out.c[.R])
	convert_pair(at[.B] * F4(Q15), at[.A] * F4(Q15), 0, Q15, &out.c[.B])
	convert_pair(at[.NX] * F4(NORMAL_SCALE), at[.NY] * F4(NORMAL_SCALE), -16383, 16383, &out.c[.NX])
	convert_pair(at[.NZ] * F4(NORMAL_SCALE), half, -16383, 16383, &out.c[.NZ])
	if dr.textured {
		u, v: F4
		u, out.base_u = rebase(at[.U] * F4(f32(dr.fp.level.w)) - half)
		v, out.base_v = rebase(at[.V] * F4(f32(dr.fp.level.h)) - half)
		convert_pair(u, v, -16383, 16383, &out.c[.U])
	}
	out.lit = false
	when !ENABLE_PHONG_SHADING do return

	light := dr.light
	ex, ey, ez := at[.EX], at[.EY], at[.EZ]
	lx, ly, lz := F4(light.light_dir.x), F4(light.light_dir.y), F4(light.light_dir.z)
	cone, atten := one, one
	if light.use_spotlight {
		lx = F4(light.light_pos.x) - ex
		ly = F4(light.light_pos.y) - ey
		lz = F4(light.light_pos.z) - ez
		l2 := dot4(lx, ly, lz, lx, ly, lz)
		il := rsqrt4(max4(l2, tiny))
		lx *= il; ly *= il; lz *= il
		toward := -dot4(lx, ly, lz, F4(light.spot_dir.x), F4(light.spot_dir.y), F4(light.spot_dir.z))
		cone = (toward - F4(light.spot_outer_cos)) * F4(1.0 / (light.spot_inner_cos - light.spot_outer_cos))
		atten = F4(3.5) / fma4(F4(0.004), l2, one)
	}
	// Wholly outside the cone or facing away: no shadow map, half vector or specular.
	ndotl := dot4(at[.NX], at[.NY], at[.NZ], lx, ly, lz)
	if simd.reduce_max(cone) <= 0 || simd.reduce_max(ndotl) <= 0 do return
	out.lit = true

	iv := rsqrt4(max4(dot4(ex, ey, ez, ex, ey, ez), tiny)) // eye at origin
	hx, hy, hz := lx - ex * iv, ly - ey * iv, lz - ez * iv
	q14 := F4(Q14)
	ih := rsqrt4(max4(dot4(hx, hy, hz, hx, hy, hz), tiny)) * q14
	convert_pair(lx * q14, ly * q14, -Q14, Q14, &out.c[.LX])
	convert_pair(lz * q14, hx * ih, -Q14, Q14, &out.c[.LZ])
	convert_pair(hy * ih, hz * ih, -Q14, Q14, &out.c[.HY])
	convert_pair(min4(cone, F4(3.9)) * F4(Q12), atten * F4(Q13), -16383, 32767, &out.c[.Cone])
	if dr.has_shadow {
		size1 := F4(f32(light.shadow_size - 1))
		iq := one / max4(at[.SQ], F4(1e-6))
		s, t: F4
		s, out.base_s = rebase(at[.SS] * iq * size1 - half)
		t, out.base_t = rebase(at[.ST] * iq * size1 - half)
		convert_pair(s, t, -16383, 16383, &out.c[.S])
		// Receiver bias is subtracted once here instead of added to nine map
		// samples per pixel.
		out.c[.Recv] = convert_u16(at[.SR] * iq * F4(65535) - F4(f32(SHADOW_DEPTH_BIAS_U16)))
	}
}

// ---- int16 shading ----
// Interpolant values for one block or triangle, then one vector at a time.
Interpolants :: struct($Value: typeid) {
	r, g, b, a, u, v, nx, ny, nz, lx, ly, lz, hx, hy, hz, cone, atten, s, t, recv: Value,
}
@(private="file")
load_interpolants :: #force_inline proc(sf: ^Interpolants($Value), lerp: ^$Lerp, dr: ^Fixed_Draw, h: ^Handoff) {
	sf.r = lerp_make(lerp, h.c[.R]); sf.g = lerp_make(lerp, h.c[.G]); sf.b = lerp_make(lerp, h.c[.B])
	sf.nx = lerp_make(lerp, h.c[.NX]); sf.ny = lerp_make(lerp, h.c[.NY]); sf.nz = lerp_make(lerp, h.c[.NZ])
	if dr.blend do sf.a = lerp_make(lerp, h.c[.A])
	if dr.textured { sf.u = lerp_make(lerp, h.c[.U]); sf.v = lerp_make(lerp, h.c[.V]) }
	if !h.lit do return
	sf.lx = lerp_make(lerp, h.c[.LX]); sf.ly = lerp_make(lerp, h.c[.LY]); sf.lz = lerp_make(lerp, h.c[.LZ])
	sf.hx = lerp_make(lerp, h.c[.HX]); sf.hy = lerp_make(lerp, h.c[.HY]); sf.hz = lerp_make(lerp, h.c[.HZ])
	sf.cone = lerp_make(lerp, h.c[.Cone]); sf.atten = lerp_make(lerp, h.c[.Atten])
	if dr.has_shadow { sf.s = lerp_make(lerp, h.c[.S]); sf.t = lerp_make(lerp, h.c[.T]); sf.recv = lerp_make(lerp, h.c[.Recv]) }
}

// One vector of visible pixels: 8 columns from (x, y), `both` if it has a second row.
Pixel_Vector :: struct {
	z, live: V,
	bits:    u32, // lane_bits(live)
	x, y:    i32,
	both:    bool,
}

@(private="file")
pixel_rows :: #force_inline proc(t: ^Fixed_Target, px: ^Pixel_Vector) -> (lo, hi: [^]u32) {
	lo = ([^]u32)(t.pixels[int(px.y) * int(t.pitch):])[px.x:]
	hi = second_half(lo, px.both ? ([^]u32)(([^]u8)(lo)[t.pitch:]) : lo)
	return
}

@(private="file")
dot_sat :: #force_inline proc(ax, ay, az, bx, by, bz: V) -> V {
	return adds(adds(mulq15(ax, bx), mulq15(ay, by)), mulq15(az, bz))
}

@(private="file")
shade_vector :: #force_inline proc(dr: ^Fixed_Draw, h: ^Handoff, lerp: ^$Lerp, sf: ^Interpolants($Value), px: ^Pixel_Vector) {
	target := dr.target
	zero := V(0)

	// Albedo, Q8.7.
	tex := Rgb16{V(255 << 7), V(255 << 7), V(255 << 7)}
	if dr.textured {
		u, v := lerp_at(lerp, &sf.u), lerp_at(lerp, &sf.v)
		if dr.fp.taps <= 1 {
			tex = sample_bilinear(dr.fp.level, u, v, h.base_u, h.base_v, px.bits)
		} else {
			share := set16((32768 + dr.fp.taps / 2) / dr.fp.taps)
			tex = {}
			for i in 0 ..< dr.fp.taps {
				s := sample_bilinear(dr.fp.level, u + V(dr.tap_u[i]), v + V(dr.tap_v[i]), h.base_u, h.base_v, px.bits)
				tex.r += mulq15(s.r, share)
				tex.g += mulq15(s.g, share)
				tex.b += mulq15(s.b, share)
			}
		}
	}
	r, g, b := mulq15(tex.r, lerp_at(lerp, &sf.r)), mulq15(tex.g, lerp_at(lerp, &sf.g)), mulq15(tex.b, lerp_at(lerp, &sf.b))

	// Unit normal, Q15. Interpolated length falls short of one, and x^48 magnifies
	// that, so renormalize: 1/sqrt(1-e) = 1 + e/2 + 3e^2/8 + 5e^3/16.
	nx, ny, nz: V
	if h.lit || dr.depth_write {
		nx = shl16(lerp_at(lerp, &sf.nx), 2); ny = shl16(lerp_at(lerp, &sf.ny), 2); nz = shl16(lerp_at(lerp, &sf.nz), 2)
		e := simd.max(V(FIXED_NORMAL_ONE) - dot_sat(nx, ny, nz, nx, ny, nz), zero)
		k := V(12288) + mulq15(e, V(10240))
		k = mulq15(e, V(16384) + mulq15(e, k))
		nx = adds(nx, mulq15(nx, k))
		ny = adds(ny, mulq15(ny, k))
		nz = adds(nz, mulq15(nz, k))
	}

	// Phong. Light scale and diffuse are Q13 (they reach 3.5); colour leaves as
	// Q10.5 so specular can overshoot 255 before the clamp.
	diffuse, spec := V(2867), zero // 0.35
	if h.lit {
		cone := clamp16(lerp_at(lerp, &sf.cone), zero, V(4095))
		scale := mulq15(shl16(cone, 3), lerp_at(lerp, &sf.atten))
		ndotl := simd.max(dot_sat(nx, ny, nz, lerp_at(lerp, &sf.lx), lerp_at(lerp, &sf.ly), lerp_at(lerp, &sf.lz)), zero) // Q14
		if dr.has_shadow {
			need := lane_bits(px.live & gt(scale, zero) & gt(ndotl, zero))
			if need != 0 {
				scale = mulq15(scale, sample_shadow(dr.light, lerp_at(lerp, &sf.s), lerp_at(lerp, &sf.t), lerp_at(lerp, &sf.recv), h.base_s, h.base_t, need))
			}
		}
		ndotl = adds(ndotl, ndotl) // Q15
		diffuse += mulq15(mulq15(ndotl, scale), V(26213)) // 0.8
		sd := simd.max(dot_sat(nx, ny, nz, lerp_at(lerp, &sf.hx), lerp_at(lerp, &sf.hy), lerp_at(lerp, &sf.hz)), zero)
		sd = adds(sd, sd)
		sd2 := mulq15(sd, sd)
		sd4 := mulq15(sd2, sd2)
		sd8 := mulq15(sd4, sd4)
		sd16 := mulq15(sd8, sd8)
		sd32 := mulq15(sd16, sd16)
		// 150 * scale in Q10.5: 150 * 32 * 2^15 / 2^13 = 19200.
		spec = mulq15(mulq15(sd32, sd16), mulq15(scale, V(19200))) & gt(ndotl, zero)
	}
	white := V(255 << 5)
	r = simd.min(adds(mulq15(r, diffuse), spec), white)
	g = simd.min(adds(mulq15(g, diffuse), spec), white)
	b = simd.min(adds(mulq15(b, diffuse), spec), white)

	// Blend and write.
	lo, hi := pixel_rows(target, px)
	old0, old1 := vload(V32, lo), vload(V32, hi)
	if dr.blend {
		mix :: #force_inline proc(s, d, a: V) -> V { d5 := shl16(d, 5); return d5 + mulq15(s - d5, a) }
		mask := V32(0x00ff00ff)
		rb0, rb1 := transmute(V)(old0 & mask), transmute(V)(old1 & mask)
		ga0, ga1 := transmute(V)(simd.shr_masked(old0, V32(8)) & mask), transmute(V)(simd.shr_masked(old1, V32(8)) & mask)
		db, dr_, dg := even16(rb0, rb1), odd16(rb0, rb1), even16(ga0, ga1)
		if dr.swap_rb do db, dr_ = dr_, db
		a := lerp_at(lerp, &sf.a)
		r = mix(r, dr_, a); g = mix(g, dg, a); b = mix(b, db, a)
	}
	r = shr16(r, 5); g = shr16(g, 5); b = shr16(b, 5)
	if dr.swap_rb do r, b = b, r
	gb, ar := b | shl16(g, 8), r | V(-256)
	mask0, mask1 := interleave_lo(px.live, px.live), interleave_hi(px.live, px.live)
	vstore(lo, simd.select(mask0, interleave_lo(gb, ar), transmute(V)old0))
	if px.both do vstore(hi, simd.select(mask1, interleave_hi(gb, ar), transmute(V)old1))

	if dr.depth_write {
		at := int(px.y) * int(target.width) + int(px.x)
		at1 := px.both ? at + int(target.width) : at
		plane := int(target.width) * int(target.height)
		zp, np := ([^]i16)(target.depth), target.normal
		blend16(px.live, px.z, zp[at:], zp[at1:], px.both)
		blend16(px.live, nx, np[at:], np[at1:], px.both)
		blend16(px.live, ny, np[plane + at:], np[plane + at1:], px.both)
		blend16(px.live, nz, np[2 * plane + at:], np[2 * plane + at1:], px.both)
	}
}

// ---- Block walker ----
// Attribute planes premultiplied by 1/w, anchored at v0. Gradients come from
// differences, so nothing cancels far from the origin.
Planes :: struct { base, dx, dy: [Attr]f32 }
Block_Corners :: struct {
	planes:    ^Planes,
	ox, oy:    f32, // block origin relative to v0
	cx, cy, w: F4,  // corner offsets, and 1 / (1/w) at each corner
}
@(fast_math=FAST_MATH)
corner_plane :: #force_inline proc(c: ^Block_Corners, base, dx, dy: f32) -> F4 {
	return fma4(F4(dx), c.cx, fma4(F4(dy), c.cy, F4(base + dx * c.ox + dy * c.oy)))
}
@(fast_math=FAST_MATH)
corner_attr :: #force_inline proc(c: ^Block_Corners, k: Attr) -> F4 {
	return corner_plane(c, c.planes.base[k], c.planes.dx[k], c.planes.dy[k]) * c.w
}

// Calls `shade` for every vector with visible pixels; `first` is true on the
// first one of each block, when the block's corner values are still to be made.
@(private="file")
@(fast_math=FAST_MATH)
walk_blocks :: #force_inline proc(
	target: ^Fixed_Target, edges: ^Edge_Setup, v0, v1, v2: ^Vertex_Varyings, setup: ^Raster_Triangle_Setup,
	x_min, x_max, y_min, y_max, x_tile_max: i32,
	state: ^$State, $shade: proc(state: ^State, lerp: ^Block_Lerp, corners: ^Block_Corners, px: ^Pixel_Vector, first: bool),
) {
	cols, odd_row := lane_col(), lane_odd_row()
	inv_area := -1.0 / setup.area
	gx1, gy1 := setup.A1 * inv_area, setup.B1 * inv_area
	gx2, gy2 := setup.A2 * inv_area, setup.B2 * inv_area
	planes: Planes = ---
	{
		a0s, a1s, a2s := vertex_attrs(v0), vertex_attrs(v1), vertex_attrs(v2)
		#unroll for i in 0 ..< len(Attr) / 8 {
			k := Attr(i * 8)
			a0 := vload(simd.f32x8, &a0s[i * 8]) * simd.f32x8(v0.inv_w)
			d1 := vload(simd.f32x8, &a1s[i * 8]) * simd.f32x8(v1.inv_w) - a0
			d2 := vload(simd.f32x8, &a2s[i * 8]) * simd.f32x8(v2.inv_w) - a0
			vstore(&planes.base[k], a0)
			vstore(&planes.dx[k], d1 * simd.f32x8(gx1) + d2 * simd.f32x8(gx2))
			vstore(&planes.dy[k], d1 * simd.f32x8(gy1) + d2 * simd.f32x8(gy2))
		}
	}
	qx := (v1.inv_w - v0.inv_w) * gx1 + (v2.inv_w - v0.inv_w) * gx2
	qy := (v1.inv_w - v0.inv_w) * gy1 + (v2.inv_w - v0.inv_w) * gy2
	q_least := min(v0.inv_w, v1.inv_w, v2.inv_w)

	bh: i32
	for by := y_min; by <= y_max; by += bh {
		// Block height for this row of blocks, from how fast 1/w changes.
		oy := f32(by) + 0.5 - v0.y
		q_row := v0.inv_w + qy * oy
		q_near := max(q_least, min(q_row + qx * (f32(x_min) + 0.5 - v0.x), q_row + qx * (f32(x_max) + 0.5 - v0.x)))
		limit := MAX_W_CHANGE * q_near
		split: u32 = 0
		for split < 2 && (abs(qy) * f32(i32(8) >> split) > limit || y_max - by < i32(4) >> split) do split += 1
		bh = 8 >> split
		rows := min(bh, y_max - by + 1)
		narrow := abs(qx) * 8.0 > limit
		row_step := i32(4096) << split // one row / block height, Q15

		span: i32
		for first := x_min; first <= x_max; first += span {
			span = (narrow || x_max - first < 4) ? 4 : 8
			// Keep all 8 columns inside the tile: its neighbours belong to other
			// workers. `skip` masks columns an earlier block already drew.
			bx := min(first, x_tile_max - (BLOCK_W - 1))
			cov: Coverage = ---
			if !coverage_begin(&cov, edges, bx, by, rows, cols, odd_row) do continue
			col := cols - set16(first - bx)
			col_dead := gt(V(0), col) | gt(col, set16(span - 1))

			lerp := Block_Lerp{fx = span == 8 ? shl16(col, 12) : shl16(col, 13), fy = odd_row & set16(row_step)}
			corners := Block_Corners{
				planes = &planes, ox = f32(first) + 0.5 - v0.x, oy = oy,
				cx = F4{0, 1, 0, 1} * F4(f32(span)), cy = F4{0, 0, 1, 1} * F4(f32(bh)),
			}
			corners.w = F4(1) / max4(corner_plane(&corners, v0.inv_w, qx, qy), F4(0.5 * q_least))
			depth := block_make(&lerp, convert_u16(corners.w * F4(FIXED_DEPTH_SCALE)))

			fresh := true
			for j := i32(0); j < rows; j += VEC_ROWS {
				both := VEC_ROWS == 1 || j + 1 < rows
				dead := coverage_next(&cov, j) | col_dead
				if !both do dead |= odd_row
				z := block_at(&lerp, &depth)
				live := ~(dead | depth_test(target, z, bx, by + j, both))
				if bits := lane_bits(live); bits != 0 {
					px := Pixel_Vector{z, live, bits, bx, by + j, both}
					shade(state, &lerp, &corners, &px, fresh)
					fresh = false
				}
				lerp.fy += set16(row_step * VEC_ROWS)
			}
		}
	}
}

@(private="file")
Lit_Block :: struct {
	dr: ^Fixed_Draw,
	h:  Handoff,
	sf: Interpolants(Block_Value),
}
@(private="file")
@(fast_math=FAST_MATH)
shade_lit_block :: #force_inline proc(s: ^Lit_Block, lerp: ^Block_Lerp, corners: ^Block_Corners, px: ^Pixel_Vector, first: bool) {
	if first {
		at: Attrs = ---
		#unroll for k in Attr { at[k] = corner_attr(corners, k) }
		convert_points(s.dr, &at, &s.h)
		load_interpolants(&s.sf, lerp, s.dr, &s.h)
	}
	shade_vector(s.dr, &s.h, lerp, &s.sf, px)
}

// Lit triangle, clipped to an inclusive tile rect at least 8 pixels wide.
@(fast_math=FAST_MATH)
draw_triangle_fixed :: proc(
	target: ^Fixed_Target, light: ^Fixed_Lighting, v0, v1, v2: ^Vertex_Varyings,
	setup: ^Raster_Triangle_Setup, texture: ^Packed_Texture,
	x_tile_min, x_tile_max, y_tile_min, y_tile_max: i32, depth_write: bool,
) {
	x_min, x_max := max(setup.x_min, x_tile_min), min(setup.x_max, x_tile_max)
	y_min, y_max := max(setup.y_min, y_tile_min), min(setup.y_max, y_tile_max)
	if x_min > x_max || y_min > y_max do return
	edges, ok := build_edges(v0, v1, v2)
	if !ok do return

	dr := Fixed_Draw{
		target      = target,
		light       = light,
		textured    = texture != nil && len(texture.levels) > 0 && len(texture.levels[0].rgb) > 0,
		blend       = !setup.opaque,
		has_shadow  = len(light.shadow_depth) > 0 && light.shadow_size > 0,
		depth_write = depth_write,
		swap_rb     = target.format.Rshift == 0, // web canvas order
	}
	if dr.textured {
		dr.fp = select_texture_footprint(texture, setup, v0, v1, v2, x_min, x_max, y_min, y_max)
		if dr.fp.taps > 1 {
			for i in 0 ..< dr.fp.taps {
				t := (f32(i) + 0.5) / f32(dr.fp.taps) - 0.5
				dr.tap_u[i] = i16(round_int(dr.fp.axis_u * t * f32(dr.fp.level.w) * TEXEL))
				dr.tap_v[i] = i16(round_int(dr.fp.axis_v * t * f32(dr.fp.level.h) * TEXEL))
			}
		}
	}

	// ---- Large triangles: hand off at block corners ----
	q_least, q_most := min(v0.inv_w, v1.inv_w, v2.inv_w), max(v0.inv_w, v1.inv_w, v2.inv_w)
	if !barycentrics_fit(&edges) || q_most > q_least * (1.0 + MAX_W_CHANGE) {
		state: Lit_Block = ---
		state.dr = &dr
		walk_blocks(target, &edges, v0, v1, v2, setup, x_min, x_max, y_min, y_max, x_tile_max, &state, shade_lit_block)
		return
	}

	// ---- Small triangles: hand off at the vertices ----
	// Needs the edge values themselves in int16 (area under 256 px) and little
	// enough perspective that a linear blend is as good as a divided one.
	cols, odd_row := lane_col(), lane_odd_row()
	h: Handoff = ---
	sf: Interpolants(Tri_Value) = ---
	lerp: Tri_Lerp
	bary := make_barycentrics(&edges)
	depth := tri_make(&lerp, convert_u16(F4(FIXED_DEPTH_SCALE) / F4{v0.inv_w, v1.inv_w, v2.inv_w, v2.inv_w}))
	loaded := false
	for by := y_min; by <= y_max; by += BLOCK_H {
		rows := min(BLOCK_H, y_max - by + 1)
		for first := x_min; first <= x_max; first += BLOCK_W {
			bx := min(first, x_tile_max - (BLOCK_W - 1))
			cov: Coverage = ---
			if !coverage_begin(&cov, &edges, bx, by, rows, cols, odd_row) do continue
			col_dead := gt(set16(first - bx), cols)
			barycentrics_begin(&bary, &edges, bx, by, cols, odd_row)
			for j := i32(0); j < rows; j += VEC_ROWS {
				both := VEC_ROWS == 1 || j + 1 < rows
				dead := coverage_next(&cov, j) | col_dead
				if !both do dead |= odd_row
				lerp = barycentrics_next(&bary)
				z := tri_at(&lerp, &depth)
				live := ~(dead | depth_test(target, z, bx, by + j, both))
				bits := lane_bits(live)
				if bits == 0 do continue
				if !loaded {
					at: Attrs = ---
					a0, a1, a2 := vertex_attrs(v0), vertex_attrs(v1), vertex_attrs(v2)
					#unroll for k in Attr { at[k] = F4{a0[int(k)], a1[int(k)], a2[int(k)], a2[int(k)]} }
					convert_points(&dr, &at, &h)
					load_interpolants(&sf, &lerp, &dr, &h)
					loaded = true
				}
				px := Pixel_Vector{z, live, bits, bx, by + j, both}
				shade_vector(&dr, &h, &lerp, &sf, &px)
			}
		}
	}
}

// ---- Spotlight cone ----
@(private="file")
Cone_Block :: struct {
	target:          ^Fixed_Target,
	light_pos, axis: Vec3,
	glow:            Block_Value,
}
@(private="file")
@(fast_math=FAST_MATH)
shade_cone_block :: #force_inline proc(s: ^Cone_Block, lerp: ^Block_Lerp, corners: ^Block_Corners, px: ^Pixel_Vector, first: bool) {
	if first {
		// Brightness is smooth, so the whole falloff is evaluated at the corners
		// and only its result (Q10.5) is interpolated.
		CONE_LEN :: f32(4.5)
		nx, ny, nz := corner_attr(corners, .NX), corner_attr(corners, .NY), corner_attr(corners, .NZ)
		ex, ey, ez := corner_attr(corners, .EX), corner_attr(corners, .EY), corner_attr(corners, .EZ)
		zero, one := F4(0), F4(1)
		reach := dot4(ex - F4(s.light_pos.x), ey - F4(s.light_pos.y), ez - F4(s.light_pos.z), F4(s.axis.x), F4(s.axis.y), F4(s.axis.z))
		along := transmute([4]f32)min4(max4(reach * F4(1.0 / CONE_LEN), zero), one)
		fade: [4]f32 = ---
		#unroll for i in 0 ..< 4 { fade[i] = 0.5 + 0.5 * math.cos(math.PI * along[i]) }
		len2 := max4(dot4(nx, ny, nz, nx, ny, nz) * dot4(ex, ey, ez, ex, ey, ez), F4(1e-12))
		edge := min4(simd.abs(dot4(nx, ny, nz, ex, ey, ez)) / (simd.sqrt(len2) * F4(0.45)), one)
		add := F4(255.0 * 32.0 * 0.22) * simd.from_array(fade) * edge * edge * (F4(3) - F4(2) * edge)
		s.glow = block_make(lerp, convert_u16(add))
	}
	// Same add on every channel: replicate to bytes, saturate.
	v := shr16(simd.max(block_at(lerp, &s.glow), V(0)), 5) & px.live
	v |= shl16(v, 8)
	@(fast_math=FAST_MATH)
	add_to :: #force_inline proc(p: [^]u32, twice: V, keep: V32) {
		Bytes :: #simd[LANES * 2]u8
		vstore(p, simd.saturating_add(vload(Bytes, p), transmute(Bytes)(transmute(V32)twice & keep)))
	}
	f := s.target.format
	keep := V32(f.Rmask | f.Gmask | f.Bmask)
	lo, hi := pixel_rows(s.target, px)
	add_to(lo, interleave_lo(v, v), keep)
	if px.both do add_to(hi, interleave_hi(v, v), keep)
}

// Volumetric spotlight cone, added over the lit image; depth-tested, no depth write.
draw_cone_fixed :: proc(target: ^Fixed_Target, cone: ^Luminaire_Cone_Buffer, light_pos, spot_dir: Vec3, x_tile_min, x_tile_max, y_tile_min, y_tile_max: i32) {
	state := Cone_Block{target = target, light_pos = light_pos, axis = vec3_normalized(spot_dir)}
	for &tri in cone.tris.storage[:cone.tris.count] {
		setup := &tri.setup
		v0, v1, v2 := &cone.vertices[tri.indices[0]], &cone.vertices[tri.indices[1]], &cone.vertices[tri.indices[2]]
		edges, ok := build_edges(v0, v1, v2)
		if !ok do continue
		x_min, x_max := max(setup.x_min, x_tile_min), min(setup.x_max, x_tile_max)
		y_min, y_max := max(setup.y_min, y_tile_min), min(setup.y_max, y_tile_max)
		if x_min > x_max || y_min > y_max do continue
		walk_blocks(target, &edges, v0, v1, v2, setup, x_min, x_max, y_min, y_max, x_tile_max, &state, shade_cone_block)
	}
}

// ---- Shadow map ----
@(private="file", rodata)
stipple_masks := [8]u32{0xA5A5, 0x5A5A, 0x5555, 0xAAAA, 0x0F0F, 0xF0F0, 0x3C3C, 0xC3C3}

// -1 on the holes of a 4x4 screendoor mask (bit y*4 + x, set = solid).
@(private="file")
stipple_holes :: #force_inline proc(mask, x, y: i32) -> V {
	// Each row's four bits rotated to start at x; lane i then tests bit i & 3,
	// four bits higher on the second row.
	row :: #force_inline proc(mask, x, y: i32) -> u32 {
		bits := (stipple_masks[mask & 7] >> u32((y & 3) * 4)) & 15
		return ((bits * 0x11) >> u32(x & 3)) & 15
	}
	when VEC_ROWS == 2 {
		test := V{1, 2, 4, 8, 1, 2, 4, 8, 16, 32, 64, 128, 16, 32, 64, 128}
	} else {
		test := V{1, 2, 4, 8, 1, 2, 4, 8}
	}
	return transmute(V)simd.lanes_eq(set16(i32(row(mask, x, y) | row(mask, x, y + 1) << 4)) & test, V(0))
}

// Twin of draw_shadow_triangle_strip; both write the same 16-bit shadow map.
@(fast_math=FAST_MATH)
draw_shadow_triangle_fixed :: proc(shadow_depth: []Shadow_Depth, shadow_size: i32, v0, v1, v2: ^Shadow_Vertex, x_tile_min, x_tile_max, y_tile_min, y_tile_max, screendoor_mask: i32) {
	x_min := max(i32(fast_floor(min(v0.x, v1.x, v2.x))), x_tile_min)
	x_max := min(i32(fast_ceil(max(v0.x, v1.x, v2.x))), x_tile_max)
	y_min := max(i32(fast_floor(min(v0.y, v1.y, v2.y))), y_tile_min)
	y_max := min(i32(fast_ceil(max(v0.y, v1.y, v2.y))), y_tile_max)
	if x_min > x_max || y_min > y_max do return
	edges, ok := build_edges(v0, v1, v2)
	if !ok do return

	cols, odd_row := lane_col(), lane_odd_row()
	// Depth is linear in screen space here, so either handoff is exact.
	small := barycentrics_fit(&edges)
	tri: Tri_Lerp
	tri_z: Tri_Value
	bary := make_barycentrics(&edges)
	zx, zy: f32
	if small {
		tri_z = tri_make(&tri, convert_u16(F4{v0.z, v1.z, v2.z, v2.z} * F4(65535)))
	} else {
		area := (v1.x - v0.x) * (v2.y - v0.y) - (v1.y - v0.y) * (v2.x - v0.x)
		if area == 0.0 do return
		d1, d2 := (v1.z - v0.z) * 65535.0 / area, (v2.z - v0.z) * 65535.0 / area
		zx = d1 * (v2.y - v0.y) - d2 * (v1.y - v0.y)
		zy = d2 * (v1.x - v0.x) - d1 * (v2.x - v0.x)
	}

	for by := y_min; by <= y_max; by += BLOCK_H {
		rows := min(BLOCK_H, y_max - by + 1)
		for first := x_min; first <= x_max; first += BLOCK_W {
			bx := min(first, x_tile_max - (BLOCK_W - 1))
			cov: Coverage = ---
			if !coverage_begin(&cov, &edges, bx, by, rows, cols, odd_row) do continue
			col_dead := gt(set16(first - bx), cols)
			block: Block_Lerp
			block_z: Block_Value
			if small {
				barycentrics_begin(&bary, &edges, bx, by, cols, odd_row)
			} else {
				z := v0.z * 65535.0 + zx * (f32(bx) + 0.5 - v0.x) + zy * (f32(by) + 0.5 - v0.y)
				block = {fx = shl16(cols, 12), fy = odd_row & V(4096)}
				block_z = block_make(&block, convert_u16(F4{z, z + zx * 8.0, z + zy * 8.0, z + (zx + zy) * 8.0}))
			}
			for j := i32(0); j < rows; j += VEC_ROWS {
				both := VEC_ROWS == 1 || j + 1 < rows
				dead := coverage_next(&cov, j) | col_dead
				z: V
				if small {
					tri = barycentrics_next(&bary)
					z = tri_at(&tri, &tri_z)
				} else {
					z = block_at(&block, &block_z)
					block.fy += V(4096 * VEC_ROWS)
				}
				if screendoor_mask >= 0 do dead |= stipple_holes(screendoor_mask, bx, by + j)
				row0 := ([^]i16)(raw_data(shadow_depth))[int(by + j) * int(shadow_size) + int(bx):]
				row1 := both ? row0[shadow_size:] : row0
				// Dead lanes become the far value, which the min ignores.
				nearest := simd.min(transmute(VU)load16(row0, row1), transmute(VU)(z | dead))
				store16(transmute(V)nearest, row0, row1, both)
			}
		}
	}
}

// tl_simd.odin — SIMD kernels of the T&L stage: vertex transform, triangle culling,
// raster setup and sphere occlusion. Each handles one vertex, triangle or sphere per
// lane, 8 at a time with AVX2 and 4 with NEON / wasm.

package main

import "base:intrinsics"
import "core:math"
import "core:simd"

TL_LANES :: 8 when ODIN_ARCH == .amd64 && intrinsics.has_target_feature("avx2") else 4

@(private="file") F :: #simd[TL_LANES]f32
@(private="file") I :: #simd[TL_LANES]i32
@(private="file") M :: #simd[TL_LANES]u32
#assert(TL_LANES <= FRAME_ARRAY_SLACK, "kernels store whole vectors past the last element")

// a * b + c; plain mul+add on wasm, which has no FMA instruction.
@(private="file")
@(fast_math=FAST_MATH)
muladd :: #force_inline proc(a, b, c: F) -> F {
	when IS_WASM {
		return a * b + c
	} else {
		return intrinsics.fused_mul_add(a, b, c)
	}
}
@(private="file")
mask_bits :: #force_inline proc(m: M) -> u32 { return u32(transmute(u8)simd.extract_msbs(m)) }
@(private="file")
min3 :: #force_inline proc(a, b, c: F) -> F { return simd.min(a, simd.min(b, c)) }
@(private="file")
max3 :: #force_inline proc(a, b, c: F) -> F { return simd.max(a, simd.max(b, c)) }

@(private="file")
Wide3 :: struct { x, y, z: F }
@(private="file")
splat3 :: #force_inline proc(v: Vec3) -> Wide3 { return {F(v.x), F(v.y), F(v.z)} }
@(private="file")
@(fast_math=FAST_MATH)
sub3 :: #force_inline proc(a, b: Wide3) -> Wide3 { return {a.x - b.x, a.y - b.y, a.z - b.z} }
@(private="file")
@(fast_math=FAST_MATH)
scale3 :: #force_inline proc(a: Wide3, s: F) -> Wide3 { return {a.x * s, a.y * s, a.z * s} }
@(private="file")
@(fast_math=FAST_MATH)
dot3 :: #force_inline proc(a, b: Wide3) -> F { return muladd(a.x, b.x, muladd(a.y, b.y, a.z * b.z)) }
@(private="file")
@(fast_math=FAST_MATH)
cross3 :: #force_inline proc(a, b: Wide3) -> Wide3 {
	return {muladd(a.y, b.z, -(a.z * b.y)), muladd(a.z, b.x, -(a.x * b.z)), muladd(a.x, b.y, -(a.y * b.x))}
}

// One matrix row; `row_point` includes the translation, `row_direction` does not.
@(private="file")
Row :: struct { x, y, z, w: F }
@(private="file")
matrix_row :: #force_inline proc(m: ^Mat4, r: int) -> Row { return {F(m.m[r][0]), F(m.m[r][1]), F(m.m[r][2]), F(m.m[r][3])} }
@(private="file")
@(fast_math=FAST_MATH)
row_point :: #force_inline proc(r: ^Row, p: Wide3) -> F { return muladd(r.x, p.x, muladd(r.y, p.y, muladd(r.z, p.z, r.w))) }
@(private="file")
@(fast_math=FAST_MATH)
row_direction :: #force_inline proc(r: ^Row, p: Wide3) -> F { return muladd(r.x, p.x, muladd(r.y, p.y, r.z * p.z)) }

// ---- Four floats per element <-> four vectors ----
@(private="file")
Quad :: struct { a, b, c, d: F }

@(private="file")
interleave_lower :: #force_inline proc(a, b: F) -> F {
	when TL_LANES == 8 {
		return simd.shuffle(a, b, 0, 8, 1, 9, 4, 12, 5, 13)
	} else {
		return simd.shuffle(a, b, 0, 4, 1, 5)
	}
}
@(private="file")
interleave_upper :: #force_inline proc(a, b: F) -> F {
	when TL_LANES == 8 {
		return simd.shuffle(a, b, 2, 10, 3, 11, 6, 14, 7, 15)
	} else {
		return simd.shuffle(a, b, 2, 6, 3, 7)
	}
}
// 4x4 transpose within each 128-bit half; its own inverse.
@(private="file")
transpose4 :: #force_inline proc(q: Quad) -> Quad {
	ac0, ac1 := interleave_lower(q.a, q.c), interleave_upper(q.a, q.c)
	bd0, bd1 := interleave_lower(q.b, q.d), interleave_upper(q.b, q.d)
	return {interleave_lower(ac0, bd0), interleave_upper(ac0, bd0), interleave_lower(ac1, bd1), interleave_upper(ac1, bd1)}
}
// Lanes k and k + 4 of four-float elements share a vector when there are 8 lanes.
@(private="file")
load_rows :: #force_inline proc(p: ^[TL_LANES]rawptr, $k: int) -> F {
	when TL_LANES == 8 {
		return simd.shuffle(vload(F4, p[k]), vload(F4, p[k + 4]), 0, 1, 2, 3, 4, 5, 6, 7)
	} else {
		return vload(F, p[k])
	}
}
// Element `lane` is the float4 at p[lane].
@(private="file")
load4 :: #force_inline proc(p: ^[TL_LANES]rawptr) -> Quad {
	return transpose4({load_rows(p, 0), load_rows(p, 1), load_rows(p, 2), load_rows(p, 3)})
}
// Writes the float4 at `float_offset` of TL_LANES consecutive elements.
@(private="file")
store4 :: #force_inline proc(q: Quad, first: [^]$T, $float_offset: int) {
	#assert(size_of(T) % size_of(f32) == 0)
	address :: #force_inline proc(first: [^]T, k: int) -> rawptr { return &(cast([^]f32)&first[k])[float_offset] }
	t := transpose4(q)
	rows := [4]F{t.a, t.b, t.c, t.d}
	#unroll for k in 0 ..< 4 {
		when TL_LANES == 8 {
			vstore(address(first, k), simd.shuffle(rows[k], rows[k], 0, 1, 2, 3))
			vstore(address(first, k + 4), simd.shuffle(rows[k], rows[k], 4, 5, 6, 7))
		} else {
			vstore(address(first, k), rows[k])
		}
	}
}

// ---- Vertices ----
VERTEX_OUTSIDE_NEAR        :: i32(1) // in front of the camera near plane
VERTEX_OUTSIDE_SHADOW_NEAR :: i32(2) // in front of the spotlight's
VERTEX_OUTSIDE_CONE        :: i32(4) // outside the spotlight's outer cone

Eye_Vertex :: struct {
	x, y, z: f32,
	flags:   i32,
}

// Transform every vertex of `mesh` once. Always writes `eye`; writes `varyings` when
// the instance is on camera and `shadow_out` when it can cast a shadow. Vertices in
// front of a near plane hold garbage there: their flag sends triangles to the clipper.
@(fast_math=FAST_MATH)
tl_transform_vertices :: proc(mesh: ^Mesh, model_view: ^Mat4, tl: ^TL_Shared_Data, tint: ^Vec3, eye: [^]Eye_Vertex, varyings: [^]Vertex_Varyings, shadow_out: [^]Shadow_Vertex) {
	flag :: #force_inline proc(m: M, bit: i32) -> I { return transmute(I)m & I(bit) }
	in_stream :: #force_inline proc(mesh: ^Mesh, s: Mesh_Stream, i: int) -> F { return vload(F, &mesh_stream(mesh, s)[i]) }

	mv := [3]Row{matrix_row(model_view, 0), matrix_row(model_view, 1), matrix_row(model_view, 2)}
	pr := [4]Row{matrix_row(&tl.projection, 0), matrix_row(&tl.projection, 1), matrix_row(&tl.projection, 2), matrix_row(&tl.projection, 3)}
	sh := [4]Row{matrix_row(&tl.shadow_matrix, 0), matrix_row(&tl.shadow_matrix, 1), matrix_row(&tl.shadow_matrix, 2), matrix_row(&tl.shadow_matrix, 3)}
	shadow_view_z := matrix_row(&tl.shadow_view_matrix, 2)
	light_pos, light_dir, spot_dir := splat3(tl.light_pos), splat3(tl.light_dir), splat3(tl.spot_dir)
	one, zero := F(1), F(0)
	half_w, half_h := F(0.5 * f32(tl.screen_width)), F(0.5 * f32(tl.screen_height))
	map_scale := F(f32(SHADOW_MAP_SIZE - 1))
	outer_cos2 := F(tl.spot_outer_cos * tl.spot_outer_cos)

	for i := 0; i < mesh.vertex_count; i += TL_LANES {
		p := Wide3{in_stream(mesh, .PX, i), in_stream(mesh, .PY, i), in_stream(mesh, .PZ, i)}
		e := Wide3{row_point(&mv[0], p), row_point(&mv[1], p), row_point(&mv[2], p)}
		flags := flag(simd.lanes_gt(e.z + F(NEAR_PLANE), zero), VERTEX_OUTSIDE_NEAR)
		s, t, r, q := row_point(&sh[0], e), row_point(&sh[1], e), row_point(&sh[2], e), row_point(&sh[3], e)

		if shadow_out != nil {
			inv_q := one / q
			store4(Quad{s * inv_q * map_scale, t * inv_q * map_scale, r * inv_q, zero}, shadow_out[i:], 0)
			if tl.use_spotlight {
				flags |= flag(simd.lanes_gt(row_point(&shadow_view_z, e) + F(tl.shadow_near), zero), VERTEX_OUTSIDE_SHADOW_NEAR)
				from_light := sub3(e, light_pos)
				along := dot3(from_light, spot_dir)
				flags |= flag(simd.lanes_le(along, zero) | simd.lanes_lt(along * along, outer_cos2 * dot3(from_light, from_light)), VERTEX_OUTSIDE_CONE)
			}
		}
		store4(Quad{e.x, e.y, e.z, transmute(F)flags}, eye[i:], 0)
		if varyings == nil do continue

		inv_w := one / row_point(&pr[3], e)
		src_n := Wide3{in_stream(mesh, .NX, i), in_stream(mesh, .NY, i), in_stream(mesh, .NZ, i)}
		// The model-view 3x3 is orthonormal, so unit normals stay unit.
		n := Wide3{row_direction(&mv[0], src_n), row_direction(&mv[1], src_n), row_direction(&mv[2], src_n)}
		color: Wide3
		if tint != nil {
			color = splat3(tint^)
		} else {
			color = {in_stream(mesh, .R, i), in_stream(mesh, .G, i), in_stream(mesh, .B, i)}
		}
		when !ENABLE_PHONG_SHADING {
			l := light_dir
			light_scale := one
			if tl.use_spotlight {
				l = sub3(light_pos, e)
				len2 := simd.max(dot3(l, l), F(1e-6))
				l = scale3(l, one / simd.sqrt(len2))
				cone := (-dot3(l, spot_dir) - F(tl.spot_outer_cos)) * F(1.0 / (tl.spot_inner_cos - tl.spot_outer_cos))
				light_scale = simd.min(one, simd.max(zero, cone)) * (F(3.5) / muladd(F(0.004), len2, one))
			}
			color = scale3(color, muladd(simd.max(zero, dot3(n, l)) * F(0.8), light_scale, F(0.35)))
		}
		out := varyings[i:]
		#assert(size_of(Vertex_Varyings) == 20 * size_of(f32), "written as five groups of four floats")
		store4(Quad{
			muladd(row_point(&pr[0], e), inv_w, one) * half_w,
			muladd(-row_point(&pr[1], e), inv_w, one) * half_h,
			row_point(&pr[2], e) * inv_w, inv_w,
		}, out, 0)
		store4(Quad{color.x, color.y, color.z, in_stream(mesh, .A, i)}, out, 4)
		store4(Quad{in_stream(mesh, .U, i), in_stream(mesh, .V, i), n.x, n.y}, out, 8)
		store4(Quad{n.z, e.x, e.y, e.z}, out, 12)
		store4(Quad{s, t, r, q}, out, 16)
	}
}

// ---- Triangle culling ----
// Indices into Mesh.triangles. The `clip` lists straddle a near plane.
Cull_Lists :: struct {
	camera, camera_clip, shadow, shadow_clip: [dynamic]u32,
}

// Lit side for the camera, unlit side for the shadow map (which avoids acne).
@(fast_math=FAST_MATH)
tl_cull_triangles :: proc(mesh: ^Mesh, eye: [^]Eye_Vertex, tl: ^TL_Shared_Data, camera, shadow, cone_cull: bool, lists: ^Cull_Lists) {
	corner :: #force_inline proc(mesh: ^Mesh, eye: [^]Eye_Vertex, i, c: int) -> Quad {
		p: [TL_LANES]rawptr = ---
		last := len(mesh.triangles) - 1
		#unroll for k in 0 ..< TL_LANES do p[k] = &eye[mesh.triangles[min(i + k, last)][c]]
		return load4(&p)
	}
	bits_of :: #force_inline proc(flags: I, bit: i32) -> u32 { return mask_bits(transmute(M)simd.lanes_ne(flags & I(bit), I(0))) }
	append_bits :: #force_inline proc(list: ^[dynamic]u32, bits_in: u32, first: int) {
		for bits := bits_in; bits != 0; bits &= bits - 1 do append(list, u32(first) + intrinsics.count_trailing_zeros(bits))
	}

	clear(&lists.camera)
	clear(&lists.camera_clip)
	clear(&lists.shadow)
	clear(&lists.shadow_clip)
	light := splat3(tl.use_spotlight ? tl.light_pos : tl.light_dir)
	zero := F(0)
	count := len(mesh.triangles)
	for i := 0; i < count; i += TL_LANES {
		q0, q1, q2 := corner(mesh, eye, i, 0), corner(mesh, eye, i, 1), corner(mesh, eye, i, 2)
		p0, p1, p2 := Wide3{q0.a, q0.b, q0.c}, Wide3{q1.a, q1.b, q1.c}, Wide3{q2.a, q2.b, q2.c}
		n := cross3(sub3(p1, p0), sub3(p2, p0))
		f0, f1, f2 := transmute(I)q0.d, transmute(I)q1.d, transmute(I)q2.d
		some, all := f0 | f1 | f2, f0 & f1 & f2
		valid := lane_limit(count - i)
		if camera {
			clipped := bits_of(some, VERTEX_OUTSIDE_NEAR)
			append_bits(&lists.camera, mask_bits(simd.lanes_le(dot3(n, p0), zero)) & ~clipped & valid, i)
			append_bits(&lists.camera_clip, clipped & ~bits_of(all, VERTEX_OUTSIDE_NEAR) & valid, i)
		}
		if shadow {
			casts := mask_bits(simd.lanes_lt(dot3(n, tl.use_spotlight ? sub3(light, p0) : light), zero)) & valid
			if cone_cull do casts &= ~bits_of(all, VERTEX_OUTSIDE_CONE)
			clipped := bits_of(some, VERTEX_OUTSIDE_SHADOW_NEAR)
			append_bits(&lists.shadow, casts & ~clipped, i)
			append_bits(&lists.shadow_clip, casts & clipped & ~bits_of(all, VERTEX_OUTSIDE_SHADOW_NEAR), i)
		}
	}
}

// Bits of the lanes that hold a real element when `remaining` are left.
@(private="file")
lane_limit :: #force_inline proc(remaining: int) -> u32 {
	return remaining >= TL_LANES ? (1 << TL_LANES) - 1 : (u32(1) << uint(remaining)) - 1
}

// ---- Tiles and bins ----
// Where setup files its triangles; the zero value files them nowhere.
Bin_Target :: struct {
	worker_id: i32,
	sort_bias: f32,
	bins:      []Tri_Ref_List,
	global:    ^Tri_Ref_List,
}

@(private="file")
Tile_Ranges :: struct {
	first_col, last_col, first_strip, last_strip: [TL_LANES]i32,
}
// From inclusive pixel bounds already clamped to the surface. The operands are small
// integers, so the rounded quotient never reaches the next integer.
@(private="file")
@(fast_math=FAST_MATH)
tile_ranges :: #force_inline proc(x_min, x_max, y_min, y_max: I, width, height: i32) -> Tile_Ranges {
	tile :: #force_inline proc(v: I, splits, extent: i32) -> [TL_LANES]i32 {
		return simd.to_array(I(F(v * I(splits)) / F(f32(extent))))
	}
	return {tile(x_min, TILE_X_SPLITS, width), tile(x_max, TILE_X_SPLITS, width), tile(y_min, NUM_STRIPS, height), tile(y_max, NUM_STRIPS, height)}
}

// File a triangle under each tile it touches, or in the global list when it spans
// more than 4.
@(private="file")
bin_triangle :: #force_inline proc(target: ^Bin_Target, mean_z: f32, index: int, tiles: ^Tile_Ranges, k: int) {
	if target.global == nil do return
	ref := make_tri_ref(mean_z + target.sort_bias, target.worker_id, index)
	first_col, last_col := tiles.first_col[k], tiles.last_col[k]
	first_strip, last_strip := tiles.first_strip[k], tiles.last_strip[k]
	if (last_col - first_col + 1) * (last_strip - first_strip + 1) > 4 {
		append_tri_ref(target.global, ref)
		return
	}
	for cc in first_col ..= last_col {
		for s in first_strip ..= last_strip do append_tri_ref(&target.bins[cc * NUM_STRIPS + s], ref)
	}
}

// True where [lo, hi] contains a pixel centre, with room for the fixed-point raster's
// snap to 1/64 px. Slivers between centres never draw.
@(private="file")
@(fast_math=FAST_MATH)
spans_center :: #force_inline proc(lo, hi: F) -> M {
	return transmute(M)simd.lanes_le(simd.ceil(lo - F(0.5 + 1.0 / 64.0)), simd.floor(hi - F(0.5 - 1.0 / 64.0)))
}

// ---- Raster setup ----
@(private="file")
triangle_corner :: #force_inline proc(tris: []Triangle_Indices, vertices: [^]$T, i, c: int) -> Quad {
	p: [TL_LANES]rawptr = ---
	#unroll for k in 0 ..< TL_LANES do p[k] = &vertices[tris[min(i + k, len(tris) - 1)][c]]
	return load4(&p)
}

// Appends the triangles that can touch a pixel to `out` and bins them.
@(fast_math=FAST_MATH)
tl_setup_triangles :: proc(
	tris: []Triangle_Indices, vertices: [^]Vertex_Varyings, texture: ^Packed_Texture, opaque, debug_unlit_red: bool,
	width, height: i32, out: ^Frame_Array(Render_Triangle), target: Bin_Target,
) {
	edge_constant :: #force_inline proc(A, B: F, v: ^Quad) -> F { return muladd(A, F(0.5) - v.a, B * (F(0.5) - v.b)) }
	target := target
	dst := frame_array_grow(out, len(tris))
	for i := 0; i < len(tris); i += TL_LANES {
		v0, v1, v2 := triangle_corner(tris, vertices, i, 0), triangle_corner(tris, vertices, i, 1), triangle_corner(tris, vertices, i, 2)
		x_lo, x_hi := min3(v0.a, v1.a, v2.a), max3(v0.a, v1.a, v2.a)
		y_lo, y_hi := min3(v0.b, v1.b, v2.b), max3(v0.b, v1.b, v2.b)
		// Clamped before conversion, which is undefined out of range; off-screen
		// triangles end up with min > max.
		x_min, x_max := I(simd.clamp(x_lo, F(0), F(f32(width)))), I(simd.clamp(x_hi, F(-1), F(f32(width - 1))))
		y_min, y_max := I(simd.clamp(y_lo, F(0), F(f32(height)))), I(simd.clamp(y_hi, F(-1), F(f32(height - 1))))
		// Edge functions w0:v1->v2, w1:v2->v0, w2:v0->v1; A=dw/dx, B=dw/dy.
		A0, B0 := v2.b - v1.b, v1.a - v2.a
		A1, B1 := v0.b - v2.b, v2.a - v0.a
		A2, B2 := v1.b - v0.b, v0.a - v1.a
		area := muladd(A1, B2, -(A2 * B1))

		keep := transmute(M)simd.lanes_ge(simd.abs(area), F(0.0001)) & spans_center(x_lo, x_hi) & spans_center(y_lo, y_hi)
		keep &= transmute(M)simd.lanes_le(x_min, x_max) & transmute(M)simd.lanes_le(y_min, y_max)
		bits := mask_bits(keep) & lane_limit(len(tris) - i)
		if bits == 0 do continue

		// Edge constants anchored at the pixel centre and computed once per triangle,
		// so every tile sees identical edge values (watertight shared edges).
		K0, K1, K2 := edge_constant(A0, B0, &v2), edge_constant(A1, B1, &v0), edge_constant(A2, B2, &v1)
		invw_max, invw_min := max3(v0.d, v1.d, v2.d), min3(v0.d, v1.d, v2.d)
		span := (invw_max - invw_min) / simd.max(invw_max, F(0.000001))
		extent := F(simd.max(x_max - x_min, y_max - y_min))
		perspective := transmute(I)simd.lanes_gt(span * extent, F(NORMAL_PERSPECTIVE_THRESHOLD)) & I(1)

		#assert(size_of(Raster_Triangle_Setup) == 16 * size_of(f32), "written as four groups of four words")
		setups: [TL_LANES]Raster_Triangle_Setup = ---
		store4(Quad{transmute(F)x_min, transmute(F)x_max, transmute(F)y_min, transmute(F)y_max}, raw_data(&setups), 0)
		store4(Quad{area, A0, B0, A1}, raw_data(&setups), 4)
		store4(Quad{B1, A2, B2, K0}, raw_data(&setups), 8)
		store4(Quad{K1, K2, transmute(F)perspective, transmute(F)I(i32(opaque))}, raw_data(&setups), 12)
		mean_z := simd.to_array((v0.c + (v1.c + v2.c)) * F(1.0 / 3.0))
		tiles := tile_ranges(x_min, x_max, y_min, y_max, width, height)
		for ; bits != 0; bits &= bits - 1 {
			k := int(intrinsics.count_trailing_zeros(bits))
			dst[0] = {setups[k], tris[i + k], b32(debug_unlit_red), texture}
			dst = dst[1:]
			bin_triangle(&target, mean_z[k], out.count, &tiles, k)
			out.count += 1
		}
	}
}

// The shadow map's counterpart: its rasterizer needs no setup, only bounds and tiles.
@(fast_math=FAST_MATH)
tl_setup_shadow_triangles :: proc(tris: []Triangle_Indices, vertices: [^]Shadow_Vertex, screendoor_mask: i32, out: ^Frame_Array(Shadow_Triangle), target: Bin_Target) {
	clamped :: #force_inline proc(v: F) -> I { return I(simd.min(simd.max(v, F(0)), F(f32(SHADOW_MAP_SIZE - 1)))) }
	target := target
	dst := frame_array_grow(out, len(tris))
	zero, last := F(0), F(f32(SHADOW_MAP_SIZE - 1))
	for i := 0; i < len(tris); i += TL_LANES {
		v0, v1, v2 := triangle_corner(tris, vertices, i, 0), triangle_corner(tris, vertices, i, 1), triangle_corner(tris, vertices, i, 2)
		x_lo, x_hi := min3(v0.a, v1.a, v2.a), max3(v0.a, v1.a, v2.a)
		y_lo, y_hi := min3(v0.b, v1.b, v2.b), max3(v0.b, v1.b, v2.b)
		x_min, x_max, y_min, y_max := simd.floor(x_lo), simd.ceil(x_hi), simd.floor(y_lo), simd.ceil(y_hi)
		on_map := simd.lanes_ge(x_max, zero) & simd.lanes_le(x_min, last) & simd.lanes_ge(y_max, zero) & simd.lanes_le(y_min, last)
		bits := mask_bits(transmute(M)on_map & spans_center(x_lo, x_hi) & spans_center(y_lo, y_hi)) & lane_limit(len(tris) - i)
		if bits == 0 do continue
		mean_z := simd.to_array((v0.c + (v1.c + v2.c)) * F(1.0 / 3.0))
		tiles := tile_ranges(clamped(x_min), clamped(x_max), clamped(y_min), clamped(y_max), SHADOW_MAP_SIZE, SHADOW_MAP_SIZE)
		for ; bits != 0; bits &= bits - 1 {
			k := int(intrinsics.count_trailing_zeros(bits))
			dst[0] = {tris[i + k], screendoor_mask}
			dst = dst[1:]
			bin_triangle(&target, mean_z[k], out.count, &tiles, k)
			out.count += 1
		}
	}
}

// ---- Occlusion ----
@(private="file")
load_occluders :: #force_inline proc(occluders: []Occluder_Eye, i: int) -> Quad {
	#assert(size_of(Occluder_Eye) == 4 * size_of(f32), "loaded as four floats")
	p: [TL_LANES]rawptr = ---
	#unroll for k in 0 ..< TL_LANES do p[k] = &occluders[min(i + k, len(occluders) - 1)]
	return load4(&p)
}

// Is a sphere at `p` fully hidden behind any occluder, seen from the point `viewer`?
// With A and B the half-angles of occluder and sphere, hidden means the angle between
// their centres is at most A - 2B; sin and cos of both follow from the radii.
@(fast_math=FAST_MATH)
occluded_from_point :: proc(viewer, p: Vec3, p_radius: f32, occluders: []Occluder_Eye) -> bool {
	to_p := vec3_sub(p, viewer)
	p_dist2 := vec3_squared_norm(to_p)
	p_dist := math.sqrt(p_dist2)
	sin_b := min(f32(0.999), p_radius / p_dist)
	cos_2b := 1.0 - 2.0 * sin_b * sin_b
	sin_2b := 2.0 * sin_b * math.sqrt(1.0 - sin_b * sin_b)
	if cos_2b <= 0.0 do return false
	eye, to_pv := splat3(viewer), splat3(to_p)
	for i := 0; i < len(occluders); i += TL_LANES {
		o := load_occluders(occluders, i)
		to_occ := sub3({o.a, o.b, o.c}, eye)
		dist2 := dot3(to_occ, to_occ)
		dist := simd.sqrt(dist2)
		sin_a := simd.min(F(0.999), o.d / dist)
		cos_a := simd.sqrt(muladd(-sin_a, sin_a, F(1)))
		cos_limit := muladd(cos_a, F(cos_2b), sin_a * F(sin_2b))
		hidden := simd.lanes_gt(dist2, F(0.000001)) & simd.lanes_lt(dist2, F(p_dist2)) & simd.lanes_gt(sin_a, F(sin_2b)) &
			simd.lanes_ge(dot3(to_occ, to_pv), cos_limit * (dist * F(p_dist)))
		if mask_bits(transmute(M)hidden) != 0 do return true
	}
	return false
}

// The same for a directional light: inside the cylinder an occluder casts along -light_dir?
@(fast_math=FAST_MATH)
occluded_from_direction :: proc(light_dir, p: Vec3, p_radius: f32, occluders: []Occluder_Eye) -> bool {
	pv, axis := splat3(p), splat3(light_dir)
	for i := 0; i < len(occluders); i += TL_LANES {
		o := load_occluders(occluders, i)
		to_occ := sub3({o.a, o.b, o.c}, pv)
		behind := dot3(to_occ, axis)
		reach := o.d + F(p_radius)
		hidden := simd.lanes_gt(behind, F(p_radius)) & simd.lanes_le(muladd(-behind, behind, dot3(to_occ, to_occ)), reach * reach)
		if mask_bits(transmute(M)hidden) != 0 do return true
	}
	return false
}

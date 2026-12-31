// cull.odin — conservative sphere/frustum + occlusion tests run before T&L.

package main

import "core:math"

Occluder_Eye :: struct {
	eye_pos:      Vec3,
	inner_radius: f32,
}

ensure_occluder_capacity :: proc(list: ^[dynamic]Occluder_Eye, n: int) {
	if cap(list^) < n do reserve(list, n)
}

append_occluder :: proc(list: ^[dynamic]Occluder_Eye, occ: Occluder_Eye) {
	append(list, occ)
}

clear_occluders :: proc(list: ^[dynamic]Occluder_Eye) {
	clear(list)
}

@(fast_math=FAST_MATH)
sphere_intersects_camera_frustum_eye :: #force_inline proc(center: Vec3, radius, aspect, tan_half_fov_y, near_plane, far_plane: f32) -> bool {
	depth := -center.z
	if depth + radius < near_plane do return false
	if depth - radius > far_plane do return false

	half_y := depth * tan_half_fov_y
	half_x := half_y * aspect
	if center.x - radius > half_x || center.x + radius < -half_x do return false
	if center.y - radius > half_y || center.y + radius < -half_y do return false
	return true
}

@(fast_math=FAST_MATH)
sphere_intersects_spotlight_frustum_eye :: #force_inline proc(center: Vec3, radius: f32, light_pos, spot_dir: Vec3, outer_cos, near_plane, far_plane: f32) -> bool {
	to_center := vec3_sub(center, light_pos)
	axial := vec3_dot(to_center, spot_dir)
	if axial + radius < near_plane do return false
	if axial - radius > far_plane do return false

	dist2 := vec3_squared_norm(to_center)
	radial2 := max(0.0, dist2 - axial * axial)
	tan_outer := math.sqrt(max(0.0, 1.0 - outer_cos * outer_cos)) / outer_cos
	max_radius := axial * tan_outer + radius
	return radial2 <= max_radius * max_radius
}

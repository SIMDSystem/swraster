// render_buffers.odin — per-frame IPC buffers shared by T&L workers, raster workers, and main.

package main

Tri_Ref_List :: [dynamic]Tri_Ref

// Grow-only array filled in place through SIMD stores: elements past `count` are
// garbage, and FRAME_ARRAY_SLACK of them are always writable.
FRAME_ARRAY_SLACK :: 8
Frame_Array :: struct($T: typeid) {
	storage: [dynamic]T,
	count:   int,
}

// Room for `more` elements after `count`; the caller fills them and bumps count.
frame_array_grow :: proc(a: ^Frame_Array($T), more: int) -> [^]T {
	need := a.count + more + FRAME_ARRAY_SLACK
	if len(a.storage) < need do non_zero_resize(&a.storage, max(need, len(a.storage) * 2))
	return raw_data(a.storage)[a.count:]
}
frame_array_push :: proc(a: ^Frame_Array($T), v: T) -> (index: u32) {
	frame_array_grow(a, 1)[0] = v
	index = u32(a.count)
	a.count += 1
	return
}
frame_array_shrink :: proc(a: ^Frame_Array($T)) {
	if len(a.storage) <= a.count * 4 + 4096 do return
	non_zero_resize(&a.storage, a.count + FRAME_ARRAY_SLACK)
	shrink(&a.storage)
}

// One triangle ready for rasterization. The indices point into the pool's `vertices`.
Render_Triangle :: struct {
	setup:           Raster_Triangle_Setup,
	indices:         Triangle_Indices,
	debug_unlit_red: b32,
	texture:         ^Packed_Texture,
}

// One shadow-map triangle; the indices point into the pool's `shadow_vertices`.
Shadow_Triangle :: struct {
	indices:         Triangle_Indices,
	screendoor_mask: i32, // -1 = solid, 0..7 = 4x4 50% mask
}

// Everything one T&L worker emits in a frame, read in place by raster: each vertex and
// each triangle is written once. Cache-line aligned: every append writes the counts,
// which neighbours must not share.
Triangle_Pool :: struct #align(64) {
	vertices:        Frame_Array(Vertex_Varyings),
	shadow_vertices: Frame_Array(Shadow_Vertex), // in shadow-map pixels
	rgb:             Frame_Array(Render_Triangle),
	shadow:          Frame_Array(Shadow_Triangle),
}

// What the bins, sorts and merges move instead of the triangle: sort key plus
// (worker, index) into that worker's Triangle_Pool.
Tri_Ref :: struct {
	sort_z: f32,
	id:     u32,
}

TRI_REF_INDEX_BITS :: 22

make_tri_ref :: #force_inline proc(sort_z: f32, worker_id: i32, index: int) -> Tri_Ref {
	return {sort_z, (u32(worker_id) << TRI_REF_INDEX_BITS) | u32(index)}
}
tri_ref_worker :: #force_inline proc(ref: Tri_Ref) -> u32 {
	return ref.id >> TRI_REF_INDEX_BITS
}
tri_ref_index :: #force_inline proc(ref: Tri_Ref) -> u32 {
	return ref.id & ((1 << TRI_REF_INDEX_BITS) - 1)
}

Triangle_Buffer :: struct {
	triangles: Tri_Ref_List,
	count:     int,
	slots:     int, // fixed IPC slot count; count is the active length within it
}

Strip_Triangle_Buffer :: struct {
	bins: []Tri_Ref_List,
}

Shadow_Box_Buffer :: struct {
	vertices: [8]Shadow_Vertex,
	visible:  [8]bool,
}

// Pre-T&L'd spotlight cone fan. Empty when the spotlight is off.
Luminaire_Cone_Buffer :: struct {
	vertices: [dynamic]Vertex_Varyings,
	tris:     Frame_Array(Render_Triangle),
}

Instance_Pose :: struct {
	tx, ty, tz:     f32,
	qx, qy, qz, qw: f32,
}

Pose_Snapshot :: struct {
	poses:    [dynamic]Instance_Pose,
	sim_time: f32,
	sequence: u64,
}

Instance_Depth :: struct {
	depth: f32,
	index: int,
}

TL_Shared_Data :: struct {
	instances:              ^[dynamic]Cube_Instance,
	sorted_instances:       ^[dynamic]Instance_Depth,
	meshes:                 ^[Instance_Type]Mesh,
	opaque_triangles:       ^Tri_Ref_List,
	trans_triangles:        ^Tri_Ref_List,
	shadow_triangles:       ^Tri_Ref_List,
	opaque_strip_triangles: ^Strip_Triangle_Buffer,
	trans_strip_triangles:  ^Strip_Triangle_Buffer,
	shadow_strip_triangles: ^Strip_Triangle_Buffer,
	projection:             Mat4,
	view_matrix:            Mat4,
	shadow_matrix:          Mat4,
	shadow_view_matrix:     Mat4,
	light_dir:              Vec3,
	light_pos:              Vec3,
	spot_dir:               Vec3,
	use_spotlight:          bool,
	spot_inner_cos:         f32,
	spot_outer_cos:         f32,
	shadow_near:            f32,
	shadow_far:             f32,
	camera_aspect:          f32,
	camera_tan_half_fov_y:  f32,
	camera_far:             f32,
	time:                   f32,
	screen_width:           i32,
	screen_height:          i32,
	format:                 ^Pixel_Format,
	occluders_eye:          ^[dynamic]Occluder_Eye,
	pose_snapshot:          ^Pose_Snapshot,
	cone_buf_write:         ^Luminaire_Cone_Buffer,
}

TL_Thread_Output :: struct {
	opaque_list:   Tri_Ref_List,
	trans:         Tri_Ref_List,
	shadow:        Tri_Ref_List,
	opaque_bins:   []Tri_Ref_List,
	trans_bins:    []Tri_Ref_List,
	shadow_bins:   []Tri_Ref_List,
	merge_scratch: Tri_Ref_List,
	// Per-instance scratch.
	eye_vertices:  [dynamic]Eye_Vertex,
	visible:       Cull_Lists,
	triangles:     [dynamic]Triangle_Indices,
}

Raster_Shared_Data :: struct {
	triangle_pools:         []Triangle_Pool, // indexed by T&L worker; Tri_Ref resolves here
	opaque_triangles:       ^Tri_Ref_List,
	trans_triangles:        ^Tri_Ref_List,
	shadow_triangles:       ^Tri_Ref_List,
	opaque_strip_triangles: ^Strip_Triangle_Buffer,
	trans_strip_triangles:  ^Strip_Triangle_Buffer,
	shadow_strip_triangles: ^Strip_Triangle_Buffer,
	opaque_count:           int,
	trans_count:            int,
	shadow_count:           int,
	pixels:                 [^]u8,
	pitch:                  i32,
	depth_buffer:           [^]f32,
	normal_buffer:          [^]f32,
	linear_z:               [^]f32,
	screen_width:           i32,
	screen_height:          i32,
	format:                 ^Pixel_Format,
	clear_color:            u32,
	projection:             Mat4,
	light_dir:              Vec3,
	light_pos:              Vec3,
	spot_dir:               Vec3,
	use_spotlight:          bool,
	spot_inner_cos:         f32,
	spot_outer_cos:         f32,
	shadow_depth:           []Shadow_Depth,
	shadow_depth_write:     []Shadow_Depth,
	shadow_size:            i32,
	shadow_box:             ^Shadow_Box_Buffer,
	depth_write_enabled:    bool,
	frame_index:            u32,
	cone_buf_read:          ^Luminaire_Cone_Buffer,
	// int16 back end instead of float32 for every raster pass of this frame. Set
	// once at publish: the two paths keep separate depth and normal buffers.
	fixed_point:            bool,
	fixed:                  Fixed_Target,
}

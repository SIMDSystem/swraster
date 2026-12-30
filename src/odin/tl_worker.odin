// tl_worker.odin — T&L half of the unified pool.

package main

import "core:sync"
// Clip a triangle that straddles a near plane and append what is left, with new
// vertices, to `triangles`.
@(private="file")
add_clipped :: proc(triangles: ^[dynamic]Triangle_Indices, tri: ^[3]Clip_Vertex, view: ^Mat4, near_plane: f32, tl: ^TL_Shared_Data, pool: ^Triangle_Pool, $shadow: bool) {
	add_vertex :: proc(v: ^Clip_Vertex, tl: ^TL_Shared_Data, pool: ^Triangle_Pool) -> u32 {
		when shadow {
			out, _ := shadow_vertex_from_homogeneous(mat4_mul_vec4(&tl.shadow_matrix, v.position))
			return frame_array_push(&pool.shadow_vertices, out)
		} else {
			return frame_array_push(&pool.vertices, project_clip_vertex(v, &tl.projection, &tl.shadow_matrix, tl.screen_width, tl.screen_height))
		}
	}
	clipped: [4]Clip_Vertex
	count := clip_triangle_near(tri, &clipped, view, near_plane)
	for k in 2 ..< count {
		a, b, c := &clipped[0], &clipped[k - 1], &clipped[k]
		when !shadow do if is_back_face_clip_vertices(a, b, c) do continue
		append(triangles, Triangle_Indices{add_vertex(a, tl, pool), add_vertex(b, tl, pool), add_vertex(c, tl, pool)})
	}
}

// Mesh triangles as indices into the pool, whose copy of the mesh starts at `base`.
@(private="file")
gather_triangles :: proc(triangles: ^[dynamic]Triangle_Indices, mesh: ^Mesh, list: []u32, base: u32) {
	clear(triangles)
	for t in list do append(triangles, mesh.triangles[t] + base)
}

tl_worker_frame :: proc(worker_id, active_tl_threads: i32, ctx: ^Renderer_Context, tl_buf_idx: i32) {
	output := ctx.tl_thread_outputs[worker_id]
	pool := &ctx.triangle_pools[tl_buf_idx][worker_id]
	tl_shared := ctx.tl_shared

	work_start_ts := perf_counter()
	work_start_cpu_ns := thread_cpu_ns()

	clear_tri_ref_list(&output.opaque_list)
	clear_tri_ref_list(&output.trans)
	clear_tri_ref_list(&output.shadow)
	pool.vertices.count = 0
	pool.shadow_vertices.count = 0
	pool.rgb.count = 0
	pool.shadow.count = 0
	for s in 0 ..< int(NUM_TILE_BINS) {
		clear_tri_ref_list(&output.opaque_bins[s])
		clear_tri_ref_list(&output.trans_bins[s])
		clear_tri_ref_list(&output.shadow_bins[s])
	}

	num_instances := i32(len(tl_shared.sorted_instances))
	instances_per_thread := (num_instances + active_tl_threads - 1) / active_tl_threads
	start_idx := worker_id * instances_per_thread
	end_idx := min(start_idx + instances_per_thread, num_instances)

	pose_snapshot := tl_shared.pose_snapshot
	visible := &output.visible
	triangles := &output.triangles
	identity := mat4_identity()

	for i in start_idx ..< end_idx {
		depth_pair := tl_shared.sorted_instances[i]
		instance_idx := depth_pair.index
		inst := tl_shared.instances[instance_idx]

		mesh := &tl_shared.meshes[inst.type]
		src_bound_radius := mesh.bound_radius

		pose := pose_snapshot.poses[instance_idx]
		model := mat4_from_pose(pose.tx, pose.ty, pose.tz, pose.qx, pose.qy, pose.qz, pose.qw)

		mv := mat4_mul(tl_shared.view_matrix, model)
		center_eye := mat4_mul_vec4(&mv, vec4_init(0, 0, 0, 1))
		center_eye3 := vec4_head3(center_eye)

		camera_visible := sphere_intersects_camera_frustum_eye(center_eye3, src_bound_radius, tl_shared.camera_aspect, tl_shared.camera_tan_half_fov_y, NEAR_PLANE, tl_shared.camera_far)
		shadow_visible := !tl_shared.use_spotlight ||
			sphere_intersects_spotlight_frustum_eye(center_eye3, src_bound_radius, tl_shared.light_pos, tl_shared.spot_dir, tl_shared.spot_outer_cos, tl_shared.shadow_near, tl_shared.shadow_far)

		small_ball_camera_occluded := false
		if inst.type == .Smallball && tl_shared.occluders_eye != nil && (camera_visible || shadow_visible) {
			occluders := tl_shared.occluders_eye[:]
			cam_occ := !camera_visible || occluded_from_point(Vec3{}, center_eye3, src_bound_radius, occluders)
			shd_occ := !shadow_visible
			if !shd_occ {
				shd_occ = tl_shared.use_spotlight ? occluded_from_point(tl_shared.light_pos, center_eye3, src_bound_radius, occluders) : occluded_from_direction(tl_shared.light_dir, center_eye3, src_bound_radius, occluders)
			}
			if cam_occ {
				small_ball_camera_occluded = true
				if !DEBUG_DRAW_CAMERA_OCCLUDED_RED do camera_visible = false
			}
			if shd_occ do shadow_visible = false
		}
		if !camera_visible && !shadow_visible do continue

		// Objects wholly in front of the near plane drop out; for the rest only
		// triangles that straddle it reach the clipper.
		if camera_visible && center_eye.z - src_bound_radius > -NEAR_PLANE do camera_visible = false
		if !camera_visible && !shadow_visible do continue

		// Transform each vertex once, then cull, set up and bin whole vectors of
		// triangles that only refer to them.
		// Untextured uses the instance tint, except the lamp housing, which carries
		// per-face colour; textured uses the mesh's.
		tint := Vec3{inst.color_r, inst.color_g, inst.color_b}
		tinted := inst.texture == nil && inst.type != .Lamp
		first_vertex := u32(pool.vertices.count)
		first_shadow_vertex := u32(pool.shadow_vertices.count)
		varyings := camera_visible ? frame_array_grow(&pool.vertices, mesh.vertex_count) : nil
		shadow_out := shadow_visible ? frame_array_grow(&pool.shadow_vertices, mesh.vertex_count) : nil
		if len(output.eye_vertices) < mesh.stride do resize(&output.eye_vertices, mesh.stride)
		eye_vertices := raw_data(output.eye_vertices)
		tl_transform_vertices(mesh, &mv, tl_shared, tinted ? &tint : nil, eye_vertices, varyings, shadow_out)
		if camera_visible do pool.vertices.count += mesh.vertex_count
		if shadow_visible do pool.shadow_vertices.count += mesh.vertex_count
		// The cone test excludes the ground: its huge triangles have all corners
		// outside but their interiors carry the visible floor shadow.
		tl_cull_triangles(mesh, eye_vertices, tl_shared, camera_visible, shadow_visible, tl_shared.use_spotlight && inst.type != .Ground, visible)

		if shadow_visible {
			gather_triangles(triangles, mesh, visible.shadow[:], first_shadow_vertex)
			for t in visible.shadow_clip {
				tri: [3]Clip_Vertex
				for index, c in mesh.triangles[t] {
					e := eye_vertices[index]
					tri[c].position = {e.x, e.y, e.z, 1.0}
				}
				add_clipped(triangles, &tri, &tl_shared.shadow_view_matrix, tl_shared.shadow_near, tl_shared, pool, true)
			}
			tl_setup_shadow_triangles(triangles[:], raw_data(pool.shadow_vertices.storage), inst.shadow_screendoor_mask, &pool.shadow,
				Bin_Target{worker_id, 0.0, output.shadow_bins, &output.shadow})
		}
		if camera_visible {
			gather_triangles(triangles, mesh, visible.camera[:], first_vertex)
			for t in visible.camera_clip {
				tri: [3]Clip_Vertex
				for index, c in mesh.triangles[t] {
					v := pool.vertices.storage[first_vertex + index]
					tri[c] = {{v.ex, v.ey, v.ez, 1.0}, {v.nx, v.ny, v.nz}, v.r, v.g, v.b, v.a, v.u, v.v}
				}
				add_clipped(triangles, &tri, &identity, NEAR_PLANE, tl_shared, pool, false)
			}
			debug_unlit_red := DEBUG_DRAW_CAMERA_OCCLUDED_RED && inst.type == .Smallball && small_ball_camera_occluded
			// Bias ground sort_z so it draws last; early-Z then skips its shadow,
			// lighting and texture work for any pixel already covered.
			target := Bin_Target{worker_id, inst.type == .Ground ? 1.0e6 : 0.0, output.opaque_bins, &output.opaque_list}
			if inst.type == .Torus do target = {worker_id, 0.0, output.trans_bins, &output.trans}
			tl_setup_triangles(triangles[:], raw_data(pool.vertices.storage), inst.texture, mesh.opaque, debug_unlit_red,
				tl_shared.screen_width, tl_shared.screen_height, &pool.rgb, target)
		}
	}

	sort_start_ts := perf_counter()
	sort_start_cpu_ns := thread_cpu_ns()
	per_instance_cpu_ns := sort_start_cpu_ns > work_start_cpu_ns ? sort_start_cpu_ns - work_start_cpu_ns : 0
	profiler_record_tl(ctx.profiler, worker_id, work_start_ts, sort_start_ts, per_instance_cpu_ns, u8(TL_Job_Tag.PerInstance))

	if ENABLE_RGB_TRIANGLE_SORT {
		sort_tri_refs(&output.opaque_list, true)
		sort_tri_refs(&output.trans, false)
		for s in 0 ..< int(NUM_TILE_BINS) {
			sort_tri_refs(&output.opaque_bins[s], true)
			sort_tri_refs(&output.trans_bins[s], false)
		}
	}
	if ENABLE_SHADOW_TRIANGLE_SORT {
		sort_tri_refs(&output.shadow, true)
		for s in 0 ..< int(NUM_TILE_BINS) {
			sort_tri_refs(&output.shadow_bins[s], true)
		}
	}

	phase1_end_ts := perf_counter()
	phase1_end_cpu_ns := thread_cpu_ns()
	local_sort_cpu_ns := phase1_end_cpu_ns > sort_start_cpu_ns ? phase1_end_cpu_ns - sort_start_cpu_ns : 0
	profiler_record_tl(ctx.profiler, worker_id, sort_start_ts, phase1_end_ts, local_sort_cpu_ns, u8(TL_Job_Tag.LocalSort))

	if worker_id == 0 {
		if tl_shared.cone_buf_write != nil {
			if tl_shared.use_spotlight {
				cone_start_ts := perf_counter()
				cone_start_cpu_ns := thread_cpu_ns()
				build_luminaire_cone_tl(tl_shared.cone_buf_write, &tl_shared.projection, tl_shared.light_pos, tl_shared.spot_dir, tl_shared.spot_outer_cos, tl_shared.screen_width, tl_shared.screen_height)
				cone_end_ts := perf_counter()
				cone_end_cpu_ns := thread_cpu_ns()
				cone_cpu_ns := cone_end_cpu_ns > cone_start_cpu_ns ? cone_end_cpu_ns - cone_start_cpu_ns : 0
				profiler_record_tl(ctx.profiler, worker_id, cone_start_ts, cone_end_ts, cone_cpu_ns, u8(TL_Job_Tag.Spotlight))
			} else {
				tl_shared.cone_buf_write.tris.count = 0
			}
		}
	}

	phase2_start_ts := perf_counter()
	phase2_start_cpu_ns := thread_cpu_ns()

	opaque_strip := &ctx.opaque_strip_buffers[tl_buf_idx]
	trans_strip := &ctx.trans_strip_buffers[tl_buf_idx]
	shadow_strip := &ctx.shadow_strip_buffers[tl_buf_idx]

	nb := NUM_TILE_BINS
	scatter_start := active_tl_threads > 0 ? (worker_id * nb) / active_tl_threads : 0
	for j in 0 ..< int(nb) {
		s := scatter_start + i32(j)
		if s >= nb do s -= nb
		// Slice the bins in place — never copy a [dynamic]T by value (Odin frees it at scope end).
		if len(output.opaque_bins[s]) == 0 && len(output.trans_bins[s]) == 0 && len(output.shadow_bins[s]) == 0 do continue
		mutex_lock(&tile_bin_locks[s])
		tl_append_bin(&opaque_strip.bins[s], output.opaque_bins[s][:], ENABLE_RGB_TRIANGLE_SORT, &output.merge_scratch, true)
		tl_append_bin(&trans_strip.bins[s], output.trans_bins[s][:], ENABLE_RGB_TRIANGLE_SORT, &output.merge_scratch, false)
		tl_append_bin(&shadow_strip.bins[s], output.shadow_bins[s][:], ENABLE_SHADOW_TRIANGLE_SORT, &output.merge_scratch, true)
		mutex_unlock(&tile_bin_locks[s])
	}

	phase2_end_cpu_ns := thread_cpu_ns()
	phase2_cpu_ns := phase2_end_cpu_ns > phase2_start_cpu_ns ? phase2_end_cpu_ns - phase2_start_cpu_ns : 0
	profiler_record_tl(ctx.profiler, worker_id, phase2_start_ts, perf_counter(), phase2_cpu_ns, u8(TL_Job_Tag.BinMerge))

	if sync.atomic_add_explicit(&tl_done_counter, 1, .Release) + 1 >= active_tl_threads {
		// empty lock parks main if it saw the stale count before we signal (lost-wakeup guard).
		mutex_lock(&mtx_main)
		mutex_unlock(&mtx_main)
		condition_signal(&cv_main)
	}
}

tl_append_bin :: proc(dst: ^Tri_Ref_List, src: []Tri_Ref, keep_sorted: bool, scratch: ^Tri_Ref_List, ascending: bool) {
	if len(src) == 0 do return
	old_size := len(dst^)
	append_tri_refs(dst, src)
	if keep_sorted && old_size > 0 {
		if ascending {
			merge_sorted_runs_tri_ref(dst, old_size, scratch)
		} else {
			merge_sorted_runs_tri_ref_desc(dst, old_size, scratch)
		}
	}
}

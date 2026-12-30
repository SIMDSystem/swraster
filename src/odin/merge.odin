// merge.odin — in-place O(n) merge of two sorted runs; only the smaller run is
// copied to scratch. Per-frame buffers clear() (retain capacity) rather than free;
// init caps (render_config.odin) are sized so per-frame append never reallocs.

package main

import "core:slice"

merge_sorted_runs :: proc($T: typeid, items: []T, mid: int, scratch: ^[dynamic]T, less_than: proc(T, T) -> bool) {
	n := len(items)
	if mid == 0 || mid >= n do return
	left_len := mid
	right_len := n - mid

	if left_len <= right_len {
		clear(scratch)
		append(scratch, ..items[:left_len])
		buf := scratch[:]
		i, j, k := 0, mid, 0
		for i < left_len && j < n {
			if less_than(items[j], buf[i]) {
				items[k] = items[j]
				j += 1
			} else {
				items[k] = buf[i]
				i += 1
			}
			k += 1
		}
		for i < left_len {
			items[k] = buf[i]
			i += 1
			k += 1
		}
	} else {
		clear(scratch)
		append(scratch, ..items[mid:n])
		buf := scratch[:]
		i, j, k := mid, right_len, n
		for i > 0 && j > 0 {
			if less_than(buf[j - 1], items[i - 1]) {
				items[k - 1] = items[i - 1]
				i -= 1
			} else {
				items[k - 1] = buf[j - 1]
				j -= 1
			}
			k -= 1
		}
		for j > 0 {
			items[k - 1] = buf[j - 1]
			j -= 1
			k -= 1
		}
	}
}

@(private)
tri_ref_less :: proc(a, b: Tri_Ref) -> bool {
	return a.sort_z < b.sort_z
}

@(private)
tri_ref_greater :: proc(a, b: Tri_Ref) -> bool {
	return a.sort_z > b.sort_z
}

sort_tri_refs :: proc(items: ^Tri_Ref_List, ascending: bool) {
	if ascending do slice.sort_by(items[:], tri_ref_less)
	else do slice.sort_by(items[:], tri_ref_greater)
}

merge_sorted_runs_tri_ref :: proc(items: ^Tri_Ref_List, mid: int, scratch: ^Tri_Ref_List, count: int = -1) {
	n := count >= 0 ? count : len(items^)
	merge_sorted_runs(Tri_Ref, items[:n], mid, scratch, tri_ref_less)
}

merge_sorted_runs_tri_ref_desc :: proc(items: ^Tri_Ref_List, mid: int, scratch: ^Tri_Ref_List, count: int = -1) {
	n := count >= 0 ? count : len(items^)
	merge_sorted_runs(Tri_Ref, items[:n], mid, scratch, tri_ref_greater)
}

append_tri_ref :: proc(list: ^Tri_Ref_List, tri: Tri_Ref) {
	append(list, tri)
}

clear_tri_ref_list :: proc(list: ^Tri_Ref_List) {
	clear(list)
}

append_tri_refs :: proc(list: ^Tri_Ref_List, src: []Tri_Ref) {
	append(list, ..src)
}

ensure_tri_ref_capacity :: proc(list: ^Tri_Ref_List, n: int) {
	if cap(list^) < n do reserve(list, n)
}

init_tri_ref_slots :: proc(list: ^Tri_Ref_List, n: int) {
	ensure_tri_ref_capacity(list, n)
	resize(list, n)
}

resize_buffer :: proc(buf: ^[dynamic]$T, n: int, fill: T) {
	if cap(buf^) < n do reserve(buf, n)
	resize(buf, n)
	for i in 0 ..< n {
		buf[i] = fill
	}
}

ensure_instance_depth_capacity :: proc(list: ^[dynamic]Instance_Depth, n: int) {
	if cap(list^) < n do reserve(list, n)
}

clear_instance_depths :: proc(list: ^[dynamic]Instance_Depth) {
	clear(list)
}

append_instance_depth :: proc(list: ^[dynamic]Instance_Depth, d: Instance_Depth) {
	append(list, d)
}

@(private="file")
instance_depth_sort_ctx: ^[dynamic]Cube_Instance

@(private="file")
instance_depth_less :: proc(a, b: Instance_Depth) -> bool {
	instances := instance_depth_sort_ctx
	trans_a := instances[a.index].type == .Torus
	trans_b := instances[b.index].type == .Torus
	if trans_a != trans_b do return !trans_a
	if trans_a do return a.depth < b.depth
	return a.depth > b.depth
}

sort_instance_depths :: proc(list: ^[dynamic]Instance_Depth, instances: ^[dynamic]Cube_Instance) {
	instance_depth_sort_ctx = instances
	slice.sort_by(list[:], instance_depth_less)
}

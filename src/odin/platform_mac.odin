// platform_mac.odin — macOS native backend (Cocoa + IOSurface).
// Framebuffer is a ring of IOSurfaces the window server composites in place (zero-copy present).

#+build darwin
package main

import "base:intrinsics"
import "core:c"
import "core:mem"
import "core:sys/posix"
import CF "core:sys/darwin/CoreFoundation"
import NS "core:sys/darwin/Foundation"
import AK "vendor:darwin/AppKit"

@(private="file")
msg_send :: intrinsics.objc_send

foreign import libSystem "system:System"

IOSurfaceRef :: rawptr

foreign libSystem {
	kIOSurfaceWidth: CF.StringRef
	kIOSurfaceHeight: CF.StringRef
	kIOSurfaceBytesPerElement: CF.StringRef
	kIOSurfaceBytesPerRow: CF.StringRef
	kIOSurfacePixelFormat: CF.StringRef
	kCAFilterNearest: rawptr
	kCAGravityResize: rawptr
	IOSurfaceCreate :: proc(props: CF.DictionaryRef) -> IOSurfaceRef ---
	IOSurfaceGetBaseAddress :: proc(s: IOSurfaceRef) -> rawptr ---
	IOSurfaceGetBytesPerRow :: proc(s: IOSurfaceRef) -> uint ---
	IOSurfaceGetAllocSize :: proc(s: IOSurfaceRef) -> uint ---
	IOSurfaceLock :: proc(s: IOSurfaceRef, options: u32, seed: ^u32) -> c.int ---
	IOSurfaceUnlock :: proc(s: IOSurfaceRef, options: u32, seed: ^u32) -> c.int ---
	IOSurfaceAlignProperty :: proc(property: CF.StringRef, value: uint) -> uint ---
}

NUM_SURFACES :: 3

mac_window: ^AK.Window
mac_view: ^AK.View
mac_quit_requested: bool
mac_app: ^AK.Application
mac_window_delegate: ^AK.WindowDelegate

mac_fb_format: Pixel_Format
mac_fb: Surface

mac_surfaces: [NUM_SURFACES]IOSurfaceRef
mac_render_index: int

request_quit :: proc "contextless" () {
	mac_quit_requested = true
}

init_format :: proc() {
	mac_fb_format = {
		BytesPerPixel = 4,
		Rshift = 16,
		Gshift = 8,
		Bshift = 0,
		Rmask = 0x00ff0000,
		Gmask = 0x0000ff00,
		Bmask = 0x000000ff,
		Amask = 0xff000000,
	}
}

bind_render_surface :: proc(idx: int) {
	s := mac_surfaces[idx]
	mac_fb.pixels = IOSurfaceGetBaseAddress(s)
	mac_fb.pitch = c.int(IOSurfaceGetBytesPerRow(s))
}

make_number :: proc($T: typeid, ty: CF.NumberType, value: T) -> CF.NumberRef {
	v := value
	return CF.NumberCreate(CF.kAllocatorDefault, ty, &v)
}

create_surfaces :: proc(w, h: i32) -> bool {
	bpr := IOSurfaceAlignProperty(kIOSurfaceBytesPerRow, uint(w) * 4)
	fmt: u32 = (u32('B') << 24) | (u32('G') << 16) | (u32('R') << 8) | u32('A')

	n_w := make_number(i32, .SInt32Type, w)
	n_h := make_number(i32, .SInt32Type, h)
	n_bpe := make_number(i32, .SInt32Type, i32(4))
	n_bpr := make_number(i64, .SInt64Type, i64(bpr))
	n_fmt := make_number(u32, .SInt32Type, fmt)
	defer {
		CF.Release(n_w)
		CF.Release(n_h)
		CF.Release(n_bpe)
		CF.Release(n_bpr)
		CF.Release(n_fmt)
	}

	keys := [5]rawptr{kIOSurfaceWidth, kIOSurfaceHeight, kIOSurfaceBytesPerElement, kIOSurfaceBytesPerRow, kIOSurfacePixelFormat}
	vals := [5]rawptr{n_w, n_h, n_bpe, n_bpr, n_fmt}
	props := CF.DictionaryCreate(CF.kAllocatorDefault, &keys[0], &vals[0], 5, &CF.kTypeDictionaryKeyCallBacks, &CF.kTypeDictionaryValueCallBacks)
	if props == nil do return false
	defer CF.Release(props)

	for i in 0 ..< NUM_SURFACES {
		mac_surfaces[i] = IOSurfaceCreate(props)
		if mac_surfaces[i] == nil do return false
		_ = IOSurfaceLock(mac_surfaces[i], 0, nil)
		base := cast([^]u8)IOSurfaceGetBaseAddress(mac_surfaces[i])
		size := IOSurfaceGetAllocSize(mac_surfaces[i])
		mem.set(rawptr(base), 0, int(size))
		_ = IOSurfaceUnlock(mac_surfaces[i], 0, nil)
	}
	mac_render_index = 0
	_ = IOSurfaceLock(mac_surfaces[0], 0, nil)
	bind_render_surface(0)
	return true
}

point_in_rect :: proc(p: NS.Point, r: NS.Rect) -> bool {
	return p.x >= r.origin.x &&
	       p.y >= r.origin.y &&
	       p.x < r.origin.x + r.size.width &&
	       p.y < r.origin.y + r.size.height
}

@(objc_class="CATransaction")
TransactionClass :: struct {
	using _: intrinsics.objc_object,
}

mac_init :: proc(w, h: i32, title: cstring) -> bool {
	init_format()
	mac_fb = {
		w      = c.int(w),
		h      = c.int(h),
		format = &mac_fb_format,
	}
	if !create_surfaces(w, h) do return false

	mac_app = AK.Application_sharedApplication()
	AK.Application_setActivationPolicy(mac_app, .Regular)

	rect := NS.Rect{{0, 0}, {NS.Float(w), NS.Float(h)}}
	style := AK.WindowStyleMask{.Titled, .Closable, .Miniaturizable}
	win := msg_send(^AK.Window, AK.Window, "alloc")
	mac_window = AK.Window_initWithContentRect(win, rect, style, .Buffered, NS.NO)
	if mac_window == nil do return false
	title_str := msg_send(^NS.String, NS.String, "alloc")
	title_str = NS.String_initWithCString_encoding(title_str, title, NS.UTF8StringEncoding)
	AK.Window_setTitle(mac_window, title_str)
	AK.Window_center(mac_window)

	mac_window_delegate = AK.window_delegate_register_and_alloc(
		AK.WindowDelegateTemplate{
			windowShouldClose = proc(_: ^AK.Window) -> NS.BOOL {
				request_quit()
				return NS.NO
			},
		},
		"SwrWindowDelegate",
		nil,
	)
	AK.Window_setDelegate(mac_window, mac_window_delegate)

	view := msg_send(^AK.View, AK.View, "alloc")
	mac_view = AK.View_initWithFrame(view, rect)
	AK.View_setWantsLayer(mac_view, NS.YES)
	layer := AK.View_layer(mac_view)
	msg_send(nil, layer, "setOpaque:", NS.BOOL(NS.YES))
	msg_send(nil, layer, "setMagnificationFilter:", kCAFilterNearest)
	msg_send(nil, layer, "setContentsGravity:", kCAGravityResize)
	AK.Window_setContentView(mac_window, mac_view)

	AK.Window_makeKeyAndOrderFront(mac_window, nil)
	AK.Application_activateIgnoringOtherApps(mac_app, NS.YES)
	AK.Application_finishLaunching(mac_app)
	return true
}

mac_shutdown :: proc() {
	if mac_window != nil {
		AK.Window_setDelegate(mac_window, nil)
		AK.Window_close(mac_window)
		mac_window = nil
	}
	mac_view = nil
	mac_window_delegate = nil
	for i in 0 ..< NUM_SURFACES {
		if mac_surfaces[i] != nil {
			CF.Release(mac_surfaces[i])
			mac_surfaces[i] = nil
		}
	}
	mac_fb = {}
}

mac_get_framebuffer :: proc() -> ^Surface {
	return &mac_fb
}

mac_present :: proc() {
	if mac_view == nil do return
	done := mac_surfaces[mac_render_index]
	_ = IOSurfaceUnlock(done, 0, nil)

	msg_send(nil, TransactionClass, "begin")
	msg_send(nil, TransactionClass, "setDisableActions:", NS.BOOL(NS.YES))
	layer := AK.View_layer(mac_view)
	msg_send(nil, layer, "setContents:", done)
	msg_send(nil, TransactionClass, "commit")

	mac_render_index = (mac_render_index + 1) % NUM_SURFACES
	_ = IOSurfaceLock(mac_surfaces[mac_render_index], 0, nil)
	bind_render_surface(mac_render_index)
}

mac_is_renderable :: proc() -> bool {
	if mac_window == nil do return false
	visible := msg_send(NS.BOOL, mac_window, "isVisible")
	mini := msg_send(NS.BOOL, mac_window, "isMiniaturized")
	return visible == NS.YES && mini == NS.NO
}

view_frame :: proc() -> NS.Rect {
	return msg_send(NS.Rect, mac_view, "frame")
}

fill_mouse_in_view :: proc(e: ^AK.Event, out: ^Event, down: bool) -> bool {
	p := AK.Event_locationInWindow(e)
	if !point_in_rect(p, view_frame()) do return false
	out.type = .MouseButton
	out.button = 1
	out.pressed = down
	return true
}

mac_poll_event :: proc(out: ^Event) -> bool {
	out^ = {}
	if mac_quit_requested {
		out.type = .Quit
		mac_quit_requested = false
		return true
	}
	distant_past := NS.Date_distantPast()
	for {
		e := AK.Application_nextEventMatchingMask(
			mac_app,
			AK.EventMaskAny,
			distant_past,
			NS.DefaultRunLoopMode,
			NS.YES,
		)
		if e == nil do return false
		etype := AK.Event_type(e)
		#partial switch etype {
		case .KeyDown:
			if AK.Event_isARepeat(e) == NS.YES do continue
			chars := AK.Event_characters(e)
			if chars != nil && NS.String_length(chars) > 0 {
				ch := NS.String_characterAtIndex(chars, 0)
				if ch < 128 {
					out.type = .KeyDown
					out.key = i32(ch)
					return true
				}
			}
			continue
		case .LeftMouseDown:
			if fill_mouse_in_view(e, out, true) do return true
			AK.Application_sendEvent(mac_app, e)
			continue
		case .LeftMouseUp:
			if fill_mouse_in_view(e, out, false) do return true
			AK.Application_sendEvent(mac_app, e)
			continue
		case .LeftMouseDragged:
			p := AK.Event_locationInWindow(e)
			if point_in_rect(p, view_frame()) {
				out.type = .MouseMotion
				out.xrel = i32(AK.Event_deltaX(e))
				out.yrel = i32(AK.Event_deltaY(e))
				return true
			}
			AK.Application_sendEvent(mac_app, e)
			continue
		case .ScrollWheel:
			out.type = .MouseWheel
			out.wheel_y = i32(AK.Event_scrollingDeltaY(e))
			if out.wheel_y != 0 do return true
			continue
		case:
			AK.Application_sendEvent(mac_app, e)
			continue
		}
	}
}

mono_ns :: proc() -> u64 {
	ts: posix.timespec
	if posix.clock_gettime(.MONOTONIC, &ts) != .OK do return 0
	return u64(ts.tv_sec) * 1_000_000_000 + u64(ts.tv_nsec)
}

mac_ticks_ms :: proc() -> u64 {
	return mono_ns() / 1_000_000
}

mac_perf_counter :: proc() -> u64 {
	return mono_ns()
}

mac_perf_frequency :: proc() -> u64 {
	return 1_000_000_000
}

mac_delay :: proc(ms: u32) {
	total_ns := u64(ms) * 1_000_000
	req := posix.timespec{
		tv_sec  = posix.time_t(total_ns / 1_000_000_000),
		tv_nsec = c.long(total_ns % 1_000_000_000),
	}
	_ = posix.nanosleep(&req, &req)
}

#+build linux
// platform_linux.odin — X11 native backend: a top-level window, a 32-bit
// ZPixmap XImage the renderer fills, and a per-frame XPutImage blit. Mirrors
// platform_windows.odin and src/cpp/platform_linux.cpp (vendor:x11/xlib).

package main

import "core:c"
import "core:c/libc"
import xlib "vendor:x11/xlib"

@(private = "file") g_dpy: ^xlib.Display
@(private = "file") g_win: xlib.Window
@(private = "file") g_gc: xlib.GC
@(private = "file") g_image: ^xlib.XImage // wraps g_fb.pixels; DestroyImage frees them
@(private = "file") g_wm_delete: xlib.Atom
@(private = "file") g_fb_format: Pixel_Format
@(private = "file") g_fb: Surface
@(private = "file") g_visible := true
@(private = "file") g_last_mx, g_last_my: i32
@(private = "file") g_have_last: bool

// Single-producer/consumer ring: events are translated inside the poll on the
// same thread that drains them, so no lock is needed.
@(private = "file") evq: [256]Event
@(private = "file") evq_head, evq_tail: int

@(private = "file")
push_event :: proc(e: Event) {
	next := (evq_tail + 1) % len(evq)
	if next == evq_head do return
	evq[evq_tail] = e
	evq_tail = next
}

// Bit index of a channel mask's lowest set bit.
@(private = "file")
mask_shift :: proc(mask: uint) -> u8 {
	m := mask
	s: u8
	for m != 0 && m & 1 == 0 {
		m >>= 1
		s += 1
	}
	return s
}

@(private = "file")
set_visible :: proc(vis: bool) {
	if vis == g_visible do return
	g_visible = vis
	push_event(Event{type = .VisibilityChanged, visible = vis})
}

@(private = "file")
handle :: proc(ev: ^xlib.XEvent) {
	#partial switch ev.type {
	case .KeyPress:
		// Translated character (shift applied), like WM_CHAR on Windows.
		buf: [8]u8
		ks: xlib.KeySym
		n := xlib.LookupString(&ev.xkey, &buf[0], len(buf), &ks, nil)
		if n == 1 && buf[0] < 128 do push_event(Event{type = .KeyDown, key = i32(buf[0])})
	case .ButtonPress:
		#partial switch ev.xbutton.button {
		case .Button1: push_event(Event{type = .MouseButton, button = 1, pressed = true})
		case .Button4: push_event(Event{type = .MouseWheel, wheel_y = 1})
		case .Button5: push_event(Event{type = .MouseWheel, wheel_y = -1})
		}
	case .ButtonRelease:
		if ev.xbutton.button == .Button1 do push_event(Event{type = .MouseButton, button = 1, pressed = false})
	case .MotionNotify:
		mx, my := ev.xmotion.x, ev.xmotion.y
		if g_have_last {
			dx, dy := mx - g_last_mx, my - g_last_my
			if dx != 0 || dy != 0 do push_event(Event{type = .MouseMotion, xrel = dx, yrel = dy})
		}
		g_last_mx, g_last_my, g_have_last = mx, my, true
	case .VisibilityNotify:
		set_visible(ev.xvisibility.state != .VisibilityFullyObscured)
	case .MapNotify:
		set_visible(true)
	case .UnmapNotify:
		set_visible(false)
	case .ClientMessage:
		if xlib.Atom(ev.xclient.data.l[0]) == g_wm_delete do push_event(Event{type = .Quit})
	}
}

linux_init :: proc(w, h: i32, title: cstring) -> bool {
	xlib.InitThreads()
	g_dpy = xlib.OpenDisplay(nil)
	if g_dpy == nil do return false
	screen := xlib.DefaultScreen(g_dpy)
	visual := xlib.DefaultVisual(g_dpy, screen)
	depth := xlib.DefaultDepth(g_dpy, screen)
	if depth != 24 && depth != 32 do return false // need a 32bpp TrueColor ZPixmap

	// The visual's channel masks define the packing: B,G,R,X memory order on
	// every X server seen (little-endian 0x00RRGGBB, the same as GDI/IOSurface).
	g_fb_format = {
		BytesPerPixel = 4,
		Rshift        = mask_shift(visual.red_mask),
		Gshift        = mask_shift(visual.green_mask),
		Bshift        = mask_shift(visual.blue_mask),
		Rmask         = u32(visual.red_mask),
		Gmask         = u32(visual.green_mask),
		Bmask         = u32(visual.blue_mask),
	}
	g_fb_format.Amask = ~(g_fb_format.Rmask | g_fb_format.Gmask | g_fb_format.Bmask)

	black := xlib.BlackPixel(g_dpy, screen)
	g_win = xlib.CreateSimpleWindow(g_dpy, xlib.RootWindow(g_dpy, screen), 0, 0, u32(w), u32(h), 0, black, black)
	if g_win == 0 do return false
	xlib.StoreName(g_dpy, g_win, title if title != nil else "swraster")
	xlib.SelectInput(g_dpy, g_win, {.KeyPress, .ButtonPress, .ButtonRelease, .PointerMotion, .StructureNotify, .VisibilityChange})
	g_wm_delete = xlib.InternAtom(g_dpy, "WM_DELETE_WINDOW", false)
	xlib.SetWMProtocols(g_dpy, g_win, &g_wm_delete, 1)

	pixels := libc.calloc(c.size_t(w) * c.size_t(h), 4)
	if pixels == nil do return false
	g_fb = Surface {
		w           = c.int(w),
		h           = c.int(h),
		pitch       = c.int(w * 4),
		format      = &g_fb_format,
		owns_pixels = false, // DestroyImage releases the buffer
		pixels      = pixels,
	}
	g_image = xlib.CreateImage(g_dpy, visual, u32(depth), .ZPixmap, 0, pixels, u32(w), u32(h), 32, w * 4)
	if g_image == nil do return false
	g_gc = xlib.DefaultGC(g_dpy, screen)

	xlib.MapWindow(g_dpy, g_win)
	xlib.Flush(g_dpy)
	return true
}

linux_shutdown :: proc() {
	if g_image != nil {
		xlib.DestroyImage(g_image)
		g_image = nil
	}
	g_fb = {}
	if g_dpy != nil {
		if g_win != 0 {
			xlib.DestroyWindow(g_dpy, g_win)
			g_win = 0
		}
		xlib.CloseDisplay(g_dpy)
		g_dpy = nil
	}
}

linux_get_framebuffer :: proc() -> ^Surface {
	return &g_fb
}

linux_present :: proc() {
	if g_dpy == nil || g_image == nil do return
	xlib.PutImage(g_dpy, xlib.Drawable(g_win), g_gc, g_image, 0, 0, 0, 0, u32(g_fb.w), u32(g_fb.h))
	xlib.Flush(g_dpy)
}

linux_is_renderable :: proc() -> bool {
	return g_dpy != nil && g_visible
}

linux_poll_event :: proc(out: ^Event) -> bool {
	// Drain the X queue (handle() enqueues translated events), then hand back one.
	if g_dpy != nil {
		ev: xlib.XEvent
		for xlib.Pending(g_dpy) != 0 {
			xlib.NextEvent(g_dpy, &ev)
			handle(&ev)
		}
	}
	if evq_head == evq_tail do return false
	out^ = evq[evq_head]
	evq_head = (evq_head + 1) % len(evq)
	return true
}

// X11 native backend: a window, a 32-bit ZPixmap XImage the renderer fills,
// and a per-frame XPutImage blit. Mirrors platform_win.zig; Xlib is declared
// directly (C ABI) and resolved at link time with -lX11.

const std = @import("std");
const platform = @import("platform.zig");
const sync = @import("sync.zig");
const PixelFormat = platform.PixelFormat;
const Surface = platform.Surface;
const Event = platform.Event;

// ---- minimal Xlib types (x86-64 layouts from Xlib.h) ----
const Display = opaque {};
const XImage = opaque {};
const Window = c_ulong;
const Atom = c_ulong;
const KeySym = c_ulong;
const GC = ?*anyopaque;
const Visual = extern struct {
    ext_data: ?*anyopaque,
    visualid: c_ulong,
    class: c_int,
    red_mask: c_ulong,
    green_mask: c_ulong,
    blue_mask: c_ulong,
    bits_per_rgb: c_int,
    map_entries: c_int,
};
const XKeyEvent = extern struct {
    type: c_int,
    serial: c_ulong,
    send_event: c_int,
    display: ?*Display,
    window: Window,
    root: Window,
    subwindow: Window,
    time: c_ulong,
    x: c_int,
    y: c_int,
    x_root: c_int,
    y_root: c_int,
    state: c_uint,
    keycode: c_uint,
    same_screen: c_int,
};
const XButtonEvent = extern struct {
    type: c_int,
    serial: c_ulong,
    send_event: c_int,
    display: ?*Display,
    window: Window,
    root: Window,
    subwindow: Window,
    time: c_ulong,
    x: c_int,
    y: c_int,
    x_root: c_int,
    y_root: c_int,
    state: c_uint,
    button: c_uint,
    same_screen: c_int,
};
const XMotionEvent = extern struct {
    type: c_int,
    serial: c_ulong,
    send_event: c_int,
    display: ?*Display,
    window: Window,
    root: Window,
    subwindow: Window,
    time: c_ulong,
    x: c_int,
    y: c_int,
    x_root: c_int,
    y_root: c_int,
    state: c_uint,
    is_hint: u8,
    same_screen: c_int,
};
const XVisibilityEvent = extern struct {
    type: c_int,
    serial: c_ulong,
    send_event: c_int,
    display: ?*Display,
    window: Window,
    state: c_int,
};
const XClientMessageEvent = extern struct {
    type: c_int,
    serial: c_ulong,
    send_event: c_int,
    display: ?*Display,
    window: Window,
    message_type: Atom,
    format: c_int,
    data: extern union { b: [20]u8, s: [10]c_short, l: [5]c_long },
};
const XEvent = extern union {
    type: c_int,
    xkey: XKeyEvent,
    xbutton: XButtonEvent,
    xmotion: XMotionEvent,
    xvisibility: XVisibilityEvent,
    xclient: XClientMessageEvent,
    pad: [24]c_long,
};

extern fn XInitThreads() c_int;
extern fn XOpenDisplay(?[*:0]const u8) ?*Display;
extern fn XCloseDisplay(*Display) c_int;
extern fn XDefaultScreen(*Display) c_int;
extern fn XRootWindow(*Display, c_int) Window;
extern fn XDefaultVisual(*Display, c_int) *Visual;
extern fn XDefaultDepth(*Display, c_int) c_int;
extern fn XDefaultGC(*Display, c_int) GC;
extern fn XBlackPixel(*Display, c_int) c_ulong;
extern fn XCreateSimpleWindow(*Display, Window, c_int, c_int, c_uint, c_uint, c_uint, c_ulong, c_ulong) Window;
extern fn XDestroyWindow(*Display, Window) c_int;
extern fn XStoreName(*Display, Window, [*:0]const u8) c_int;
extern fn XSelectInput(*Display, Window, c_long) c_int;
extern fn XInternAtom(*Display, [*:0]const u8, c_int) Atom;
extern fn XSetWMProtocols(*Display, Window, *Atom, c_int) c_int;
extern fn XMapWindow(*Display, Window) c_int;
extern fn XFlush(*Display) c_int;
extern fn XPending(*Display) c_int;
extern fn XNextEvent(*Display, *XEvent) c_int;
extern fn XLookupString(*XKeyEvent, [*]u8, c_int, *KeySym, ?*anyopaque) c_int;
extern fn XCreateImage(*Display, *Visual, c_uint, c_int, c_int, ?[*]u8, c_uint, c_uint, c_int, c_int) ?*XImage;
extern fn XDestroyImage(*XImage) c_int;
extern fn XPutImage(*Display, Window, GC, *XImage, c_int, c_int, c_int, c_int, c_uint, c_uint) c_int;
extern fn usleep(c_uint) c_int;

const KeyPress: c_int = 2;
const ButtonPress: c_int = 4;
const ButtonRelease: c_int = 5;
const MotionNotify: c_int = 6;
const VisibilityNotify: c_int = 15;
const UnmapNotify: c_int = 18;
const MapNotify: c_int = 19;
const ClientMessage: c_int = 33;
const KeyPressMask: c_long = 1 << 0;
const ButtonPressMask: c_long = 1 << 2;
const ButtonReleaseMask: c_long = 1 << 3;
const PointerMotionMask: c_long = 1 << 6;
const VisibilityChangeMask: c_long = 1 << 16;
const StructureNotifyMask: c_long = 1 << 17;
const Button1: c_uint = 1;
const Button4: c_uint = 4;
const Button5: c_uint = 5;
const ZPixmap: c_int = 2;
const VisibilityFullyObscured: c_int = 2;

var dpy: ?*Display = null;
var win: Window = 0;
var gc: GC = null;
var image: ?*XImage = null; // wraps fb_surface.pixels; XDestroyImage frees them
var wm_delete: Atom = 0;
var fb_format: PixelFormat = .{};
var fb_surface: Surface = .{};
var page_visible = true;
var last_mx: i32 = 0;
var last_my: i32 = 0;
var have_last = false;

const QueueLen = 256;
var event_mtx: sync.Mutex = .{};
var event_queue: [QueueLen]Event = undefined;
var q_head: usize = 0;
var q_tail: usize = 0;

fn pushEvent(ev: Event) void {
    event_mtx.lock();
    defer event_mtx.unlock();
    const next = (q_tail + 1) % QueueLen;
    if (next == q_head) return; // drop on overflow
    event_queue[q_tail] = ev;
    q_tail = next;
}

// Bit index of a channel mask's lowest set bit.
fn maskShift(mask: c_ulong) u8 {
    if (mask == 0) return 0;
    return @intCast(@ctz(mask));
}

fn setVisible(vis: bool) void {
    if (vis == page_visible) return;
    page_visible = vis;
    pushEvent(.{ .type = .VisibilityChanged, .visible = vis });
}

fn handle(ev: *XEvent) void {
    switch (ev.type) {
        KeyPress => {
            // Translated character (shift applied), like WM_CHAR on Windows.
            var buf: [8]u8 = undefined;
            var ks: KeySym = 0;
            const n = XLookupString(&ev.xkey, &buf, buf.len, &ks, null);
            if (n == 1 and buf[0] < 128) pushEvent(.{ .type = .KeyDown, .key = buf[0] });
        },
        ButtonPress => {
            if (ev.xbutton.button == Button1) {
                pushEvent(.{ .type = .MouseButton, .button = 1, .pressed = true });
            } else if (ev.xbutton.button == Button4 or ev.xbutton.button == Button5) {
                pushEvent(.{ .type = .MouseWheel, .wheel_y = if (ev.xbutton.button == Button4) 1 else -1 });
            }
        },
        ButtonRelease => {
            if (ev.xbutton.button == Button1) pushEvent(.{ .type = .MouseButton, .button = 1, .pressed = false });
        },
        MotionNotify => {
            const mx: i32 = ev.xmotion.x;
            const my: i32 = ev.xmotion.y;
            if (have_last) {
                const dx = mx - last_mx;
                const dy = my - last_my;
                if (dx != 0 or dy != 0) pushEvent(.{ .type = .MouseMotion, .xrel = dx, .yrel = dy });
            }
            last_mx = mx;
            last_my = my;
            have_last = true;
        },
        VisibilityNotify => setVisible(ev.xvisibility.state != VisibilityFullyObscured),
        MapNotify => setVisible(true),
        UnmapNotify => setVisible(false),
        ClientMessage => {
            if (@as(Atom, @bitCast(ev.xclient.data.l[0])) == wm_delete) pushEvent(.{ .type = .Quit });
        },
        else => {},
    }
}

pub fn init(w: i32, h: i32, title: [*:0]const u8) bool {
    _ = XInitThreads();
    const d = XOpenDisplay(null) orelse return false;
    dpy = d;
    const screen = XDefaultScreen(d);
    const visual = XDefaultVisual(d, screen);
    const depth = XDefaultDepth(d, screen);
    if (depth != 24 and depth != 32) return false; // need a 32bpp TrueColor ZPixmap

    // The visual's channel masks define the packing: B,G,R,X memory order on
    // every X server seen (little-endian 0x00RRGGBB, the same as GDI/IOSurface).
    fb_format = .{};
    fb_format.BytesPerPixel = 4;
    fb_format.Rmask = @truncate(visual.red_mask);
    fb_format.Gmask = @truncate(visual.green_mask);
    fb_format.Bmask = @truncate(visual.blue_mask);
    fb_format.Amask = ~(fb_format.Rmask | fb_format.Gmask | fb_format.Bmask);
    fb_format.Rshift = maskShift(visual.red_mask);
    fb_format.Gshift = maskShift(visual.green_mask);
    fb_format.Bshift = maskShift(visual.blue_mask);

    const black = XBlackPixel(d, screen);
    win = XCreateSimpleWindow(d, XRootWindow(d, screen), 0, 0, @intCast(w), @intCast(h), 0, black, black);
    if (win == 0) return false;
    _ = XStoreName(d, win, title);
    _ = XSelectInput(d, win, KeyPressMask | ButtonPressMask | ButtonReleaseMask | PointerMotionMask | StructureNotifyMask | VisibilityChangeMask);
    wm_delete = XInternAtom(d, "WM_DELETE_WINDOW", 0);
    _ = XSetWMProtocols(d, win, &wm_delete, 1);

    fb_surface = .{};
    fb_surface.w = w;
    fb_surface.h = h;
    fb_surface.pitch = w * 4;
    fb_surface.format = &fb_format;
    fb_surface.owns_pixels = false; // XDestroyImage releases the buffer
    const count: usize = @as(usize, @intCast(w)) * @as(usize, @intCast(h));
    const pixels = std.heap.c_allocator.alloc(u32, count) catch return false;
    @memset(pixels, 0);
    fb_surface.pixels = pixels.ptr;
    image = XCreateImage(d, visual, @intCast(depth), ZPixmap, 0, @ptrCast(pixels.ptr), @intCast(w), @intCast(h), 32, w * 4) orelse return false;
    gc = XDefaultGC(d, screen);

    _ = XMapWindow(d, win);
    _ = XFlush(d);
    return true;
}

pub fn shutdown() void {
    if (image) |img| {
        _ = XDestroyImage(img);
        image = null;
    }
    fb_surface = .{};
    if (dpy) |d| {
        if (win != 0) {
            _ = XDestroyWindow(d, win);
            win = 0;
        }
        _ = XCloseDisplay(d);
        dpy = null;
    }
}

pub fn getFramebuffer() ?*Surface {
    return &fb_surface;
}

pub fn present() void {
    const d = dpy orelse return;
    const img = image orelse return;
    _ = XPutImage(d, win, gc, img, 0, 0, 0, 0, @intCast(fb_surface.w), @intCast(fb_surface.h));
    _ = XFlush(d);
}

pub fn isRenderable() bool {
    return dpy != null and page_visible;
}

pub fn pollEvent(out: *Event) bool {
    // Drain the X queue (handle() enqueues translated events), then hand back one.
    if (dpy) |d| {
        var ev: XEvent = undefined;
        while (XPending(d) != 0) {
            _ = XNextEvent(d, &ev);
            handle(&ev);
        }
    }
    event_mtx.lock();
    defer event_mtx.unlock();
    if (q_head == q_tail) return false;
    out.* = event_queue[q_head];
    q_head = (q_head + 1) % QueueLen;
    return true;
}

pub fn perfFrequency() u64 {
    return 1_000_000_000;
}
pub fn perfCounter() u64 {
    var ts: std.c.timespec = undefined;
    if (std.c.clock_gettime(.MONOTONIC, &ts) != 0) return 0;
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}
pub fn ticksMs() u64 {
    return perfCounter() / 1_000_000;
}
pub fn delay(ms: u32) void {
    _ = usleep(ms * 1000);
}

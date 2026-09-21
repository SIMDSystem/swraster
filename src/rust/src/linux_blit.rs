//! X11 native backend: a top-level window, a 32-bit ZPixmap XImage the renderer
//! fills, and a per-frame XPutImage blit. Raw `extern "C"` Xlib bindings (no
//! winit/x11 crates) to mirror win_blit.rs and the C++/Zig/Odin backends.
#![allow(non_snake_case)]

use std::ffi::{c_char, c_int, c_long, c_short, c_uint, c_ulong, c_void};

type Display = c_void;
type XImage = c_void;
type XWindow = c_ulong;
type Atom = c_ulong;
type KeySym = c_ulong;
type Gc = *mut c_void;

#[repr(C)]
struct Visual {
    ext_data: *mut c_void,
    visualid: c_ulong,
    class: c_int,
    red_mask: c_ulong,
    green_mask: c_ulong,
    blue_mask: c_ulong,
    bits_per_rgb: c_int,
    map_entries: c_int,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct XKeyEvent {
    type_: c_int,
    serial: c_ulong,
    send_event: c_int,
    display: *mut Display,
    window: XWindow,
    root: XWindow,
    subwindow: XWindow,
    time: c_ulong,
    x: c_int,
    y: c_int,
    x_root: c_int,
    y_root: c_int,
    state: c_uint,
    keycode: c_uint,
    same_screen: c_int,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct XButtonEvent {
    type_: c_int,
    serial: c_ulong,
    send_event: c_int,
    display: *mut Display,
    window: XWindow,
    root: XWindow,
    subwindow: XWindow,
    time: c_ulong,
    x: c_int,
    y: c_int,
    x_root: c_int,
    y_root: c_int,
    state: c_uint,
    button: c_uint,
    same_screen: c_int,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct XMotionEvent {
    type_: c_int,
    serial: c_ulong,
    send_event: c_int,
    display: *mut Display,
    window: XWindow,
    root: XWindow,
    subwindow: XWindow,
    time: c_ulong,
    x: c_int,
    y: c_int,
    x_root: c_int,
    y_root: c_int,
    state: c_uint,
    is_hint: c_char,
    same_screen: c_int,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct XVisibilityEvent {
    type_: c_int,
    serial: c_ulong,
    send_event: c_int,
    display: *mut Display,
    window: XWindow,
    state: c_int,
}
#[repr(C)]
#[derive(Clone, Copy)]
union XClientData {
    b: [c_char; 20],
    s: [c_short; 10],
    l: [c_long; 5],
}
#[repr(C)]
#[derive(Clone, Copy)]
struct XClientMessageEvent {
    type_: c_int,
    serial: c_ulong,
    send_event: c_int,
    display: *mut Display,
    window: XWindow,
    message_type: Atom,
    format: c_int,
    data: XClientData,
}
#[repr(C)]
#[derive(Clone, Copy)]
union XEvent {
    type_: c_int,
    key: XKeyEvent,
    button: XButtonEvent,
    motion: XMotionEvent,
    visibility: XVisibilityEvent,
    client: XClientMessageEvent,
    pad: [c_long; 24],
}

#[link(name = "X11")]
extern "C" {
    fn XInitThreads() -> c_int;
    fn XOpenDisplay(name: *const c_char) -> *mut Display;
    fn XCloseDisplay(d: *mut Display) -> c_int;
    fn XDefaultScreen(d: *mut Display) -> c_int;
    fn XRootWindow(d: *mut Display, screen: c_int) -> XWindow;
    fn XDefaultVisual(d: *mut Display, screen: c_int) -> *mut Visual;
    fn XDefaultDepth(d: *mut Display, screen: c_int) -> c_int;
    fn XDefaultGC(d: *mut Display, screen: c_int) -> Gc;
    fn XBlackPixel(d: *mut Display, screen: c_int) -> c_ulong;
    fn XCreateSimpleWindow(d: *mut Display, parent: XWindow, x: c_int, y: c_int, w: c_uint, h: c_uint, border_w: c_uint, border: c_ulong, bg: c_ulong) -> XWindow;
    fn XDestroyWindow(d: *mut Display, w: XWindow) -> c_int;
    fn XStoreName(d: *mut Display, w: XWindow, name: *const c_char) -> c_int;
    fn XSelectInput(d: *mut Display, w: XWindow, mask: c_long) -> c_int;
    fn XInternAtom(d: *mut Display, name: *const c_char, only_if_exists: c_int) -> Atom;
    fn XSetWMProtocols(d: *mut Display, w: XWindow, protocols: *mut Atom, count: c_int) -> c_int;
    fn XMapWindow(d: *mut Display, w: XWindow) -> c_int;
    fn XFlush(d: *mut Display) -> c_int;
    fn XPending(d: *mut Display) -> c_int;
    fn XNextEvent(d: *mut Display, ev: *mut XEvent) -> c_int;
    fn XLookupString(ev: *mut XKeyEvent, buf: *mut c_char, len: c_int, keysym: *mut KeySym, status: *mut c_void) -> c_int;
    fn XCreateImage(d: *mut Display, visual: *mut Visual, depth: c_uint, format: c_int, offset: c_int, data: *mut c_char, w: c_uint, h: c_uint, pad: c_int, bytes_per_line: c_int) -> *mut XImage;
    fn XDestroyImage(img: *mut XImage) -> c_int;
    fn XPutImage(d: *mut Display, w: XWindow, gc: Gc, img: *mut XImage, sx: c_int, sy: c_int, dx: c_int, dy: c_int, w: c_uint, h: c_uint) -> c_int;
}
extern "C" {
    // XDestroyImage frees the pixel buffer with free(), so it is malloc-allocated.
    fn calloc(n: usize, size: usize) -> *mut c_void;
}

const KEY_PRESS: c_int = 2;
const BUTTON_PRESS: c_int = 4;
const BUTTON_RELEASE: c_int = 5;
const MOTION_NOTIFY: c_int = 6;
const VISIBILITY_NOTIFY: c_int = 15;
const UNMAP_NOTIFY: c_int = 18;
const MAP_NOTIFY: c_int = 19;
const CLIENT_MESSAGE: c_int = 33;
const KEY_PRESS_MASK: c_long = 1 << 0;
const BUTTON_PRESS_MASK: c_long = 1 << 2;
const BUTTON_RELEASE_MASK: c_long = 1 << 3;
const POINTER_MOTION_MASK: c_long = 1 << 6;
const VISIBILITY_CHANGE_MASK: c_long = 1 << 16;
const STRUCTURE_NOTIFY_MASK: c_long = 1 << 17;
const BUTTON1: c_uint = 1;
const BUTTON4: c_uint = 4;
const BUTTON5: c_uint = 5;
const Z_PIXMAP: c_int = 2;
const VISIBILITY_FULLY_OBSCURED: c_int = 2;

pub enum Event {
    Quit,
    Key(i32),
    MouseButton { pressed: bool },
    MouseMotion { dx: i32, dy: i32 },
    Wheel(i32),
}

pub struct Window {
    dpy: *mut Display,
    win: XWindow,
    gc: Gc,
    image: *mut XImage, // wraps `fb`; XDestroyImage frees the buffer
    wm_delete: Atom,
    fb: *mut u32,
    w: i32,
    h: i32,
    visible: bool,
    last_cursor: Option<(i32, i32)>,
}

impl Window {
    pub fn new(w: i32, h: i32, title: &str) -> Window {
        let title_c = std::ffi::CString::new(title).unwrap();
        unsafe {
            XInitThreads();
            let dpy = XOpenDisplay(std::ptr::null());
            assert!(!dpy.is_null(), "XOpenDisplay failed (no DISPLAY?)");
            let screen = XDefaultScreen(dpy);
            let visual = XDefaultVisual(dpy, screen);
            let depth = XDefaultDepth(dpy, screen);
            assert!(depth == 24 || depth == 32, "need a 32bpp TrueColor visual, got depth {depth}");
            // platform::FB_FORMAT is fixed at 0x00RRGGBB (as on macOS/Windows);
            // verify the visual packs the same way rather than swizzling.
            let v = &*visual;
            assert!(
                v.red_mask == 0x00ff_0000 && v.green_mask == 0x0000_ff00 && v.blue_mask == 0x0000_00ff,
                "unexpected visual masks {:x}/{:x}/{:x}", v.red_mask, v.green_mask, v.blue_mask
            );

            let black = XBlackPixel(dpy, screen);
            let win = XCreateSimpleWindow(dpy, XRootWindow(dpy, screen), 0, 0, w as c_uint, h as c_uint, 0, black, black);
            assert!(win != 0, "XCreateSimpleWindow failed");
            XStoreName(dpy, win, title_c.as_ptr());
            XSelectInput(dpy, win, KEY_PRESS_MASK | BUTTON_PRESS_MASK | BUTTON_RELEASE_MASK | POINTER_MOTION_MASK | STRUCTURE_NOTIFY_MASK | VISIBILITY_CHANGE_MASK);
            let mut wm_delete = XInternAtom(dpy, c"WM_DELETE_WINDOW".as_ptr(), 0);
            XSetWMProtocols(dpy, win, &mut wm_delete, 1);

            let fb = calloc((w * h) as usize, 4) as *mut u32;
            assert!(!fb.is_null(), "framebuffer allocation failed");
            let image = XCreateImage(dpy, visual, depth as c_uint, Z_PIXMAP, 0, fb as *mut c_char, w as c_uint, h as c_uint, 32, w * 4);
            assert!(!image.is_null(), "XCreateImage failed");
            let gc = XDefaultGC(dpy, screen);

            XMapWindow(dpy, win);
            XFlush(dpy);

            Window { dpy, win, gc, image, wm_delete, fb, w, h, visible: true, last_cursor: None }
        }
    }

    pub fn framebuffer_mut(&mut self) -> &mut [u32] {
        // SAFETY: `fb` is a live calloc'd w*h u32 buffer owned by the XImage.
        unsafe { std::slice::from_raw_parts_mut(self.fb, (self.w * self.h) as usize) }
    }

    pub fn present(&mut self) {
        unsafe {
            XPutImage(self.dpy, self.win, self.gc, self.image, 0, 0, 0, 0, self.w as c_uint, self.h as c_uint);
            XFlush(self.dpy);
        }
    }

    pub fn is_minimized(&self) -> bool {
        !self.visible
    }

    // Drain the X queue, translating into renderer events (XLookupString gives
    // the shifted ASCII character, like WM_CHAR).
    pub fn pump(&mut self) -> Vec<Event> {
        let mut out = Vec::new();
        unsafe {
            let mut ev = std::mem::zeroed::<XEvent>();
            while XPending(self.dpy) != 0 {
                XNextEvent(self.dpy, &mut ev);
                match ev.type_ {
                    KEY_PRESS => {
                        let mut buf = [0 as c_char; 8];
                        let mut ks: KeySym = 0;
                        let n = XLookupString(&mut ev.key, buf.as_mut_ptr(), buf.len() as c_int, &mut ks, std::ptr::null_mut());
                        if n == 1 && (buf[0] as u8) < 128 {
                            out.push(Event::Key(buf[0] as u8 as i32));
                        }
                    }
                    BUTTON_PRESS => match ev.button.button {
                        BUTTON1 => out.push(Event::MouseButton { pressed: true }),
                        BUTTON4 => out.push(Event::Wheel(1)),
                        BUTTON5 => out.push(Event::Wheel(-1)),
                        _ => {}
                    },
                    BUTTON_RELEASE => {
                        if ev.button.button == BUTTON1 {
                            out.push(Event::MouseButton { pressed: false });
                        }
                    }
                    MOTION_NOTIFY => {
                        let (mx, my) = (ev.motion.x, ev.motion.y);
                        if let Some((lx, ly)) = self.last_cursor {
                            let (dx, dy) = (mx - lx, my - ly);
                            if dx != 0 || dy != 0 {
                                out.push(Event::MouseMotion { dx, dy });
                            }
                        }
                        self.last_cursor = Some((mx, my));
                    }
                    VISIBILITY_NOTIFY => self.visible = ev.visibility.state != VISIBILITY_FULLY_OBSCURED,
                    MAP_NOTIFY => self.visible = true,
                    UNMAP_NOTIFY => self.visible = false,
                    CLIENT_MESSAGE => {
                        if ev.client.data.l[0] as Atom == self.wm_delete {
                            out.push(Event::Quit);
                        }
                    }
                    _ => {}
                }
            }
        }
        out
    }
}

impl Drop for Window {
    fn drop(&mut self) {
        unsafe {
            XDestroyImage(self.image); // frees `fb`
            XDestroyWindow(self.dpy, self.win);
            XCloseDisplay(self.dpy);
        }
    }
}

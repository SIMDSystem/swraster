// X11 native backend: a top-level window, a 32-bit ZPixmap XImage the renderer
// fills, and a per-frame XPutImage blit. Mirrors platform_win.cpp (XPutImage
// is the socket-copy counterpart of StretchDIBits; the renderer is CPU-bound,
// so the ~5 MB/frame copy is not the limiter).
#if defined(__linux__) && !defined(__EMSCRIPTEN__)

#include "platform.h"

#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <mutex>
#include <unistd.h>

namespace Platform {

namespace {

Display*    g_dpy        = nullptr;
Window      g_win        = 0;
GC          g_gc         = nullptr;
XImage*     g_image      = nullptr;   // wraps g_fb.pixels; XDestroyImage frees them
Atom        g_wm_delete  = 0;
PixelFormat g_fb_format{};
Surface     g_fb{};
bool        g_visible    = true;
bool        g_quit       = false;
int         g_last_mx    = 0;   // last cursor pos for relative motion
int         g_last_my    = 0;
bool        g_have_last  = false;

std::mutex        g_queue_mtx;
std::deque<Event> g_queue;

void push(const Event& e) {
    std::lock_guard<std::mutex> lk(g_queue_mtx);
    if (g_queue.size() < 256) g_queue.push_back(e);
}

// Bit index of a channel mask's lowest set bit.
uint8_t mask_shift(unsigned long m) {
    uint8_t s = 0;
    while (m && !(m & 1u)) { m >>= 1; ++s; }
    return s;
}

void set_visible(bool vis) {
    if (vis == g_visible) return;
    g_visible = vis;
    Event e; e.type = Event::VisibilityChanged; e.visible = vis; push(e);
}

void handle(XEvent& ev) {
    switch (ev.type) {
    case KeyPress: {
        // Translated character (shift applied), like WM_CHAR on Windows.
        char buf[8];
        KeySym ks;
        int n = XLookupString(&ev.xkey, buf, sizeof(buf), &ks, nullptr);
        if (n == 1 && (unsigned char)buf[0] < 128) {
            Event e; e.type = Event::KeyDown; e.key = (unsigned char)buf[0]; push(e);
        }
        break;
    }
    case ButtonPress: {
        Event e;
        if (ev.xbutton.button == Button1) {
            e.type = Event::MouseButton; e.button = 1; e.pressed = true; push(e);
        } else if (ev.xbutton.button == Button4 || ev.xbutton.button == Button5) {
            e.type = Event::MouseWheel; e.wheel_y = (ev.xbutton.button == Button4) ? 1 : -1; push(e);
        }
        break;
    }
    case ButtonRelease: {
        if (ev.xbutton.button == Button1) {
            Event e; e.type = Event::MouseButton; e.button = 1; e.pressed = false; push(e);
        }
        break;
    }
    case MotionNotify: {
        int mx = ev.xmotion.x, my = ev.xmotion.y;
        if (g_have_last) {
            Event e; e.type = Event::MouseMotion;
            e.xrel = mx - g_last_mx; e.yrel = my - g_last_my;
            if (e.xrel || e.yrel) push(e);
        }
        g_last_mx = mx; g_last_my = my; g_have_last = true;
        break;
    }
    case VisibilityNotify:
        set_visible(ev.xvisibility.state != VisibilityFullyObscured);
        break;
    case MapNotify:   set_visible(true);  break;
    case UnmapNotify: set_visible(false); break;
    case ClientMessage:
        if ((Atom)ev.xclient.data.l[0] == g_wm_delete) {
            Event e; e.type = Event::Quit; push(e);
        }
        break;
    }
}

} // anon

bool Init(int w, int h, const char* title) {
    XInitThreads();
    g_dpy = XOpenDisplay(nullptr);
    if (!g_dpy) return false;
    int     screen = XDefaultScreen(g_dpy);
    Visual* visual = XDefaultVisual(g_dpy, screen);
    int     depth  = XDefaultDepth(g_dpy, screen);
    if (depth != 24 && depth != 32) return false;   // need a 32bpp TrueColor ZPixmap

    // The visual's channel masks define the packing: B,G,R,X memory order on
    // every X server seen (little-endian 0x00RRGGBB, the same as GDI/IOSurface).
    g_fb_format = PixelFormat{};
    g_fb_format.BytesPerPixel = 4;
    g_fb_format.Rmask = (uint32_t)visual->red_mask;
    g_fb_format.Gmask = (uint32_t)visual->green_mask;
    g_fb_format.Bmask = (uint32_t)visual->blue_mask;
    g_fb_format.Amask = ~(g_fb_format.Rmask | g_fb_format.Gmask | g_fb_format.Bmask);
    g_fb_format.Rshift = mask_shift(visual->red_mask);
    g_fb_format.Gshift = mask_shift(visual->green_mask);
    g_fb_format.Bshift = mask_shift(visual->blue_mask);

    unsigned long black = XBlackPixel(g_dpy, screen);
    g_win = XCreateSimpleWindow(g_dpy, XRootWindow(g_dpy, screen), 0, 0,
                                (unsigned)w, (unsigned)h, 0, black, black);
    if (!g_win) return false;
    XStoreName(g_dpy, g_win, title ? title : "swraster");
    XSelectInput(g_dpy, g_win, KeyPressMask | ButtonPressMask | ButtonReleaseMask |
                               PointerMotionMask | StructureNotifyMask | VisibilityChangeMask);
    g_wm_delete = XInternAtom(g_dpy, "WM_DELETE_WINDOW", False);
    XSetWMProtocols(g_dpy, g_win, &g_wm_delete, 1);

    g_fb = Surface{};
    g_fb.w = w; g_fb.h = h; g_fb.pitch = w * 4;
    g_fb.format = &g_fb_format;
    g_fb.owns_pixels = false;               // XDestroyImage releases the buffer
    g_fb.pixels = calloc((size_t)w * (size_t)h, 4);
    if (!g_fb.pixels) return false;
    g_image = XCreateImage(g_dpy, visual, (unsigned)depth, ZPixmap, 0, (char*)g_fb.pixels,
                           (unsigned)w, (unsigned)h, 32, w * 4);
    if (!g_image) return false;
    g_gc = XDefaultGC(g_dpy, screen);

    XMapWindow(g_dpy, g_win);
    XFlush(g_dpy);
    return true;
}

void Shutdown() {
    if (g_image) { XDestroyImage(g_image); g_image = nullptr; }
    g_fb = Surface{};
    if (g_win) { XDestroyWindow(g_dpy, g_win); g_win = 0; }
    if (g_dpy) { XCloseDisplay(g_dpy); g_dpy = nullptr; }
}

Surface* GetFramebuffer() { return &g_fb; }

void Present() {
    if (!g_dpy || !g_image) return;
    XPutImage(g_dpy, g_win, g_gc, g_image, 0, 0, 0, 0, (unsigned)g_fb.w, (unsigned)g_fb.h);
    XFlush(g_dpy);
}

bool IsRenderable() {
    return g_dpy && g_visible;
}

bool PollEvent(Event& out) {
    // Drain the X queue (handle() enqueues translated events), then hand back one.
    XEvent ev;
    while (g_dpy && XPending(g_dpy)) {
        XNextEvent(g_dpy, &ev);
        handle(ev);
    }
    std::lock_guard<std::mutex> lk(g_queue_mtx);
    if (g_queue.empty()) return false;
    out = g_queue.front();
    g_queue.pop_front();
    return true;
}

Uint64 PerfFrequency() { return 1000000000ull; }
Uint64 PerfCounter() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (Uint64)ts.tv_sec * 1000000000ull + (Uint64)ts.tv_nsec;
}
Uint64 TicksMs() { return PerfCounter() / 1000000ull; }
void Delay(Uint32 ms) { usleep((useconds_t)ms * 1000u); }

} // namespace Platform

#endif // __linux__ && !__EMSCRIPTEN__

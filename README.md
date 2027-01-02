# swraster

A multithreaded SIMD **software renderer** in performant compiled languages, implemented **four times** (C++, Zig, Odin, Rust) preserving algorithmic equivalence, each ported to its language's native idiom. It runs the same scene (Jolt-physics-driven instances, a spotlight with shadows, SSAO, textured meshes) across **macOS, Windows and Linux (native) and the browser (WebAssembly)**.

The point of the project is an exploration of comparative language performance and implementation on an interesting problem. It bridges languages and platforms with some language specific optimizations without which performance parity would fall well short. I'm reluctant to call this a benchmark as apples to apples comparisons in the face of all the variances and required tuning is folly. It's a snapshot of code and compilers at a moment in time subject to compiler stack limitations in some cases.

<img width="1257" height="999" alt="Screenshot 2026-06-20 at 12 41 52 PM" src="https://github.com/user-attachments/assets/0736ced0-cf01-4732-8ff7-c8f3bdccbf4f" />

## Highlights

- **CPU-only renderer**: tiled rasterization, a unified multithreaded worker pool with live thread controls, frame-lagged pipelining, and an on-screen per-thread concurrency profiler.
- **SIMD throughout**: vertices and triangles are processed 8 at a time with AVX2 (4 with NEON / wasm) from a shared, indexed vertex pool, and int16 pixels 16 at a time (8 with NEON / wasm).
- **Two raster back ends**: int16 fixed point (the default) and float32, switchable live with the `I` key (see [Controls](#controls)). On AVX2, int16 is a bit over twice as fast, for a near-identical picture.
- **Effects**: hemisphere SSAO over G-buffers, 16-bit PCF spotlight shadows, a two-sided spotlight housing with a distance-scaled glare disk.
- **Physics**: Jolt Physics, called directly from C++ and through a small C ABI wrapper (`joltc`) from Zig, Odin and Rust.
- **Four ports at parity**: every optimization that lands in one port is mirrored in the others.

See [documentation.md](documentation.md) for the engineering notes (architecture, threading model, per-language nativization, build internals, measurements).

## Ports × platforms

| Port | macOS (native) | Web (WASM) | Windows (native) | Linux (native) |
|------|:---:|:---:|:---:|:---:|
| C++ | ✓ | ✓ | ✓ | ✓ |
| Zig | ✓ | ✓ | ✓ | ✓ |
| Odin | ✓ | ✓ | ✓ | ✓ |
| Rust | ✓ | ✓ | ✓ | ✓ |

- **macOS** backend: Cocoa + IOSurface. Output is a signed `Raster.app` bundle.
- **Web** backend: emscripten + `<canvas>`, pthreads (needs cross-origin isolation).
- **Windows** backend: Win32 + GDI (`StretchDIBits`), PE32+ GUI, `x86-64-v3` (AVX2 + FMA3). Built with Zig's LLVM-mingw toolchain, either natively on Windows or cross-compiled from macOS. All four ports run on real hardware (Ryzen 9 5950X, Windows 10).
- **Linux** backend: Xlib (`XPutImage`), ELF, `x86-64-v3`. Built with the same Zig toolchain on a Linux host; all four ports run under X11 (tested on Ubuntu 22.04 / WSLg).

## Controls

The same in every port and on every platform, except where noted.

| Input | Action |
|---|---|
| **`I`** | **switch the raster back end: int16 fixed point (the default) or float32** |
| `S` | show / hide the per-thread profiler overlay |
| `Space` | pause / resume physics |
| Left button + drag | orbit the camera around the scene |
| Scroll wheel | zoom in and out |
| `-` / `=` | fewer / more active worker threads |
| `[` / `]` | fewer / more workers that prefer T&L |
| `Q` | toggle the 4-wide quad pixel path (float32 back end only) |
| `B` | toggle the hard raster barrier, for strict per-pass profiling |
| `F` | keep recording profiler intervals while paused |
| `T` | watchdog: pause and freeze the profiler on a long frame (needs the overlay on; not in the Rust port) |
| `Esc` | quit (native Rust port only; close the window in the others) |

The label at the top left always shows the port, the active / T&L worker counts and the current back end (`i16` or `f32`), for example `CPP 16/16 i16`; the frame rate is at the top right.

## Repository layout

```
src/cpp  src/zig  src/odin  src/rust   the four ports
src/web                                shared web shell + JS glue
scripts                                setup-{windows,linux}.sh, serve_web.py,
                                       create_icon.{sh,py}, make_ico.py, ico_to_obj.py (icons),
                                       zig-cc-win.{sh,bat}, zig-cc-linux.sh (Rust linker shims)
assets                                 textures, icon.png, Info.plist, win_icon.rc
third_party/JoltPhysics  third_party/highway   submodules
tools/                                 toolchains (gitignored, so not in a clone): filled by
                                       scripts/setup-*.sh on Windows and Linux, Zig only on macOS
build/{apple,windows,linux,web}/<lang>/  build output (gitignored)
```

## Requirements

Build hosts are **macOS on Apple Silicon** (every lane), **Windows x64** (the Windows and web lanes; see [Windows (native host)](#windows-native-host)) and **Linux x86-64** (the Linux lanes; see [Linux](#linux)).

### Compiler versions

| Tool | Version | Notes |
|---|---|---|
| **Zig** | 0.18 nightly (`0.18.0-dev.2038+a539e62dd`) or 0.16.0 | The source builds with both. The nightly is preferred; the setup scripts fall back to 0.16.0 if it is no longer hosted. The Makefile uses whichever is under `tools/`, and `make ZIG=/path/to/zig` overrides it. |
| **Odin** | `dev-2026-12a` or newer | Older releases do not build. |
| **Emscripten SDK** | `7.0.5` | Also supplies the clang (24) that generates machine code for the Zig and Odin ports. An SDK with an older clang cannot read the IR from the Zig nightly. |
| **Rust** | stable; nightly for the web build | |

The Zig and Odin ports are compiled in two halves: their own compiler emits LLVM IR, and a newer clang turns that into machine code, which is faster than letting either finish the job itself. That clang comes from emsdk. The Windows and Linux builds fall back to the one bundled in Zig when there is no emsdk; the macOS builds need emsdk.

### Why every Windows and Linux lane uses Zig build tooling

This is purely a build expediency, not a design dependency: the other ports need *a* C/C++ compiler and linker for Windows and Linux, and the Zig download happens to be the most convenient one. Any equivalent toolchain (LLVM-mingw, MSVC, gcc/clang) could take its place with Makefile changes only; nothing in the C++, Odin or Rust source depends on Zig.

The Zig toolchain is therefore used in two unrelated roles, and only the first involves the Zig language:

1. **The Zig port** is written in Zig and compiled by it.
2. **The C/C++ toolchain for the Windows and Linux builds of every port.** The Zig download bundles clang/LLVM together with the Windows (mingw-w64) and Linux (glibc) C runtimes and libc++, so `zig cc` / `zig c++` is a complete C/C++ compiler and linker for those targets with nothing else to install: no Visual Studio, no gcc, and it cross-compiles Windows from macOS. The build uses it to compile Jolt Physics and the `joltc` wrapper once per platform (shared by all four ports), to compile the C++ port, and to link the Zig, Odin and Rust ports.

No Zig-language code ends up in the C++, Odin or Rust binaries: Rust and Odin code is compiled as described above, and Zig's part is to link it, so that all four ports share one C++ runtime and one build of the physics library. macOS-native and web builds of the other ports do not use Zig at all (Apple clang and Emscripten respectively).

## Setup

Clone with submodules, whatever the platform:

```sh
git clone --recurse-submodules https://github.com/SIMDSystem/swraster.git
cd swraster
#   already cloned without submodules?
git submodule update --init
```

Jolt Physics is **not** installed system-wide; the Makefile builds it from the submodule on first build.

On **Windows** and **Linux** a script fetches everything else: skip to [Windows (native host)](#windows-native-host) or [Linux](#linux).

### macOS

Paths assume Homebrew at `/opt/homebrew`.

| Dependency | Needed for | Install |
|---|---|---|
| Xcode Command Line Tools | every build | `xcode-select --install` |
| **CMake** | building Jolt Physics | `brew install cmake` |
| **Eigen** (headers) | C++ port | `brew install eigen` |
| **Zig** | Zig port; every Windows build | see below |
| **Odin** | Odin port | `brew install odin` |
| **Rust** (rustup/cargo) | Rust port | https://rustup.rs |
| **Emscripten SDK** | every web build, and the native C++, Zig and Odin apps\* | https://emscripten.org |
| **LLVM** (`llvm-windres`) | the icon in Windows builds | `brew install llvm` |

\* `make cpp-apple` and `make odin-bin` build without it, using Apple clang and Odin's own code generator.

```sh
xcode-select --install
brew install cmake eigen odin llvm        # odin/llvm only for the builds that need them

# Zig: unpack it where the Makefile looks
mkdir -p tools/zig-toolchain
curl -fL "https://ziglang.org/builds/zig-aarch64-macos-0.18.0-dev.2038+a539e62dd.tar.xz" | tar xJ -C tools/zig-toolchain
#   if that nightly is gone, use the release instead:
#   curl -fL https://ziglang.org/download/0.16.0/zig-aarch64-macos-0.16.0.tar.xz | tar xJ -C tools/zig-toolchain

# Rust (only for the Rust port)
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh

# Emscripten (clone https://github.com/emscripten-core/emsdk first)
/path/to/emsdk/emsdk install 7.0.5
/path/to/emsdk/emsdk activate 7.0.5
# then in each shell
source /path/to/emsdk/emsdk_env.sh
```

## Build

All output lands under `build/<platform>/<lang>/`. `build/` is gitignored.

### macOS (native)

```sh
make              # default: C++ app, built with emsdk's clang
make cpp-apple    # C++ app with stock Apple clang (no emsdk)
make zig          # Zig app  -> build/apple/zig/Raster.app   (needs emsdk)
make odin         # Odin app (needs emsdk)
make rust         # Rust app
make apps         # all four app bundles (for side-by-side comparison)

# raw binaries instead of .app bundles:
make zig-bin odin-bin rust-bin     # odin-bin uses Odin's own code generator, no emsdk
```

### Mac build targets: your Mac or any M series Mac

By default the build detects the Mac it runs on and compiles all four ports and Jolt for that CPU. This is the fastest option, and the right one if you run the app on the machine that built it.

**Do not ship that binary.** Newer M series chips have instructions the older ones lack, so an app built on an M4 may crash on an M1. To build one for other people, target the oldest chip:

```sh
make apps MAC_CPU=apple-m1    # runs on every M series Mac
```

It works with every macOS target (`make`, `make zig`, `make odin`, `make rust` and so on), and switching rebuilds what it needs to. Expect it to be about 3% slower. Intel Macs are not supported. Web builds are not affected.

### Web (WebAssembly)

Requires an active emsdk. The Rust web build also needs nightly Rust (`rustup toolchain install nightly`); the Makefile then adds `rust-src` and the `wasm32-unknown-emscripten` target itself.

```sh
make web-cpp
make web-zig
make web-odin
make web-rust
make web-all      # all four

# serve with the COOP/COEP headers SharedArrayBuffer/pthreads need:
python3 scripts/serve_web.py            # http://127.0.0.1:8000  (python on Windows)
```

Then open `http://127.0.0.1:8000` and pick a port.

### Windows (cross-compiled from macOS)

Produces `build/windows/<lang>/bin/raster.exe` (PE32+ GUI, `x86-64-v3`/FMA3) using Zig as the C/C++ toolchain, so no Windows machine is required to build. The icon step uses `llvm-windres` (`brew install llvm`). The Rust lane needs the `x86_64-pc-windows-gnullvm` target (`rustup target add x86_64-pc-windows-gnullvm`).

```sh
make windows-cpp
make windows-zig
make windows-odin
make windows-rust
make windows-all  # all four
```

### Windows (native host)

The same `windows-*` and `web-*` lanes build on a Windows machine through the same toolchain: Zig's LLVM-mingw for the exes, and emsdk for wasm and for the Zig and Odin ports' machine code. Prerequisites on the host are only **Git for Windows** (its `sh` runs the make recipes) and **Python 3**; `scripts/setup-windows.sh` vendors everything else into `tools/` (Zig, Odin, emsdk, Eigen, GNU make, CMake, Ninja) and installs Rust per-user via rustup with the `x86_64-pc-windows-gnu` host, so no admin rights and no Visual Studio are needed. From Git Bash at the repo root:

```sh
sh scripts/setup-windows.sh                # once (idempotent); 3-4 GB under tools/
export PATH="$PWD/tools/make/bin:$PATH"    # per shell
make                                       # = make windows-all -> build/windows/<lang>/bin/raster.exe
make web-all                               # the four WASM lanes -> build/web/<lang>/
python scripts/serve_web.py
```

The exes locate `assets/` relative to their own path, so they run from Explorer as well as from a shell.

### Linux

Native X11 builds of all four ports, produced on a Linux host by the same Zig toolchain (`zig c++` for Jolt, joltc and the C++ port, for the Zig and Odin machine code when there is no emsdk, and to link every port). The only system dependencies are the X11 development package (`libx11-dev` on Debian/Ubuntu) and Python 3; `scripts/setup-linux.sh` vendors Zig, Odin and Eigen into `tools/` and installs Rust via rustup. Tested on Ubuntu 22.04 under WSL2/WSLg.

```sh
sh scripts/setup-linux.sh                  # once (idempotent)
make                                       # = make linux-all -> build/linux/<lang>/bin/raster
make linux-cpp | linux-zig | linux-odin | linux-rust
```

### Clean

```sh
make clean        # remove build/
make clean-deps   # remove built dependencies (Jolt/joltc)
make clean-cpp | clean-zig | clean-odin | clean-rust | clean-web | clean-linux
```

## Running

Launch a `Raster.app` (or a raw `build/apple/<lang>/bin/raster`), a `build/windows/<lang>/bin/raster.exe`, a `build/linux/<lang>/bin/raster`, or open the web build in a browser. The keys and mouse are under [Controls](#controls).

| Option (native builds) | Effect |
|---|---|
| `--float32` | start in the float32 back end instead of int16 |
| `--threadperf` | benchmark, then exit: runs every combination of T&L and raster worker counts and writes `threaadperf.log` in the current directory |
| `--threadperf-frames N` | frames per combination (default 1000) |
| `--threadperf-tl-min N`, `--threadperf-tl-max N` | range of T&L worker counts (default 4 to 20) |
| `--threadperf-raster-min N`, `--threadperf-raster-max N` | range of raster worker counts (default 4 to 20) |

A full sweep is 289 combinations, so for one quick figure fix both counts, for example 16 on a 16-core machine:

```sh
raster --threadperf --threadperf-frames 300 --threadperf-tl-min 16 --threadperf-tl-max 16 --threadperf-raster-min 16 --threadperf-raster-max 16
```

## License

Released under the [MIT License](LICENSE).

# swraster

A multithreaded SIMD **software renderer** in performant compiled languages, implemented **four times** (C++, Zig, Odin, Rust) preserving algorithmic equivalence, each ported to its language's native idiom. It runs the same scene (Jolt-physics-driven instances, a spotlight with shadows, SSAO, textured meshes) across **macOS (native), the browser (WebAssembly), and Windows (native)**.

The point of the project is an exploration of comparative language performance and implementation on an interesting problem. It bridges languages and platforms with some language specific optimizations without which performance parity would fall well short. I'm reluctant to call this a benchmark as apples to apples comparisons in the face of all the variances and required tuning is folly. It's a snapshot of code and compilers at a moment in time subject to compiler stack limitations in some cases.

<img width="1257" height="999" alt="Screenshot 2026-06-20 at 12 41 52 PM" src="https://github.com/user-attachments/assets/0736ced0-cf01-4732-8ff7-c8f3bdccbf4f" />

## Highlights

- **CPU-only renderer**: tiled rasterization, a unified multithreaded worker pool with live thread controls, frame-lagged pipelining, and an on-screen per-thread concurrency profiler.
- **SIMD throughout**: vertices and triangles are processed 8 at a time with AVX2 (4 with NEON / wasm) from a shared, indexed vertex pool, and int16 pixels 16 at a time (8 with NEON / wasm).
- **Two raster back ends**: int16 fixed point (the default) and float32, switchable live with `I`. On AVX2, int16 is a bit over twice as fast, for a near-identical picture.
- **Effects**: hemisphere SSAO over G-buffers, 16-bit PCF spotlight shadows, a two-sided spotlight housing with a distance-scaled glare disk.
- **Physics**: Jolt Physics, driven from all four ports via a small C ABI wrapper (`joltc`).
- **Four ports at parity**: every optimization that lands in one port is mirrored in the others.

See [documentation.md](documentation.md) for the engineering notes (architecture, threading model, per-language nativization, build internals).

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

## Repository layout

```
src/cpp  src/zig  src/odin  src/rust   the four ports
src/web                                shared web shell + JS glue
scripts                                serve_web.py, make_ico.py, setup-{windows,linux}.sh,
                                       zig-cc-win.{sh,bat}, zig-cc-linux.sh (Rust linker shims)
assets                                 meshes/textures, icon.png, Info.plist
third_party/JoltPhysics  third_party/highway   submodules
tools/                                 vendored toolchains (gitignored): Zig on macOS;
                                       everything on a Windows or Linux host (scripts/setup-*.sh)
build/{apple,windows,linux,web}/<lang>/  build output (gitignored)
```

## Requirements

Build hosts are **macOS on Apple Silicon** (every lane), **Windows x64** (the Windows and web lanes; see [Windows (native host)](#windows-native-host)) and **Linux x86-64** (the Linux lanes; see [Linux](#linux)).

### Why every Windows and Linux lane uses Zig build tooling

This is purely a build expediency, not a design dependency: the other ports need *a* C/C++ compiler and linker for Windows and Linux, and the Zig download happens to be the most convenient one. Any equivalent toolchain (LLVM-mingw, MSVC, gcc/clang) could take its place with Makefile changes only; nothing in the C++, Odin or Rust source depends on Zig.

The Zig toolchain is therefore used in two unrelated roles, and only the first involves the Zig language:

1. **The Zig port** is written in Zig and compiled by it.
2. **The C/C++ toolchain for the Windows and Linux builds of every port.** The Zig download bundles clang/LLVM together with the Windows (mingw-w64) and Linux (glibc) C runtimes and libc++, so `zig cc` / `zig c++` is a complete C/C++ compiler and linker for those targets with nothing else to install: no Visual Studio, no gcc, and it cross-compiles Windows from macOS. The build uses it to compile Jolt Physics and the `joltc` wrapper once per platform (shared by all four ports), to compile the C++ port, and to link the Odin and Rust ports.

The Zig source builds with both the 0.16.0 release and the 0.18 nightly. The setup scripts vendor the nightly pinned in the Makefile (`ZIG_VERSIONS`) and fall back to 0.16.0 if it is no longer hosted; the Makefile uses whichever is in `tools/`, and `make ZIG=/path/to/zig` overrides it.

No Zig-language code ends up in the C++, Odin or Rust binaries: Rust compiles its own code and Odin emits LLVM IR for clang to compile (emsdk's, or the one bundled in Zig), and `zig cc` only links the results, so that all four ports share one C++ runtime and one build of the physics library. macOS-native and web builds of the other ports do not use Zig at all (Apple clang and Emscripten respectively).

On macOS, paths assume Homebrew at `/opt/homebrew`. Zig is vendored in `tools/`, so it does not need installing. Everything else is per-target:

| Dependency | Needed for | Install |
|---|---|---|
| Xcode Command Line Tools | clang++, `codesign`, `sips`, `iconutil` | `xcode-select --install` |
| **Eigen** (headers) | C++ port | `brew install eigen` |
| **CMake** | building Jolt Physics | `brew install cmake` |
| Submodules: JoltPhysics, highway | all ports | `git submodule update --init` (see below) |
| **Odin** (`dev-2026-12a` or newer) | Odin port | `brew install odin` |
| **Rust** (rustup/cargo) | Rust port | https://rustup.rs |
| **Emscripten SDK** | *all* web builds **and** the default native build* | https://emscripten.org (`emsdk install latest && emsdk activate latest`, then `source emsdk_env.sh`) |
| **LLVM** (`llvm-windres`) | embedding the icon in Windows builds | `brew install llvm` |

\* The default `make` bundles a **clang-23** build for cross-language codegen parity, and emsdk is where clang-23 comes from. If you don't have emsdk, use `make cpp-apple` to build the C++ port with stock Apple clang instead (no emsdk required).

## Setup

```sh
# 1. Clone with submodules (or init them after the fact)
git clone --recurse-submodules <repo-url> swraster
cd swraster
#   already cloned without submodules?
git submodule update --init

# 2. Host toolchain
xcode-select --install
brew install eigen cmake odin llvm        # llvm/odin only if you build those lanes

# 3. Rust (only for the Rust port)
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh

# 4. Emscripten (web builds + the default clang-23 native lane)
#    install per emscripten.org, then in each shell:
source /path/to/emsdk/emsdk_env.sh
```

Jolt Physics is **not** installed system-wide; it's built out-of-tree from the submodule by the Makefile on first build.

## Build

All output lands under `build/<platform>/<lang>/`. `build/` is gitignored.

### macOS (native)

```sh
make              # default: C++ app (clang-23 lane; needs emsdk)
make cpp-apple    # C++ app with stock Apple clang (no emsdk)
make zig          # Zig app  -> build/apple/zig/Raster.app
make odin         # Odin app
make rust         # Rust app
make apps         # all four app bundles (for side-by-side comparison)

# raw binaries instead of .app bundles:
make zig-bin  odin-bin  rust-bin
```

### Web (WebAssembly)

Requires an active emsdk. The Rust web lane additionally needs nightly Rust with `rust-src` and the `wasm32-unknown-emscripten` target; the Makefile adds these automatically.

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

Produces `build/windows/<lang>/bin/raster.exe` (PE32+ GUI, `x86-64-v3`/FMA3) using the vendored Zig as the toolchain, so no Windows machine is required to build. The icon step uses `llvm-windres` (`brew install llvm`). The Rust lane needs the `x86_64-pc-windows-gnullvm` target (`rustup target add x86_64-pc-windows-gnullvm`).

```sh
make windows-cpp
make windows-zig
make windows-odin
make windows-rust
make windows-all  # all four
```

### Windows (native host)

The same `windows-*` and `web-*` lanes build on a Windows machine through the same toolchain (Zig's LLVM-mingw for the exes, emsdk for wasm). Prerequisites on the host are only **Git for Windows** (its `sh` runs the make recipes) and **Python 3**; `scripts/setup-windows.sh` vendors everything else into `tools/` (Zig, Odin, emsdk, Eigen, GNU make, CMake, Ninja) and installs Rust per-user via rustup with the `x86_64-pc-windows-gnu` host, so no admin rights and no Visual Studio are needed. From Git Bash at the repo root:

```sh
sh scripts/setup-windows.sh                # once (idempotent); ~2 GB under tools/
export PATH="$PWD/tools/make/bin:$PATH"    # per shell
make                                       # = make windows-all -> build/windows/<lang>/bin/raster.exe
make web-all                               # the four WASM lanes -> build/web/<lang>/
python scripts/serve_web.py
```

The exes locate `assets/` relative to their own path, so they run from Explorer as well as from a shell.

### Linux

Native X11 builds of all four ports, produced on a Linux host by the same Zig toolchain (`zig c++` for Jolt, joltc and the C++ port; `zig cc` as the link driver for the Zig, Odin and Rust lanes). The only system dependency is the X11 development package (`libx11-dev` on Debian/Ubuntu); `scripts/setup-linux.sh` vendors Zig, Odin and Eigen into `tools/` and installs Rust via rustup. Tested on Ubuntu 22.04 under WSL2/WSLg.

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

Launch a `Raster.app` (or a raw `build/apple/<lang>/bin/raster`), a `build/windows/<lang>/bin/raster.exe`, a `build/linux/<lang>/bin/raster`, or open the web build in a browser.

**Mouse**

| Input | Action |
|---|---|
| Left button + drag | Orbit the camera around the scene (yaw / pitch) |
| Scroll wheel | Zoom: dolly the camera in and out |

**Keyboard**

| Key | Action |
|---|---|
| `Space` | pause / resume physics |
| `S` | toggle the stats / thread-profiler overlay |
| `F` | keep recording profiler intervals while paused |
| `T` | watchdog: auto-pause + freeze on a long frame (overlay on) |
| `I` | switch the raster back end between int16 fixed point and float32 (`--float32` starts in float) |
| `Q` | toggle the 4-wide quad pixel path (float32 back end) |
| `B` | toggle the hard raster barrier (strict per-pass profiling) |
| `-` / `=` | decrease / increase active worker count |
| `[` / `]` | decrease / increase the T&L-preferred worker subset |

## License

Released under the [MIT License](LICENSE).

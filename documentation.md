# swraster: Engineering Notes

A multithreaded SIMD software renderer in performant compiled languages, implemented four times (C++, Zig, Odin, Rust) preserving algorithmic equivalence, each ported to its language's native idiom. Targets: macOS-native (Cocoa/IOSurface), Windows-native (Win32/GDI), and WebAssembly (emscripten/canvas).

This is an exploration of comparative language performance on one non-trivial problem, not a benchmark: with the per-language tuning each build needs to reach parity, strict apples-to-apples comparison is not meaningful. Treat the numbers as a snapshot of these languages and compiler stacks at one moment in time.

These notes describe the state of the code by subsystem and record the engineering lessons that shaped it. Every optimization that lands in one port is mirrored in the others, so the per-language sections describe how the same idea is expressed in each language rather than four different designs.

---

## Architecture

- **Single render path, thin platform backends.** A `Platform` abstraction exposes window/input/blit/timing; the renderer is backend-agnostic. Backends are macOS Cocoa (`platform_mac.mm`), Windows Win32 (`platform_win.cpp` plus per-language equivalents), and web (direct `<canvas>` with JS-driven input). The platform layer owns its own `PixelFormat`/`Surface` types.
- **`main` does only setup, spawn, run, and shutdown.** Functionality lives in functionally-grouped modules: `render_loop` (per-frame loop, animation reset, T&L merge, threadperf accounting), `tl_worker`, `raster_worker`, `physics_pipeline` (async physics producer plus pose snapshot), `renderer_context.h` (a flat struct of pointers shared with workers), `threading` (pool sync and perf), `render_buffers.h` (plain IPC types), `scene`, `physics_setup` (Jolt callbacks/layers/Factory RAII), plus the pure render-math modules (`clip`, `cull`, `draw`, `shadow`, `pixel`, `texture`, `geometry`).
- **Four ports, file-for-file.** Zig, Odin, and Rust mirror the C++ module layout and algorithms exactly; only idiom differs. A `joltc` C ABI wrapper (`src/cpp/joltc.*`) lets the non-C++ ports drive Jolt Physics.

## Threading & worker pool

- **Unified homogeneous pool** sized to hardware concurrency. T&L-preferred workers run a frame's T&L first, then every active worker drains the previous frame's raster passes through a shared pass state machine. A single homogeneous pool avoids the oversubscription and idle barrier spins that separate T&L and raster pools produce.
- **Frame-lagged pipelining.** A frame's transform-and-lighting runs concurrently with rasterization of the previous frame and with physics for the current frame. The split raster/pool wait lets the T&L bin-merge tail overlap overlays and present.
- **Scatter-merge T&L (no phase-1 barrier).** Each worker merges its sorted local bins straight into the published slot under per-tile locks the moment it finishes its own per-instance sweep, so a fast worker's merge overlaps a slower worker's transform. `main` clears the target slot once before the kick.
- **The barrier is a blocking condvar, not a spin.** Lesson: under intentional oversubscription, a worker that spins on a pause/yield loop after finishing early steals a core from the straggler holding the barrier. Early arrivals block on a dedicated condvar so the OS reclaims the core; the last arrival notifies. A lost-wakeup guard keeps this correct: the counter increment happens under the barrier mutex, and workers take `mtx_main` before notifying `cv_main`. No architecture-specific `pause` intrinsic is used, so the barrier is portable.
- **Row-sticky raster workers.** Per-row `raster_row_next_col[]` atomic claim counters replace a single global ticket. Each worker starts on row `(thread_id % NUM_STRIPS)` and drains it left-to-right before advancing, keeping the same framebuffer/depth/shadow scanlines hot across all four raster passes. Workers that drain their own row scavenge columns from other rows so none sit idle.
- **Shadow-depth pre-pass first.** A non-blocking `shadow_only` pass runs ahead of T&L in `pool_worker`. The Color pass hard-depends on the finished shadow map, so draining shadow first lets Color start the moment T&L frees a worker.
- **Live controls:** `-`/`=` adjust active worker count, `[`/`]` adjust the T&L-preferred subset, capped at a launched capacity of 20 (all threads captured in the profiler).
- **Jolt pool capped; physics async** via a 2-slot ping-pong pose snapshot the workers read directly.

## Rasterization pipeline

- **Tiled traversal** through one canonical `tile_span()` splitter so tile boundaries never drift across modes; the fine `2*NUM_STRIPS` luminaire grid nests exactly inside the coarse Color/SSAO grid that gates it.
- **Pull-model overlap.** A completed Color tile only attempts its own SSAO (gated on its 8 neighbors); a completed SSAO tile only runs its own cone tiles. No tile triggers its neighbors. The `b` key toggles a hard raster barrier: when on, each effect runs only in its own pass for clean strictly-ordered profiling; when off (default), per-tile overlap is active.
- **Per-tile barycentric seeding.** Lesson: folding the vertex coordinate into a per-tile subtraction rounds differently per tile, shifting shared edges and cracking the ground quad near the near plane. Each tile's edge-function row accumulators are seeded from shared per-triangle constants (edge value at a single origin) plus the integer tile origin instead. The tiled shadow rasterizer uses the same seeding.
- **Near plane at 1.0.** Lesson: a near plane of 0.1 leaves `1/w` large on near-clipped vertices and amplifies edge-function precision error. A near plane of 1.0 caps `1/w` (roughly 10x smaller worst-case screen coords) and shrinks residual error.
- **4-wide quad path.** A maskless 4-wide pixel quad path for the Lit shader (full coverage plus depth gate, scalar fallback otherwise), toggled at runtime with `Q`.
- **Triangles are written once and binned by reference.** Each T&L worker appends finished triangles to its own `TrianglePool`; the tile bins, sorts, merges and raster loops handle only an 8-byte `TriRef` (sort key plus worker and index), and raster reads the triangle in place. Pools are double-buffered with the bins. Shadow-map triangles have their own small record, already divided through to map pixels, instead of a mostly empty full triangle.
- **Vertices are shared and processed a vector at a time.** Meshes are stored as one float stream per attribute (`Mesh`), and `tl_simd` (same name in all four languages) transforms, projects and shadow-projects each vertex once into the worker's pool, 8 at a time with AVX2 and 4 with NEON / wasm. Triangles hold three indices. Backface, shadow-caster and spotlight-cone culling, raster setup, tile ranges and sphere occlusion run at the same width. Only triangles that straddle a near plane go through the scalar clipper. In C++ an RGB triangle is 88 bytes and a shadow triangle 16. Triangles that contain no pixel centre are dropped at setup.
- **What that bought (Ryzen 9 5950X):** in C++, per-instance T&L fell from 12.5 to 4.7 thread-ms per frame; the frame rate went from about 166 to 205 fps with the int16 back end and from 87 to 95 with float32; peak memory from 214 to 180 MB. Sorting and merging the bins stay scalar: together they are about 0.12 ms of a 4.9 ms frame. With int16 and float32 respectively, Zig went from 165 to 209 and 93 to 102 fps, and Odin from 153 to 198 and 82 to 87. The C++ web build, 4 lanes wide, gained almost nothing (about 101 and 60 fps).
- **Lesson: copying triangles was the frame's bottleneck.** Bins used to hold the ~470-byte triangles themselves, copied into up to 4 tiles, twice more by the sort, and again by the merge under a lock, with 16 threads competing for memory bandwidth. With the float32 back end, moving to references took C++ from 50 to 87 fps, Zig from 52 to 91, Odin from 50 to 80 and Rust from 53 to 80 (Ryzen 9 5950X); C++ with the int16 back end went from 61 to about 170. Peak memory fell from 1.1-1.7 GB to about 0.2 GB. The picture is unchanged.

## Fixed-point raster back end

T&L is float32. From rasterization on there are two complete back ends, float32 (`draw`, `shadow`) and int16 (`raster_fixed`, `ssao_fixed`), switched live with `I`. The choice is latched per frame because each path owns its depth and normal buffers. All four languages have both, with the same file names; `fixed_simd` in each is the short list of int16 operations the rest is built on.

- **Where float becomes int16.** Not at the vertices (1/w has too much range for 16 bits) and not per pixel (about 18 conversions each), but at *handoff points*. Large triangles hand off at the corners of 8x8 blocks: float evaluates the perspective divide and the normalized light and half vectors there, each value is converted once, and int16 interpolates bilinearly inside. Blocks split to 4x8, 8x4 or 8x2 where 1/w changes by more than 10%. Triangles under 250 px^2 with little perspective hand off at their own three vertices and blend with int16 barycentrics.
- **Lesson: small triangles need the vertex handoff.** With block corners alone, corners land far outside a small triangle, extrapolate and saturate, which speckled silhouettes and tile edges. The vertex handoff raised the match with float from 43.6 to 53.2 dB.
- **Coverage is exact.** Vertices snap to 1/64 px and edge functions are integers with a top-left rule, so shared edges neither crack nor double-hit. Whole-pixel steps never touch the low 6 bits, so those drop out without error, and edges a block lies wholly inside become zero, which leaves int16 enough range for edges up to about 70 px. Longer edges fall back to 64-bit coverage in the blocks they cross.
- **Formats.** Depth is u16 linear eye depth, 320 steps per unit, shared by the depth test and SSAO. Normals are Q15, light and half vectors Q14, texels Q8.7, light scale and diffuse Q13, shaded colour Q10.5, texture and shadow coordinates 8.8 relative to a per-block base texel. The G-buffer is 8 bytes per pixel against 20.
- **Specular.** `x^48` by squaring survives Q15, but it magnifies any shortfall in normal length, so interpolated normals are renormalized with a cubic for `1/sqrt`.
- **SSAO runs one tap across a vector of pixels** instead of four taps of one pixel, with a branch-free tangent frame and a piecewise-linear falloff in place of the per-tap divide.
- **Cost, one captured frame on one thread (Ryzen 9 5950X, AVX2):** colour 57 to 17 ms, SSAO 35 to 8, shadow map 10 to 5, cone 2 to 0.8. Using only 8 lanes gives most of that (colour 19 ms, SSAO 11), so the layout matters more than the vector width. On its own this took the whole frame only from 50 to 61 fps, because triangle copying dominated; with triangles binned by reference it is worth 87 to about 170 fps.
- **Whole frame, float32 to int16, 300 frames (Ryzen 9 5950X, AVX2):** C++ 88 to 170 fps, Zig 96 to 173, Odin 84 to 162. Rust had no benchmark mode at the time; its on-screen counter read 81 and 174.
- **Whole frame, float32 to int16, 500 frames, 16/16 threads, median of 3 (Apple M4 Max, NEON):** C++ 183 to 385 fps, Zig 192 to 390, Odin 186 to 363, Rust 160 to 341.
- **Vector width.** AVX2 builds use 16 int16 lanes (two rows of 8 pixels), NEON and wasm 8 lanes (one row). The float32 back end stays explicitly 4-wide in the Zig, Odin and Rust ports.
- **The rounding Q15 multiply needs an intrinsic.** LLVM does not recognize the widening-multiply pattern, so each port names the instruction: `vpmulhrsw`, `sqrdmulh` or `i16x8.q15mulr_sat_s`, through Highway in C++, `core::arch` in Rust and `llvm.*` declarations in Zig and Odin. Everything else is ordinary vector code.
- **Lesson: Highway was building for SSSE3.** `x86-64-v3` does not include AES, and Highway will not pick its AVX2 target without it unless `HWY_DISABLE_PCLMUL_AES` is defined.
- **Lesson: `lrintf` is a library call on Windows** that saves the floating-point environment; two per triangle cost a third of the colour pass.

## Shading: SSAO, shadows, spotlight

- **Hemisphere SSAO over G-buffers.** Lesson: a screen-space-radius / depth-derivative SSAO polygonizes and vanishes up close. The pipeline uses canonical hemisphere SSAO (LearnOpenGL/Crytek lineage). The Color pass writes two G-buffers: smooth eye-space shading normals (hemisphere oriented off the interpolated vertex normal, not a depth derivative) and final linear eye-space Z (`= 1/inv_w`), so SSAO reads eye depth directly with no NDC-to-eye linearization. Samples are placed in eye space and projected back to screen for a world-constant footprint, capped at 16px so an SSAO tile's reads stay inside its 3x3 neighbourhood (preserving Color/SSAO overlap), with 8 IGN-dithered clustered samples and a smoothstep range check. `LINEAR_Z_SKY` is the background sentinel.
- **Shadows.** Shadow maps are stored as quantized 16-bit depth with NEON compare paths. Lookups are compare-filtered (PCF); because lit pixels are guaranteed inside the cone's shadow frustum, the PCF is a single branchless clamped pass with no image-edge handling. Back faces are cast into the shadow map (no self-shadow acne to fight), so the constant bias is `0.00125`, pulling contact shadows back toward casters.
- **Spotlight cone modulation before shadow sampling.** A single `light_scale > 0` branch skips both the shadow-map fetch and the diffuse/specular path outside the cone (ambient only).
- **Spotlight housing lamp (type 6).** A render-only UV-sphere shell with a 35-degree cap carved toward the beam, two-sided via a reverse-wound inward-normal inner block (purple outer skin, white inner lining). It is parked at the light, aimed down the beam, with no physics body. The glare disk is sized in 3D (just under the housing radius) so it scales with distance; its depth test (`z >= depth`, strictly in front, no bias) matches the scene and cone so it cannot bleed through geometry.
- **Specular `x^48` by exponentiation-by-squaring** (6 muls, no general `pow`/`powf` per lit pixel).

## Physics (Jolt)

- The `joltc` C ABI wrapper drives Jolt from Zig/Odin/Rust. Physics runs concurrently with T&L via a 2-slot ping-pong pose snapshot. Jolt's worker pool is capped and `Factory` is managed with RAII. The spotlight luminaire cone vertex transforms are hoisted out of the per-tile raster inner loop into a single once-per-frame T&L pass.

## Per-language ports & nativization

Only algorithms, optimizations, and performance characteristics are shared across ports. Each port follows its own language idiom rather than mirroring C++ style.

- **Zig.** Non-optional `RendererContext` fields (no `.?` unwraps, no silent-null UB class in ReleaseFast); IPC double-buffers are `*[2]T`, not `?[*]T`; a `scene.InstanceType` enum replaces magic 0 to 6 ints (exhaustive mesh switch); out-pointer params are struct/optional returns; `make_packed_texture` uses an error-union inner fn with `errdefer` cleanup; LoadBMP decodes straight into the malloc'd Surface buffer; loops are for-ranges/slices/zips; lock regions use `defer`. `std.ArrayList` is unmanaged with an explicit `c_allocator` at call sites; functions are camelCase (keeping `main`, the `swr_push_*` JS ABI, extern C and `jph_*` FFI, struct fields, and SCREAMING config). A `[7]MeshRef` table replaces per-mesh `RendererContext` fields and `TLSharedData` mirrors, so the mesh switch is one indexed load.
- **Rust (soundness and idiom).** Lesson: a worker that copies the frame plan after releasing the kick mutex races `main`'s `publish_tl` rewriting it. The worker snapshots `FramePlan` inside the kick mutex (this race was unique to the Rust port). `merge_flat_globals` clamps to the recorded active worker count to avoid a stale merge after shrinking workers (the C++ `k_eff` guard). Framebuffer/G-buffer raw pointers are derived once per frame (removes a Stacked-Borrows re-borrow hazard); `RenderPool` is the first struct field so `Drop` joins workers before buffers free on unwind; tile bins are `Vec<Mutex<TileBins>>` (the lock owns its data); `#![deny(unsafe_op_in_unsafe_fn)]` is set; `JoltScope::leak()` is documented; static `EVENTS` is const-init.
- **Odin (correctness and idiom).** Lesson: on Darwin, zero-initialized pthread mutexes/condvars are invalid; every lock/wait becomes a silent `EINVAL` no-op, producing bin corruption, flicker, and busy-spin parallelism. They are explicitly initialized. Lesson: `thread_spawn` memcpys its args, so passing the physics pipeline by value gives the worker a private copy (physics freezes, exit hangs); it is passed by pointer. `os.args` is not freed manually (`delete_program_args` would free core:os-owned memory), and `@(fini)` is skipped via `os.exit(0)`. Buffer capacities match the Zig port, with `periodic_capacity_shrink` and a per-frame temp arena reset. Idiom: `Instance_Type :: enum i32`, multiple returns instead of out-params, no `g_` prefixes, range-for, `@(rodata)` tables.

## SIMD & per-language performance

Cross-port optimization parity means no build misses a trick another has: 4-wide maskless quad path, 4-wide masked SSAO taps, fused FMA interpolation, hardware floor/round, wasm pmin/pmax selection, 3x3-grid shadow sampler, reciprocal hoists, and `x^48` specular by squaring.

- **Zig:** `@Vector` linalg (Mat4xMat4 as FMA column-combination GEMM, Mat4xVec4 and Mat3xVec3 as vector reductions, shuffle-based cross); `@setFloatMode(.optimized)` across raster/SSAO/transform/shadow so barycentric interpolation contracts to FMA; `noalias` raster buffer pointers; a single (r,g,b) FMA chain for bilinear sampling; per-worker scratch with `@memcpy` bulk copies.
- **C++:** Highway quad path, masked SSAO, and `shade_lit` extraction; no `powf`; Highway texture sampler.
- **Rust:** explicit `mul_add` FMA; 4-wide masked SSAO (NEON, wasm and SSE); pmin/pmax; render loop on a dedicated thread rather than `requestAnimationFrame`-capped under `set_main_loop`; IOSurface-backed presentation; explicit raster/texture SIMD math through a 4-lane `F32x4`/`Mask4` wrapper with NEON, wasm-SIMD and x86 (SSE4.1 + FMA3, `x86-64-v3`) backends. Lesson: the x86 backend was added after the first Windows run; without it the whole quad path was `cfg`'d out and the Windows exe ran the scalar per-pixel path (46 vs 54 fps once ported).
- **Odin:** vectorized quad-path coverage/depth tests; fma/interp helpers; fast floor/round via the SIMD unit; rodata SSAO kernel.

### Relaxed float maths

Only functional equivalence matters here, not the last bit, so all four ports let the compiler bend IEEE rules in the renderer: fuse multiply-adds, reorder sums, use reciprocals and ignore the sign of zero. Jolt itself keeps strict maths.

- **C++:** `FLOAT_FLAGS` in the Makefile. **Zig:** `@setFloatMode(.optimized)`, which also assumes no NaN or infinity. **Odin:** `@(fast_math=FAST_MATH)`. Both are per procedure, so new float code needs the line too; one-time scene and mesh setup goes without.
- **Rust:** `-Cllvm-args=-fp-contract=fast`, which fuses everywhere, SIMD intrinsics included. It has no effect on wasm, which has no FMA, so the web build leaves it out. The stable `algebraic_*` operators cover scalars only.
- **Lesson: reordering can cost speed.** Putting all four relaxations on every float instruction of the Rust port took float32 from 86 to 81 fps; without reordering it reached 90. In C++ reordering helps slightly.
- **What it bought (Ryzen 9 5950X, Windows, median fps, int16 (float32)):** C++ 227 (101) to 236 (105), Rust 219 (86) to 220 (88). Extending Zig and Odin from the raster code to T&L, culling and clipping made no clear difference. At least 99.6% of pixels are unchanged in every port, and there are no more isolated specks than before.

### Lesson: no FMA in baseline WebAssembly SIMD

Native targets have a hardware fused multiply-add (NEON, AVX2 plus FMA3), so FMA-contracted barycentric interpolation and bilinear sampling lower to one instruction. Baseline 128-bit WebAssembly SIMD has no FMA op (it lives only in the optional relaxed-SIMD proposal), so the same `mul_add`-shaped code lowers to a separate multiply and add on the web. The contraction is left in place because it is a large native win and stays numerically correct on wasm; the relaxed-SIMD FMA is not relied upon, for portability across wasm engines.

### Lesson: the min4/max4 wasm shim (keep it)

A compare-plus-select form (`min4`/`max4`) is used for float min/max on all four wasm builds instead of the language's intrinsic min/max. Two reasons: Odin `dev-2026-06` segfaults on float `simd.min`/`simd.max` for wasm32 (reported upstream), and the compare-plus-select form measures faster because it lowers to wasm `pmin`/`pmax`. The measured speedup is the reason it is kept on all four builds even after the compiler bug is fixed.

## Build system & layout

- **Out-of-tree deps.** Jolt builds out-of-tree so the submodule stays pristine; the `joltc` wrapper is built once and shared by the Zig/Odin/Rust links. JoltPhysics and Highway are git submodules.
- **Platform-first build tree:** `build/{apple,windows,web}/<lang>/`, with each platform holding its own `deps/{jolt,joltc}` and per-language `obj`/`bin`/`Raster.app` (Rust uses `cargo/`). The web docroot is pure: only `raster.{html,js,wasm,data}`.
- **Two-step C++ build:** per-TU objects with `-MMD` header tracking, then ThinLTO (native) or `emcc -O3` (web) link, so incremental rebuilds avoid recompiling all TUs. The clang-23 lane is a deliberate unity TU (an lld Mach-O LTO limitation).

### Lesson: split-compiler codegen (Zig and Odin IR lowered by a newer clang)

The Zig wasm build trailed the C++ wasm build by about 20%. Cause: Zig 0.16 bundles LLVM 21 while emcc uses LLVM 23, which has a materially better wasm/SIMD backend. Rather than wait for Zig to catch up, the toolchain is split at the IR boundary: Zig's frontend and optimizer run as normal and emit optimized LLVM bitcode (`-femit-llvm-bc`), then emsdk's clang/LLVM 23 (`-O3`) lowers that IR to the final wasm or arm64 object. This keeps Zig's language semantics and high-level optimization while taking LLVM 23's code generation. It applies to `make web-zig` and `make zig`, so the native Zig and Odin clang-23 lanes require emsdk, and the make rules check for it and error clearly.

The Windows and Linux Zig lanes are split the same way. They use emsdk's clang when there is one with an x86 target and otherwise the clang bundled in zig (`zig c++` accepts the bitcode), so they do not require emsdk. On a Ryzen 9 5950X with the int16 raster (float32 in brackets), median fps by front end + back end, measured in one sitting:

| | zig's own codegen | emsdk clang 24 |
|---|---|---|
| Zig 0.16.0 | 225 (106) | 230 (109) |
| Zig 0.17.1 | 188 (105) | 219 (111) |
| Zig 0.18.0-dev.2038 | 189 (105)* | 229 (111) |

\* From an earlier, slightly slower sitting. Zig 0.16 and 0.17 disable LLVM's loop vectorizer to dodge a miscompile; 0.18 turns it back on. That matters little here because the hot loops are explicit vectors. The int16 slowdown in 0.17 and 0.18 comes from zig's own codegen (cause not found) and disappears when clang lowers the same IR.

`src/zig` builds with 0.16.0 and 0.18. What that takes: `@splat` instead of `**`, brackets around `<<` mixed with `|`, `@Int`, unmanaged hash maps, `bufPrintSentinel`, and `callconv(.x86_64_sysv)` on the `vpmulhrsw` intrinsic, because 0.18 otherwise applies the Win64 rule and passes its vectors by pointer.

The Odin lanes are split on every target too, with the same fallback on Windows and Linux. Same machine and format, median fps:

| | Odin's own codegen | emsdk clang 24 | clang 24 + `FAST_MATH` |
|---|---|---|---|
| Odin dev-2026-09 (LLVM 20) | 215 (93) | 214 (92)* | 216 (96) |
| Odin dev-2026-12a (LLVM 22) | 230 (97) | 233 (98) | 236 (104) |

\* From an earlier sitting. Most of the int16 gain is the newer Odin front end; lowering dev-2026-09's IR with clang 24 gains nothing. `FAST_MATH` (`linalg.odin`) is the counterpart of Zig's `@setFloatMode(.optimized)`: `@(fast_math=FAST_MATH)` on each procedure that does float maths, since the flags attach to the instructions of the procedure they are written in, inlined or not. It leaves out the no-NaN and no-infinity flags. Without it the picture is bit-identical between the two Odin releases; with it at least 99.7% of pixels are, and the rest are isolated pixels.

dev-2026-12a is the minimum: it moved AppKit to `vendor:darwin/AppKit` (`platform_mac.odin`), its Windows entry point is `wmain` (hence `-municode` in the link), and `slice.sort_by` no longer takes a ternary of two procedures.

- **Asset lookup.** Loaders walk asset paths relative to the executable's own directory (`exe/assets` through several parent levels, plus `exe/../Resources` for bundles), resolved via `_NSGetExecutablePath` on macOS and `GetModuleFileNameA` on Windows (ANSI, matching the `fopen` the loaders use); Rust uses `current_exe()`. The platform-first layout places `build/<platform>/<lang>/bin/raster` deeper, so the loaders try 4-up and 5-up candidates; otherwise a raw binary run from a non-repo CWD (an exe double-clicked in Explorer starts in its own `bin/`) renders untextured.
- **Build hosts.** macOS builds every lane. A Windows host builds the `windows-*` and `web-*` lanes and a Linux host the `linux-*` lanes, from the same recipes: the Makefile detects the host (`uname`: MINGW/MSYS under Git Bash, `Linux`) and points `ZIG`/`ODIN`/`EIGEN_INC`/`PYTHON`/`EMSCRIPTEN_ROOT` at toolchains that `scripts/setup-{windows,linux}.sh` vendor under the gitignored `tools/` (the same place the macOS host keeps its Zig). GNU make is a native Windows binary running recipes under Git's `sh`, so `find | xargs -P`, `sed`, `mv` and friends behave as on macOS; `$(abspath)` yields `C:/...` paths that every native tool accepts.

## Web (WASM)

- emscripten pthreads; 2MB pthread stacks; 4GB max memory; custom HTML shell. Input flows through WASM-exported `swr_push_*` entry points invoked from JS (bypassing the proxied-callback path).
- Per-language docroot (`build/web/{cpp,zig,odin,rust}/`), a shared `web_shell.html`, and one prebuilt Jolt WASM archive. The Rust lane links with `em++` (`-Clinker`) rather than rustc's default `emcc`: current emsdks no longer add libc++ for `emcc` links, and the `joltc` wrapper is C++. `web_zig_lib.js` supplies canvas setup/present glue (main-thread proxied) that the C++ build embeds via `MAIN_THREAD_EM_ASM`. A COOP/COEP static server is required for `SharedArrayBuffer`.
- **Zig wasm threading.** Zig 0.16's `std.Thread` cannot target threaded wasm (WasmAllocator is unimplemented for multithreaded use, and the bare-wasm thread model does not fit emscripten's pthread runtime), so spawn/join go through emscripten pthreads in `thread.zig`. std's panic/log/Io.Threaded/WasmAllocator machinery does not work for this target, so the root panic and logFn are overridden and prints route through `dbg.zig` (`emscripten_console_log`). The build also uses `link_libc` to reach `__main_argc_argv`, enables atomics and bulk_memory features, a 32-bit publish atomic, a usleep-based delay, and `emscripten_num_logical_cores`.
- **Odin wasm.** The build exports `__main_argc_argv`, uses an emscripten-malloc-backed context plus temp arena, and uses plain `foreign import` symbols (the `system:c` module mangling leaves every libc/jolt import unresolvable). The Makefile handles Odin's `-build-mode:llvm-ir` output convention (since dev-2026-09 `-out:` names a directory and the compiler names the file inside it; the rule emits into a scratch `ir/` dir and moves whatever `.ll` appears), and `program_exit()` lives in the per-target `os_args_{native,wasm}.odin` split because `core:os` does not compile on `freestanding_wasm32`.

## Windows

All four ports build to PE32+ GUI x86-64, microarch `x86-64-v3` (SSE through AVX2 plus FMA3 and BMI; no AVX-512), either cross-compiled from macOS or natively on a Windows host; the lanes are the same either way. Targets: `make windows-{cpp,zig,odin,rust}` (or `windows-all`) produce `build/windows/<lang>/bin/raster.exe`. The shared `build/windows/deps/{jolt,joltc}` is built once with `zig c++` (libc++ ABI).

- **C++ / Zig:** both link with `zig c++`; Zig emits bitcode that clang lowers first (see the split-compiler lesson). Win32 backends are `platform_win.{cpp,zig}`. The C++ lane uses the macOS `-O3` flag set and the same unity-TU whole-program build as the macOS clang-23 lane; ThinLTO through zig's lld on COFF drops the mingw libm objects (undefined `frexpf` at link), so the unity TU is the cross-TU inlining path. `fast_rsqrt` and the 4-tap shadow compare have SSE forms beside the NEON ones.
- **Odin:** Odin cannot cross-link Windows from macOS ("Linking for cross compilation ... not yet supported"). The build emits LLVM IR (`-build-mode:llvm-ir -target:windows_amd64`), lowers it with clang and links with `zig c++ -municode` (mingw's `wmainCRTStartup` calls the `wmain` Odin exports). It needs `win_fltused.c` (defines `_fltused`, which zig's mingw omits) and `-lbcrypt -lntdll` (the Odin runtime's `BCryptGenRandom` and `Rtl*` wait-on-address). Backend is `platform_windows.odin` (core:sys/windows), with `sync_windows.odin` (SRWLOCK) and a `cpu_time_{native,windows}.odin` split to keep posix off Windows.
- **Rust:** target `x86_64-pc-windows-gnullvm` (the LLVM-mingw flavor), not `-gnu` (the gnu target hardcodes a libgcc/libpthread.a GCC late-link set zig lacks). The linker shim `scripts/zig-cc-win.sh` drives the link through `zig cc`, stripping rustc's mingw runtime `-l` flags and adding `-lc`. The raw Win32 backend is `win_blit.rs` (no winit); `#![cfg_attr(windows, windows_subsystem="windows")]` makes it a GUI app; a `sincosf` shim covers the symbol LLVM emits and zig libm omits. `build.rs` links the prebuilt Jolt/joltc plus `-lc++`.
- **DIB present** is identical across ports: top-down 32bpp BI_RGB (`biHeight=-h`), memory order B,G,R,X = `0x00RRGGBB`, `StretchDIBits`. This is the same pixel format as the macOS IOSurface path, so there is no swizzle.

### Lesson: the `sincosf` shim recursed into itself

The first run on real hardware died at startup with `STATUS_STACK_OVERFLOW`, and the faulting function called itself: the shim was written as `*s = x.sin(); *c = x.cos();`, and LLVM's libcall simplifier fused that sin/cos pair of one argument back into a `sincosf` call, which inside `sincosf`'s own body is unbounded recursion. Nothing in the renderer's call graph was involved, and it never showed on macOS because only Windows compiles the shim. The fix passes one input through `std::hint::black_box`, so the two arguments are no longer provably equal and the fusion cannot happen; a tail-call formulation would not have helped (the recursion is infinite either way).

### Windows host

`scripts/setup-windows.sh` (Git Bash, no admin rights, no Visual Studio) reproduces the toolchain under `tools/`: Zig (the pinned 0.18 nightly, or 0.16.0 if that is no longer hosted), Odin, emsdk (7.0.5), Eigen 5.0.1 (Homebrew's version), and portable GNU make, CMake and Ninja; Rust comes from rustup with the `x86_64-pc-windows-gnu` host toolchain (its bundled mingw links `build.rs` without any system compiler) plus the `x86_64-pc-windows-gnullvm` and `wasm32-unknown-emscripten` targets. Host-specific differences the Makefile absorbs:

- **Resource compiler:** `zig rc` (resinator, `/:output-format coff`) replaces `llvm-windres`, so the Windows host needs no LLVM install. The macOS cross lane keeps `llvm-windres`.
- **Rust linker shim:** rustc spawns its linker through `CreateProcess`, which cannot run a `.sh`, so `scripts/zig-cc-win.bat` hands the same arguments to `zig-cc-win.sh` under Git's `sh`.
- **Jolt for wasm:** `emcmake cmake -G Ninja` (no Visual Studio generator); the native Windows Jolt is glob-compiled with zig as on macOS.
- **emsdk launchers:** emscripten 6.x ships `emcc.exe`/`em++.exe`/`emar.exe`, not `.bat` files, so the bare names resolve for `sh`, cargo and rustc alike. cc-rs still assumes `emar.bat` on Windows, hence the explicit `AR_wasm32_unknown_emscripten`, and rustc assumes `emcc.bat`, hence the explicit `-Clinker`.
- **Python:** `python3` under Git Bash resolves to the Microsoft Store stub, so the Makefile uses `python` there (`PYTHON`).
- **Eigen:** 3.4.0 includes `<mmintrin.h>` under `-msse4.2`, which emscripten's SSE-compat headers do not cover; 5.0.1 (Homebrew's) does not, so the Windows host vendors 5.0.1 for parity.
- **libc++ warnings:** the first link of each flavor prints ~119 `-Wnullability-completeness` warnings per TU. That is zig compiling its bundled libc++ into its cache, not project code; it is silent afterwards (Rust echoes it once as `linker_messages`).

## Linux

All four ports build to ELF x86-64 (`x86-64-v3`) on a Linux host: `make linux-{cpp,zig,odin,rust}` (or `linux-all`) produce `build/linux/<lang>/bin/raster`. The lane is the Windows lane's twin: `zig c++ -target x86_64-linux-gnu` compiles Jolt, joltc and the C++ unity TU, and `zig cc` drives the Zig, Odin (IR lowered by clang, then link) and Rust (`scripts/zig-cc-linux.sh`) links, so every binary shares zig's libc++ and compiler-rt. The only system pieces are the X11 headers and `libX11`.

- **Backend:** `platform_linux.{cpp,zig,odin}` and `linux_blit.rs` mirror the Win32 backends one for one: one window, a 32-bit `ZPixmap` `XImage` wrapping the renderer's framebuffer, `XPutImage` + `XFlush` per frame, events drained with `XPending`/`XNextEvent` on the main thread. `XLookupString` yields the shifted ASCII character, matching `WM_CHAR`; wheel is X buttons 4/5; `WM_DELETE_WINDOW` becomes `Quit`; visibility follows `VisibilityNotify`/`MapNotify`/`UnmapNotify`. The pixel packing is taken from the default visual's channel masks (every server seen is B,G,R,X = `0x00RRGGBB`, the same as GDI and IOSurface, so there is no swizzle; the Rust port, whose format is a constant, asserts it). `XDestroyImage` frees the pixel buffer, so the framebuffer is `malloc`-allocated and not owned by the `Surface`. `XPutImage` copies through the X socket (~5 MB/frame at 1280x1024); the renderer is CPU-bound, so MIT-SHM was not worth its extension dependency.
- **Toolchain lessons:** an explicit `-target` makes zig treat the build as cross and skip the system include/lib dirs, so the X11 headers come in with `-idirafter /usr/include` (after zig's own glibc headers, never shadowing them) and the library with `-L/usr/lib/x86_64-linux-gnu`. rustc's gnu link line asks for `-lgcc_s`; the shim drops it and appends `-lunwind`, zig's equivalent. Odin's `vendor:x11/xlib` bindings are used as-is (`foreign import "system:X11"`, satisfied by the same `-lX11`).
- **WSL:** WSLg provides the X server (`DISPLAY=:0`), and windows can be captured for inspection with `xwininfo -name swraster` + `import -window`. The VM stops a few seconds after the last process exits and Ubuntu clears `/tmp` on boot, so scratch files belong under `build/`.

## Icons

- **macOS `.icns`:** the generator is source-size-aware. It produces each iconset slot directly from the master PNG and skips any slot larger than the source instead of upscaling (with a 512-square master, the 1024px `512x512@2x` slot is skipped).
- **Windows `.ico`:** `scripts/make_ico.py` assembles a multi-size `.ico` (16/24/32/48/64/128/256, PNG-encoded entries), resizing with Pillow when installed and falling back to `sips` on macOS. It is compiled to a COFF resource object via `llvm-windres` on the macOS host or `zig rc` on a Windows host (resource script `assets/win_icon.rc`, `1 ICON "icon.ico"`) and linked into every Windows exe, so Explorer and the taskbar show the app icon.

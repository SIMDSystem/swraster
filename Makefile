CXX = clang++
EMCXX ?= em++
EMCC ?= emcc
EMAR ?= emar
EMCMAKE ?= emcmake

# --- Build host --------------------------------------------------------------
# macOS (Apple Silicon, Homebrew) is the primary host and builds every lane. A
# Windows host (GNU make + Git Bash sh) builds the windows-* and web-* lanes and
# a Linux host (x86-64, X11) the linux-* and web-* lanes, from the same recipes:
# the same zig/emsdk-driven toolchain, vendored under tools/ by
# scripts/setup-{windows,linux}.sh (tools/ is gitignored, like the macOS zig SDK).
UNAME_S := $(shell uname -s)
ifneq (,$(findstring MINGW,$(UNAME_S))$(findstring MSYS,$(UNAME_S)))
HOST := windows
else ifeq ($(UNAME_S),Linux)
HOST := linux
else
HOST := macos
endif

# Vendored zig: the pinned 0.18 nightly when present, else the 0.16.0 release
# (src/zig builds with both). Override with `make ZIG=/path/to/zig`.
ZIG_VERSIONS := 0.18.0-dev.2038+a539e62dd 0.16.0
find_zig = $(or $(firstword $(wildcard $(foreach v,$(ZIG_VERSIONS),tools/zig-toolchain/zig-$(1)-$(v)/$(2)))),tools/zig-toolchain/zig-$(1)-$(firstword $(ZIG_VERSIONS))/$(2))

ifeq ($(HOST),windows)
TOOLS_DIR      := tools
ZIG            ?= $(call find_zig,x86_64-windows,zig.exe)
ODIN           ?= $(TOOLS_DIR)/odin/odin.exe
EIGEN_INC      ?= $(TOOLS_DIR)/eigen
PYTHON         ?= python
EMSCRIPTEN_ROOT := $(abspath $(TOOLS_DIR)/emsdk/upstream/emscripten)
WEB_CMAKE_GEN  ?= -G Ninja
WIN_RUST_LINKER ?= scripts/zig-cc-win.bat
export PATH := $(abspath $(TOOLS_DIR)/cmake/bin);$(abspath $(TOOLS_DIR)/ninja);$(EMSCRIPTEN_ROOT);$(USERPROFILE)/.cargo/bin;$(PATH)
.DEFAULT_GOAL := windows-all
else ifeq ($(HOST),linux)
TOOLS_DIR      := tools
ZIG            ?= $(call find_zig,x86_64-linux,zig)
ODIN           ?= $(TOOLS_DIR)/odin-linux/odin
EIGEN_INC      ?= $(TOOLS_DIR)/eigen
PYTHON         ?= python3
EMSCRIPTEN_ROOT := $(shell dirname "$$(command -v $(EMCXX) 2>/dev/null)" 2>/dev/null)
WEB_CMAKE_GEN  ?=
WIN_RUST_LINKER ?= scripts/zig-cc-win.sh
export PATH := $(HOME)/.cargo/bin:$(PATH)
.DEFAULT_GOAL := linux-all
else
EIGEN_INC      ?= /opt/homebrew/include/eigen3
PYTHON         ?= python3
EMSCRIPTEN_ROOT := $(shell dirname "$$(command -v $(EMCXX) 2>/dev/null)" 2>/dev/null)
WEB_CMAKE_GEN  ?=
WIN_RUST_LINKER ?= scripts/zig-cc-win.sh
endif

# Layout: src/<lang> code; src/web page sources; build/deps shared Jolt+joltc;
# build/<lang> intermediates+bin+app; build/web/<lang> docroot.
SRC_DIR   = src/cpp
WEB_SRC_DIR = src/web
SCRIPT_DIR = scripts
ASSET_DIR = assets
BUILD_DIR = build
# Platform-first layout: build/{apple,windows,web}/ each hold that platform's
# deps + per-language obj/bin. apple = arm64 macOS; windows = x86-64-v3
# (AVX2+FMA3); web = wasm. Each <platform>/<lang>/ mirrors the same shape.
APPLE_DIR = $(BUILD_DIR)/apple
WIN_DIR   = $(BUILD_DIR)/windows
WEB_BUILD_DIR = $(BUILD_DIR)/web
DEPS_DIR  = $(APPLE_DIR)/deps
CPP_BUILD_DIR = $(APPLE_DIR)/cpp
ZIG_BUILD_DIR = $(APPLE_DIR)/zig
ODIN_BUILD_DIR = $(APPLE_DIR)/odin
RUST_BUILD_DIR = $(APPLE_DIR)/rust
JOLT_DIR  = third_party/JoltPhysics
# Names the Jolt version, so it changes with every upgrade: whatever compiles against
# Jolt's headers depends on it.
JOLT_VERSION_FILE = $(JOLT_DIR)/Build/CMakeLists.txt
# Jolt's GPU compute (hair) is on by default and adds defines and libraries; unused here.
JOLT_NO_COMPUTE = -DJPH_USE_DX12=OFF -DJPH_USE_VK=OFF -DJPH_USE_MTL=OFF -DJPH_USE_CPU_COMPUTE=OFF
# Header-only SIMD (google/highway), no build step.
HIGHWAY_DIR = third_party/highway
HIGHWAY_HEADER = $(HIGHWAY_DIR)/hwy/highway.h

# Shared web page sources.
WEB_SHELL = $(WEB_SRC_DIR)/web_shell.html
WEB_INDEX = $(WEB_SRC_DIR)/web_index.html
WEB_JSLIB = $(WEB_SRC_DIR)/web_zig_lib.js
INFO_PLIST = $(ASSET_DIR)/Info.plist

# CPU the macOS builds target. `native` detects the build machine, so the apps may not
# run on an older M series Mac; MAC_CPU=apple-m1 builds ones that run on all of them.
MAC_CPU ?= native
# Rewritten only when MAC_CPU changes, so that switching rebuilds everything.
MAC_CPU_STAMP = $(DEPS_DIR)/.mac_cpu

JOLT_BUILD_DIR = $(DEPS_DIR)/jolt
JOLT_LIB = $(JOLT_BUILD_DIR)/libJolt.a
JOLT_CMAKE_FLAGS = -DCMAKE_BUILD_TYPE=Release $(JOLT_NO_COMPUTE) \
  -DCMAKE_CXX_FLAGS_RELEASE="-O3 -DNDEBUG -mcpu=$(MAC_CPU)"
# JPH_* defines must match how libJolt.a was built; adding JPH_ENABLE_ASSERTS
# here without asserts in Jolt leaves JPH::AssertFailed unresolved at link.
# Relaxed float maths for the renderer: fused multiply-adds, reordering, reciprocals.
# NaN and infinity keep their meaning. Jolt is built without it. The Zig and Odin
# counterparts are @setFloatMode(.optimized) and @(fast_math=FAST_MATH) in their sources.
FLOAT_FLAGS = -fassociative-math -freciprocal-math -fno-signed-zeros -fno-trapping-math -fno-math-errno -ffp-contract=fast
# rustc can only fuse; Rust's algebraic operators also reorder, but not SIMD vectors.
RUST_FLOAT_FLAGS = -Cllvm-args=-fp-contract=fast
CXXFLAGS = -std=c++17 -Wall -Wextra -DNDEBUG -O3 $(FLOAT_FLAGS) -mcpu=$(MAC_CPU) -flto=thin -fomit-frame-pointer -fstrict-aliasing -funroll-loops -fvectorize -fslp-vectorize -finline-functions -I$(SRC_DIR) -I$(EIGEN_INC) -I$(JOLT_DIR) -I$(HIGHWAY_DIR) -DJPH_PROFILE_ENABLED -DJPH_DEBUG_RENDERER -DJPH_OBJECT_STREAM
# Codegen flags repeated at the ThinLTO link, where cross-TU opt runs.
LDFLAGS = -flto=thin -O3 -mcpu=$(MAC_CPU) -fomit-frame-pointer
TARGET = $(CPP_BUILD_DIR)/bin/raster
APP_NAME = $(CPP_BUILD_DIR)/Raster.app
SRC_NAMES = main.cpp geometry.cpp platform.cpp pixel.cpp texture.cpp clip.cpp shadow.cpp draw.cpp threading.cpp physics_setup.cpp physics_pipeline.cpp scene.cpp tl_worker.cpp raster_worker.cpp raster_fixed.cpp ssao_fixed.cpp pool_worker.cpp render_loop.cpp thread_profiler.cpp
SOURCES = $(addprefix $(SRC_DIR)/,$(SRC_NAMES))
CPP_HEADERS = $(wildcard $(SRC_DIR)/*.h)
NATIVE_SOURCES = $(SOURCES) $(SRC_DIR)/platform_mac.mm
NATIVE_FRAMEWORKS = -framework Cocoa -framework QuartzCore -framework CoreGraphics -framework IOSurface
ICON_PNG  = $(ASSET_DIR)/icon.png
ICON_ICNS = $(APPLE_DIR)/icon.icns
JOLT_WEB_BUILD_DIR = $(WEB_BUILD_DIR)/deps/jolt
JOLT_WEB_LIB = $(JOLT_WEB_BUILD_DIR)/libJolt.a
CPP_WEB_DIR = $(WEB_BUILD_DIR)/cpp
ZIG_WEB_DIR = $(WEB_BUILD_DIR)/zig
ODIN_WEB_DIR = $(WEB_BUILD_DIR)/odin
RUST_WEB_DIR = $(WEB_BUILD_DIR)/rust
WEB_TARGET = $(CPP_WEB_DIR)/raster.html
ZIG_WEB_TARGET = $(ZIG_WEB_DIR)/raster.html
ODIN_WEB_TARGET = $(ODIN_WEB_DIR)/raster.html
RUST_WEB_TARGET = $(RUST_WEB_DIR)/raster.html
# emsdk sysroot libc headers (the Zig wasm compile needs these).
EM_SYSROOT_INC = $(EMSCRIPTEN_ROOT)/cache/sysroot/include
ASSET_NAMES = baboon.bmp lenna.bmp tiles.bmp
ASSET_FILES = $(addprefix $(ASSET_DIR)/,$(ASSET_NAMES))
WEB_JOBS ?= 8
WEB_TL_THREADS ?= 16
WEB_RASTER_THREADS ?= 16
WEB_JOLT_WORKER_THREADS ?= 1
WEB_PTHREAD_POOL_SIZE ?= 24
WEB_MEMORY ?= 268435456
WEB_WASM_FEATURES = -msimd128 -msse4.2 -mnontrapping-fptoint -msign-ext -mbulk-memory -mmutable-globals -mmultivalue -mextended-const
# Also compiles the Zig/Odin joltc glue. The -O3 at the link below is where
# Binaryen's wasm-opt runs; without it emcc links at -O0.
WEB_CXXFLAGS = -std=c++17 -Wall -Wextra -DNDEBUG -O3 -fomit-frame-pointer -fstrict-aliasing \
  $(WEB_WASM_FEATURES) \
  -I$(SRC_DIR) -I$(EIGEN_INC) -I$(JOLT_DIR) -I$(HIGHWAY_DIR) \
  -DJPH_PROFILE_ENABLED -DJPH_DEBUG_RENDERER -DJPH_OBJECT_STREAM -DJPH_CROSS_PLATFORM_DETERMINISTIC -DJPH_ENABLE_ASSERTS \
  -DDEFAULT_TL_THREADS=$(WEB_TL_THREADS) -DDEFAULT_RASTER_THREADS=$(WEB_RASTER_THREADS) -DDEFAULT_JOLT_WORKER_THREADS=$(WEB_JOLT_WORKER_THREADS) \
  -pthread
WEB_LDFLAGS = -O3 -pthread -sUSE_PTHREADS=1 -sPROXY_TO_PTHREAD=1 \
  -sPTHREAD_POOL_SIZE=$(WEB_PTHREAD_POOL_SIZE) \
  -sINITIAL_MEMORY=$(WEB_MEMORY) -sALLOW_MEMORY_GROWTH=1 -sMAXIMUM_MEMORY=4294967296 \
  -sSTACK_SIZE=2097152 -sDEFAULT_PTHREAD_STACK_SIZE=2097152 \
  -sASSERTIONS=1 -sEXIT_RUNTIME=0 \
  -sEXPORTED_RUNTIME_METHODS=HEAPU8,HEAP32 \
  -g2
# Mount each asset at its bare basename in the virtual FS (loader asks for "baboon.bmp").
WEB_PRELOADS = $(foreach a,$(ASSET_NAMES),--preload-file $(ASSET_DIR)/$(a)@$(a))
WEB_JOLT_CMAKE_FLAGS = -DCMAKE_BUILD_TYPE=Release $(JOLT_NO_COMPUTE) -DUSE_ASSERTS=ON \
  -DINTERPROCEDURAL_OPTIMIZATION=OFF -DCROSS_PLATFORM_DETERMINISTIC=ON -DUSE_WASM_SIMD=ON \
  -DENABLE_ALL_WARNINGS=OFF -DCMAKE_CXX_FLAGS="-pthread -g2 $(WEB_WASM_FEATURES)"

# --- joltc wrapper (shared dependency) ---------------------------------------
# Jolt C++ -> jph_* C ABI bridge for the Zig/Odin/Rust ports, built once.
# Flags must match libJolt.a (defines / no rtti / no exceptions) or the
# BroadPhaseLayerInterface vtables won't line up.
JOLTC_DIR = $(DEPS_DIR)/joltc
JOLTC_LIB = $(JOLTC_DIR)/libjoltc.a
JOLTC_FLAGS = -std=c++17 -O3 -fno-rtti -fno-exceptions -ffp-model=precise \
  -faligned-allocation -arch arm64 -mcpu=$(MAC_CPU) -DNDEBUG \
  -DJPH_PROFILE_ENABLED -DJPH_DEBUG_RENDERER -DJPH_OBJECT_STREAM \
  -I$(JOLT_DIR) -I$(SRC_DIR)
# joltc wasm objects, shared by the Zig and Odin web links.
JOLTC_WEB_DIR = $(WEB_BUILD_DIR)/deps/joltc
JOLTC_WEB_OBJS = $(JOLTC_WEB_DIR)/joltc.o $(JOLTC_WEB_DIR)/physics_setup.o

# --- Zig native build -------------------------------------------------------
ZIG ?= $(call find_zig,aarch64-macos,zig)
ZIG_CACHE = tools/zig-cache
ZIG_SRC_DIR = src/zig
ZIG_OPT ?= ReleaseFast
ZIG_BIN = $(ZIG_BUILD_DIR)/bin/raster
ZIG_APP = $(ZIG_BUILD_DIR)/Raster.app
ZIG_SOURCES = $(wildcard $(ZIG_SRC_DIR)/*.zig)
ZIG_OBJ_DIR = $(ZIG_BUILD_DIR)/obj
ZIG_OBJ_WEB_DIR = $(WEB_BUILD_DIR)/zig/obj

# --- Zig web (emscripten) build ---------------------------------------------
# Larger pthread pool + explicit export list (Zig `export fn` symbols must be
# kept for the page shell). -O3 at the link is where Binaryen's wasm-opt runs.
WEB_LDFLAGS_ZIG = -O3 -pthread -sUSE_PTHREADS=1 -sPROXY_TO_PTHREAD=1 \
  -sPTHREAD_POOL_SIZE=32 \
  -sINITIAL_MEMORY=$(WEB_MEMORY) -sALLOW_MEMORY_GROWTH=1 -sMAXIMUM_MEMORY=4294967296 \
  -sSTACK_SIZE=2097152 -sDEFAULT_PTHREAD_STACK_SIZE=2097152 \
  -sASSERTIONS=1 -sEXIT_RUNTIME=0 \
  -sEXPORTED_RUNTIME_METHODS=HEAPU8,HEAP32 \
  -sEXPORTED_FUNCTIONS=_main,_swr_push_key,_swr_push_mouse_button,_swr_push_mouse_motion,_swr_push_wheel,_swr_push_visibility \
  -g2

# --- LLVM 23+ codegen backend (from the active emsdk) -----------------------
# The split lanes keep Zig's frontend + optimizer but re-run codegen with emsdk's
# clang (LLVM 23 or newer): Zig emits optimized IR, clang lowers it. With Zig 0.16
# (LLVM 21) that closed ~all of the web gap. With the 0.18 nightly it is what keeps
# the int16 raster fast on x86: zig's own codegen runs it ~15% slower.
LLVM23_BIN = $(abspath $(EMSCRIPTEN_ROOT)/../bin)
LLVM23_CLANG = $(LLVM23_BIN)/clang
# Rewritten by `emsdk install`, so everything emsdk's compilers produce is rebuilt
# when the SDK changes. Empty without an emsdk.
EMSDK_STAMP := $(wildcard $(EMSCRIPTEN_ROOT)/../.emsdk_version)
# Same clang for the x86-64 lanes; empty without an emsdk (or one with no x86
# target), and those lanes then lower with the clang bundled in zig.
X86_CLANG = $(if $(shell "$(LLVM23_CLANG)" -print-targets 2>/dev/null | grep -w x86-64),$(LLVM23_CLANG))
# Must match src/zig/build.zig's wasm feature set so IR and codegen agree.
# "mvp" + an explicit list: zig 0.18 dropped the "generic" wasm CPU.
ZIG_WEB_MCPU = mvp+atomics+bulk_memory+simd128+nontrapping_fptoint+sign_ext+mutable_globals+multivalue+extended_const
ZIG_WEB_LLVM23_FEATURES = $(filter-out -msse4.2,$(WEB_WASM_FEATURES))
ZIG_WEB_BC = $(ZIG_OBJ_WEB_DIR)/swraster_web.bc
ZIG_WEB_OBJ = $(ZIG_OBJ_WEB_DIR)/swraster_web.o
MACOS_SDK := $(shell xcrun --show-sdk-path 2>/dev/null)
ZIG_NATIVE_BC = $(ZIG_OBJ_DIR)/swraster_native.bc
ZIG_NATIVE_OBJ = $(ZIG_OBJ_DIR)/swraster_native.o
ZIG_NATIVE_FRAMEWORKS = -framework Cocoa -framework QuartzCore -framework IOSurface -framework Foundation -lobjc

# --- Odin native build ------------------------------------------------------
ODIN ?= odin
ODIN_SRC_DIR = src/odin
# -no-bounds-check: without it every pixel-loop slice index pays a branch.
ODIN_OPT ?= -o:speed -no-bounds-check
ODIN_MICROARCH ?= -microarch:$(MAC_CPU)
ODIN_BIN = $(ODIN_BUILD_DIR)/bin/raster
ODIN_APP = $(ODIN_BUILD_DIR)/Raster.app
ODIN_SOURCES = $(wildcard $(ODIN_SRC_DIR)/*.odin)
ODIN_OBJ_DIR = $(ODIN_BUILD_DIR)/obj
ODIN_OBJ_WEB_DIR = $(WEB_BUILD_DIR)/odin/obj
ODIN_NATIVE_OBJ = $(ODIN_OBJ_DIR)/swraster_native.o
ODIN_NATIVE_FRAMEWORKS = -framework Cocoa -framework QuartzCore -framework IOSurface -framework Foundation -lobjc -lc++ -pthread
# -build-mode:llvm-ir takes a directory for -out and names the file itself
# (`main.ll` in dev-2026-12a, a bare `.ll` before), so the IR rules emit into a
# scratch ir/ dir and mv whatever .ll appears into place.
ODIN_WEB_BC = $(ODIN_OBJ_WEB_DIR)/swraster_web.ll
ODIN_WEB_OPT ?= -o:speed -no-bounds-check
ODIN_WEB_OBJ = $(ODIN_OBJ_WEB_DIR)/swraster_web.o
ODIN_WEB_FEATURES = -msimd128 -mnontrapping-fptoint -msign-ext -mbulk-memory -mmutable-globals -mmultivalue -mextended-const
ODIN_WEB_LLVM_FEATURES = $(WEB_WASM_FEATURES)
WEB_LDFLAGS_ODIN = -O3 -pthread -sUSE_PTHREADS=1 -sPROXY_TO_PTHREAD=1 \
  -sPTHREAD_POOL_SIZE=32 \
  -sINITIAL_MEMORY=$(WEB_MEMORY) -sALLOW_MEMORY_GROWTH=1 -sMAXIMUM_MEMORY=4294967296 \
  -sSTACK_SIZE=2097152 -sDEFAULT_PTHREAD_STACK_SIZE=2097152 \
  -sASSERTIONS=1 -sEXIT_RUNTIME=0 \
  -sEXPORTED_RUNTIME_METHODS=HEAPU8,HEAP32 \
  -sEXPORTED_FUNCTIONS=_main,_swr_push_key,_swr_push_mouse_button,_swr_push_mouse_motion,_swr_push_wheel,_swr_push_visibility \
  -g2

# --- C++ native via LLVM 23 -------------------------------------------------
# clang-23 instead of Apple clang, to isolate backend vintage in the native
# ladder. Single-shot unity TU (not the incremental obj/ pipeline): ld64.lld's
# Mach-O LTO rejects clang-23 ThinLTO bitcode on arm64 ("Unsupported stack
# probing method") and emsdk ships no llvm-link, so unity is the only cross-TU
# inlining path. physics_pipeline.cpp's set_physics_qos collides in unity -> own TU.
CPP_LLVM23_OBJ_DIR = $(CPP_BUILD_DIR)/obj-llvm23
CPP_LLVM23_BIN = $(CPP_BUILD_DIR)/bin/raster-llvm23
CPP_LLVM23_FLAGS = -std=c++17 -Wall -Wextra -DNDEBUG -O3 $(FLOAT_FLAGS) -mcpu=$(MAC_CPU) \
  -fomit-frame-pointer -fstrict-aliasing -funroll-loops -fvectorize -fslp-vectorize -finline-functions \
  -target arm64-apple-macos -isysroot $(MACOS_SDK) \
  -I$(SRC_DIR) -I$(EIGEN_INC) -I$(JOLT_DIR) -I$(HIGHWAY_DIR) \
  -DJPH_PROFILE_ENABLED -DJPH_DEBUG_RENDERER -DJPH_OBJECT_STREAM

$(CPP_LLVM23_BIN): $(NATIVE_SOURCES) $(JOLT_LIB) Makefile $(EMSDK_STAMP) $(MAC_CPU_STAMP)
	@[ -x $(LLVM23_CLANG) ] || { echo "Error: LLVM 23 clang not found at $(LLVM23_CLANG). Activate/install emsdk first."; exit 1; }
	@mkdir -p $(CPP_LLVM23_OBJ_DIR) $(CPP_BUILD_DIR)/bin
	@echo "Whole-program unity TU with clang-23 (-O3 -mcpu=$(MAC_CPU))..."
	@for n in $(filter-out physics_pipeline.cpp,$(SRC_NAMES)); do echo "#include \"$$n\""; done > $(CPP_LLVM23_OBJ_DIR)/unity.cpp
	$(LLVM23_CLANG)++ $(CPP_LLVM23_FLAGS) -I$(SRC_DIR) -c $(CPP_LLVM23_OBJ_DIR)/unity.cpp -o $(CPP_LLVM23_OBJ_DIR)/unity.o
	$(LLVM23_CLANG)++ $(CPP_LLVM23_FLAGS) -c $(SRC_DIR)/physics_pipeline.cpp -o $(CPP_LLVM23_OBJ_DIR)/physics_pipeline_23.o
	$(LLVM23_CLANG)++ $(CPP_LLVM23_FLAGS) -c $(SRC_DIR)/platform_mac.mm -o $(CPP_LLVM23_OBJ_DIR)/platform_mac_23.o
	@echo "Linking with system ld64..."
	$(CXX) -o $(CPP_LLVM23_BIN) $(CPP_LLVM23_OBJ_DIR)/unity.o $(CPP_LLVM23_OBJ_DIR)/physics_pipeline_23.o $(CPP_LLVM23_OBJ_DIR)/platform_mac_23.o $(JOLT_LIB) $(NATIVE_FRAMEWORKS)
	@echo "Full LLVM 23 C++ native -> $(CPP_LLVM23_BIN)"

cpp-llvm23: $(CPP_LLVM23_BIN)

cpp-apple: $(TARGET)

# --- Rust native build ------------------------------------------------------
# cargo + build.rs (compiles joltc, links libJolt.a). CARGO_TARGET_DIR is set
# explicitly so artifacts land under build/rust even if the shell exports its own.
CARGO ?= cargo
RUST_SRC_DIR = src/rust
RUST_CARGO_DIR = $(RUST_BUILD_DIR)/cargo
RUST_CARGO_BIN = $(RUST_CARGO_DIR)/release/raster
RUST_BIN = $(RUST_BUILD_DIR)/bin/raster
RUST_APP = $(RUST_BUILD_DIR)/Raster.app
RUST_SOURCES = $(wildcard $(RUST_SRC_DIR)/src/*.rs) $(RUST_SRC_DIR)/Cargo.toml $(RUST_SRC_DIR)/build.rs
RUST_WEB_CARGO_DIR = $(WEB_BUILD_DIR)/rust/cargo
# cargo uplifts the bin's raster.js + raster.wasm here; the emcc preload bundle
# raster.data stays wherever the link ran (deps/ on older cargo, the crate's
# build/<hash>/out/ on current nightlies), so the docroot rule locates it.
RUST_WEB_OUT_DIR = $(RUST_WEB_CARGO_DIR)/wasm32-unknown-emscripten/release
RUST_WEB_JS = $(RUST_WEB_OUT_DIR)/raster.js
# -Clinker: link with em++ rather than rustc's default emcc, which in current
# emsdks no longer links libc++ (joltc is C++) and on Windows is looked up as an
# emcc.bat that no longer ships.
RUST_WEB_RUSTFLAGS = -Clinker=$(EMCXX) -C target-cpu=generic -C target-feature=+atomics,+bulk-memory,+bulk-memory-opt,+mutable-globals,+simd128,+sign-ext,+nontrapping-fptoint,+multivalue,+extended-const
# Host triple of the installed rustc (names the nightly toolchain's rust-src).
RUSTC ?= rustc
RUST_HOST = $(shell $(RUSTC) -vV 2>/dev/null | sed -n 's/^host: //p')

all: deps $(APP_NAME)

.PHONY: FORCE
FORCE:
$(MAC_CPU_STAMP): FORCE
	@mkdir -p $(@D)
	@echo "$(MAC_CPU)" | cmp -s - $@ || echo "$(MAC_CPU)" > $@

# Fetch third_party submodules (fresh clones use --recurse-submodules instead).
.PHONY: deps
deps: $(HIGHWAY_HEADER)

$(HIGHWAY_HEADER):
	@echo "Initializing third_party submodules..."
	@git submodule update --init --depth 1 third_party/highway


# iconutil requires the source dir to end in ".iconset".
$(ICON_ICNS): $(ICON_PNG)
	@mkdir -p $(APPLE_DIR)
	@if [ -f "$(ICON_PNG)" ]; then \
		ICONSET=$(APPLE_DIR)/icon.iconset; \
		rm -rf $$ICONSET; mkdir -p $$ICONSET; \
		SRC=$$(sips -g pixelWidth "$(ICON_PNG)" 2>/dev/null | awk '/pixelWidth/{print $$2}'); \
		[ -n "$$SRC" ] || SRC=0; \
		for slot in 16x16:16 16x16@2x:32 32x32:32 32x32@2x:64 128x128:128 128x128@2x:256 256x256:256 256x256@2x:512 512x512:512 512x512@2x:1024; do \
			name=$${slot%%:*}; px=$${slot##*:}; \
			if [ "$$px" -le "$$SRC" ]; then \
				sips -z $$px $$px "$(ICON_PNG)" --out $$ICONSET/icon_$$name.png >/dev/null 2>&1; \
			else \
				echo "  skip icon_$$name.png ($${px}px > $${SRC}px source; not upscaling)"; \
			fi; \
		done; \
		iconutil -c icns $$ICONSET -o $(ICON_ICNS); \
		rm -rf $$ICONSET; \
	fi

# Jolt built out-of-tree (source CMakeLists in the submodule, build under build/deps).
$(JOLT_LIB): $(JOLT_VERSION_FILE) $(MAC_CPU_STAMP)
	@echo "Building Jolt Physics (native)..."
	cmake -S $(JOLT_DIR)/Build -B $(JOLT_BUILD_DIR) $(JOLT_CMAKE_FLAGS)
	cmake --build $(JOLT_BUILD_DIR) --target Jolt --parallel $(WEB_JOBS)
	@touch $@

# --- C++ native (two-step: per-TU ThinLTO bitcode -> ThinLTO link). Incremental;
# -MMD/-MP track header deps.
CPP_OBJ_DIR = $(CPP_BUILD_DIR)/obj
CPP_OBJS = $(addprefix $(CPP_OBJ_DIR)/,$(SRC_NAMES:.cpp=.o)) $(CPP_OBJ_DIR)/platform_mac.o

$(CPP_OBJ_DIR)/%.o: $(SRC_DIR)/%.cpp $(HIGHWAY_HEADER) Makefile $(MAC_CPU_STAMP)
	@mkdir -p $(CPP_OBJ_DIR)
	$(CXX) $(CXXFLAGS) -MMD -MP -c $< -o $@

$(CPP_OBJ_DIR)/platform_mac.o: $(SRC_DIR)/platform_mac.mm $(HIGHWAY_HEADER) Makefile $(MAC_CPU_STAMP)
	@mkdir -p $(CPP_OBJ_DIR)
	$(CXX) $(CXXFLAGS) -MMD -MP -c $< -o $@

$(TARGET): $(CPP_OBJS) $(JOLT_LIB)
	@mkdir -p $(CPP_BUILD_DIR)/bin
	@echo "Linking C++ native (ThinLTO)..."
	$(CXX) $(LDFLAGS) -o $(TARGET) $(CPP_OBJS) $(JOLT_LIB) -pthread $(NATIVE_FRAMEWORKS)

-include $(CPP_OBJS:.o=.d)

$(JOLT_WEB_LIB): Makefile $(JOLT_VERSION_FILE) $(EMSDK_STAMP)
	@command -v $(EMCMAKE) >/dev/null 2>&1 || { echo "Error: Emscripten emcmake not found. Activate/install emsdk first."; exit 1; }
	@echo "Building Jolt Physics for WebAssembly..."
	@mkdir -p $(JOLT_WEB_BUILD_DIR)
	$(EMCMAKE) cmake -S $(JOLT_DIR)/Build -B $(JOLT_WEB_BUILD_DIR) $(WEB_CMAKE_GEN) $(WEB_JOLT_CMAKE_FLAGS)
	cmake --build $(JOLT_WEB_BUILD_DIR) --target Jolt --parallel $(WEB_JOBS) $(if $(filter $(EMSDK_STAMP),$?),--clean-first)
	@touch $@

# C++ web (two-step): per-TU wasm objects, then the emcc -O3 wasm-opt link.
CPP_WEB_OBJ_DIR = $(WEB_BUILD_DIR)/cpp/obj
CPP_WEB_OBJS = $(addprefix $(CPP_WEB_OBJ_DIR)/,$(SRC_NAMES:.cpp=.o))

$(CPP_WEB_OBJ_DIR)/%.o: $(SRC_DIR)/%.cpp $(HIGHWAY_HEADER) Makefile $(EMSDK_STAMP)
	@command -v $(EMCXX) >/dev/null 2>&1 || { echo "Error: Emscripten em++ not found. Activate/install emsdk first."; exit 1; }
	@mkdir -p $(CPP_WEB_OBJ_DIR)
	$(EMCXX) $(WEB_CXXFLAGS) $(FLOAT_FLAGS) -MMD -MP -c $< -o $@

$(WEB_TARGET): $(CPP_WEB_OBJS) $(JOLT_WEB_LIB) $(ASSET_FILES) $(WEB_SHELL) Makefile
	@mkdir -p $(CPP_WEB_DIR)
	$(EMCXX) -o $(WEB_TARGET) $(CPP_WEB_OBJS) $(JOLT_WEB_LIB) $(WEB_LDFLAGS) $(WEB_PRELOADS) --shell-file $(WEB_SHELL)

-include $(CPP_WEB_OBJS:.o=.d)

# Zig wasm step 1: Zig emits optimized IR (-lc for the __main_argc_argv entry,
# pthreads, wasm features). Step 2 below lowers it with clang-23.
$(ZIG_WEB_BC): $(ZIG_SOURCES) $(EMSDK_STAMP)
	@command -v $(EMCXX) >/dev/null 2>&1 || { echo "Error: Emscripten not found (needed for the LLVM 23 backend + sysroot). Activate/install emsdk first."; exit 1; }
	@command -v $(ZIG) >/dev/null 2>&1 || [ -x $(ZIG) ] || { echo "Error: zig not found at $(ZIG)."; exit 1; }
	@mkdir -p $(ZIG_OBJ_WEB_DIR)
	@echo "Emitting Zig wasm LLVM IR ($(ZIG_OPT))..."
	cd $(ZIG_SRC_DIR) && $(abspath $(ZIG)) build-obj main.zig \
		-target wasm32-emscripten -mcpu=$(ZIG_WEB_MCPU) -O$(ZIG_OPT) \
		-lc -fno-single-threaded -fno-emit-bin \
		-femit-llvm-bc=$(abspath $(ZIG_WEB_BC)) \
		-I$(abspath $(EM_SYSROOT_INC)) \
		--cache-dir $(abspath $(ZIG_CACHE))/local \
		--global-cache-dir $(abspath $(ZIG_CACHE))/global

$(ZIG_WEB_OBJ): $(ZIG_WEB_BC) Makefile $(EMSDK_STAMP)
	@echo "Lowering Zig wasm IR with LLVM 23 (clang-23 -O3)..."
	$(EMCC) -c $(ZIG_WEB_BC) -o $(ZIG_WEB_OBJ) -O3 -pthread $(ZIG_WEB_LLVM23_FEATURES)

# Shared joltc wasm objects (used by the Zig and Odin web links).
$(JOLTC_WEB_DIR)/joltc.o: $(SRC_DIR)/joltc.cpp $(SRC_DIR)/joltc.h $(JOLT_VERSION_FILE) Makefile $(EMSDK_STAMP)
	@mkdir -p $(JOLTC_WEB_DIR)
	$(EMCXX) $(WEB_CXXFLAGS) -fno-rtti -fno-exceptions -c $(SRC_DIR)/joltc.cpp -o $@
$(JOLTC_WEB_DIR)/physics_setup.o: $(SRC_DIR)/physics_setup.cpp $(SRC_DIR)/physics_setup.h $(JOLT_VERSION_FILE) Makefile $(EMSDK_STAMP)
	@mkdir -p $(JOLTC_WEB_DIR)
	$(EMCXX) $(WEB_CXXFLAGS) -fno-rtti -fno-exceptions -c $(SRC_DIR)/physics_setup.cpp -o $@

$(ZIG_WEB_TARGET): $(ZIG_WEB_OBJ) $(JOLTC_WEB_OBJS) $(JOLT_WEB_LIB) $(ASSET_FILES) $(WEB_SHELL) $(WEB_JSLIB) Makefile
	@mkdir -p $(ZIG_WEB_DIR)
	$(EMCXX) -o $(ZIG_WEB_TARGET) \
		$(ZIG_WEB_OBJ) $(JOLTC_WEB_OBJS) $(JOLT_WEB_LIB) \
		$(WEB_LDFLAGS_ZIG) --js-library $(WEB_JSLIB) \
		$(WEB_PRELOADS) --shell-file $(WEB_SHELL)

$(WEB_BUILD_DIR)/index.html: $(WEB_INDEX)
	@mkdir -p $(WEB_BUILD_DIR)
	@cp $(WEB_INDEX) $@

web-cpp: $(WEB_TARGET) $(WEB_BUILD_DIR)/index.html
	@echo "C++ web build written to $(CPP_WEB_DIR)/"

web-zig: $(ZIG_WEB_TARGET) $(WEB_BUILD_DIR)/index.html
	@echo "Zig web build written to $(ZIG_WEB_DIR)/"

# $(call odin_ir,<ir-dir>,<out.ll>,<clang command>): collect Odin's IR with the data
# layout replaced by clang's own, the only one clang accepts. The two differ in
# alignments that depend on each side's LLVM version (wide vectors, f128); Odin's
# loads and stores carry explicit alignments, so they do not rely on the layout.
define odin_ir
	@layout="$$(echo | $(3) -x c -S -emit-llvm -o - - | grep '^target datalayout')"; \
	[ -n "$$layout" ] || { echo "Error: could not read clang's data layout."; exit 1; }; \
	sed "s/^target datalayout = .*/$$layout/" "$$(find $(1) -name '*.ll' | head -n 1)" > $(2)
endef

# Odin wasm: emit freestanding_wasm32 IR -> emcc lowers -> emcc link + joltc + Jolt.
$(ODIN_WEB_BC): $(ODIN_SOURCES) Makefile $(EMSDK_STAMP)
	@command -v $(EMCC) >/dev/null 2>&1 || { echo "Error: Emscripten not found. Activate/install emsdk first."; exit 1; }
	@command -v $(ODIN) >/dev/null 2>&1 || { echo "Error: odin not found. Install via brew install odin."; exit 1; }
	@rm -rf $(ODIN_OBJ_WEB_DIR)/ir && mkdir -p $(ODIN_OBJ_WEB_DIR)/ir
	@echo "Emitting Odin wasm LLVM IR ($(ODIN_WEB_OPT))..."
	$(ODIN) build $(ODIN_SRC_DIR) -target:freestanding_wasm32 -build-mode:llvm-ir \
		-out:$(ODIN_OBJ_WEB_DIR)/ir $(ODIN_WEB_OPT) -strict-target-features \
		-target-features:+atomics,+bulk-memory,+simd128,+nontrapping-fptoint,+sign-ext,+mutable-globals,+multivalue,+extended-const
	$(call odin_ir,$(ODIN_OBJ_WEB_DIR)/ir,$(ODIN_WEB_BC),$(EMCC) $(ODIN_WEB_LLVM_FEATURES))

$(ODIN_WEB_OBJ): $(ODIN_WEB_BC) Makefile $(EMSDK_STAMP)
	@echo "Lowering Odin wasm IR with emcc -O3..."
	$(EMCC) -c $(ODIN_WEB_BC) -o $(ODIN_WEB_OBJ) -O3 -pthread $(ODIN_WEB_LLVM_FEATURES)

$(ODIN_WEB_TARGET): $(ODIN_WEB_OBJ) $(JOLTC_WEB_OBJS) $(JOLT_WEB_LIB) $(ASSET_FILES) $(WEB_SHELL) $(WEB_JSLIB) Makefile
	@mkdir -p $(ODIN_WEB_DIR)
	$(EMCXX) -o $(ODIN_WEB_TARGET) \
		$(ODIN_WEB_OBJ) $(JOLTC_WEB_OBJS) $(JOLT_WEB_LIB) \
		$(WEB_LDFLAGS_ODIN) --js-library $(WEB_JSLIB) \
		$(WEB_PRELOADS) --shell-file $(WEB_SHELL)

web-odin: $(ODIN_WEB_TARGET) $(WEB_BUILD_DIR)/index.html
	@echo "Odin web build written to $(ODIN_WEB_DIR)/"

$(RUST_WEB_JS): $(RUST_SOURCES) $(JOLT_WEB_LIB) $(ASSET_FILES) $(WEB_JSLIB) $(WEB_SHELL) Makefile $(EMSDK_STAMP)
	@command -v $(CARGO) >/dev/null 2>&1 || { echo "Error: cargo not found. Install Rust (https://rustup.rs)."; exit 1; }
	@command -v $(EMCC) >/dev/null 2>&1 || { echo "Error: Emscripten not found. Activate/install emsdk first."; exit 1; }
	@rustup +nightly --version >/dev/null 2>&1 || { echo "Error: nightly Rust toolchain required for -Z build-std (rustup toolchain install nightly)."; exit 1; }
	@rustup +nightly target list --installed | grep -q wasm32-unknown-emscripten || rustup +nightly target add wasm32-unknown-emscripten
	@rustup component list --toolchain nightly-$(RUST_HOST) --installed | grep -q '^rust-src' || rustup component add rust-src --toolchain nightly-$(RUST_HOST)
	@rm -rf $(RUST_WEB_CARGO_DIR)
	@echo "Building Rust web (nightly build-std, wasm32-unknown-emscripten)..."
	cd $(RUST_SRC_DIR) && CARGO_TARGET_DIR=$(abspath $(RUST_WEB_CARGO_DIR)) CARGO_INCREMENTAL=0 \
		CC_wasm32_unknown_emscripten=$(EMCC) CXX_wasm32_unknown_emscripten=$(EMCXX) AR_wasm32_unknown_emscripten=$(EMAR) \
		RUSTFLAGS="$(RUST_WEB_RUSTFLAGS)" \
		$(CARGO) +nightly build -Z build-std=std,panic_abort --release --target wasm32-unknown-emscripten

$(RUST_WEB_TARGET): $(RUST_WEB_JS) $(WEB_SHELL)
	@mkdir -p $(RUST_WEB_DIR)
	@cp $(RUST_WEB_JS) $(RUST_WEB_DIR)/raster.js
	@cp $(RUST_WEB_OUT_DIR)/raster.wasm $(RUST_WEB_DIR)/raster.wasm
	@cp "$$(find $(RUST_WEB_OUT_DIR) -name raster.data | head -n 1)" $(RUST_WEB_DIR)/raster.data
	@sed 's#{{{ SCRIPT }}}#<script async type="text/javascript" src="raster.js"></script>#' $(WEB_SHELL) > $(RUST_WEB_TARGET)

web-rust: $(RUST_WEB_TARGET) $(WEB_BUILD_DIR)/index.html
	@echo "Rust web build written to $(RUST_WEB_DIR)/"

web: web-zig

web-all: web-cpp web-zig web-odin web-rust

# $(call make_app_bundle,<exe-path>,<app-path>). The quarantine strip matters:
# browser-downloaded asset BMPs carry com.apple.quarantine, which makes Launch
# Services refuse the signed bundle (AppKit aborts in _RegisterApplication).
define make_app_bundle
	@echo "Bundling $(2)..."
	@mkdir -p $(2)/Contents/MacOS $(2)/Contents/Resources
	@cp $(1) $(2)/Contents/MacOS/raster
	@cp $(INFO_PLIST) $(2)/Contents/Info.plist
	@if [ -f $(ICON_ICNS) ] && [ -s $(ICON_ICNS) ]; then cp $(ICON_ICNS) $(2)/Contents/Resources/icon.icns; fi
	@for a in $(ASSET_NAMES); do \
		if [ -f $(ASSET_DIR)/$$a ]; then cp $(ASSET_DIR)/$$a $(2)/Contents/Resources/$$a; \
		else echo "Error: $(ASSET_DIR)/$$a not found!"; exit 1; fi; \
	done
	@echo "APPL????" > $(2)/Contents/PkgInfo
	@xattr -dr com.apple.quarantine $(2) 2>/dev/null || true
	@codesign --force --deep --sign - $(2) >/dev/null 2>&1
	@touch $(2)
	@echo "  -> $(2)/Contents/MacOS/raster"
endef

# Bundles the clang-23 build so all ports share one codegen family. Apple-clang
# stays available: `make cpp-apple`, or `make app CPP_APP_BIN=$(TARGET)`.
CPP_APP_BIN ?= $(CPP_LLVM23_BIN)
$(APP_NAME): $(CPP_APP_BIN) $(INFO_PLIST) $(ICON_ICNS) $(ASSET_FILES)
	$(call make_app_bundle,$(CPP_APP_BIN),$(APP_NAME))

app: $(APP_NAME)

# --- Zig native build -------------------------------------------------------
# joltc archive, shared by the Zig and Odin native links.
$(JOLTC_LIB): $(SRC_DIR)/joltc.cpp $(SRC_DIR)/joltc.h $(SRC_DIR)/physics_setup.cpp $(SRC_DIR)/physics_setup.h $(JOLT_VERSION_FILE) $(MAC_CPU_STAMP)
	@echo "Building joltc wrapper..."
	@mkdir -p $(JOLTC_DIR)
	$(CXX) $(JOLTC_FLAGS) -c $(SRC_DIR)/joltc.cpp -o $(JOLTC_DIR)/joltc.o
	$(CXX) $(JOLTC_FLAGS) -c $(SRC_DIR)/physics_setup.cpp -o $(JOLTC_DIR)/physics_setup.o
	ar rcs $@ $(JOLTC_DIR)/joltc.o $(JOLTC_DIR)/physics_setup.o

# Zig native: emit IR (-lc -lc++ for the libc entry + Jolt's C++ runtime) ->
# clang-23 lowers -> link Jolt + joltc + Cocoa.
$(ZIG_NATIVE_BC): $(ZIG_SOURCES) $(MAC_CPU_STAMP)
	@command -v $(ZIG) >/dev/null 2>&1 || [ -x $(ZIG) ] || { echo "Error: zig not found at $(ZIG). Set ZIG=/path/to/zig."; exit 1; }
	@[ -x $(LLVM23_CLANG) ] || { echo "Error: LLVM 23 clang not found at $(LLVM23_CLANG). Activate/install emsdk first."; exit 1; }
	@mkdir -p $(ZIG_OBJ_DIR)
	@echo "Emitting Zig native LLVM IR ($(ZIG_OPT))..."
	cd $(ZIG_SRC_DIR) && $(abspath $(ZIG)) build-obj main.zig \
		-target aarch64-macos -mcpu=$(subst -,_,$(MAC_CPU)) -O$(ZIG_OPT) \
		-lc -lc++ -fno-emit-bin \
		-femit-llvm-bc=$(abspath $(ZIG_NATIVE_BC)) \
		--cache-dir $(abspath $(ZIG_CACHE))/local \
		--global-cache-dir $(abspath $(ZIG_CACHE))/global

$(ZIG_NATIVE_OBJ): $(ZIG_NATIVE_BC) Makefile $(EMSDK_STAMP) $(MAC_CPU_STAMP)
	@echo "Lowering Zig native IR with LLVM 23 (clang-23 -O3)..."
	$(LLVM23_CLANG) -target arm64-apple-macos -mcpu=$(MAC_CPU) -O3 \
		-isysroot $(MACOS_SDK) -c $(ZIG_NATIVE_BC) -o $(ZIG_NATIVE_OBJ)

$(ZIG_BIN): $(ZIG_NATIVE_OBJ) $(JOLT_LIB) $(JOLTC_LIB)
	@mkdir -p $(ZIG_BUILD_DIR)/bin
	@echo "Linking Zig native (LLVM 23)..."
	$(CXX) -o $(ZIG_BIN) $(ZIG_NATIVE_OBJ) $(JOLTC_LIB) $(JOLT_LIB) $(ZIG_NATIVE_FRAMEWORKS)

$(ZIG_APP): $(ZIG_BIN) $(INFO_PLIST) $(ICON_ICNS) $(ASSET_FILES)
	$(call make_app_bundle,$(ZIG_BIN),$(ZIG_APP))

zig-bin: $(ZIG_BIN)

zig: $(ZIG_APP)

# --- Odin native build ------------------------------------------------------
$(ODIN_NATIVE_OBJ): $(ODIN_SOURCES) $(MAC_CPU_STAMP)
	@command -v $(ODIN) >/dev/null 2>&1 || { echo "Error: odin not found. Install via brew install odin."; exit 1; }
	@mkdir -p $(ODIN_OBJ_DIR)
	@echo "Emitting Odin native object ($(ODIN_OPT) $(ODIN_MICROARCH))..."
	$(ODIN) build $(ODIN_SRC_DIR) -build-mode:obj -out:$(ODIN_NATIVE_OBJ) $(ODIN_OPT) $(ODIN_MICROARCH)

$(ODIN_BIN): $(ODIN_NATIVE_OBJ) $(JOLT_LIB) $(JOLTC_LIB)
	@mkdir -p $(ODIN_BUILD_DIR)/bin
	@echo "Linking Odin native..."
	$(CXX) -target arm64-apple-macos -isysroot $(MACOS_SDK) -O3 -mcpu=$(MAC_CPU) \
		-o $(ODIN_BIN) $(ODIN_NATIVE_OBJ) $(JOLTC_LIB) $(JOLT_LIB) \
		$(ODIN_NATIVE_FRAMEWORKS)

# --- Odin native via LLVM 23 (split IR interchange): Odin -o:speed IR, clang-23
# does the final NEON codegen. ~1% over Odin's own LLVM 22 backend. (llvm-ir
# emits into the ir/ scratch dir; see odin_ir.)
ODIN_LLVM23_DIR = $(ODIN_BUILD_DIR)/obj-llvm23
ODIN_LLVM23_BIN = $(ODIN_BUILD_DIR)/bin/raster-llvm23
ODIN_NATIVE_LL = $(ODIN_LLVM23_DIR)/swraster_native.ll

$(ODIN_NATIVE_LL): $(ODIN_SOURCES) Makefile $(EMSDK_STAMP) $(MAC_CPU_STAMP)
	@command -v $(ODIN) >/dev/null 2>&1 || { echo "Error: odin not found. Install via brew install odin."; exit 1; }
	@[ -x $(LLVM23_CLANG) ] || { echo "Error: LLVM 23 clang not found at $(LLVM23_CLANG). Activate/install emsdk first."; exit 1; }
	@rm -rf $(ODIN_LLVM23_DIR)/ir && mkdir -p $(ODIN_LLVM23_DIR)/ir
	@echo "Emitting Odin native LLVM IR ($(ODIN_OPT) $(ODIN_MICROARCH))..."
	$(ODIN) build $(ODIN_SRC_DIR) -build-mode:llvm-ir -out:$(ODIN_LLVM23_DIR)/ir $(ODIN_OPT) $(ODIN_MICROARCH)
	$(call odin_ir,$(ODIN_LLVM23_DIR)/ir,$(ODIN_NATIVE_LL),$(LLVM23_CLANG) -target arm64-apple-macos)

$(ODIN_LLVM23_DIR)/swraster_native.o: $(ODIN_NATIVE_LL)
	@echo "Lowering Odin native IR with LLVM 23 (clang-23 -O3 -mcpu=$(MAC_CPU))..."
	$(LLVM23_CLANG) -target arm64-apple-macos -isysroot $(MACOS_SDK) -O3 -mcpu=$(MAC_CPU) \
		-Wno-override-module -c $(ODIN_NATIVE_LL) -o $@

$(ODIN_LLVM23_BIN): $(ODIN_LLVM23_DIR)/swraster_native.o $(JOLT_LIB) $(JOLTC_LIB)
	@mkdir -p $(ODIN_BUILD_DIR)/bin
	@echo "Linking Odin native (LLVM 23)..."
	$(CXX) -target arm64-apple-macos -isysroot $(MACOS_SDK) -O3 \
		-o $(ODIN_LLVM23_BIN) $(ODIN_LLVM23_DIR)/swraster_native.o $(JOLTC_LIB) $(JOLT_LIB) \
		$(ODIN_NATIVE_FRAMEWORKS)

odin-llvm23: $(ODIN_LLVM23_BIN)

# Bundles the clang-23 split build. Stock backend: `make odin-bin`, or
# `make odin ODIN_APP_BIN=$(ODIN_BIN)`.
ODIN_APP_BIN ?= $(ODIN_LLVM23_BIN)
$(ODIN_APP): $(ODIN_APP_BIN) $(INFO_PLIST) $(ICON_ICNS) $(ASSET_FILES)
	$(call make_app_bundle,$(ODIN_APP_BIN),$(ODIN_APP))

odin-bin: $(ODIN_BIN)

odin: $(ODIN_APP)

# All four bundles — run before comparative benchmarks to avoid stale bundles.
apps: app zig odin rust

# --- Rust native build ------------------------------------------------------
# RUSTFLAGS replaces the rustflags in .cargo/config.toml, so target-cpu is repeated here.
$(RUST_CARGO_BIN): $(RUST_SOURCES) $(JOLT_LIB) Makefile $(MAC_CPU_STAMP)
	@command -v $(CARGO) >/dev/null 2>&1 || { echo "Error: cargo not found. Install Rust (https://rustup.rs)."; exit 1; }
	@echo "Building Rust (fresh non-incremental cargo --release) -> $(RUST_CARGO_DIR)..."
	cd $(RUST_SRC_DIR) && CARGO_TARGET_DIR=$(abspath $(RUST_CARGO_DIR)) CARGO_INCREMENTAL=0 MAC_CPU=$(MAC_CPU) RUSTFLAGS="-Ctarget-cpu=$(MAC_CPU) $(RUST_FLOAT_FLAGS)" $(CARGO) build --release
	@rm -rf $(RUST_CARGO_DIR)/release/incremental

$(RUST_BIN): $(RUST_CARGO_BIN)
	@mkdir -p $(RUST_BUILD_DIR)/bin
	@cp $(RUST_CARGO_BIN) $(RUST_BIN)
	@echo "  -> $(RUST_BIN)"

rust-bin: $(RUST_BIN)

# NSHighResolutionCapable=false: gives a logical-res surface the window server
# upscales (no per-frame CPU upscale), matching the IOSurface backends. Editing
# the plist breaks the signature, so re-sign after.
$(RUST_APP): $(RUST_BIN) $(INFO_PLIST) $(ICON_ICNS) $(ASSET_FILES)
	$(call make_app_bundle,$(RUST_BIN),$(RUST_APP))
	@plutil -replace NSHighResolutionCapable -bool false $(RUST_APP)/Contents/Info.plist
	@codesign --force --deep --sign - $(RUST_APP) >/dev/null 2>&1
	@echo "  -> NSHighResolutionCapable=false (logical-res surface, compositor-scaled)"

rust: $(RUST_APP)

# --- Windows (x86-64-v3 / FMA3) — platform scaffolding -----------------------
# Mirrors the apple layout under build/windows/. Path vars + the dir skeleton
# are in place now; the compile/link rules and the Win32 window/blit backend
# land in the Windows build phase. x86-64-v3 = SSE..AVX2 + FMA3 + BMI (prosumer;
# no AVX-512/Xeon). Built on Windows or cross-compiled where the toolchain allows.
WIN_DEPS_DIR  = $(WIN_DIR)/deps
WIN_JOLT_DIR  = $(WIN_DEPS_DIR)/jolt
WIN_JOLTC_DIR = $(WIN_DEPS_DIR)/joltc
WIN_CPP_DIR   = $(WIN_DIR)/cpp
WIN_ZIG_DIR   = $(WIN_DIR)/zig
WIN_ODIN_DIR  = $(WIN_DIR)/odin
WIN_RUST_DIR  = $(WIN_DIR)/rust
WIN_MARCH    ?= x86-64-v3

# Cross toolchain: zig ships mingw-w64 headers + libc, so `zig c++` cross-builds
# the whole Windows lane (port + Jolt + joltc) from macOS with no install, and
# `zig ar` archives. Runtime testing still needs Windows.
WIN_ZIG_TGT  = -target x86_64-windows-gnu -mcpu=$(subst -,_,$(WIN_MARCH))
WIN_CXX      = $(ZIG) c++ $(WIN_ZIG_TGT)
WIN_AR       = $(ZIG) ar
WIN_INC      = -I$(SRC_DIR) -I$(EIGEN_INC) -I$(JOLT_DIR) -I$(HIGHWAY_DIR)
# HWY_DISABLE_PCLMUL_AES: x86-64-v3 has AVX2 + FMA but not AES, and Highway will
# not select its AVX2 target without AES unless told it is unused. Without this
# the SIMD paths silently compile for SSSE3 (8 int16 lanes, no FMA).
HWY_X86_DEFS = -DHWY_DISABLE_PCLMUL_AES
WIN_DEFS     = $(HWY_X86_DEFS) -DNDEBUG -DJPH_PROFILE_ENABLED -DJPH_DEBUG_RENDERER -DJPH_OBJECT_STREAM -D_USE_MATH_DEFINES
# Same optimization set as the macOS CXXFLAGS (-O3 + vectorize/unroll). The app
# is a whole-program unity TU like the macOS clang-23 lane: ThinLTO through
# zig's lld on COFF loses the mingw libm objects (undefined frexpf at link).
WIN_CXXFLAGS = -std=c++17 -DNDEBUG -O3 -fomit-frame-pointer -fstrict-aliasing -funroll-loops -fvectorize -fslp-vectorize -finline-functions \
  -Wno-nullability-completeness $(WIN_INC) $(WIN_DEFS)
WIN_LIBS     = -lgdi32 -luser32

# App icon: assemble a multi-size .ico from the master PNG (scripts/make_ico.py,
# Pillow or sips), compile it to a COFF resource object, and link it into every
# lane. Windows uses the lowest-id ICON resource as the exe/taskbar icon. The
# macOS host compiles the .rc with llvm-windres; the Windows host wraps the .ico
# itself (scripts/ico_to_obj.py), so no LLVM install is needed there.
WINDRES      ?= /opt/homebrew/opt/llvm/bin/llvm-windres
WIN_ICO      = $(WIN_DIR)/icon.ico
WIN_ICON_RC  = $(ASSET_DIR)/win_icon.rc
WIN_ICON_OBJ = $(WIN_DIR)/icon.o
$(WIN_ICO): $(ICON_PNG) scripts/make_ico.py
	@mkdir -p $(WIN_DIR)
	@echo "Assembling Windows .ico from $(ICON_PNG)..."
	@$(PYTHON) scripts/make_ico.py $(ICON_PNG) $@
ifeq ($(HOST),windows)
$(WIN_ICON_OBJ): $(WIN_ICO) scripts/ico_to_obj.py
	$(PYTHON) scripts/ico_to_obj.py $(WIN_ICO) $@
else
$(WIN_ICON_OBJ): $(WIN_ICO) $(WIN_ICON_RC)
	@command -v $(WINDRES) >/dev/null 2>&1 || { echo "Error: llvm-windres not found at $(WINDRES) (brew install llvm)."; exit 1; }
	$(WINDRES) --target=pe-x86-64 -I $(WIN_DIR) -O coff -o $@ $(WIN_ICON_RC)
endif

# Materialize the empty platform skeleton (build/ is gitignored; regenerate any time).
windows-dirs:
	@mkdir -p $(WIN_JOLT_DIR) $(WIN_JOLTC_DIR) \
	          $(WIN_CPP_DIR)/obj $(WIN_CPP_DIR)/bin \
	          $(WIN_ZIG_DIR)/obj $(WIN_ZIG_DIR)/bin \
	          $(WIN_ODIN_DIR)/obj $(WIN_ODIN_DIR)/bin \
	          $(WIN_RUST_DIR)/cargo $(WIN_RUST_DIR)/bin
	@echo "Windows build skeleton ready under $(WIN_DIR)/"

# --- C++ Windows build (zig cross, x86-64-v3 / FMA3) -------------------------
WIN_CPP_BIN      = $(WIN_CPP_DIR)/bin/raster.exe
WIN_CPP_SOURCES  = $(SOURCES) $(SRC_DIR)/platform_win.cpp
WIN_JOLT_LIB     = $(WIN_JOLT_DIR)/libJolt.a
WIN_JOLTC_LIB    = $(WIN_JOLTC_DIR)/libjoltc.a

# Jolt: glob-compile its TUs with zig (parallel) and archive. Recipes run
# in /bin/sh so the find|xargs split is well-defined.
$(WIN_JOLT_LIB): $(JOLT_VERSION_FILE) Makefile
	@command -v $(ZIG) >/dev/null 2>&1 || [ -x $(ZIG) ] || { echo "Error: zig not found at $(ZIG)."; exit 1; }
	@mkdir -p $(WIN_JOLT_DIR)/obj
	@echo "Cross-compiling Jolt for Windows ($(WIN_MARCH))..."
	@find $(JOLT_DIR)/Jolt -name '*.cpp' -print0 | xargs -0 -P 8 -I{} sh -c \
	  '$(WIN_CXX) $(WIN_CXXFLAGS) -fno-rtti -fno-exceptions -c "$$1" -o "$(WIN_JOLT_DIR)/obj/$$(echo "$$1" | sed "s#[/.]#_#g").o"' _ {}
	$(WIN_AR) rcs $@ $(WIN_JOLT_DIR)/obj/*.o

$(WIN_JOLTC_LIB): $(SRC_DIR)/joltc.cpp $(SRC_DIR)/joltc.h $(SRC_DIR)/physics_setup.cpp $(SRC_DIR)/physics_setup.h $(JOLT_VERSION_FILE) Makefile
	@mkdir -p $(WIN_JOLTC_DIR)
	$(WIN_CXX) $(WIN_CXXFLAGS) -fno-rtti -fno-exceptions -c $(SRC_DIR)/joltc.cpp -o $(WIN_JOLTC_DIR)/joltc.o
	$(WIN_CXX) $(WIN_CXXFLAGS) -fno-rtti -fno-exceptions -c $(SRC_DIR)/physics_setup.cpp -o $(WIN_JOLTC_DIR)/physics_setup.o
	$(WIN_AR) rcs $@ $(WIN_JOLTC_DIR)/joltc.o $(WIN_JOLTC_DIR)/physics_setup.o

# Unity TU + link (physics_pipeline.cpp's set_physics_qos collides in unity ->
# own TU, as does the Win32 backend). -mwindows + explicit --subsystem,windows
# for a GUI (no console) app; mingw's libmingw32 bridges WinMain -> int main().
WIN_CPP_OBJS = $(addprefix $(WIN_CPP_DIR)/obj/,unity.o physics_pipeline.o platform_win.o)
$(WIN_CPP_BIN): $(WIN_CPP_SOURCES) $(CPP_HEADERS) $(WIN_JOLT_LIB) $(WIN_JOLTC_LIB) $(WIN_ICON_OBJ) $(HIGHWAY_HEADER) Makefile
	@mkdir -p $(WIN_CPP_DIR)/obj $(WIN_CPP_DIR)/bin
	@echo "Compiling swraster C++ for Windows ($(WIN_MARCH)), unity TU..."
	@for n in $(filter-out physics_pipeline.cpp,$(SRC_NAMES)); do echo "#include \"$$n\""; done > $(WIN_CPP_DIR)/obj/unity.cpp
	$(WIN_CXX) $(WIN_CXXFLAGS) $(FLOAT_FLAGS) -c $(WIN_CPP_DIR)/obj/unity.cpp -o $(WIN_CPP_DIR)/obj/unity.o
	$(WIN_CXX) $(WIN_CXXFLAGS) $(FLOAT_FLAGS) -c $(SRC_DIR)/physics_pipeline.cpp -o $(WIN_CPP_DIR)/obj/physics_pipeline.o
	$(WIN_CXX) $(WIN_CXXFLAGS) $(FLOAT_FLAGS) -c $(SRC_DIR)/platform_win.cpp -o $(WIN_CPP_DIR)/obj/platform_win.o
	@echo "Linking raster.exe..."
	$(WIN_CXX) -mwindows -Wl,--subsystem,windows -O3 -o $@ \
	  $(WIN_CPP_OBJS) $(WIN_ICON_OBJ) $(WIN_JOLTC_LIB) $(WIN_JOLT_LIB) $(WIN_LIBS)
	@echo "  -> $@"

windows-cpp: $(WIN_CPP_BIN)

# --- Zig Windows build (split codegen, x86-64-v3 / FMA3) ---------------------
# Zig emits IR, clang lowers it, zig c++ links (see LLVM23_CLANG above).
WIN_ZIG_BIN = $(WIN_ZIG_DIR)/bin/raster.exe
WIN_ZIG_BC  = $(WIN_ZIG_DIR)/obj/swraster_win.bc
WIN_ZIG_OBJ = $(WIN_ZIG_DIR)/obj/swraster_win.o
WIN_IR_LOWER = $(if $(X86_CLANG),$(X86_CLANG) --target=x86_64-w64-windows-gnu -march=$(WIN_MARCH),$(WIN_CXX))
$(WIN_ZIG_BIN): $(ZIG_SOURCES) $(WIN_JOLT_LIB) $(WIN_JOLTC_LIB) $(WIN_ICON_OBJ) Makefile $(EMSDK_STAMP)
	@command -v $(ZIG) >/dev/null 2>&1 || [ -x $(ZIG) ] || { echo "Error: zig not found at $(ZIG)."; exit 1; }
	@mkdir -p $(WIN_ZIG_DIR)/obj $(WIN_ZIG_DIR)/bin
	@echo "Emitting Zig LLVM IR for Windows ($(WIN_MARCH))..."
	cd $(ZIG_SRC_DIR) && $(abspath $(ZIG)) build-obj main.zig \
		$(WIN_ZIG_TGT) -O$(ZIG_OPT) \
		-lc -lc++ -fno-emit-bin \
		-femit-llvm-bc=$(abspath $(WIN_ZIG_BC)) \
		--cache-dir $(abspath $(ZIG_CACHE))/local --global-cache-dir $(abspath $(ZIG_CACHE))/global
	@echo "Lowering Zig IR with $(if $(X86_CLANG),emsdk clang,zig's bundled clang)..."
	$(WIN_IR_LOWER) -O3 -w -c $(WIN_ZIG_BC) -o $(WIN_ZIG_OBJ)
	$(WIN_CXX) -mwindows -Wl,--subsystem,windows -O3 -o $@ \
	  $(WIN_ZIG_OBJ) $(WIN_ICON_OBJ) $(WIN_JOLTC_LIB) $(WIN_JOLT_LIB) $(WIN_LIBS) -lntdll
	@echo "  -> $(WIN_ZIG_BIN)"

windows-zig: $(WIN_ZIG_BIN)

# --- Odin Windows build -----------------------------------------------------
# Same split as the Zig lane: Odin emits LLVM IR for windows_amd64, clang lowers
# it, and zig (mingw) links. -municode picks the crt startup that calls the
# `wmain` Odin emits. -lbcrypt/-lntdll satisfy the Odin runtime's
# BCryptGenRandom and Rtl* (wait-on-address) references.
WIN_ODIN_BIN = $(WIN_ODIN_DIR)/bin/raster.exe
WIN_ODIN_LL  = $(WIN_ODIN_DIR)/obj/swraster_win.ll
WIN_ODIN_OBJ = $(WIN_ODIN_DIR)/obj/swraster_win.o
WIN_ODIN_MARCH ?= -microarch:x86-64-v3
$(WIN_ODIN_BIN): $(ODIN_SOURCES) $(WIN_JOLT_LIB) $(WIN_JOLTC_LIB) $(WIN_ICON_OBJ) Makefile $(EMSDK_STAMP)
	@command -v $(ODIN) >/dev/null 2>&1 || { echo "Error: odin not found. Install via brew install odin."; exit 1; }
	@mkdir -p $(WIN_ODIN_DIR)/obj/ir $(WIN_ODIN_DIR)/bin
	@echo "Emitting Odin LLVM IR for Windows ($(ODIN_OPT) $(WIN_ODIN_MARCH))..."
	$(ODIN) build $(ODIN_SRC_DIR) -build-mode:llvm-ir -target:windows_amd64 \
		$(ODIN_OPT) $(WIN_ODIN_MARCH) -out:$(WIN_ODIN_DIR)/obj/ir
	@mv -f "$$(find $(WIN_ODIN_DIR)/obj/ir -name '*.ll' | head -n 1)" $(WIN_ODIN_LL)
	@echo "Lowering Odin IR with $(if $(X86_CLANG),emsdk clang,zig's bundled clang)..."
	$(WIN_IR_LOWER) -O3 -w -c $(WIN_ODIN_LL) -o $(WIN_ODIN_OBJ)
	@echo "Linking Odin raster.exe for Windows ($(WIN_MARCH))..."
	$(WIN_CXX) -municode -mwindows -Wl,--subsystem,windows -O2 -o $@ \
		$(WIN_ODIN_OBJ) $(ODIN_SRC_DIR)/win_fltused.c $(WIN_ICON_OBJ) \
		$(WIN_JOLTC_LIB) $(WIN_JOLT_LIB) $(WIN_LIBS) -lbcrypt -lntdll
	@echo "  -> $(WIN_ODIN_BIN)"

windows-odin: $(WIN_ODIN_BIN)

# --- Rust Windows build -----------------------------------------------------
# cargo cross-build to x86_64-pc-windows-gnu using zig as the linker driver, so
# the mingw CRT + libc++ (which the prebuilt Jolt/joltc archives need) stay
# consistent with the other Windows lanes. Raw Win32 backend (win_blit.rs), no winit.
# gnullvm = the LLVM-mingw flavor (clang/lld/libc++/compiler-rt), matching zig's
# toolchain — unlike gnu, which hardcodes a libgcc/libpthread.a GCC late-link set.
WIN_RUST_TARGET    = x86_64-pc-windows-gnullvm
WIN_RUST_BIN       = $(WIN_RUST_DIR)/bin/raster.exe
WIN_RUST_CARGO_DIR = $(WIN_RUST_DIR)/cargo
WIN_RUST_CARGO_BIN = $(WIN_RUST_CARGO_DIR)/$(WIN_RUST_TARGET)/release/raster.exe
# WIN_RUST_LINKER: scripts/zig-cc-win.sh (macOS) or .bat (Windows; see host block).
$(WIN_RUST_BIN): $(RUST_SOURCES) $(WIN_RUST_LINKER) $(WIN_JOLT_LIB) $(WIN_JOLTC_LIB) $(WIN_ICON_OBJ) Makefile
	@command -v $(CARGO) >/dev/null 2>&1 || { echo "Error: cargo not found. Install Rust (https://rustup.rs)."; exit 1; }
	@rustup target list --installed 2>/dev/null | grep -q $(WIN_RUST_TARGET) || { echo "Error: rust target $(WIN_RUST_TARGET) not installed (rustup target add $(WIN_RUST_TARGET))."; exit 1; }
	@mkdir -p $(WIN_RUST_DIR)/bin
	@echo "Cross-compiling Rust for Windows ($(WIN_MARCH))..."
	cd $(RUST_SRC_DIR) && CARGO_TARGET_DIR=$(abspath $(WIN_RUST_CARGO_DIR)) CARGO_INCREMENTAL=0 \
		ZIG=$(abspath $(ZIG)) ZIG_MCPU=$(subst -,_,$(WIN_MARCH)) \
		RUSTFLAGS="-Clinker=$(abspath $(WIN_RUST_LINKER)) -Ctarget-cpu=$(WIN_MARCH) $(RUST_FLOAT_FLAGS)" \
		$(CARGO) build --release --target $(WIN_RUST_TARGET)
	@cp $(WIN_RUST_CARGO_BIN) $(WIN_RUST_BIN)
	@echo "  -> $(WIN_RUST_BIN)"

windows-rust: $(WIN_RUST_BIN)

# All four Windows exes (the default goal on a Windows host).
windows-all: windows-cpp windows-zig windows-odin windows-rust

# --- Linux (x86-64-v3 / FMA3, X11) -------------------------------------------
# The same zig-driven lane as Windows, built on a Linux host: `zig c++` against
# an explicit x86_64-linux-gnu target compiles Jolt, joltc and the ports (so the
# codegen family matches the other lanes), with the system X11 headers and libs
# added after zig's own (-idirafter / -L). Backends are platform_linux.{cpp,zig,
# odin} and linux_blit.rs: an XImage the renderer fills, blitted with XPutImage.
LINUX_DIR       = $(BUILD_DIR)/linux
LINUX_DEPS_DIR  = $(LINUX_DIR)/deps
LINUX_JOLT_DIR  = $(LINUX_DEPS_DIR)/jolt
LINUX_JOLTC_DIR = $(LINUX_DEPS_DIR)/joltc
LINUX_CPP_DIR   = $(LINUX_DIR)/cpp
LINUX_ZIG_DIR   = $(LINUX_DIR)/zig
LINUX_ODIN_DIR  = $(LINUX_DIR)/odin
LINUX_RUST_DIR  = $(LINUX_DIR)/rust
LINUX_MARCH    ?= x86-64-v3
LINUX_SYS_INC  ?= /usr/include
LINUX_SYS_LIB  ?= /usr/lib/x86_64-linux-gnu

LINUX_ZIG_TGT  = -target x86_64-linux-gnu -mcpu=$(subst -,_,$(LINUX_MARCH))
LINUX_CXX      = $(ZIG) c++ $(LINUX_ZIG_TGT)
LINUX_AR       = $(ZIG) ar
LINUX_INC      = -I$(SRC_DIR) -I$(EIGEN_INC) -I$(JOLT_DIR) -I$(HIGHWAY_DIR) -idirafter $(LINUX_SYS_INC)
LINUX_DEFS     = $(HWY_X86_DEFS) -DNDEBUG -DJPH_PROFILE_ENABLED -DJPH_DEBUG_RENDERER -DJPH_OBJECT_STREAM
LINUX_CXXFLAGS = -std=c++17 -O3 -fomit-frame-pointer -fstrict-aliasing -funroll-loops -fvectorize -fslp-vectorize -finline-functions \
  -Wno-nullability-completeness $(LINUX_INC) $(LINUX_DEFS)
LINUX_LIBS     = -L$(LINUX_SYS_LIB) -lX11

LINUX_JOLT_LIB  = $(LINUX_JOLT_DIR)/libJolt.a
LINUX_JOLTC_LIB = $(LINUX_JOLTC_DIR)/libjoltc.a

$(LINUX_JOLT_LIB): $(JOLT_VERSION_FILE) Makefile
	@command -v $(ZIG) >/dev/null 2>&1 || [ -x $(ZIG) ] || { echo "Error: zig not found at $(ZIG)."; exit 1; }
	@mkdir -p $(LINUX_JOLT_DIR)/obj
	@echo "Compiling Jolt for Linux ($(LINUX_MARCH))..."
	@find $(JOLT_DIR)/Jolt -name '*.cpp' -print0 | xargs -0 -P 8 -I{} sh -c \
	  '$(LINUX_CXX) $(LINUX_CXXFLAGS) -fno-rtti -fno-exceptions -c "$$1" -o "$(LINUX_JOLT_DIR)/obj/$$(echo "$$1" | sed "s#[/.]#_#g").o"' _ {}
	$(LINUX_AR) rcs $@ $(LINUX_JOLT_DIR)/obj/*.o

$(LINUX_JOLTC_LIB): $(SRC_DIR)/joltc.cpp $(SRC_DIR)/joltc.h $(SRC_DIR)/physics_setup.cpp $(SRC_DIR)/physics_setup.h $(JOLT_VERSION_FILE) Makefile
	@mkdir -p $(LINUX_JOLTC_DIR)
	$(LINUX_CXX) $(LINUX_CXXFLAGS) -fno-rtti -fno-exceptions -c $(SRC_DIR)/joltc.cpp -o $(LINUX_JOLTC_DIR)/joltc.o
	$(LINUX_CXX) $(LINUX_CXXFLAGS) -fno-rtti -fno-exceptions -c $(SRC_DIR)/physics_setup.cpp -o $(LINUX_JOLTC_DIR)/physics_setup.o
	$(LINUX_AR) rcs $@ $(LINUX_JOLTC_DIR)/joltc.o $(LINUX_JOLTC_DIR)/physics_setup.o

# --- C++ Linux build (unity TU, like the Windows and macOS clang-23 lanes) ----
LINUX_CPP_BIN     = $(LINUX_CPP_DIR)/bin/raster
LINUX_CPP_SOURCES = $(SOURCES) $(SRC_DIR)/platform_linux.cpp
LINUX_CPP_OBJS    = $(addprefix $(LINUX_CPP_DIR)/obj/,unity.o physics_pipeline.o platform_linux.o)
$(LINUX_CPP_BIN): $(LINUX_CPP_SOURCES) $(CPP_HEADERS) $(LINUX_JOLT_LIB) $(LINUX_JOLTC_LIB) $(HIGHWAY_HEADER) Makefile
	@mkdir -p $(LINUX_CPP_DIR)/obj $(LINUX_CPP_DIR)/bin
	@echo "Compiling swraster C++ for Linux ($(LINUX_MARCH)), unity TU..."
	@for n in $(filter-out physics_pipeline.cpp,$(SRC_NAMES)); do echo "#include \"$$n\""; done > $(LINUX_CPP_DIR)/obj/unity.cpp
	$(LINUX_CXX) $(LINUX_CXXFLAGS) $(FLOAT_FLAGS) -c $(LINUX_CPP_DIR)/obj/unity.cpp -o $(LINUX_CPP_DIR)/obj/unity.o
	$(LINUX_CXX) $(LINUX_CXXFLAGS) $(FLOAT_FLAGS) -c $(SRC_DIR)/physics_pipeline.cpp -o $(LINUX_CPP_DIR)/obj/physics_pipeline.o
	$(LINUX_CXX) $(LINUX_CXXFLAGS) $(FLOAT_FLAGS) -c $(SRC_DIR)/platform_linux.cpp -o $(LINUX_CPP_DIR)/obj/platform_linux.o
	@echo "Linking raster..."
	$(LINUX_CXX) -O3 -o $@ $(LINUX_CPP_OBJS) $(LINUX_JOLTC_LIB) $(LINUX_JOLT_LIB) $(LINUX_LIBS) -lpthread
	@echo "  -> $@"

linux-cpp: $(LINUX_CPP_BIN)

# --- Zig Linux build (split codegen, like the Windows lane) -------------------
LINUX_ZIG_BIN = $(LINUX_ZIG_DIR)/bin/raster
LINUX_ZIG_BC  = $(LINUX_ZIG_DIR)/obj/swraster_linux.bc
LINUX_ZIG_OBJ = $(LINUX_ZIG_DIR)/obj/swraster_linux.o
LINUX_IR_LOWER = $(if $(X86_CLANG),$(X86_CLANG) --target=x86_64-linux-gnu -march=$(LINUX_MARCH),$(LINUX_CXX))
$(LINUX_ZIG_BIN): $(ZIG_SOURCES) $(LINUX_JOLT_LIB) $(LINUX_JOLTC_LIB) Makefile $(EMSDK_STAMP)
	@command -v $(ZIG) >/dev/null 2>&1 || [ -x $(ZIG) ] || { echo "Error: zig not found at $(ZIG)."; exit 1; }
	@mkdir -p $(LINUX_ZIG_DIR)/obj $(LINUX_ZIG_DIR)/bin
	@echo "Emitting Zig LLVM IR for Linux ($(LINUX_MARCH))..."
	cd $(ZIG_SRC_DIR) && $(abspath $(ZIG)) build-obj main.zig \
		$(LINUX_ZIG_TGT) -O$(ZIG_OPT) \
		-lc -lc++ -fno-emit-bin \
		-femit-llvm-bc=$(abspath $(LINUX_ZIG_BC)) \
		--cache-dir $(abspath $(ZIG_CACHE))/local --global-cache-dir $(abspath $(ZIG_CACHE))/global
	@echo "Lowering Zig IR with $(if $(X86_CLANG),emsdk clang,zig's bundled clang)..."
	$(LINUX_IR_LOWER) -O3 -w -c $(LINUX_ZIG_BC) -o $(LINUX_ZIG_OBJ)
	$(LINUX_CXX) -O3 -o $@ $(LINUX_ZIG_OBJ) $(LINUX_JOLTC_LIB) $(LINUX_JOLT_LIB) $(LINUX_LIBS) -lm -lpthread
	@echo "  -> $(LINUX_ZIG_BIN)"

linux-zig: $(LINUX_ZIG_BIN)

# --- Odin Linux build --------------------------------------------------------
# Emit IR, lower it with clang and link with zig, as the Windows lane does.
LINUX_ODIN_BIN = $(LINUX_ODIN_DIR)/bin/raster
LINUX_ODIN_LL  = $(LINUX_ODIN_DIR)/obj/swraster_linux.ll
LINUX_ODIN_OBJ = $(LINUX_ODIN_DIR)/obj/swraster_linux.o
LINUX_ODIN_MARCH ?= -microarch:x86-64-v3
$(LINUX_ODIN_BIN): $(ODIN_SOURCES) $(LINUX_JOLT_LIB) $(LINUX_JOLTC_LIB) Makefile $(EMSDK_STAMP)
	@command -v $(ODIN) >/dev/null 2>&1 || [ -x $(ODIN) ] || { echo "Error: odin not found at $(ODIN)."; exit 1; }
	@mkdir -p $(LINUX_ODIN_DIR)/obj/ir $(LINUX_ODIN_DIR)/bin
	@echo "Emitting Odin LLVM IR for Linux ($(ODIN_OPT) $(LINUX_ODIN_MARCH))..."
	$(ODIN) build $(ODIN_SRC_DIR) -build-mode:llvm-ir -target:linux_amd64 \
		$(ODIN_OPT) $(LINUX_ODIN_MARCH) -out:$(LINUX_ODIN_DIR)/obj/ir
	@mv -f "$$(find $(LINUX_ODIN_DIR)/obj/ir -name '*.ll' | head -n 1)" $(LINUX_ODIN_LL)
	@echo "Lowering Odin IR with $(if $(X86_CLANG),emsdk clang,zig's bundled clang)..."
	$(LINUX_IR_LOWER) -O3 -w -c $(LINUX_ODIN_LL) -o $(LINUX_ODIN_OBJ)
	@echo "Linking Odin raster for Linux ($(LINUX_MARCH))..."
	$(LINUX_CXX) -O3 -o $@ $(LINUX_ODIN_OBJ) $(LINUX_JOLTC_LIB) $(LINUX_JOLT_LIB) $(LINUX_LIBS) -lm -lpthread
	@echo "  -> $(LINUX_ODIN_BIN)"

linux-odin: $(LINUX_ODIN_BIN)

# --- Rust Linux build --------------------------------------------------------
# cargo build for the host target with zig cc as the linker driver (scripts/
# zig-cc-linux.sh), so libc++ and the prebuilt archives resolve as in the other
# lanes. Raw Xlib backend (linux_blit.rs), no winit.
LINUX_RUST_TARGET    = x86_64-unknown-linux-gnu
LINUX_RUST_BIN       = $(LINUX_RUST_DIR)/bin/raster
LINUX_RUST_CARGO_DIR = $(LINUX_RUST_DIR)/cargo
LINUX_RUST_CARGO_BIN = $(LINUX_RUST_CARGO_DIR)/$(LINUX_RUST_TARGET)/release/raster
LINUX_RUST_LINKER    = scripts/zig-cc-linux.sh
$(LINUX_RUST_BIN): $(RUST_SOURCES) $(LINUX_RUST_LINKER) $(LINUX_JOLT_LIB) $(LINUX_JOLTC_LIB) Makefile
	@command -v $(CARGO) >/dev/null 2>&1 || { echo "Error: cargo not found. Install Rust (https://rustup.rs)."; exit 1; }
	@mkdir -p $(LINUX_RUST_DIR)/bin
	@echo "Compiling Rust for Linux ($(LINUX_MARCH))..."
	cd $(RUST_SRC_DIR) && CARGO_TARGET_DIR=$(abspath $(LINUX_RUST_CARGO_DIR)) CARGO_INCREMENTAL=0 \
		ZIG=$(abspath $(ZIG)) ZIG_MCPU=$(subst -,_,$(LINUX_MARCH)) ZIG_LIBDIR=$(LINUX_SYS_LIB) \
		RUSTFLAGS="-Clinker=$(abspath $(LINUX_RUST_LINKER)) -Ctarget-cpu=$(LINUX_MARCH) $(RUST_FLOAT_FLAGS)" \
		$(CARGO) build --release --target $(LINUX_RUST_TARGET)
	@cp $(LINUX_RUST_CARGO_BIN) $(LINUX_RUST_BIN)
	@echo "  -> $(LINUX_RUST_BIN)"

linux-rust: $(LINUX_RUST_BIN)

# All four Linux binaries (the default goal on a Linux host).
linux-all: linux-cpp linux-zig linux-odin linux-rust

clean-linux:
	rm -rf $(LINUX_DIR)

clean:
	rm -rf $(BUILD_DIR)

clean-deps:
	rm -rf $(DEPS_DIR)

clean-cpp:
	rm -rf $(CPP_BUILD_DIR)

clean-zig:
	rm -rf $(ZIG_BUILD_DIR)

clean-odin:
	rm -rf $(ODIN_BUILD_DIR)

clean-web:
	rm -rf $(WEB_BUILD_DIR)

clean-rust:
	rm -rf $(RUST_BUILD_DIR)

rebuild-cpp:
	$(MAKE) clean-cpp
	$(MAKE) app

rebuild-zig:
	$(MAKE) clean-zig
	$(MAKE) zig

rebuild-odin:
	$(MAKE) clean-odin
	$(MAKE) odin

rebuild-rust:
	$(MAKE) clean-rust
	$(MAKE) rust

.PHONY: apps cpp-llvm23 cpp-apple odin-llvm23 clean clean-deps clean-cpp clean-zig clean-odin clean-web clean-rust clean-linux rebuild-cpp rebuild-zig rebuild-odin rebuild-rust app all web web-cpp web-zig web-odin web-rust web-all zig zig-bin odin odin-bin rust rust-bin windows-dirs windows-cpp windows-zig windows-odin windows-rust windows-all linux-cpp linux-zig linux-odin linux-rust linux-all

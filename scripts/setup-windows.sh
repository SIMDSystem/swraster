#!/bin/sh
# Windows host bootstrap: vendors every toolchain the windows-* and web-* lanes
# need under tools/ (gitignored, mirroring the macOS host's vendored zig), and
# installs Rust per-user via rustup. Run from Git Bash at the repo root:
#
#   sh scripts/setup-windows.sh
#
# No admin rights and no Visual Studio required. Idempotent: each step is
# skipped when its tool is already present. Afterwards:
#
#   export PATH="$PWD/tools/make/bin:$PATH"
#   make windows-all      # build/windows/<lang>/bin/raster.exe
#   make web-all          # build/web/<lang>/
set -e

# Zig nightly, plus the release to fall back on if ziglang.org has dropped it
# (src/zig and the Makefile accept either).
ZIG_VERSION=0.18.0-dev.2038+a539e62dd
ZIG_SHA256=d21f32230b7c45851cea551061900820b9f5d9dff00dcd638b7e48883cf564dd
ZIG_FALLBACK_VERSION=0.16.0
ZIG_FALLBACK_SHA256=68659eb5f1e4eb1437a722f1dd889c5a322c9954607f5edcf337bc3684a75a7e
ODIN_RELEASE=dev-2026-12a
ODIN_ASSET=$ODIN_RELEASE-christmas # the name its downloads carry
EIGEN_VERSION=5.0.1
MAKE_VERSION=4.4.1
CMAKE_VERSION=4.4.3
NINJA_VERSION=1.13.2
EMSDK_VERSION=${EMSDK_VERSION:-latest}

cd "$(dirname "$0")/.."
mkdir -p tools/dl
DL=tools/dl

fetch() { # fetch <url> <out>
	[ -s "$2" ] || { echo "  downloading $(basename "$2")..."; curl -sSL -o "$2" "$1"; }
}

# --- zig ---------------------------------------------------------------------
get_zig() { # get_zig <version> <sha256> <url dir>; sets ZIG_DIR
	ZIG_DIR=tools/zig-toolchain/zig-x86_64-windows-$1
	[ -x "$ZIG_DIR/zig.exe" ] && return 0
	echo "zig $1"
	ZIG_AR="$DL/zig-x86_64-windows-$1.zip"
	curl -fsSL -o "$ZIG_AR" "$3/zig-x86_64-windows-$1.zip" || { rm -f "$ZIG_AR"; return 1; }
	echo "$2 *$ZIG_AR" | sha256sum -c - >/dev/null || { rm -f "$ZIG_AR"; return 1; }
	mkdir -p tools/zig-toolchain
	unzip -qo "$ZIG_AR" -d tools/zig-toolchain
}
get_zig "$ZIG_VERSION" "$ZIG_SHA256" https://ziglang.org/builds || {
	echo "  zig $ZIG_VERSION is not available; using $ZIG_FALLBACK_VERSION"
	get_zig "$ZIG_FALLBACK_VERSION" "$ZIG_FALLBACK_SHA256" "https://ziglang.org/download/$ZIG_FALLBACK_VERSION"
}
"$ZIG_DIR/zig.exe" version

# --- odin (nightly release; the Windows zip nests everything under dist/) ---
if ! tools/odin/odin.exe version 2>/dev/null | grep -q "${ODIN_RELEASE%[a-z]}"; then # missing or older
	echo "odin $ODIN_RELEASE"
	fetch "https://github.com/odin-lang/Odin/releases/download/$ODIN_RELEASE/odin-windows-amd64-$ODIN_ASSET.zip" "$DL/odin-$ODIN_RELEASE.zip"
	rm -rf tools/odin && mkdir -p tools/odin
	unzip -qo "$DL/odin-$ODIN_RELEASE.zip" -d tools/odin
	if [ -d tools/odin/dist ]; then mv tools/odin/dist/* tools/odin/ && rmdir tools/odin/dist; fi
fi
tools/odin/odin.exe version

# --- eigen (header-only; Homebrew's /opt/homebrew/include/eigen3 on macOS) ---
if [ ! -f tools/eigen/Eigen/Dense ]; then
	echo "eigen $EIGEN_VERSION"
	fetch "https://gitlab.com/libeigen/eigen/-/archive/$EIGEN_VERSION/eigen-$EIGEN_VERSION.tar.gz" "$DL/eigen.tar.gz"
	rm -rf tools/eigen "tools/eigen-$EIGEN_VERSION"
	tar xzf "$DL/eigen.tar.gz" -C tools && mv "tools/eigen-$EIGEN_VERSION" tools/eigen
fi

# --- GNU make (ezwinports native build; runs recipes under Git's sh) ---------
if [ ! -x tools/make/bin/make.exe ]; then
	echo "make $MAKE_VERSION"
	fetch "https://sourceforge.net/projects/ezwinports/files/make-$MAKE_VERSION-without-guile-w32-bin.zip/download" "$DL/make.zip"
	mkdir -p tools/make && unzip -qo "$DL/make.zip" -d tools/make
fi
tools/make/bin/make.exe --version | head -1

# --- cmake + ninja (Jolt's wasm build; no Visual Studio generator here) ------
if [ ! -x tools/cmake/bin/cmake.exe ]; then
	echo "cmake $CMAKE_VERSION"
	fetch "https://github.com/Kitware/CMake/releases/download/v$CMAKE_VERSION/cmake-$CMAKE_VERSION-windows-x86_64.zip" "$DL/cmake.zip"
	rm -rf tools/cmake "tools/cmake-$CMAKE_VERSION-windows-x86_64"
	unzip -qo "$DL/cmake.zip" -d tools && mv "tools/cmake-$CMAKE_VERSION-windows-x86_64" tools/cmake
fi
tools/cmake/bin/cmake.exe --version | head -1
if [ ! -x tools/ninja/ninja.exe ]; then
	echo "ninja $NINJA_VERSION"
	fetch "https://github.com/ninja-build/ninja/releases/download/v$NINJA_VERSION/ninja-win.zip" "$DL/ninja.zip"
	mkdir -p tools/ninja && unzip -qo "$DL/ninja.zip" -d tools/ninja
fi
echo "ninja $(tools/ninja/ninja.exe --version)"

# --- emscripten (web lanes + the LLVM backend the split Zig/Odin lanes use) --
if [ ! -d tools/emsdk ]; then
	echo "emsdk"
	git clone -q --depth 1 https://github.com/emscripten-core/emsdk.git tools/emsdk
fi
if [ ! -x tools/emsdk/upstream/emscripten/emcc.exe ]; then
	(cd tools/emsdk && ./emsdk install "$EMSDK_VERSION" && ./emsdk activate "$EMSDK_VERSION")
fi
tools/emsdk/upstream/bin/clang.exe --version | head -1

# --- Rust: gnu host (self-contained mingw, links build scripts without VS), --
# stable for the Windows lane, nightly + rust-src for the web lane's build-std.
CARGO_BIN="$USERPROFILE/.cargo/bin"
if [ ! -x "$CARGO_BIN/rustup.exe" ]; then
	echo "rustup"
	fetch https://static.rust-lang.org/rustup/dist/x86_64-pc-windows-gnu/rustup-init.exe "$DL/rustup-init.exe"
	"$DL/rustup-init.exe" -y --no-modify-path --default-host x86_64-pc-windows-gnu \
		--default-toolchain stable --profile minimal
fi
export PATH="$CARGO_BIN:$PATH"
rustup toolchain list | grep -q '^nightly-' || rustup toolchain install nightly --profile minimal -c rust-src
rustup target list --installed | grep -q x86_64-pc-windows-gnullvm || rustup target add x86_64-pc-windows-gnullvm
rustup +nightly target list --installed | grep -q wasm32-unknown-emscripten || rustup +nightly target add wasm32-unknown-emscripten
rustc -vV | sed -n '1p;/^host/p'

# --- Pillow: scripts/make_ico.py resizes the app icon with it off-macOS ------
python -c 'import PIL' 2>/dev/null || python -m pip install --user -q Pillow
echo "Pillow $(python -c 'import PIL; print(PIL.__version__)')"

echo
echo "Windows toolchain ready. Next:"
echo "  export PATH=\"\$PWD/tools/make/bin:\$PATH\""
echo "  make windows-all && make web-all"

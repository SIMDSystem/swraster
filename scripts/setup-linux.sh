#!/bin/sh
# Linux host bootstrap (x86-64; tested on Ubuntu 22.04 under WSL2/WSLg): vendors
# the toolchains the linux-* lanes need under tools/ (gitignored, like the
# other hosts) and installs Rust per-user via rustup. Run at the repo root:
#
#   sh scripts/setup-linux.sh
#   make            # = make linux-all -> build/linux/<lang>/bin/raster
#
# Needs only the distro's X11 development headers (libx11-dev) and python3;
# no system C/C++ compiler is used (zig builds everything). Idempotent.
set -e

# Zig nightly, plus the release to fall back on if ziglang.org has dropped it
# (src/zig and the Makefile accept either).
ZIG_VERSION=0.18.0-dev.2038+a539e62dd
ZIG_SHA256=9e2fa13d06ae1b3d8b96bbd35fdb56b9bcac554d3b0dfaa82c5305ede2e09e4e
ZIG_FALLBACK_VERSION=0.16.0
ZIG_FALLBACK_SHA256=70e49664a74374b48b51e6f3fdfbf437f6395d42509050588bd49abe52ba3d00
ODIN_RELEASE=dev-2026-12a
ODIN_ASSET=$ODIN_RELEASE-christmas # the name its downloads carry
EIGEN_VERSION=5.0.1

cd "$(dirname "$0")/.."
mkdir -p tools/dl
DL=tools/dl

fetch() { # fetch <url> <out>
	[ -s "$2" ] || { echo "  downloading $(basename "$2")..."; curl -sSL -o "$2" "$1"; }
}

# --- X11 headers (the only system dependency) -------------------------------
[ -f /usr/include/X11/Xlib.h ] || { echo "Error: X11 headers missing (Debian/Ubuntu: sudo apt install libx11-dev)"; exit 1; }

# --- zig ---------------------------------------------------------------------
get_zig() { # get_zig <version> <sha256> <url dir>; sets ZIG_DIR
	ZIG_DIR=tools/zig-toolchain/zig-x86_64-linux-$1
	[ -x "$ZIG_DIR/zig" ] && return 0
	echo "zig $1"
	ZIG_AR="$DL/zig-x86_64-linux-$1.tar.xz"
	curl -fsSL -o "$ZIG_AR" "$3/zig-x86_64-linux-$1.tar.xz" || { rm -f "$ZIG_AR"; return 1; }
	echo "$2  $ZIG_AR" | sha256sum -c - >/dev/null || { rm -f "$ZIG_AR"; return 1; }
	mkdir -p tools/zig-toolchain
	tar xJf "$ZIG_AR" -C tools/zig-toolchain
}
get_zig "$ZIG_VERSION" "$ZIG_SHA256" https://ziglang.org/builds || {
	echo "  zig $ZIG_VERSION is not available; using $ZIG_FALLBACK_VERSION"
	get_zig "$ZIG_FALLBACK_VERSION" "$ZIG_FALLBACK_SHA256" "https://ziglang.org/download/$ZIG_FALLBACK_VERSION"
}
"$ZIG_DIR/zig" version

# --- odin (nightly release; tools/odin is the Windows one) -------------------
if ! tools/odin-linux/odin version 2>/dev/null | grep -q "${ODIN_RELEASE%[a-z]}"; then # missing or older
	echo "odin $ODIN_RELEASE"
	fetch "https://github.com/odin-lang/Odin/releases/download/$ODIN_RELEASE/odin-linux-amd64-$ODIN_ASSET.tar.gz" "$DL/odin-linux-$ODIN_RELEASE.tar.gz"
	rm -rf tools/odin-linux && mkdir -p tools/odin-linux
	tar xzf "$DL/odin-linux-$ODIN_RELEASE.tar.gz" -C tools/odin-linux --strip-components=1
fi
tools/odin-linux/odin version

# --- eigen (header-only; shared with the Windows host) -----------------------
if [ ! -f tools/eigen/Eigen/Dense ]; then
	echo "eigen $EIGEN_VERSION"
	fetch "https://gitlab.com/libeigen/eigen/-/archive/$EIGEN_VERSION/eigen-$EIGEN_VERSION.tar.gz" "$DL/eigen.tar.gz"
	rm -rf tools/eigen "tools/eigen-$EIGEN_VERSION"
	tar xzf "$DL/eigen.tar.gz" -C tools && mv "tools/eigen-$EIGEN_VERSION" tools/eigen
fi

# --- Rust (stable; the Linux lane links through zig cc) ----------------------
if [ ! -x "$HOME/.cargo/bin/rustup" ]; then
	echo "rustup"
	curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --no-modify-path --profile minimal --default-toolchain stable
fi
"$HOME/.cargo/bin/rustc" -vV | sed -n '1p;/^host/p'

echo
echo "Linux toolchain ready. Next: make   (or make linux-cpp | linux-zig | linux-odin | linux-rust)"

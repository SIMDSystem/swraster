#!/bin/sh
# Rust linker shim for the x86_64-unknown-linux-gnu target: drive the link
# through `zig cc` so the zig-built Jolt/joltc archives (libc++ ABI) and zig's
# own libc++ resolve, matching the C++/Zig/Odin Linux lanes. rustc emits gcc's
# runtime set (-lgcc_s for unwinding); zig's compiler-rt covers libgcc and its
# libunwind replaces libgcc_s. ZIG, ZIG_MCPU and ZIG_LIBDIR (the system lib dir
# holding libX11) come from the Makefile recipe environment.
saved=$#
i=0
while [ $i -lt $saved ]; do
	a=$1
	shift
	case "$a" in
	-lgcc_s | -lgcc) : ;;
	*) set -- "$@" "$a" ;;
	esac
	i=$((i + 1))
done
exec "$ZIG" cc -target x86_64-linux-gnu -mcpu="${ZIG_MCPU:-x86_64_v3}" \
	${ZIG_LIBDIR:+-L"$ZIG_LIBDIR"} "$@" -lunwind

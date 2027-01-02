#!/usr/bin/env python3
# Wrap a Windows .ico in an x86-64 COFF object that links as the app icon: what a
# resource compiler makes of `1 ICON "icon.ico"`. Zig dropped its own (`zig rc`) in 0.17.
import struct
import sys

RT_ICON, RT_GROUP_ICON = 3, 14
LANG_EN_US = 0x409
SUBDIR = 0x80000000  # high bit of a directory entry: points at another directory


def directory(entries):
    return struct.pack("<IIHHHH", 0, 0, 0, 0, 0, len(entries)) + b"".join(
        struct.pack("<II", ident, offset) for ident, offset in entries)


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: ico_to_obj.py <in.ico> <out.o>")
    with open(sys.argv[1], "rb") as f:
        ico = f.read()

    # The group lists the images like the .ico header does, but by resource ID, not offset.
    count = struct.unpack_from("<HHH", ico)[2]
    group = ico[:6]
    resources = []  # (type, id, data), in the ascending order the format requires
    for i in range(count):
        entry = ico[6 + 16 * i:22 + 16 * i]
        size, offset = struct.unpack_from("<II", entry, 8)
        group += entry[:12] + struct.pack("<H", i + 1)
        resources.append((RT_ICON, i + 1, ico[offset:offset + size]))
    resources.append((RT_GROUP_ICON, 1, group))

    # .rsrc: type -> ID -> language directories, then the data entries, then the data.
    types = [RT_ICON, RT_GROUP_ICON]
    ids_at = 16 + 8 * len(types)
    langs_at = ids_at + 16 * len(types) + 8 * len(resources)
    entries_at = langs_at + 24 * len(resources)
    data_at = entries_at + 16 * len(resources)

    root, ids, first = [], b"", 0
    for t in types:
        root.append((t, SUBDIR | (ids_at + len(ids))))
        n = sum(r[0] == t for r in resources)
        ids += directory([(resources[k][1], SUBDIR | (langs_at + 24 * k)) for k in range(first, first + n)])
        first += n
    langs, entries, data, relocs = b"", b"", b"", b""
    for k, (_, _, blob) in enumerate(resources):
        entry_at = entries_at + 16 * k
        langs += directory([(LANG_EN_US, entry_at)])
        entries += struct.pack("<IIII", data_at + len(data), len(blob), 0, 0)
        relocs += struct.pack("<IIH", entry_at, 0, 3)  # IMAGE_REL_AMD64_ADDR32NB: make it an RVA
        data += blob + bytes(-len(blob) % 8)
    rsrc = directory(root) + ids + langs + entries + data

    raw_at = 20 + 40
    relocs_at = raw_at + len(rsrc)
    header = struct.pack("<HHIIIHH", 0x8664, 1, 0, relocs_at + len(relocs), 1, 0, 0)
    section = struct.pack("<8sIIIIIIHHI", b".rsrc", 0, 0, len(rsrc), raw_at, relocs_at, 0,
                          len(resources), 0, 0x40300040)  # initialized data, readable, align 4
    symbol = struct.pack("<8sIhHBB", b".rsrc", 0, 1, 0, 3, 0)  # static, for the relocations
    with open(sys.argv[2], "wb") as f:
        f.write(header + section + rsrc + relocs + symbol + struct.pack("<I", 4))


if __name__ == "__main__":
    main()

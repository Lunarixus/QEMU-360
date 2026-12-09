#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-or-later
#
# Build xenos-replay from the emulator's own renderer sources (no QEMU build
# needed).  Output: ./xenos-replay
set -e
here="$(cd "$(dirname "$0")" && pwd)"
cd "$here"                  # relative paths: the tree may contain spaces
here=.
ppc=../../hw/ppc
cflags="${OPT:--O2} -g -std=gnu11 -fno-common -fno-strict-aliasing -fwrapv"
cflags="$cflags -ftrivial-auto-var-init=zero -Wno-c23-extensions"
cflags="$cflags -Ishim -I$ppc $(pkg-config --cflags glib-2.0)"
clang $cflags -c "$ppc/xenos_gpu.c" -o "$here/xenos_gpu.o"
clang $cflags -c "$ppc/xenos_translate.c" -o "$here/xenos_translate.o"
clang $cflags -x objective-c -c "$ppc/xenos_metal.m" -o "$here/xenos_metal.o"
clang $cflags -c "$here/replay.c" -o "$here/replay.o"
clang ./*.o -o "$here/xenos-replay" $(pkg-config --libs glib-2.0) -lz \
    -framework Metal -framework Foundation -framework QuartzCore
# object files are kept: macOS keeps the debug info in them
echo "built $here/xenos-replay"

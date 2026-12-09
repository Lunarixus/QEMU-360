#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-or-later
#
# Package QEMU binaries for macOS with the non-system libraries they link
# (Homebrew), so the result runs without Homebrew installed.
#
#   bundle-macos.sh <build dir> <output dir> <binary>...
#
# Binaries go to <output dir>/bin, libraries to <output dir>/lib; install
# names are rewritten to @executable_path/../lib and @loader_path, and
# everything is re-signed ad hoc (qemu-system-* with QEMU's entitlements).
set -eu

build=$1; out=$2; shift 2
src=$(cd "$(dirname "$0")/../.." && pwd)
mkdir -p "$out/bin" "$out/lib"

# non-system dylibs a Mach-O file links against
deps() {
    otool -L "$1" | tail -n +2 | awk '{print $1}' |
        grep -v -E '^(/usr/lib/|/System/|@)' || true
}

queue=""
for b in "$@"; do
    cp "$build/$b" "$out/bin/$b"
    chmod u+w "$out/bin/$b"
    queue="$queue $out/bin/$b"
done

# copy dependencies transitively
while [ -n "$queue" ]; do
    set -- $queue; f=$1; shift; queue="$*"
    for d in $(deps "$f"); do
        real=$(realpath "$d")
        name=$(basename "$d")
        if [ ! -f "$out/lib/$name" ]; then
            cp "$real" "$out/lib/$name"
            chmod u+w "$out/lib/$name"
            queue="$queue $out/lib/$name"
        fi
    done
done

# rewrite install names
for f in "$out"/bin/* "$out"/lib/*; do
    case $f in
    "$out"/bin/*) prefix=@executable_path/../lib ;;
    *) prefix=@loader_path
       install_name_tool -id "@rpath/$(basename "$f")" "$f" 2>/dev/null ;;
    esac
    for d in $(deps "$f"); do
        install_name_tool -change "$d" "$prefix/$(basename "$d")" "$f" \
            2>/dev/null
    done
done

# re-sign: install_name_tool invalidates the signatures
for f in "$out"/lib/*; do
    codesign --force --sign - "$f"
done
for f in "$out"/bin/*; do
    case $(basename "$f") in
    qemu-system-*)
        codesign --force --sign - \
            --entitlements "$src/accel/hvf/entitlements.plist" "$f" ;;
    *)  codesign --force --sign - "$f" ;;
    esac
done

# nothing may still point into Homebrew
left=$(for f in "$out"/bin/* "$out"/lib/*; do deps "$f"; done)
if [ -n "$left" ]; then
    echo "unbundled dependencies left:" >&2
    echo "$left" >&2
    exit 1
fi

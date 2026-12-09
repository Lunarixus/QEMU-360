# QEMU-360

QEMU with an emulated Microsoft Xbox 360: the Xenon CPU (with the VMX128
vector extension and an optional PowerPC to AArch64 recompiler), the
southbridge devices, XMA audio and the Xenos GPU rendered through Metal.

It runs the console's own boot chain from a dump of its NAND flash, or
homebrew such as XeLL. No Microsoft code or keys are included: you need a
NAND dump and keys from your own console.

Only **macOS on Apple silicon** is supported.

## Download

Builds are published on the [Releases](https://github.com/Lunarixus/QEMU-360/releases) page. Unzip one and
run `bin/qemu-system-ppc64 -M xbox360,...`. The binaries are not
notarised; if macOS refuses to open them, run
`xattr -dr com.apple.quarantine <folder>` once.

## Usage

See [docs/system/ppc/xbox360.rst](../docs/system/ppc/xbox360.rst) for the
emulated hardware, the machine options, how to boot, how to create hard
disk and USB flash drive images (with the tools in
[contrib/xbox360](../contrib/xbox360)), the controller and keyboard
mapping, snapshots, GPU frame captures and every `X360_*` environment
switch.

## Building

```sh
brew install ninja pkgconf glib pixman libslirp ffmpeg
mkdir build && cd build
../configure --target-list=ppc64-softmmu --enable-cocoa
ninja qemu-system-ppc64
```

FFmpeg is optional; without it XMA audio is silent.

## Releases

Releases are made by the [Build macOS arm64](workflows/build-macos.yml)
workflow: in the Actions tab, choose it, press "Run workflow" and enter
the version (for example `v0.1.0`). It builds, bundles the libraries the
binaries need, and publishes the release with that tag. Untick "Publish a
GitHub release" to only build.

## Credits

The Xbox 360 machine was written with the help of the documentation and
source code of [Xenia](https://github.com/xenia-project/xenia),
[xenon-emu](https://github.com/xenon-emu/xenon),
[libxenon and XeLL](https://github.com/Free60Project) (Free60),
[freedreno](https://gitlab.freedesktop.org/mesa/mesa) and
[FFmpeg](https://ffmpeg.org); see the
[credits](../docs/system/ppc/xbox360.rst#credits) for what each was used
for.

QEMU itself is developed at [qemu.org](https://www.qemu.org); this fork
keeps its licence (GPL-2.0, see [COPYING](../COPYING)).

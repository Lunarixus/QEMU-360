Microsoft Xbox 360 (``xbox360``)
================================

The ``xbox360`` machine emulates a Jasper-era Xbox 360 console: the
three-core, six-thread Xenon CPU, 512 MiB of RAM, the southbridge devices
and the Xenos GPU.  It runs the console's own boot chain from a dump of
its NAND flash, or homebrew such as XeLL.

QEMU ships no Microsoft code or keys.  To boot the console's system
software you need a NAND dump and keys from your own console.

Supported hosts
---------------

The machine is built and tested on macOS on Apple silicon (arm64) only.
The Xenos GPU renders through Metal; without it, rendering falls back to
a much slower software renderer.  The ``xrec`` recompiler generates
AArch64 code and is only available on arm64 hosts.

Emulated devices
----------------

* Xenon CPU (``-cpu xenon``): six hardware threads with the hypervisor
  mode, the software-managed TLB and the VMX128 vector extension.
* Per-thread interrupt controller (IIC) with inter-processor interrupts.
* Southbridge: debug UART, SMC (power, real-time clock, tray, AV pack,
  I2C to the video scaler and the display's DDC), SFCX NAND controller,
  SATA DVD drive and hard disk, Fast Ethernet, OHCI/EHCI USB, and the
  audio DMA engine.
* XMA audio decoding, when QEMU is built with FFmpeg (``libavcodec``).
* Xenos GPU: PM4 command processor, shader translation to the Metal
  Shading Language, an emulated EDRAM, resolves, and display scan-out.
* A wired Xbox 360 controller (``usb-x360pad``), fed from a game
  controller connected to the host (any controller macOS supports) or from
  the keyboard.

Machine options
---------------

``nand=<file>``
  The console's NAND dump, with or without ECC data.

``onebl-key=<hex>``
  The 1BL key (32 hex digits), used to decrypt CB_A.

``cpu-key=<hex>`` or ``fuses=<file>``
  The console's CPU key, or a text file with its 12 fuse lines (as printed
  by XeLL).

``dvd-key=<hex>``
  The console's DVD key (key vault offset 0x100), for the DVD drive's
  authentication.

``glitch=on``
  Emulate an RGH glitch: CB_A accepts a modified CB_B.

``rgh-patches=<file>``
  Apply an xeBuild kernel/hypervisor patch set (for example
  ``patches_g2falcon.bin``) before the hypervisor starts, as a glitched
  console's patched CD does.

``rsa-bypass=on``
  Make CD's RSA signature checks pass (QEMU has no 1BL public key).

``skip-bootanim=on``
  Don't start the boot animation.

Booting
-------

Homebrew, for example XeLL, is loaded with ``-kernel`` and started the way
a modified console would start it:

.. code-block:: bash

  $ qemu-system-ppc64 -M xbox360,nand=nand.bin -kernel xell.bin \
      -serial stdio

Without ``-kernel``, an HLE 1BL decrypts CB_A from the NAND dump with the
1BL key and runs the console's own boot chain:

.. code-block:: bash

  $ qemu-system-ppc64 -M xbox360,nand=nand.bin,onebl-key=<key>,cpu-key=<key> \
      -display cocoa

Storage and network are attached by drive and device id:

``-drive if=none,id=x360hdd,file=hdd.img,format=raw``
  SATA hard disk.

``-drive if=none,id=x360dvd,file=disc.iso,format=raw,media=cdrom,readonly=on``
  Disc image in the DVD drive.

``-drive if=none,id=x360usb,file=usb.img,format=raw``
  USB flash drive in a front port (``x360usb2`` for a second one).

``-netdev user,id=n0 -net nic,netdev=n0,model=xbox360-enet``
  The console's Ethernet port.

With ``QEMU_EMU_WINDOW=1`` in the environment, the Cocoa display opens a
resizable 1280x720 window that keeps its size when the guest changes
resolution, and the window size at boot becomes the display's preferred
resolution.

Performance options
-------------------

``X360_XREC=1``
  Translate guest code with ``xrec``, a PowerPC to AArch64 block
  recompiler, instead of TCG.

The machine also reads a number of ``X360_*`` environment variables that
enable diagnostics (performance counters, traces, frame captures for
``contrib/xenos-replay``) or switch individual optimisations off for
comparison.  They are described where they are read in the source.

Credits
-------

This machine was written with the help of the documentation and source
code of other projects.  Where the source follows one of them, the code
says so.

* `Xenia <https://github.com/xenia-project/xenia>`_ (BSD 3-Clause): the
  reference for VMX128 instruction encodings and semantics, the Xenos
  shader microcode semantics, the render backend and output merger,
  texture tiling and formats, the PM4 packets and the XMA context format.
* `xenon-emu <https://github.com/xenon-emu/xenon>`_ (GPL-2.0): register
  layouts and behaviour of the SATA controllers, Ethernet, SMC, PCI
  bridge, IIC, OHCI/EHCI and GPU interrupts, the DVD drive's
  authentication, and the HANA video scaler reset state, which is taken
  from it.
* `libxenon <https://github.com/Free60Project/libxenon>`_ and `XeLL
  <https://github.com/Free60Project/xell-reloaded>`_ (Free60 project):
  driver behaviour for the Ethernet controller, the SMC, audio, the
  software TLB and the console; XeLL is also the homebrew used for testing.
* `Free60 <https://free60.org>`_: documentation of the hardware and the
  boot chain.
* `freedreno <https://gitlab.freedesktop.org/mesa/mesa>`_ (Mesa): the a2xx
  shader instruction layouts.
* `FFmpeg <https://ffmpeg.org>`_ (LGPL-2.1): the ``xma2`` decoder used for
  XMA audio.
* xeBuild: the format of the freeBOOT patch files that ``rgh-patches``
  applies.
* UModel: the 2D tiled texture layout.

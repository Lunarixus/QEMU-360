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
  Shading Language (including memory export from shaders), an emulated
  EDRAM, resolves, and display scan-out.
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

NAND writes
-----------

The console writes its settings, profiles and system updates to flash.
These writes go back to the NAND image, a second after the last write and
when QEMU exits.  The first time, the original image is kept next to it as
``<nand>.orig``.  ``X360_NAND_READONLY=1`` keeps all writes in memory.

Disk images
-----------

Hard disk
~~~~~~~~~

The hard disk is a raw image.  Create an empty one with ``qemu-img`` (the
data partition starts about 4.8 GiB into the disk, so make it larger than
that; 20 GiB or more is a sensible size):

.. code-block:: bash

  $ qemu-img create -f raw hdd.img 20G

Attach it with ``-drive if=none,id=x360hdd,file=hdd.img,format=raw`` and
format it from the dashboard (Settings > System > Storage).  The image is
sparse: it only takes host disk space as it fills up.

``contrib/xbox360/x360hdd.py`` works on a formatted image while QEMU is not
using it:

``x360hdd.py ls hdd.img [path]``
  List the data partition (``Hdd:\``).

``x360hdd.py put hdd.img <host folder> <dir>``
  Copy a folder into ``Hdd:\<dir>``.

``x360hdd.py iso hdd.img <disc.iso> <dir>``
  Copy the game partition of an Xbox 360 disc image into ``Hdd:\<dir>``.
  It checks first that the host has room for the image to grow.

USB flash drives
~~~~~~~~~~~~~~~~

``contrib/xbox360/x360usb.py`` creates and edits USB flash drive images:

``x360usb.py create usb.img [--size 8G] [--label XBOX360]``
  Create a blank drive: an MBR and one FAT32 partition, as a sparse file.

``x360usb.py ls usb.img [path]`` and ``x360usb.py fat-add usb.img <files> [--to /DIR]``
  List and add files on the FAT32 side, which homebrew sees as the USB
  drive's root.

``x360usb.py xls usb.img [path]``
  List the Xbox 360 content partition, once the console has configured
  the drive for storage (Settings > System > Storage > USB > Configure
  Now).

``x360usb.py rgh usb.img [--xexmenu <package>] [--dashlaunch <xex>] [--ini <launch.ini>]``
  On a configured drive, add a homebrew launcher package and the
  DashLaunch installer and its settings.

Plug the drive in with ``-drive if=none,id=x360usb,file=usb.img,format=raw``.
It appears as a high-speed mass-storage device in a front port.  A second
drive, ``id=x360usb2``, goes in the next port.

DVD drive
~~~~~~~~~

``-drive if=none,id=x360dvd,file=disc.iso,format=raw,media=cdrom,readonly=on``
puts a disc image in the DVD drive.  The drive answers the console's drive
authentication with the console's DVD key (``dvd-key=``).  Xbox game disc
authentication is not emulated, so a game disc image shows up as a data
disc; on a console set up to run unsigned code, a game you own can be run
from the hard disk instead (``x360hdd.py iso``).

Controller and keyboard
-----------------------

A wired Xbox 360 controller is plugged into the first USB port.  Its input
comes from any game controller macOS supports (Xbox, DualShock,
DualSense, MFi; USB or Bluetooth, connected before or while QEMU runs), and
from the keyboard while the window has focus:

======================  ==================
Key                     Controller
======================  ==================
Arrow keys              D-pad
Return, A               A
Escape, Backspace, B    B
X, Y                    X, Y
Space                   Start
Tab                     Back
G, Home                 Guide
Q, E                    LB, RB
1, 3                    LT, RT
======================  ==================

Short key presses are held for at least ``X360_PAD_HOLD_MS`` (default 300)
milliseconds, so a guest that samples the pad once per frame sees them.
``X360_KBD=remote`` sends the keyboard to the IR media remote instead, and
``X360_NOPAD=1`` leaves the port empty.

Network
-------

``-netdev user,id=n0 -net nic,netdev=n0,model=xbox360-enet`` connects the
console's Ethernet port to QEMU's user-mode network: it gets an address by
DHCP (10.0.2.15, gateway 10.0.2.2, DNS 10.0.2.3).  Do not use
``restrict=on``, which leaves the gateway and DNS server out of the DHCP
reply.  Any other ``-netdev`` backend works too, for example ``vmnet-shared``.

``-object filter-dump,id=f0,netdev=n0,file=net.pcap`` records the traffic.
``X360_NET_DRYRUN=1`` drops (and prints) every frame addressed past the
user-mode network except DNS, to see what the console tries to reach
without anything leaving the host.

Snapshots
---------

A running machine can be saved by migrating it to a file from the monitor
and restored by starting QEMU again with the same options plus
``-incoming``:

.. code-block:: bash

  (qemu) migrate file:/path/to/state.mig
  (qemu) quit
  $ qemu-system-ppc64 -M xbox360,... -incoming file:/path/to/state.mig

Snapshots save some CPU state in the host's layout, so they can only be
restored by the same QEMU build on the same kind of host.

GPU frame captures
------------------

``X360_CAPTURE=<file>[,at=<seconds>][,frames=<n>]`` records what the GPU is
asked to do: register state, shaders, the guest memory the draws read, and
the draws and resolves themselves.  Capture starts at the first frame flip
at least ``at`` seconds after the first draw and stops after ``n`` flips
(default 1).

``contrib/xenos-replay`` replays a capture outside the emulator through the
same renderers and writes what every resolve produced, and optionally the
render target after every draw, as PNG files.  Build it with
``contrib/xenos-replay/build.sh`` (no QEMU build needed) and run
``xenos-replay [options] capture.xcap outdir``; the comment at the top of
``replay.c`` lists the options.

Environment variables
---------------------

The machine reads the following environment variables.  Unless noted, a
switch is enabled by setting it to any value, and a switch that is on by
default is turned off with ``=0``.

Performance
~~~~~~~~~~~

``X360_XREC=1``
  Translate guest code with ``xrec``, a PowerPC to AArch64 block
  recompiler, instead of TCG.

``X360_IDLE_US=<n>``
  How long, in microseconds, a vCPU spinning on low-priority hints may
  sleep per hint (default 50; 0 never sleeps).

``X360_SPIN_US=<n>``
  How long a streak of hints spins before it may sleep (default 30
  microseconds), so short spinlock waits stay fast.

``X360_GPU=soft``
  Use the software renderer even when Metal is available.

``X360_GPU_THREADS=<n>``
  Worker threads of the software renderer (default: host CPUs minus 2).

``X360_SHADER_THREADS=<n>``
  Threads that build Metal pipelines (default 4).

``X360_ASYNC_SHADERS=0``
  Wait for every pipeline to be built instead of skipping draws whose
  pipeline is not ready yet.

``X360_SHADER_WAIT_MS=<n>``
  How long a draw waits for its pipeline before it is skipped (default 4).

``X360_SHADER_SKIP_QUADS=1``
  Also skip screen-space passes (post-processing, HUD) whose pipeline is
  not ready; by default they wait.

``X360_SHADER_CACHE=<dir>``
  Where built pipelines are cached between runs; ``=0`` turns the cache
  off.

``X360_HOSTRT=1``
  Render suitable draws into host render targets with hardware blending
  and depth test, instead of the emulated EDRAM.

``X360_GPU_KEEPALIVE=0``
  Don't keep the host GPU clocked up while the guest renders.

``X360_GPU_CHARGE=<fraction>``
  Rate at which host time spent in the command processor counts as guest
  time (default 1/12), so slow rendering does not make the guest see
  overlong frames.

``X360_CP_WAIT_MS=<n>``
  Give up on a GPU wait that has not been satisfied after this many
  milliseconds (default 1000; 0 waits forever, as the hardware does).

Display
~~~~~~~

``QEMU_EMU_WINDOW=1``
  Resizable, scaled emulator window (see `Booting`_).

``X360_FIXED_EDID=1``
  Don't derive the display's resolution from the window size.

``X360_NO_EDID=1``
  No display on the DDC bus.

``X360_NO_MIPS=1``, ``X360_NO_ANISO=1``
  Don't generate mipmaps for textures that allow them; don't use
  anisotropic filtering.

``X360_MTL_TEXFMT=16|32``
  Decode every texture into RGBA16Float or RGBA32Float (default: the
  narrowest host format that holds the data).

``X360_MTL_TEXCACHE=0``, ``X360_TEXDIRTY=0``, ``X360_TEXDECODE=batch``
  Decode textures once per frame, also when the guest has not written
  them; turn off tracking of CPU writes to guest RAM; decode for every
  batch of draws.

Audio
~~~~~

``X360_NOAUDIO=1``
  No host audio output.

``X360_XMA_SILENT=1``
  Don't decode XMA (silence), even when built with FFmpeg.

``X360_AUDDUMP=<file>``
  Append the audio output (48 kHz stereo, 16-bit) to a raw PCM file.

``X360_AUD_ENDIAN=be``
  Treat the audio output as big-endian.

USB and storage
~~~~~~~~~~~~~~~

``X360_USBPORT=<n>``
  EHCI port of the first USB flash drive (default 2).

``X360_USBOHCI=1``
  Put the USB flash drive on the full-speed OHCI controller.

``X360_USBFIXED=1``
  Report the USB flash drive as a fixed disk instead of removable media.

``X360_PADPORT=<n>``
  USB port of the controller (default 1).

``X360_EHCI_MAXFRAMES=<n>``
  Most frames between two polls of an idle EHCI schedule (default 8).

``X360_EHCI_STUB=1``
  Replace the EHCI controller with a register stub.

``X360_NAND_READONLY=1``
  Keep NAND writes in memory (see `NAND writes`_).

Hardware details
~~~~~~~~~~~~~~~~

``X360_RNGSEED=<n>``
  Seed of the hardware random number generator, which is deterministic so
  boots are reproducible.

``X360_RTC_DAYS=<n>``
  Shift the real-time clock by this many days.

``X360_NET_DRYRUN=1``
  See `Network`_.

Optimisation switches
~~~~~~~~~~~~~~~~~~~~~

These turn individual optimisations off (or, where noted, on), to compare
behaviour and performance.

``X360_FASTFP=0``
  Scalar and vector floating point through softfloat only.

``X360_CPU_AB=0``
  No ``TCG_CALL_NO_RWG`` FP helper and no inline ``vsldoi`` / word merges.

``X360_VMX128_TCG=0``
  All VMX128 instructions through the generic run-time decoding helper.

``X360_MTMSRD_HELPER=1``
  ``mtmsrd`` with L=1 through the helper and a TB exit.

``X360_NOFASTIRQ=1``, ``X360_NOMASKEDFAST=1``
  Check for deliverable interrupts under the BQL.

``X360_MMIO_LF=0``, ``X360_IO_RECOMPILE=1``
  Take the BQL for lockless MMIO regions; retranslate TBs on MMIO in the
  middle of a block.

``X360_IIC_BQL=1``, ``X360_AUD_LOCKED=1``, ``X360_GPU_LOCKED=1``
  Interrupt controller, audio/XMA and GPU registers under the BQL.

``X360_GPU_MAINLOOP=1``
  Run the GPU command processor from a main-loop timer instead of its own
  thread.

``X360_GFX_BQL=1``
  Hold the BQL while copying the front buffer to the display.

``X360_MTL_CPUPOST=0``
  Let the GPU, not the CPU, perform command-processor timeline writes.

``X360_GPU_SYNC=1``
  Make command-processor fences and interrupts wait for the GPU.

``X360_TLBIE_GLOBAL=1``, ``X360_RFLUSH_FULL=1``
  Flush all QEMU TLBs on every ``tlbie``; flush everything when another
  CPU's software TLB entry is dropped.

``X360_IDLE_FUTEX=1``
  Sleep in priority hints by waiting on an address rather than with
  ``nanosleep``.

``X360_XREC_<feature>=0``
  Turn off one xrec feature: ``FP`` and ``VMX`` (floating point and vector
  instructions), ``FCACHE`` and ``VCACHE`` (keeping FPRs and VRs in host
  registers), ``VCLEAN`` (tracking registers already free of denormals),
  ``FM`` (page tables for guest memory), ``JC`` (inline jump-cache probes),
  ``RAS`` (return-address ring), ``LOOPS`` (blocks with internal loops).
  ``X360_XREC_FWD=1`` also compiles blocks with forward internal branches
  as one region, ``X360_XREC_PIN=1`` keeps some guest registers in host
  registers across chained blocks, ``X360_XREC_VEXACT=1`` checks vector
  float lanes exactly instead of flushing denormals inline, and
  ``X360_XREC_MISC=<bits>`` picks inline ``mftb`` (1) and ``dcbz`` (2)
  (default 3).

``QEMU_QOS=0``, ``QEMU_ALLOW_APP_NAP=1``
  Keep macOS's default thread priority; allow App Nap.

Diagnostics
~~~~~~~~~~~

Counters and timelines:

``X360_PERF=1``
  Print execution, TLB, interrupt and GPU counters every two seconds.

``X360_TIMELINE=1``
  Print host-time events for frame pacing.

``X360_PAUSELOG=1``
  Print where vCPUs spin on priority hints.

``X360_MMIO_STATS=1``
  Print which regions BQL-taking MMIO accesses go to.

``X360_TBMAP=<file>``
  Write ``host_start size guest_pc`` for every translated block, to map
  JIT frames in a macOS ``sample`` profile back to guest code.

``X360_XREC_COUNT=1``, ``X360_XREC_STATS=1``, ``X360_XREC_CSTAT=1``, ``X360_XREC_FLUSHLOG=1``
  xrec guest instruction and block-exit counts, the instructions that end
  blocks, register cache use, and what flushes its page tables.

``X360_XREC_DUMP=<dir>`` [``X360_XREC_DUMP_PC=<lo>-<hi>``], ``X360_XREC_DEBUG=1``
  Write the host code of each xrec block (in a guest address range) to a
  directory; log every block translated.

Device logs, written to the QEMU log (``-D``) or standard error:
``X360_SMCLOG``, ``X360_SFCXLOG``, ``X360_NANDLOG``, ``X360_PCILOG``,
``X360_SOCLOG``, ``X360_DDCLOG``, ``X360_SATALOG``, ``X360_ENETLOG``,
``X360_EHCILOG``, ``X360_PADLOG``, ``X360_AUDLOG``, ``X360_XMALOG``,
``X360_GPULOG``, ``X360_GPUDBG``, ``X360_CPLOG``, ``X360_FENCELOG``,
``X360_LUTLOG``, ``X360_MTLLOG``, ``X360_RSLOG``, ``X360_TEXLOG``,
``X360_SWLOG``, ``X360_SYNCLOG``, ``X360_EXPLOG``, ``X360_POSTSP``
(CPU state at each POST code).

``X360_USBTRACE=1``, ``X360_DMACHECK=1|2``, ``X360_PADPCAP=<file>``
  Trace USB mass-storage commands and EHCI transfers; report EHCI DMA into
  the lowest 256 KiB of guest memory; record the controller's USB traffic.

``X360_TLBWATCH=<ea>``, ``X360_TLBSHADOW=1``, ``X360_REGWATCH=<reg>``, ``X360_TLADDR=<pa>``
  Log software TLB activity for one page; remember every TLB entry ever
  loaded so the monitor can translate evicted pages; log writes to one GPU
  register; log GPU-timeline writes to one guest word.

GPU debugging: ``X360_FRAMELOG=<first>,<count>`` describes draws and
resolves; ``X360_MSLDUMP=<dir>`` keeps the generated Metal source;
``X360_SHDUMP=<dir>`` dumps each guest shader; ``X360_GPUSTAT=1`` counts
draw states; ``X360_MTLPROF=1`` labels command buffers for GPU profiling;
``X360_NOGFX=1`` skips the display copy; ``X360_MTLDEFS=<A,B>`` (with
``X360_MTLDEFS_PS=<hash,...>``) adds shader defines; ``X360_MTL_NOSPEC``,
``X360_MTL_NOZCLIP``, ``X360_NO_TEX3D``, ``X360_POINTS_SW``,
``X360_VTXPRIV``, ``X360_VTXDBG``, ``X360_MTLPROF_VERTS``,
``X360_TEXLOG_DRAW``, ``X360_HOSTRT_*`` and ``X360_TEXDECODE`` change or
trace individual rendering paths.

Runtime control file
~~~~~~~~~~~~~~~~~~~~

``X360_CTL=<file>`` names a file the machine re-reads about every two
seconds, so some switches can be changed while the guest runs.  It holds
``key=value`` pairs: ``idle_us``, ``spin_us``, ``nanosleep``,
``pauselog``, ``tl`` (timeline), ``mmio_lf``, ``eoi_lf``, ``cpuab``,
``tlbieglobal``, ``ras`` and ``fwd`` (xrec; these retranslate
everything), ``hostrt``, ``decode_all``, ``vsconc``, ``rptr_now``,
``skipps``, ``swlog``, ``framelog``, ``defs``, ``prof``, ``dump``
(interrupt state of every thread) and ``capture=<file>[:frames]``.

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

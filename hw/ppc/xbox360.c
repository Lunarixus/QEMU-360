/*
 * Microsoft Xbox 360 (Jasper-era) machine.
 *
 * Modelled:
 *   - six Xenon hardware threads (3 cores x 2 SMT threads), thread 0
 *     running at reset, the others started via CTRL.TE / IPIs as on HW
 *   - 512 MiB of main RAM at physical 0 (and its mirrors)
 *   - the CPU-internal 1BL ROM window (HLE stub, no Microsoft code)
 *   - 64 KiB on-die SRAM, the eFuse block (12 x 64-bit lines), the POST
 *     code register (logged), the RNG and security-mode registers
 *   - the per-thread interrupt controller (IIC): IPIs, priorities,
 *     thread wake-up
 *   - the southbridge: debug UART (-serial), SMC message FIFO (power,
 *     RTC, tray, AV pack, I2C to the video scaler and the display's DDC),
 *     SFCX NAND controller and memory-mapped
 *     NAND window backed by the user's own dump, SATA DVD and hard disk,
 *     Fast Ethernet, OHCI/EHCI USB with a wired controller, and the audio
 *     DMA engine with XMA decoding
 *   - the Xenos GPU: register file, PM4 command processor, scan-out of
 *     the front buffer, and rendering through xenos_gpu.c (Metal on macOS)
 *   - the PCI configuration space of the on-board devices
 *   - everything else in the 0x200_xxxx_xxxx SoC space as logged
 *     "unimplemented" regions (use -d unimp to see accesses)
 *
 * Two ways to boot:
 *   -kernel FILE  load homebrew (XeLL .bin at 0x1c000000, or any ELF) and
 *                 start it the way a glitched/JTAG console would
 *   (default)     HLE 1BL: decrypt CB_A from the NAND with the user's 1BL
 *                 key, then run it (needs onebl-key and the CPU key/fuses)
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */

#include "qemu/osdep.h"
#include "migration/vmstate.h"
#include "hw/ppc/xbox360_xma.h"
#include "exec/x360-stats.h"
#include "exec/tb-flush.h"
#ifndef CGETENV
/* getenv() cached per call site: the hot GPU paths check debug switches */
#define CGETENV(n)                   \
    ({                               \
        static const char *cge_v;    \
        static int cge_i;            \
        if (!qatomic_read(&cge_i)) { \
            cge_v = getenv(n);       \
            qatomic_set(&cge_i, 1);  \
        }                            \
        cge_v;                       \
    })
#endif

#include "qemu/units.h"
#include "qemu/cutils.h"
#include "qemu/timer.h"
#include "qemu/error-report.h"
#include "qemu/log.h"
#include "qemu/bitops.h"
#include "qemu/guest-random.h"
#include "qapi/error.h"
#include "system/address-spaces.h"
#include "system/memory.h"
#include "system/reset.h"
#include "system/system.h"
#include "system/cpus.h"
#include "hw/core/boards.h"
#include "hw/core/loader.h"
#include "hw/core/cpu.h"
#include "hw/ppc/ppc.h"
#include "xenos_gpu.h"
#include "xenos_metal.h"
#include "xenos_capture.h"
#include "xbox360_xma.h"
#include "qemu/audio.h"
#include "hw/misc/unimp.h"
#include "chardev/char-fe.h"
#include "ui/console.h"
#include "ui/input.h"
#include "crypto/hmac.h"
#include "crypto/hash.h"
#include "target/ppc/cpu.h"
#include "target/ppc/helper_regs.h"
#include "target/ppc/mmu-hash64.h"
#include "target/ppc/xenon_vmx128.h"
#include "target/ppc/xrec.h"
#include "elf.h"
#include "hw/usb/usb.h"
#include "hw/usb/hcd-ohci.h"
#include "hw/usb/hcd-ehci.h"
#include "hw/usb/x360pad.h"
#include "hw/core/sysbus.h"
#include "hw/core/irq.h"
#include "system/runstate.h"
#include "qemu/main-loop.h"
#include "xbox360_enet.h"
#include "xbox360_sata.h"
#include "system/block-backend.h"
#include "hw/core/qdev-properties-system.h"

#define TYPE_XBOX360_MACHINE MACHINE_TYPE_NAME("xbox360")
OBJECT_DECLARE_SIMPLE_TYPE(Xbox360MachineState, XBOX360_MACHINE)

/* Physical addresses (real-mode EAs have bit 0 set: 0x8000_0200_....) */
#define X360_SOC_BASE       0x20000000000ULL
#define X360_ROM_BASE       (X360_SOC_BASE + 0x00000000ULL)
#define X360_ROM_SIZE       (32 * KiB)
#define X360_SRAM_BASE      (X360_SOC_BASE + 0x00010000ULL)
#define X360_SRAM_SIZE      (64 * KiB)
#define X360_FUSE_BASE      (X360_SOC_BASE + 0x00020000ULL)
#define X360_FUSE_LINES     12
#define X360_FUSE_STRIDE    0x200
#define X360_IIC_BASE       (X360_SOC_BASE + 0x00050000ULL)
#define X360_IIC_SIZE       0x8000
#define X360_POST_BASE      (X360_SOC_BASE + 0x00061010ULL)
#define X360_NAND_BASE      (X360_SOC_BASE + 0xC8000000ULL)
#define X360_UART_BASE      (X360_SOC_BASE + 0xEA001000ULL)
#define X360_SMC_BASE       (X360_SOC_BASE + 0xEA001080ULL)
#define X360_SFCX_BASE      (X360_SOC_BASE + 0xEA00C000ULL)
#define X360_GPU_BASE       (X360_SOC_BASE + 0xEC800000ULL)
#define X360_GPU_SIZE       0x10000
/*
 * The 1 GiB southbridge/GPU/flash window appears both at 0x200_c000_0000
 * (used in real mode) and at 0xc000_0000 (used through the MMU).
 */
#define X360_PCI_BASE       (X360_SOC_BASE + 0xC0000000ULL)
#define X360_PCI_ALIAS      0xC0000000ULL
#define X360_PCI_SIZE       (1 * GiB)
#define X360_RAM_SIZE       (512 * MiB)
#define X360_TB_FREQ        50000000
#define X360_NR_THREADS     6
#define X360_XELL_LOAD      0x1c000000ULL

#define X360_EA_REALMODE    0x8000000000000000ULL

/* IIC vectors are multiples of 4; 0x7c means "nothing pending". */
#define IIC_SPURIOUS        0x7c

typedef struct Xbox360IIC {
    uint64_t self_mask;   /* 0x00 */
    uint64_t ctpr;        /* 0x08 task priority, set only by software */
    uint32_t pending;     /* bit n = vector n*4, not yet acknowledged */
    uint32_t inservice;   /* acknowledged, waiting for EOI */
    uint64_t reg70;
    uint32_t upd_seq;     /* odd while iic_update runs (lock-free checks) */
} Xbox360IIC;

struct Xbox360MachineState {
    MachineState parent_obj;

    PowerPCCPU *cpu[X360_NR_THREADS];
    bool running[X360_NR_THREADS];
    bool powered[X360_NR_THREADS];   /* has run since reset */
    Xbox360IIC iic[X360_NR_THREADS];
    uint64_t iic_misc[0x2000 / 8];  /* 0x6000.. power/misc, plain storage */

    MemoryRegion sram_alias, secmode, rng;
    /* 0x1xx hashed, 0x3xx encrypted; DRAM mirrored through each 4 GiB */
    MemoryRegion ram_mirror, ram_mirror_part[4 * GiB / X360_RAM_SIZE];
    MemoryRegion ram_prot[2][256];
    MemoryRegion biu;          /* PCI 0:1 GPU host interface (BAR0) */
    MemoryRegion pcibr, smcctl;
    struct X360Enet *enet;
    MemoryRegion audio, xma;
    uint32_t xma_reg[0x100];        /* XMA registers 0x600..0x6ff */
    uint32_t xma_pending[10];       /* kicked contexts (bitmasks) */
    QEMUTimer *xma_timer;
    QEMUTimer *sfcx_timer;
    uint32_t aud_reg[0x10];         /* audio controller 0xEA001600 */
    QEMUTimer *aud_timer;
    int64_t aud_next[2];            /* virtual us of next descriptor done */
    struct X360Usb {
        MemoryRegion mr;
        bool ehci;
        unsigned ports;
        uint32_t reg[0x100];        /* 0x400 bytes of registers */
    } usb[4];
    uint32_t pcibr_reg[64];    /* 0xEA000000: interrupt routing etc. */
    uint32_t smc_ctl[8];       /* 0xEA001050-0x6F: SMI and clock */
    int64_t rtc_offset_ms;     /* SMC RTC minus host UTC (set by cmd 0x85) */
    QEMUTimer *clk_timer;
    int64_t clk_next;          /* next 1 ms tick due (virtual ns) */
    uint32_t clk_pending;      /* ticks missed while the host was busy */
    int64_t gpu_ns;            /* GPU host time hidden from guest time */
    uint32_t flip_base;        /* front buffer at that frame */
    uint64_t flips;
    int64_t cp_ns;
    QEMUTimer *vbl_timer;
    int64_t vbl_next;          /* next vblank deadline (ns, virtual) */
    uint32_t vbl_count;
    uint64_t secmode_val;
    MemoryRegion rom, sram, fuses, post, nand, iicmr, uart, smc, gpumr, sfcx;

    /* NAND controller */
    uint8_t *nand_raw;           /* with 16-byte spare per 512-byte page */
    size_t nand_pages;
    uint32_t nand_raw_len;       /* snapshots: nand_pages * 0x210 */
    bool nand_has_ecc;           /* the file has spare areas */
    bool nand_dirty;             /* written since the last save */
    QEMUTimer *nand_save_timer;
    Notifier nand_exit;
    uint32_t sfcx_reg[0x40];
    uint8_t sfcx_buf[0x210];
    unsigned sfcx_ptr;
    QemuConsole *con;
    MemoryRegion pcispace, pcialias, pciunimp, pcicfg, sata[2];
    uint8_t pcicfg_space[0x40][256];   /* bus 0, devices 0..0x3f */
    bool pcicfg_present[0x40];
    MemoryRegion cpuspeed;
    uint64_t cpuspeed_val;

    /* SMC message FIFOs (16-byte messages) */
    uint8_t smc_tx[16];
    unsigned smc_tx_pos;
    uint8_t smc_rx[8][16];
    unsigned smc_rx_head, smc_rx_count, smc_rx_pos;
    uint8_t ir_queue[32];           /* IR remote codes from the keyboard */
    unsigned ir_head, ir_count, ir_toggle;
    uint32_t smc_ana[256];
    uint8_t ddc_reg[256];           /* HDMI transmitter DDC master */
    uint8_t edid[256];              /* the display's EDID (from the window) */
    int edid_w, edid_h;             /* its preferred (largest) mode */
    uint16_t ddc_pos, ddc_left;

    /* Xenos register file */
    uint32_t gpu[0x8000];           /* indexed by byte offset / 4 */
    uint32_t lut[256];              /* display gamma LUT (DC_LUT_30_COLOR) */
    unsigned lut_idx, lut_writes;
    /* Xenos command processor */
    uint32_t cp_rptr;               /* primary ring read index (dwords) */
    int cp_reset;                   /* ring base written: restart (atomic) */
    bool cp_wptr_stale;             /* no WPTR write since the ring was reset */
    uint32_t cp_reset_rptr;         /* read index the pending reset sets */
    uint32_t cp_ib_addr, cp_ib_left;/* indirect buffer being executed */
    bool cp_busy;
    bool cp_waiting;           /* blocked on WAIT_REG_MEM: poll fast */
    QEMUTimer *cp_timer;
    /* command processor thread (runs without the BQL) */
    QemuThread gpu_thread;
    QemuMutex gpu_mu;
    QemuCond gpu_cond;
    bool gpu_kick, gpu_threaded;
    int cp_in_run;                  /* CP thread inside xe_cp_run (snapshots) */
    XenosGPU xg;                    /* renderer (shaders, EDRAM) */
    uint64_t cp_bin_mask, cp_bin_select;
    bool edram_crc_patched;
    uint64_t cp_draws, cp_packets;
    /* EDRAM sideband registers (self-test) */
    uint32_t edram_reg[0x10000];
    uint32_t edram_wr, edram_rd;
    unsigned edram_seq[4];
    uint32_t mc_data[2][8];         /* last 8 write-data words per channel */
    uint32_t mc_cfg[2], mc_sel[2];  /* 0x2028/0x2128 latch + selector */
    CharFrontend serial;
    uint32_t uart_cfg;

    char *nand_path;
    char *onebl_key_hex;
    char *cpu_key_hex;
    char *dvd_key_hex;         /* key vault +0x100, for the DVD drive */
    struct X360Sata *sata_dev[2];
    char *fuses_path;
    char *rgh_patches;           /* xeBuild patch set (freeBOOT) */

    uint8_t *nand_data;          /* ECC-stripped */
    size_t nand_size;
    uint64_t fuse[X360_FUSE_LINES];
    uint8_t onebl_key[16];
    bool have_onebl_key;
    uint64_t last_post;
    uint64_t kernel_entry;
    bool have_kernel;
    bool glitch;
    bool skip_bootanim, bootanim_patched;
    bool xsm3_patched;
    bool rsa_bypass;               /* opt-in: CD's RSA checks pass */
    bool rsa_patched, rsa_hv_patched;
    bool rgh_applied;
    bool ohci0_level, ehci0_level;  /* USB interrupt lines */
};

static Xbox360MachineState *x360_state;

/*
 * Numbers in debug and tuning switches (environment, X360_CTL): parse the
 * leading number and ignore what follows; 0 when there is none.
 */
static uint64_t x360_parse_u64(const char *str, int base)
{
    const char *end;
    uint64_t v = 0;

    qemu_strtou64(str, &end, base, &v);
    return v;
}

static int64_t x360_parse_i64(const char *str, int base)
{
    const char *end;
    int64_t v = 0;

    qemu_strtoi64(str, &end, base, &v);
    return v;
}

/* ------------------------------------------------------------------ */
/* helpers                                                             */

static bool parse_hex16(const char *hex, uint8_t out[16], Error **errp)
{
    if (!hex || strlen(hex) != 32) {
        error_setg(errp, "expected 32 hex digits, got '%s'", hex ? hex : "");
        return false;
    }
    for (int i = 0; i < 16; i++) {
        unsigned v;
        if (sscanf(hex + i * 2, "%2x", &v) != 1) {
            error_setg(errp, "bad hex digit in '%s'", hex);
            return false;
        }
        out[i] = v;
    }
    return true;
}

static void rc4(const uint8_t *key, size_t klen, uint8_t *buf, size_t len)
{
    uint8_t s[256];
    unsigned i, j = 0;

    for (i = 0; i < 256; i++) {
        s[i] = i;
    }
    for (i = 0; i < 256; i++) {
        j = (j + s[i] + key[i % klen]) & 0xff;
        uint8_t t = s[i]; s[i] = s[j]; s[j] = t;
    }
    i = j = 0;
    for (size_t n = 0; n < len; n++) {
        i = (i + 1) & 0xff;
        j = (j + s[i]) & 0xff;
        uint8_t t = s[i]; s[i] = s[j]; s[j] = t;
        buf[n] ^= s[(s[i] + s[j]) & 0xff];
    }
}

/*
 * Raw dumps carry 16 spare/ECC bytes after every 512-byte page.  Such a
 * dump is 33/32 the size of a power of two; strip the spare area.
 */
/*
 * Flash writes (settings, profiles, "setup done"...) go back to the NAND
 * image, as on a console: a second after the last write and at exit.  The
 * first save keeps the original image as <nand>.orig.  X360_NAND_READONLY=1
 * keeps everything in memory.
 */
static void save_nand(Xbox360MachineState *s)
{
    g_autofree char *tmp = NULL, *orig = NULL;
    GError *gerr = NULL;

    if (!s->nand_dirty || !s->nand_path || getenv("X360_NAND_READONLY")) {
        return;
    }
    s->nand_dirty = false;
    orig = g_strdup_printf("%s.orig", s->nand_path);
    if (!g_file_test(orig, G_FILE_TEST_EXISTS)) {
        gchar *old;
        gsize len;
        if (g_file_get_contents(s->nand_path, &old, &len, NULL)) {
            g_file_set_contents(orig, old, len, NULL);
            g_free(old);
            info_report("xbox360: saved the original NAND image as %s", orig);
        }
    }
    if (!g_file_set_contents(
            s->nand_path,
            (const char *)(s->nand_has_ecc ? s->nand_raw : s->nand_data),
            s->nand_has_ecc ? s->nand_pages * 0x210 : s->nand_size, &gerr)) {
        error_report("xbox360: cannot save NAND '%s': %s", s->nand_path,
                     gerr->message);
        g_error_free(gerr);
    }
}

static void nand_save_tick(void *opaque)
{
    save_nand(opaque);
}

static void nand_exit_notify(Notifier *n, void *data)
{
    save_nand(container_of(n, Xbox360MachineState, nand_exit));
}

static void nand_written(Xbox360MachineState *s)
{
    s->nand_dirty = true;
    if (!s->nand_save_timer) {
        s->nand_save_timer =
            timer_new_ms(QEMU_CLOCK_REALTIME, nand_save_tick, s);
        s->nand_exit.notify = nand_exit_notify;
        qemu_add_exit_notifier(&s->nand_exit);
    }
    timer_mod(s->nand_save_timer,
              qemu_clock_get_ms(QEMU_CLOCK_REALTIME) + 1000);
}

static void load_nand(Xbox360MachineState *s)
{
    gchar *raw;
    gsize len;
    GError *gerr = NULL;

    if (!g_file_get_contents(s->nand_path, &raw, &len, &gerr)) {
        error_report("xbox360: cannot read NAND '%s': %s", s->nand_path,
                     gerr->message);
        exit(1);
    }

    if (len % 0x210 == 0 && is_power_of_2(len / 0x210 * 0x200)) {
        size_t pages = len / 0x210;
        s->nand_size = pages * 0x200;
        s->nand_data = g_malloc(s->nand_size);
        for (size_t p = 0; p < pages; p++) {
            memcpy(s->nand_data + p * 0x200, raw + p * 0x210, 0x200);
        }
        s->nand_raw = (uint8_t *)raw;
        s->nand_pages = pages;
        s->nand_has_ecc = true;
        info_report("xbox360: NAND %s: stripped ECC, %zu MiB of data",
                    s->nand_path, (size_t)(s->nand_size / MiB));
    } else {
        s->nand_data = (uint8_t *)raw;
        s->nand_size = len;
        s->nand_pages = len / 0x200;
        s->nand_raw = g_malloc(s->nand_pages * 0x210);
        memset(s->nand_raw, 0xff, s->nand_pages * 0x210);
        for (size_t p = 0; p < s->nand_pages; p++) {
            memcpy(s->nand_raw + p * 0x210, raw + p * 0x200, 0x200);
        }
        info_report("xbox360: NAND %s: raw image, %zu bytes",
                    s->nand_path, s->nand_size);
    }

    if (s->nand_size < 0x100 || lduw_be_p(s->nand_data) != 0xFF4F) {
        error_report("xbox360: '%s' does not start with the 0xFF4F flash "
                     "header", s->nand_path);
        exit(1);
    }
}

static void load_fuses(Xbox360MachineState *s)
{
    /* Retail defaults; lines 3..6 hold the per-console CPU key. */
    s->fuse[0] = 0xC0FFFFFFFFFFFFFFULL;
    s->fuse[1] = 0x0F0F0F0F0F0F0FF0ULL;

    if (s->fuses_path) {
        gchar *txt;
        GError *gerr = NULL;
        int n = 0;

        if (!g_file_get_contents(s->fuses_path, &txt, NULL, &gerr)) {
            error_report("xbox360: cannot read fuses '%s': %s",
                         s->fuses_path, gerr->message);
            exit(1);
        }
        /* Take every 16-hex-digit token in order (works with XeLL output). */
        for (char *p = txt; *p && n < X360_FUSE_LINES; ) {
            size_t k = 0;
            while (g_ascii_isxdigit(p[k])) {
                k++;
            }
            if (k == 16) {
                s->fuse[n++] = g_ascii_strtoull(p, NULL, 16);
            }
            p += k ? k : 1;
        }
        g_free(txt);
        if (n != X360_FUSE_LINES) {
            error_report("xbox360: found %d fuse lines in '%s', need %d",
                         n, s->fuses_path, X360_FUSE_LINES);
            exit(1);
        }
    } else if (s->cpu_key_hex) {
        uint8_t key[16];
        if (!parse_hex16(s->cpu_key_hex, key, &error_fatal)) {
            exit(1);
        }
        s->fuse[3] = s->fuse[4] = ldq_be_p(key);
        s->fuse[5] = s->fuse[6] = ldq_be_p(key + 8);
        warn_report("xbox360: fuses synthesised from cpu-key; the CB "
                    "lockdown line is a guess - prefer fuses=<file>");
    } else if (!s->have_kernel) {
        warn_report("xbox360: no fuses or cpu-key given; CB_B cannot be "
                    "decrypted by CB_A without the console's CPU key");
    }
}

/* ------------------------------------------------------------------ */
/* threads                                                             */

typedef struct {
    uint64_t nip, hrmor;
} X360StartInfo;

static void x360_set_entry(PowerPCCPU *cpu, int pir, uint64_t nip,
                           uint64_t hrmor)
{
    CPUPPCState *env = &cpu->env;

    env->spr[SPR_PIR] = pir;
    env->spr[SPR_HRMOR] = hrmor;
    env->msr = (1ULL << MSR_SF) | MSR_HVB | (1ULL << MSR_ME);
    hreg_compute_hflags(env);
    env->nip = nip;
}

static void x360_do_wake(CPUState *cs, run_on_cpu_data data)
{
    /* Thread paused via CTRL resumes through the system reset vector. */
    cs->halted = 0;
    ppc_cpu_do_system_reset(cs);
}

static void x360_do_start(CPUState *cs, run_on_cpu_data data)
{
    X360StartInfo *si = data.host_ptr;
    PowerPCCPU *cpu = POWERPC_CPU(cs);

    cpu_reset(cs);
    x360_set_entry(cpu, cs->cpu_index, si->nip, si->hrmor);
    cs->halted = 0;
    g_free(si);
}

/* Power a stopped thread on at @nip (real mode, hypervisor). */
static void x360_start_thread(Xbox360MachineState *s, int n, uint64_t nip,
                              uint64_t hrmor)
{
    X360StartInfo *si;

    if (n >= X360_NR_THREADS || !s->cpu[n] || s->running[n]) {
        return;
    }
    s->running[n] = true;
    s->powered[n] = true;
    si = g_new(X360StartInfo, 1);
    si->nip = nip;
    si->hrmor = hrmor;
    qemu_log_mask(CPU_LOG_INT, "xbox360: starting thread %d at 0x%016"
                  PRIx64 " (HRMOR 0x%" PRIx64 ")\n", n, nip, hrmor);
    async_run_on_cpu(CPU(s->cpu[n]), x360_do_start, RUN_ON_CPU_HOST_PTR(si));
    qemu_cpu_kick(CPU(s->cpu[n]));
}

static void x360_update_ctrl(Xbox360MachineState *s, int core)
{
    uint64_t te = (s->running[core * 2] ? 0x800000 : 0) |
                  (s->running[core * 2 + 1] ? 0x400000 : 0);

    for (int t = 0; t < 2; t++) {
        PowerPCCPU *c = s->cpu[core * 2 + t];
        if (c) {
            c->env.spr[SPR_CTRL] = (c->env.spr[SPR_CTRL] & ~0xC00000ULL) | te;
        }
    }
}

/*
 * A thread woken from power-off starts in the 1BL at the reset vector.
 * The real 1BL sends secondary cores to the address stored at SRAM
 * 0x1ff80 + 0x68 + 8 * core when it holds the "OCR land" magic.  Do that
 * here instead of running ROM code.
 */
static void x360_wake_from_1bl(Xbox360MachineState *s, int n)
{
    int core = n / 2;
    uint8_t buf[8];
    uint64_t v, off;

    address_space_read(&address_space_memory,
                       X360_SRAM_BASE + 0xff80 + 0x68 + 8 * core,
                       MEMTXATTRS_UNSPECIFIED, buf, 8);
    v = ldq_be_p(buf);
    off = v & 0xffff;
    if (core > 0 && (n & 1) == 0 &&
        v == (((off ^ 0xffff) << 48) | (off << 32) |
              ((off ^ 0xffff) << 16) | off)) {
        x360_start_thread(s, n, X360_EA_REALMODE | (X360_SRAM_BASE + off),
                          X360_SOC_BASE);
    } else {
        x360_start_thread(s, n, 0x100, X360_SOC_BASE);
    }
}

/*
 * Opt-in "rsa-bypass": we have no 1BL ROM, so no RSA public key, and CD
 * cannot verify CF's signature.  CB_B writes CTRL right before entering CD
 * (already decrypted and hash-checked at RAM 0x04000000); at that point make
 * CD's XeCryptBnQwBeSigVerify return 1.  Found by its key-header check
 * "lwz r10,0(r6); lwz r11,4(r6); cmplwi cr6,r10,32" 12 bytes into it.
 * Decryption and hash checks of CF/CG are untouched.
 */
static const uint32_t x360_sigverify_pat[] = {
    0x81460000, 0x81660004, 0x2b0a0020    /* lwz r10,0(r6); lwz r11,4(r6) */
};

/* Make the XeCryptBnQwBeSigVerify in [base, base+size) return 1. */
static bool x360_patch_sigverify(hwaddr base, uint32_t size, const char *who)
{
    g_autofree uint8_t *buf = g_malloc(size);
    const uint32_t *pat = x360_sigverify_pat;

    address_space_read(&address_space_memory, base, MEMTXATTRS_UNSPECIFIED,
                       buf, size);
    for (uint32_t i = 12; i + 12 <= size; i += 4) {
        if (ldl_be_p(buf + i) == pat[0] && ldl_be_p(buf + i + 4) == pat[1] &&
            ldl_be_p(buf + i + 8) == pat[2]) {
            uint8_t stub[8];
            stl_be_p(stub, 0x38600001);         /* li r3,1 */
            stl_be_p(stub + 4, 0x4e800020);     /* blr */
            address_space_write(&address_space_memory, base + i - 12,
                                MEMTXATTRS_UNSPECIFIED, stub, sizeof(stub));
            info_report("xbox360: rsa-bypass: %s signature verify at +0x%x "
                        "forced to succeed", who, i - 12);
            return true;
        }
    }
    warn_report("xbox360: rsa-bypass: %s signature verify not found", who);
    return false;
}

/*
 * The hypervisor also has its own PKCS#1 signature check (hash, signature,
 * public key) used for the keyvault signature and other signed blobs; it
 * does not go through XeCryptBnQwBeSigVerify.  The keyvault signature is
 * over an HMAC keyed with the CPU key, so a donor keyvault never verifies
 * with another console's CPU key (RGH/JTAG images patch this out).  Found by
 * its key-size check "lwz r10,0(r30); lwz r11,0(r11); rlwinm r31,r10,3,0,28;
 * cmplwi cr6,r31,512", 0x1c bytes into the function (HV 17559).
 */
static void x360_patch_hv_pkcs_verify(void)
{
    static const uint32_t pat[] = { 0x815e0000, 0x816b0000, 0x555f1838,
                                    0x2b1f0200 };
    g_autofree uint8_t *buf = g_malloc(0x40000);

    address_space_read(&address_space_memory, 0, MEMTXATTRS_UNSPECIFIED, buf,
                       0x40000);
    for (uint32_t i = 0x1c; i + 16 <= 0x40000; i += 4) {
        if (ldl_be_p(buf + i) == pat[0] && ldl_be_p(buf + i + 4) == pat[1] &&
            ldl_be_p(buf + i + 8) == pat[2] &&
            ldl_be_p(buf + i + 12) == pat[3]) {
            uint8_t stub[8];
            stl_be_p(stub, 0x38600001);         /* li r3,1 */
            stl_be_p(stub + 4, 0x4e800020);     /* blr */
            address_space_write(&address_space_memory, i - 0x1c,
                                MEMTXATTRS_UNSPECIFIED, stub, sizeof(stub));
            info_report("xbox360: rsa-bypass: hypervisor PKCS signature check "
                        "at +0x%x forced to succeed", i - 0x1c);
            return;
        }
    }
    warn_report("xbox360: rsa-bypass: hypervisor PKCS check not found");
}

/*
 * The hypervisor (header "NN" at RAM 0) has its own copy and checks
 * signatures with the 1BL public key too.  CD decompresses it, then sets
 * HRMOR and enters it: patch it on that HRMOR write.
 */
/*
 * Emulated RGH ("rgh-patches=<file>"): on a glitched console xeBuild's
 * patched CD applies the freeBOOT kernel/hypervisor patch set from NAND
 * after it has decompressed the HV and kernel, right before entering the
 * HV.  Do the same with a patch file from xeBuild (<build>/bin/
 * patches_g2<board>.bin etc.): sections of {u32 address, u32 count,
 * count u32 words} ended by 0xFFFFFFFF; the last section holds the
 * kernel/HV patches, addressed by physical address (HV at 0, kernel at
 * 0x40000+).  The earlier sections (CB_B, CD) are applied by xeBuild when
 * it builds an image and are not needed here: the emulated boot chain runs
 * the retail CB/CD.  This gives what the patches give a real RGH: unsigned
 * code, the HV peek/poke expansion, and launch.xex (DashLaunch) loading.
 */
static void x360_apply_rgh_patches(Xbox360MachineState *s)
{
    g_autofree char *buf = NULL;
    g_autoptr(GError) err = NULL;
    gsize len;
    uint32_t n, i, sec_start = 0, last = 0, nsec = 0, words = 0, cnt = 0;
    uint8_t hdr[16];

    s->rgh_applied = true;
    if (!g_file_get_contents(s->rgh_patches, &buf, &len, &err)) {
        warn_report("xbox360: rgh: %s", err->message);
        return;
    }
    n = len / 4;
    /* find the last non-empty section */
    for (i = 0; i < n; ) {
        uint32_t a = ldl_be_p(buf + i * 4);
        if (a == 0xffffffff) {
            if (i > sec_start) {
                last = sec_start;
                nsec++;
            }
            sec_start = ++i;
            continue;
        }
        if (i + 1 >= n) {
            break;
        }
        i += 2 + ldl_be_p(buf + i * 4 + 4);
    }
    if (!nsec) {
        warn_report("xbox360: rgh: no patch sections in %s", s->rgh_patches);
        return;
    }
    address_space_read(&address_space_memory, 0, MEMTXATTRS_UNSPECIFIED,
                       hdr, sizeof(hdr));
    for (i = last; i + 2 <= n; ) {
        uint32_t a = ldl_be_p(buf + i * 4), c = ldl_be_p(buf + i * 4 + 4);
        if (a == 0xffffffff || i + 2 + c > n || a >= 0x20000000) {
            break;
        }
        address_space_write(&address_space_memory, a, MEMTXATTRS_UNSPECIFIED,
                            buf + (i + 2) * 4, c * 4);
        words += c;
        cnt++;
        i += 2 + c;
    }
    info_report("xbox360: rgh: applied %u kernel/HV patches (%u words) from "
                "%s to hypervisor %u", cnt, words, s->rgh_patches,
                lduw_be_p(hdr + 2));
}

static void x360_hrmor_hook(PowerPCCPU *cpu, target_ulong val)
{
    Xbox360MachineState *s = x360_state;
    uint8_t hdr[16];

    if ((!s->rsa_bypass || s->rsa_hv_patched) &&
        (!s->rgh_patches || s->rgh_applied)) {
        return;
    }
    address_space_read(&address_space_memory, 0, MEMTXATTRS_UNSPECIFIED,
                       hdr, sizeof(hdr));
    if (hdr[0] != 'N' || hdr[1] != 'N') {
        return;
    }
    if (s->rgh_patches && !s->rgh_applied) {
        x360_apply_rgh_patches(s);
    }
    if (!s->rsa_bypass || s->rsa_hv_patched) {
        return;
    }
    s->rsa_hv_patched = true;
    /*
     * With freeBOOT applied, leave the HV's XeCryptBnQwBeSigVerify alone:
     * the XEX public key is in the HV image (HV+0x108b8), so signed XEXs
     * still verify, and freeBOOT's HV patch (HV 17559 +0x29b08) uses a
     * failed check to pick the devkit (zero) XEX key for unsigned
     * homebrew such as DashLaunch plugins.  Forcing it to succeed makes
     * the HV decrypt those with the retail key, and the kernel then fails
     * the LZX decompression with STATUS_FILE_CORRUPT_ERROR (0xC0000102).
     */
    if (!s->rgh_patches) {
        x360_patch_sigverify(0, 0x40000, "hypervisor");
    }
    x360_patch_hv_pkcs_verify();
}

static void x360_patch_cd_sigverify(Xbox360MachineState *s)
{
    static const uint32_t pat[] = { 0x81460000, 0x81660004, 0x2b0a0020 };
    uint8_t hdr[16], *cd;
    uint32_t size;

    if (!s->rsa_bypass || s->rsa_patched) {
        return;
    }
    address_space_read(&address_space_memory, 0x04000000,
                       MEMTXATTRS_UNSPECIFIED, hdr, sizeof(hdr));
    size = ldl_be_p(hdr + 12);
    if (hdr[0] != 'C' || hdr[1] != 'D' || size < 0x400 || size > 0x20000) {
        return;
    }
    cd = g_malloc(size);
    address_space_read(&address_space_memory, 0x04000000,
                       MEMTXATTRS_UNSPECIFIED, cd, size);
    for (uint32_t i = 12; i + 12 <= size; i += 4) {
        if (ldl_be_p(cd + i) == pat[0] && ldl_be_p(cd + i + 4) == pat[1] &&
            ldl_be_p(cd + i + 8) == pat[2]) {
            uint8_t stub[8];
            stl_be_p(stub, 0x38600001);         /* li r3,1 */
            stl_be_p(stub + 4, 0x4e800020);     /* blr */
            address_space_write(&address_space_memory, 0x04000000 + i - 12,
                                MEMTXATTRS_UNSPECIFIED, stub, sizeof(stub));
            s->rsa_patched = true;
            info_report("xbox360: rsa-bypass: CD (build %u) signature "
                        "verify at CD+0x%x forced to succeed",
                        lduw_be_p(hdr + 2), i - 12);
            break;
        }
    }
    if (!s->rsa_patched) {
        warn_report("xbox360: rsa-bypass: CD signature verify not found");
        s->rsa_patched = true;
    }
    g_free(cd);
}

static void x360_ctrl_hook(PowerPCCPU *cpu, target_ulong val)
{
    Xbox360MachineState *s = x360_state;
    int self = CPU(cpu)->cpu_index;
    int core = self / 2;

    x360_patch_cd_sigverify(s);

    for (int t = 0; t < 2; t++) {
        int n = core * 2 + t;
        bool te = val & (0x800000 >> t);

        if (te && !s->running[n] && s->powered[n]) {
            /*
             * A thread that paused itself (CTRL[TE] off) resumes through a
             * system reset interrupt with its state (HSPRG0/1 etc.) intact;
             * the hypervisor's 0x100 handler relies on that when it wakes
             * the other threads after changing the power mode.
             */
            s->running[n] = true;
            async_run_on_cpu(CPU(s->cpu[n]), x360_do_wake, RUN_ON_CPU_NULL);
            qemu_cpu_kick(CPU(s->cpu[n]));
        } else if (te && !s->running[n]) {
            /* Sibling starts at the system reset vector, sharing HRMOR. */
            x360_start_thread(s, n, 0x100, cpu->env.spr[SPR_HRMOR]);
        } else if (!te && s->running[n] && n == self) {
            s->running[n] = false;
            CPU(cpu)->halted = 1;
            cpu_exit(CPU(cpu));
        }
    }
    x360_update_ctrl(s, core);
}

/* ------------------------------------------------------------------ */
/* IIC (interrupt controller)                                          */

static bool iic_level(Xbox360IIC *ic)
{
    uint32_t pend = qatomic_read(&ic->pending);
    int top = pend ? 31 - clz32(pend) : -1;
    return top >= 0 && (uint64_t)top * 4 > qatomic_read(&ic->ctpr);
}

static void iic_update(Xbox360MachineState *s, int n)
{
    Xbox360IIC *ic = &s->iic[n];
    bool level;

    /*
     * upd_seq is odd while the line is being recomputed and set: a
     * lock-free writer that saw no change in the line falls back to this
     * (under the BQL) if an update overlapped its check, since that update
     * may have used the priority from before the write.
     */
    qatomic_set(&ic->upd_seq, ic->upd_seq + 1);
    /* pairs with the barrier in the lock-free task priority write */
    smp_mb();
    level = iic_level(ic);

    if (s->cpu[n]) {
        ppc_set_irq(s->cpu[n], PPC_INTERRUPT_EXT, level);
    }
    /* the line is set before upd_seq says the update is over */
    smp_mb();
    qatomic_set(&ic->upd_seq, ic->upd_seq + 1);
}

/*
 * Lock-free writers (task priority, EOI): after their store and a full
 * barrier, the line is correct if it matches the level and no iic_update
 * ran during the check (seq unchanged and even).  Else redo it under the
 * BQL.
 */
static void iic_lockfree_settle(Xbox360MachineState *s, int n, uint32_t seq0)
{
    Xbox360IIC *ic = &s->iic[n];
    bool ok = !(seq0 & 1) &&
              iic_level(ic) == !!(qatomic_read(&cpu_env(CPU(s->cpu[n]))->
                                   pending_interrupts) & PPC_INTERRUPT_EXT);
    /* check the line before re-reading upd_seq (seqlock read side) */
    smp_mb();
    if (ok && qatomic_read(&ic->upd_seq) == seq0) {
        return;
    }
    bql_lock();
    iic_update(s, n);
    bql_unlock();
}

static void iic_raise(Xbox360MachineState *s, int n, unsigned vec);

/*
 * PCI bridge at 0xEA000000.  Registers 0x10 + 4 * k route one southbridge
 * interrupt each (0x10 clock, 0x14 DVD, 0x18 HDD, 0x1C SMC FIFO, 0x20/0x24
 * OHCI, ...): bit 23 = enable, bits 8-13 = target thread mask (the IIC
 * logical ids).  Layout from xenon-emu's PCIBridge.
 */
#define X360_IRQ_CLOCK  0x74
#define X360_IRQ_SMM    0x14

static void x360_route_irq(Xbox360MachineState *s, unsigned reg, unsigned vec)
{
    uint32_t r = s->pcibr_reg[reg / 4];

    if (!(r & 0x00800000)) {
        return;
    }
    for (int t = 0; t < X360_NR_THREADS; t++) {
        if ((r >> 8) & (1u << t)) {
            iic_raise(s, t, vec);
        }
    }
}

static uint64_t pcibr_read(void *opaque, hwaddr addr, unsigned size)
{
    Xbox360MachineState *s = opaque;
    return s->pcibr_reg[(addr / 4) % ARRAY_SIZE(s->pcibr_reg)];
}

static void pcibr_write(void *opaque, hwaddr addr, uint64_t val, unsigned size)
{
    Xbox360MachineState *s = opaque;
    s->pcibr_reg[(addr / 4) % ARRAY_SIZE(s->pcibr_reg)] = val;
    qemu_log_mask(CPU_LOG_INT, "pcibr W %02x <- %08x\n", (unsigned)addr,
                  (uint32_t)val);
}

static const MemoryRegionOps pcibr_ops = {
    .read = pcibr_read,
    .write = pcibr_write,
    .endianness = DEVICE_LITTLE_ENDIAN,
    .valid = { .min_access_size = 4, .max_access_size = 4 },
};

/*
 * SMC control block at 0xEA001050: 0x50 SMI status, 0x58 SMI ack, 0x5C SMI
 * enable, 0x64 clock interrupt enable (0x10000000), 0x6C clock status
 * (1 = ready, 3 = taken).  While enabled and ready, the SMC timer raises
 * the clock interrupt (vector 0x74) and marks it taken; the kernel writes
 * 1 back to re-arm it.  From xenon-emu's SMC model.
 */
static bool x360_clk_enabled(Xbox360MachineState *s)
{
    uint32_t v = s->smc_ctl[(0x64 - 0x50) / 4];
    return v == 0x10000000 || v == 0x10;
}

/*
 * The clock is a 1 ms tick.  When the main loop is busy (software rendering)
 * timer callbacks run late; ticks that fell due meanwhile are counted and
 * delivered back-to-back as soon as the kernel re-arms the interrupt, so
 * guest time (KeTimeStampBundle) keeps up with virtual time.
 */
/*
 * GPU time dilation: on hardware a frame's GPU work takes a few ms, here it
 * can take hundreds, and titles clamp long frame steps (the boot animation
 * treats a step over 0.1 s as zero and would never finish).  Host time
 * spent in the command processor counts as guest time only at the rate
 * X360_GPU_CHARGE (default 1/12); guest time otherwise stands still while
 * the software GPU renders.
 */
static int64_t x360_guest_ns(Xbox360MachineState *s)
{
    return qemu_clock_get_ns(QEMU_CLOCK_VIRTUAL) - s->gpu_ns;
}

static void x360_clk_account(Xbox360MachineState *s)
{
    int64_t now = x360_guest_ns(s);

    if (!s->clk_next) {
        s->clk_next = now;
    }
    if (now - s->clk_next > 2000 * SCALE_MS) {
        s->clk_next = now - 2000 * SCALE_MS;   /* owe at most 2 s */
    }
    while (s->clk_next <= now) {
        s->clk_pending++;
        s->clk_next += SCALE_MS;
    }
}

/* Deliver one owed tick if the kernel has the interrupt armed. */
static void x360_clk_deliver(Xbox360MachineState *s)
{
    uint32_t *st = &s->smc_ctl[(0x6c - 0x50) / 4];

    if (!x360_clk_enabled(s)) {
        s->clk_pending = 0;
        return;
    }
    if (s->clk_pending && (*st == 1 || *st == 0x01000000)) {
        *st = 3;
        s->clk_pending--;
        x360_route_irq(s, 0x10, X360_IRQ_CLOCK);
    }
}

static void x360_clk_tick(void *opaque)
{
    Xbox360MachineState *s = opaque;

    x360_clk_account(s);
    x360_clk_deliver(s);
    timer_mod_ns(s->clk_timer, s->clk_next + s->gpu_ns);
}

static uint64_t smcctl_read(void *opaque, hwaddr addr, unsigned size)
{
    Xbox360MachineState *s = opaque;
    return s->smc_ctl[addr / 4];
}

static void smcctl_write(void *opaque, hwaddr addr, uint64_t val,
                         unsigned size)
{
    Xbox360MachineState *s = opaque;
    s->smc_ctl[addr / 4] = val;
    if (addr == 0x6c - 0x50) {
        /*
         * Re-armed: if ticks fell due meanwhile, deliver the next one now
         * (from the vCPU thread; the main loop may be busy rendering).
         */
        x360_clk_account(s);
        x360_clk_deliver(s);
    }
    qemu_log_mask(CPU_LOG_INT, "smcctl W %02x <- %08x\n",
                  (unsigned)addr + 0x50, (uint32_t)val);
}

static const MemoryRegionOps smcctl_ops = {
    .read = smcctl_read,
    .write = smcctl_write,
    .endianness = DEVICE_LITTLE_ENDIAN,
    .valid = { .min_access_size = 4, .max_access_size = 4 },
};

/* ------------------------------------------------------------------ */
/* guest RAM write epochs (texture cache invalidation)                 */

#define X360_EPOCH_CHUNK_SHIFT 18               /* 256 KiB chunks */
static MemoryRegion *x360_ram_mr;
static uint32_t *x360_page_epoch;               /* per 4 KiB page */
static uint32_t *x360_chunk_epoch;              /* max over the chunk */
static uint32_t x360_epoch = 1;

/*
 * CPU and device writes come from QEMU's dirty log (DIRTY_MEMORY_VGA on
 * guest RAM, X360_TEXDIRTY=0 off), folded into the page epochs once per
 * displayed frame.  Writers mark pages with epoch+1 under the lock and
 * only then publish the new epoch, so a reader that took epoch E before
 * a write always sees that write's pages as newer than E.
 */
static bool x360_track_cpu;
static QemuMutex x360_epoch_lock;

static void x360_ram_track_init(MemoryRegion *ram)
{
    x360_ram_mr = ram;
    x360_page_epoch = g_new0(uint32_t, X360_RAM_SIZE >> 12);
    x360_chunk_epoch =
        g_new0(uint32_t, X360_RAM_SIZE >> X360_EPOCH_CHUNK_SHIFT);
    qemu_mutex_init(&x360_epoch_lock);
    const char *e = getenv("X360_TEXDIRTY");
    x360_track_cpu = !(e && !atoi(e));
    if (x360_track_cpu) {
        memory_region_set_log(ram, true, DIRTY_MEMORY_VGA);
    }
}

bool x360_ram_tracks_cpu(void)
{
    return x360_track_cpu;
}

static void x360_epoch_mark(uint32_t first_page, uint32_t last_page, uint32_t e)
{
    for (uint32_t p = first_page; p <= last_page; p++) {
        qatomic_set(&x360_page_epoch[p], e);
        qatomic_set(&x360_chunk_epoch[p >> (X360_EPOCH_CHUNK_SHIFT - 12)], e);
    }
}

uint32_t x360_ram_epoch_now(void)
{
    return qatomic_load_acquire(&x360_epoch);
}

/* the GPU (or a software path) wrote guest RAM directly */
void x360_ram_gpu_wrote(uint32_t addr, uint32_t len)
{
    if (!x360_page_epoch || !len) {
        return;
    }
    addr &= X360_RAM_SIZE - 1;
    len = MIN(len, X360_RAM_SIZE - addr);
    qemu_mutex_lock(&x360_epoch_lock);
    uint32_t e = x360_epoch + 1;
    x360_epoch_mark(addr >> 12, (addr + len - 1) >> 12, e);
    qatomic_store_release(&x360_epoch, e);
    qemu_mutex_unlock(&x360_epoch_lock);
}

/* fold the pages the CPU/devices wrote since the last call into the epochs */
static void x360_ram_dirty_sync(void)
{
    if (!x360_track_cpu || !x360_page_epoch) {
        return;
    }
    DirtyBitmapSnapshot *snap =
        memory_region_snapshot_and_clear_dirty(x360_ram_mr, 0, X360_RAM_SIZE,
                                               DIRTY_MEMORY_VGA);
    const uint64_t chunk = 1ull << X360_EPOCH_CHUNK_SHIFT;
    qemu_mutex_lock(&x360_epoch_lock);
    uint32_t e = x360_epoch + 1;
    bool any = false;
    for (uint64_t c = 0; c < X360_RAM_SIZE; c += chunk) {
        if (!memory_region_snapshot_get_dirty(x360_ram_mr, snap, c, chunk)) {
            continue;
        }
        for (uint64_t a = c; a < c + chunk; a += 4096) {
            if (memory_region_snapshot_get_dirty(x360_ram_mr, snap, a, 4096)) {
                x360_epoch_mark(a >> 12, a >> 12, e);
                any = true;
            }
        }
    }
    if (any) {
        qatomic_store_release(&x360_epoch, e);
    }
    qemu_mutex_unlock(&x360_epoch_lock);
    g_free(snap);
}

/*
 * Epoch of the latest recorded write to [addr, addr+len).  Recorded writes
 * are GPU writes (resolves, CP memory writes) and the ranges the guest
 * makes coherent for the GPU (COHER_BASE/SIZE_HOST) after the CPU or a
 * device wrote them, which is how D3D tells the GPU about new data.
 */
uint32_t x360_ram_written_epoch(uint32_t addr, uint32_t len)
{
    if (!x360_page_epoch || !len) {
        return x360_epoch;
    }
    addr &= X360_RAM_SIZE - 1;
    len = MIN(len, X360_RAM_SIZE - addr);
    uint32_t p0 = addr >> 12, p1 = (addr + len - 1) >> 12;
    uint32_t e = 0;
    const unsigned sh = X360_EPOCH_CHUNK_SHIFT - 12;
    for (uint32_t c = p0 >> sh; c <= p1 >> sh; c++) {
        if (qatomic_read(&x360_chunk_epoch[c]) > e) {
            /* only look at pages in chunks newer than what we have */
            uint32_t a = MAX(p0, c << sh), b = MIN(p1, ((c + 1) << sh) - 1);
            for (uint32_t p = a; p <= b; p++) {
                e = MAX(e, qatomic_read(&x360_page_epoch[p]));
            }
        }
    }
    return e;
}

/* X360_TIMELINE=1 (or X360_CTL tl=1|0): host-time events for frame pacing */
static int x360_tl_on = -1;
static bool x360_tl(void)
{
    if (unlikely(x360_tl_on < 0)) {
        x360_tl_on = getenv("X360_TIMELINE") != NULL;
    }
    return x360_tl_on;
}

/* X360_PERF: interrupts raised per thread and vector (vec / 4) */
/*
 * Current scanline, on the same 60 Hz grid as the vblank interrupt: the
 * vblank tick is the first line after the active area (D1MODE 0x652c, 1080
 * or 720 lines; total 1125 / 750).  The kernel's swap code reads this to
 * grant a swap at once when the beam is already past its VLINE (0x6538),
 * so it has to agree with when the vblank interrupt really fires.
 */
static uint32_t x360_scanline(Xbox360MachineState *s, uint32_t *active_out)
{
    const int64_t period = 1000000000LL / 60;
    uint32_t active = s->gpu[0x652c / 4] & 0x1fff;
    if (active < 240 || active > 1200) {
        active = 720;
    }
    uint32_t vtotal = active * 1125 / 1080;
    int64_t into =
        qemu_clock_get_ns(QEMU_CLOCK_VIRTUAL) - (s->vbl_next - period);
    into = MAX(MIN(into, period - 1), (int64_t)0);
    if (active_out) {
        *active_out = active;
    }
    return (uint32_t)((active + into * vtotal / period) % vtotal);
}

static uint32_t x360_irq_stats[X360_NR_THREADS][32];

static void iic_raise(Xbox360MachineState *s, int n, unsigned vec)
{
    if (vec >= IIC_SPURIOUS) {
        return;
    }
    if (n < X360_NR_THREADS && vec / 4 < 32) {
        qatomic_inc(&x360_irq_stats[n][vec / 4]);
    }
    if (!s->running[n] && s->powered[n]) {
        /* Paused thread: pend the IRQ and resume it at the reset vector. */
        s->iic[n].pending |= 1u << (vec / 4);
        s->running[n] = true;
        x360_update_ctrl(s, n / 2);
        async_run_on_cpu(CPU(s->cpu[n]), x360_do_wake, RUN_ON_CPU_NULL);
        qemu_cpu_kick(CPU(s->cpu[n]));
        return;
    }
    if (!s->running[n]) {
        /*
         * An interrupt to a powered-off thread powers it on (via 1BL) and is
         * consumed by that: delivering it later as well makes the kernel's
         * IPI handler switch to a context that isn't prepared yet.
         */
        x360_wake_from_1bl(s, n);
        return;
    }
    s->iic[n].pending |= 1u << (vec / 4);
    iic_update(s, n);
}

/*
 * The USB host controllers' interrupt lines are level-triggered: a line
 * still high at EOI (a transfer completed while the ISR ran, after it read
 * the status register) interrupts again.  Without this the completion is
 * lost and the mass-storage driver waits forever for its data phase, never
 * fetching the status (CSW).
 */
#define X360_IRQ_OHCI0 0x2C
#define X360_IRQ_EHCI0 0x30

static void x360_usb_irq_reassert(Xbox360MachineState *s)
{
    if (s->ohci0_level) {
        x360_route_irq(s, 0x20, X360_IRQ_OHCI0);
    }
    if (s->ehci0_level) {
        x360_route_irq(s, 0x24, X360_IRQ_EHCI0);
    }
}

static uint64_t iic_read_locked(void *opaque, hwaddr addr, unsigned size)
{
    Xbox360MachineState *s = opaque;
    int n = addr / 0x1000;
    hwaddr reg = addr & 0xfff;
    Xbox360IIC *ic;
    uint64_t r = 0;

    if (n >= X360_NR_THREADS) {
        return s->iic_misc[(addr - 0x6000) / 8 % ARRAY_SIZE(s->iic_misc)];
    }
    ic = &s->iic[n];
    switch (reg) {
    case 0x00:
        r = ic->self_mask;
        break;
    case 0x08:
        r = ic->ctpr;
        break;
    case 0x50: {
        /*
         * Acknowledge: return the highest pending vector above the task
         * priority and mark it in service.  The priority itself is left
         * alone; the kernel manages it (see xenon-emu's XenonIIC).
         */
        int top = ic->pending ? 31 - clz32(ic->pending) : -1;
        if (top >= 0 && (uint64_t)top * 4 > ic->ctpr) {
            ic->pending &= ~(1u << top);
            ic->inservice |= 1u << top;
            r = top * 4;
            if (x360_tl() && (r == 0x58 || r == 0x54)) {
                fprintf(stderr, "TL %" PRId64 " ack%02x t%d\n",
                        get_clock() / 1000, (unsigned)r, n);
            }
        } else {
            r = IIC_SPURIOUS;
        }
        iic_update(s, n);
        break;
    }
    case 0x70:
        r = ic->reg70;
        break;
    default:
        qemu_log_mask(LOG_UNIMP, "xbox360: IIC%d read 0x%03" HWADDR_PRIx "\n",
                      n, reg);
    }
    qemu_log_mask(CPU_LOG_INT, "iic%d R %03x -> %" PRIx64 " (by cpu %d)\n", n,
                  (unsigned)reg, r, current_cpu ? current_cpu->cpu_index : -1);
    return r;
}

static void iic_write_locked(void *opaque, hwaddr addr, uint64_t val,
                             unsigned size)
{
    Xbox360MachineState *s = opaque;
    int n = addr / 0x1000;
    hwaddr reg = addr & 0xfff;
    Xbox360IIC *ic;

    if (n >= X360_NR_THREADS) {
        s->iic_misc[(addr - 0x6000) / 8 % ARRAY_SIZE(s->iic_misc)] = val;
        return;
    }
    ic = &s->iic[n];
    qemu_log_mask(
        CPU_LOG_INT,
        "iic%d W %03x <- %" PRIx64 " (by cpu %d"
        " pir %" PRIx64 " hsprg0 %" PRIx64 ")\n",
        n, (unsigned)reg, val, current_cpu ? current_cpu->cpu_index : -1,
        current_cpu ? (uint64_t)cpu_env(current_cpu)->spr[SPR_PIR] : 0,
        current_cpu ? (uint64_t)cpu_env(current_cpu)->spr[SPR_HSPRG0] : 0);
    switch (reg) {
    case 0x00:
        ic->self_mask = val;
        break;
    case 0x08:
        ic->ctpr = val & 0xff;
        iic_update(s, n);
        break;
    case 0x10: {                    /* send IPI: (thread mask << 16) | vec */
        unsigned mask = (val >> 16) & 0x3f;
        for (int t = 0; t < X360_NR_THREADS; t++) {
            if (mask & (1 << t)) {
                iic_raise(s, t, val & 0x7c);
            }
        }
        break;
    }
    case 0x60:                      /* EOI */
    case 0x68:                      /* EOI and set task priority */
        if (ic->inservice) {
            ic->inservice &= ~(1u << (31 - clz32(ic->inservice)));
        }
        if (reg == 0x68) {
            ic->ctpr = val & 0xff;
        }
        x360_usb_irq_reassert(s);
        iic_update(s, n);
        break;
    case 0x70:
        ic->reg70 = val;
        break;
    default:
        qemu_log_mask(LOG_UNIMP, "xbox360: IIC%d write 0x%03" HWADDR_PRIx
                      " = 0x%" PRIx64 "\n", n, reg, val);
    }
}

/*
 * The IIC region is lockless (no BQL around the handlers): the kernel writes
 * the task priority on every IRQL raise/lower, and taking the BQL for each
 * was a large share of busy vCPU time.  Plain registers and a priority
 * write that does not change the interrupt line run without the BQL;
 * everything else takes it.  X360_IIC_BQL=1 restores the locked path.
 *
 * Priority write vs. a concurrent raise (pending updated under the BQL):
 * the writer stores ctpr, full barrier, loads pending; iic_update stores
 * pending, full barrier, loads ctpr.  At least one side sees the other's
 * store, and a writer that would change the line re-runs iic_update under
 * the BQL, so the line ends up matching the final state.
 */
static bool iic_bql_always(void)
{
    static int v = -1;
    if (v < 0) {
        v = getenv("X360_IIC_BQL") != NULL;
    }
    return v;
}

static uint64_t xma_stat
    [7]; /* XMA packets, samples, errors, kicks, peak, loops, host bytes */
static uint64_t x360_iic_acc[2];      /* reads, writes (X360_PERF) */
/* accesses that took the BQL: reads, writes, EOIs (X360_PERF) */
static uint64_t x360_iic_locked[3];
/* X360_CTL eoi_lf=0|1: lock-free EOI (default on) */
static int x360_eoi_lockless = 1;

static uint64_t iic_read(void *opaque, hwaddr addr, unsigned size)
{
    Xbox360MachineState *s = opaque;
    qatomic_inc(&x360_iic_acc[0]);
    int n = addr / 0x1000;
    hwaddr reg = addr & 0xfff;
    uint64_t r;

    if (bql_locked()) {
        return iic_read_locked(opaque, addr, size);
    }
    if (!iic_bql_always()) {
        if (n >= X360_NR_THREADS) {
            return qatomic_read(&s->iic_misc[(addr - 0x6000) / 8 %
                                             ARRAY_SIZE(s->iic_misc)]);
        }
        switch (reg) {
        case 0x00:
            return qatomic_read(&s->iic[n].self_mask);
        case 0x08:
            return qatomic_read(&s->iic[n].ctpr);
        case 0x70:
            return qatomic_read(&s->iic[n].reg70);
        }
    }
    qatomic_inc(&x360_iic_locked[0]);
    bql_lock();
    r = iic_read_locked(opaque, addr, size);
    bql_unlock();
    return r;
}

static void iic_write(void *opaque, hwaddr addr, uint64_t val, unsigned size)
{
    Xbox360MachineState *s = opaque;
    qatomic_inc(&x360_iic_acc[1]);
    int n = addr / 0x1000;
    hwaddr reg = addr & 0xfff;

    if (bql_locked()) {
        iic_write_locked(opaque, addr, val, size);
        return;
    }
    if (!iic_bql_always()) {
        if (n >= X360_NR_THREADS) {
            qatomic_set(&s->iic_misc[(addr - 0x6000) / 8 %
                                     ARRAY_SIZE(s->iic_misc)], val);
            return;
        }
        switch (reg) {
        case 0x00:
            qatomic_set(&s->iic[n].self_mask, val);
            return;
        case 0x70:
            qatomic_set(&s->iic[n].reg70, val);
            return;
        case 0x08: {
            Xbox360IIC *ic = &s->iic[n];
            uint32_t seq0 = qatomic_read(&ic->upd_seq);
            /* read upd_seq before the state it guards (seqlock read side) */
            smp_rmb();
            qatomic_set(&ic->ctpr, val & 0xff);
            /* store the priority before checking the line (iic_update) */
            smp_mb();
            if (!s->cpu[n]) {
                return;
            }
            iic_lockfree_settle(s, n, seq0);
            return;
        }
        case 0x60:                  /* EOI */
        case 0x68: {                /* EOI and set task priority */
            /*
             * Lock-free when the owning thread EOIs its own controller (only
             * it acks and EOIs, so inservice has a single writer) and no
             * level-triggered USB line needs re-asserting.  The task
             * priority store follows the 0x08 protocol above: store,
             * barrier, compare the line, and take the BQL only if it must
             * change.
             */
            Xbox360IIC *ic = &s->iic[n];
            uint32_t ins;

            if (!qatomic_read(&x360_eoi_lockless) || !s->cpu[n] ||
                current_cpu != CPU(s->cpu[n]) ||
                qatomic_read(&s->ohci0_level) ||
                qatomic_read(&s->ehci0_level)) {
                break;
            }
            uint32_t seq0 = qatomic_read(&ic->upd_seq);
            /* read upd_seq before the state it guards (seqlock read side) */
            smp_rmb();
            ins = qatomic_read(&ic->inservice);
            if (ins) {
                qatomic_set(&ic->inservice, ins & ~(1u << (31 - clz32(ins))));
            }
            if (reg == 0x68) {
                qatomic_set(&ic->ctpr, val & 0xff);
            }
            /* store before checking the line (pairs with iic_update) */
            smp_mb();
            iic_lockfree_settle(s, n, seq0);
            return;
        }
        }
    }
    qatomic_inc(&x360_iic_locked[reg == 0x60 || reg == 0x68 ? 2 : 1]);
    bql_lock();
    iic_write_locked(opaque, addr, val, size);
    bql_unlock();
}

static const MemoryRegionOps iic_ops = {
    .read = iic_read,
    .write = iic_write,
    .endianness = DEVICE_BIG_ENDIAN,
    .valid = { .min_access_size = 4, .max_access_size = 8 },
    .impl = { .min_access_size = 8, .max_access_size = 8 },
};

/* ------------------------------------------------------------------ */
/* UART (southbridge, 0xea001000)                                      */

static uint8_t uart_rx_buf[64];
static unsigned uart_rx_head, uart_rx_len;

static uint64_t uart_read(void *opaque, hwaddr addr, unsigned size)
{
    Xbox360MachineState *s = opaque;
    uint32_t r = 0;

    switch (addr) {
    case 0x10:                      /* RX data in the top byte */
        if (uart_rx_len) {
            r = (uint32_t)uart_rx_buf[uart_rx_head] << 24;
            uart_rx_head = (uart_rx_head + 1) % sizeof(uart_rx_buf);
            uart_rx_len--;
            qemu_chr_fe_accept_input(&s->serial);
        }
        break;
    case 0x18:                      /* status: TX empty | RX ready */
        r = 0x02000000 | (uart_rx_len ? 0x01000000 : 0);
        break;
    case 0x1c:
        r = s->uart_cfg;
        break;
    }
    return r;
}

static void uart_write(void *opaque, hwaddr addr, uint64_t val, unsigned size)
{
    Xbox360MachineState *s = opaque;

    switch (addr) {
    case 0x14: {
        uint8_t c = val >> 24;
        qemu_chr_fe_write_all(&s->serial, &c, 1);
        break;
    }
    case 0x1c:
        s->uart_cfg = val;
        break;
    }
}

static const MemoryRegionOps uart_ops = {
    .read = uart_read,
    .write = uart_write,
    .endianness = DEVICE_BIG_ENDIAN,
    .valid = { .min_access_size = 4, .max_access_size = 4 },
    .impl = { .min_access_size = 4, .max_access_size = 4 },
};

static int uart_can_receive(void *opaque)
{
    return sizeof(uart_rx_buf) - uart_rx_len;
}

static void uart_receive(void *opaque, const uint8_t *buf, int size)
{
    for (int i = 0; i < size && uart_rx_len < sizeof(uart_rx_buf); i++) {
        uart_rx_buf[(uart_rx_head + uart_rx_len++) % sizeof(uart_rx_buf)] =
            buf[i];
    }
}

/* ------------------------------------------------------------------ */
/* SMC (system management controller) message FIFO, 0xea001080          */
/*   0x80 TX data, 0x84 TX control (bit 2: ready / start)               */
/*   0x90 RX data, 0x94 RX control (bit 2: message available)           */
/* Control registers are little-endian (libxenon uses read32/write32).  */

static void smc_reply(Xbox360MachineState *s, const uint8_t *msg)
{
    /*
     * The SMC has a single reply buffer: a new command's reply replaces
     * any reply software never read (the kernel doesn't read every one).
     */
    s->smc_rx_head = 0;
    s->smc_rx_count = 1;
    s->smc_rx_pos = 0;
    memcpy(s->smc_rx[0], msg, 16);
}

/*
 * HANA (video scaler) register reset values for fat consoles, read and
 * written over SMC I2C.  From xenon-emu (Core/PCI/Devices/SMC/HANA_State.h,
 * GPL-2.0).
 */
static const uint32_t x360_fat_hana_reset[256] = {
    0x00000000, 0x0000001f, 0x00000000, 0x00000000, 0x00000000, 0xffffffff,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0xffffffff,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff,
    0xffffffff, 0xffffffff, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0xffffffff, 0xffffffff,
    0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff,
    0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff,
    0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff,
    0xffffffff, 0xdeadbeef, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00001001, 0x00011a78, 0x00000000,
    0x00000000, 0x00000000, 0xdeadbeef, 0x00000000, 0x00000000, 0xffffffff,
    0xffffffff, 0x0000008f, 0xffffffff, 0xffffffff, 0x00000000, 0xffffffff,
    0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff,
    0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff,
    0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff,
    0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff,
    0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff,
    0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff,
    0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff,
    0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff,
    0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff,
    0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff,
    0xffffffff, 0xffffffff, 0x00000000, 0xffffffff, 0xffffffff, 0xffffffff,
    0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff,
    0xffffffff, 0x020c804e, 0x08e84014, 0x00000014, 0x00055a9d, 0x001f4a9f,
    0x002cfe1f, 0x09832017, 0x0990e00e, 0x00000000, 0x00000000, 0x0000000f,
    0x0000000f, 0x00000020, 0x00000002, 0x00000004, 0x000042aa, 0xffffffff,
    0xffffffff, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x8436f666,
    0x0000001b, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff,
    0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff,
    0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff,
    0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff,
    0x00000000, 0x00000000, 0x00010001, 0x00000000,
};


/*
 * HDMI transmitter DDC master (SMC I2C device 0xb9, DDC sub-commands 0x11
 * read / 0x21 write / 0x81 burst write).  The kernel programs it like a
 * Silicon Image transmitter: 0xed slave address (0xa0 = EDID), 0xee
 * segment, 0xef offset, 0xf0/0xf1 byte count, 0xf3 command (0x02/0x04
 * read, 0x09 clear FIFO), then polls 0xf2 status / 0xf5 FIFO count and
 * reads the bytes from 0xf4.  Behind it sits an HDMI display whose EDID is
 * built from the window size (x360_edid_build; 1080p without a window), so
 * the kernel picks an HD widescreen mode instead of its 640x480 fallback.
 */

/*
 * EDID for the emulated HDMI display, built from the window size: the
 * Xbox 360 output modes that fit in it, the largest preferred (first
 * detailed timing), CEA extension with the matching VICs, basic LPCM
 * audio and an HDMI VSDB (so the console keeps HDMI audio).  Timings are
 * the CEA/DMT/CVT-RB ones for 60 Hz.
 */
typedef struct X360Mode {
    int w, h, pclk_khz;                     /* pixel clock */
    int hfp, hsync, hbp, vfp, vsync, vbp;
    uint8_t std1, std2;                     /* standard timing (0 = none) */
    uint8_t vic;                            /* CEA video ID (0 = none) */
} X360Mode;

static const X360Mode x360_modes[] = {
    {  640,  480,  25175, 16,  96,  48,  10, 2, 33, 0x00, 0x00,  1 },
    {  848,  480,  33750, 16, 112, 112,   6, 8, 23, 0x00, 0x00,  0 },
    { 1024,  768,  65000, 24, 136, 160,   3, 6, 29, 0x61, 0x40,  0 },
    { 1280,  720,  74250, 110, 40, 220,   5, 5, 20, 0x81, 0xc0,  4 },
    { 1280,  768,  68250, 48,  32,  80,   3, 7, 12, 0x00, 0x00,  0 },
    { 1280, 1024, 108000, 48, 112, 248,   1, 3, 38, 0x81, 0x80,  0 },
    { 1360,  768,  85500, 64, 112, 256,   3, 6, 18, 0x00, 0x00,  0 },
    { 1440,  900,  88750, 48,  32,  80,   3, 6, 17, 0x95, 0x00,  0 },
    { 1680, 1050, 119000, 48,  32,  80,   3, 6, 21, 0xb3, 0x00,  0 },
    { 1920, 1080, 148500, 88,  44, 148,   4, 5, 36, 0xd1, 0xc0, 16 },
};

static void edid_dtd(uint8_t *d, const X360Mode *m)
{
    int hb = m->hfp + m->hsync + m->hbp, vb = m->vfp + m->vsync + m->vbp;
    int pc = m->pclk_khz / 10, hmm = 708, vmm = 398;    /* 32" 16:9 */

    d[0] = pc & 0xff; d[1] = pc >> 8;
    d[2] = m->w & 0xff; d[3] = hb & 0xff;
    d[4] = (m->w >> 8) << 4 | hb >> 8;
    d[5] = m->h & 0xff; d[6] = vb & 0xff;
    d[7] = (m->h >> 8) << 4 | vb >> 8;
    d[8] = m->hfp & 0xff; d[9] = m->hsync & 0xff;
    d[10] = (m->vfp & 15) << 4 | (m->vsync & 15);
    d[11] = (m->hfp >> 8) << 6 | (m->hsync >> 8) << 4 |
            (m->vfp >> 4) << 2 | m->vsync >> 4;
    d[12] = hmm & 0xff; d[13] = vmm & 0xff;
    d[14] = (hmm >> 8) << 4 | vmm >> 8;
    d[15] = d[16] = 0;
    d[17] = 0x1e;                           /* digital, +hsync +vsync */
}

static void edid_sum(uint8_t *b)
{
    uint8_t c = 0;
    for (int i = 0; i < 127; i++) {
        c += b[i];
    }
    b[127] = -c;
}

/* largest mode that fits; returns its index */
static int x360_edid_build(uint8_t *e, int maxw, int maxh)
{
    static const uint8_t head[] = {
        0x00, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00, 0x44, 0xad, 0x60, 0x36,
        0x01, 0x00, 0x00, 0x00, 0x01, 0x1e, 0x01, 0x03, 0x80, 0x48, 0x28, 0x78,
        0x0a, 0xee, 0x91, 0xa3, 0x54, 0x4c, 0x99, 0x26, 0x0f, 0x50, 0x54,
    };
    int n = ARRAY_SIZE(x360_modes), top = 0, k;
    uint8_t *d, *c;

    for (int i = 0; i < n; i++) {
        if (x360_modes[i].w <= maxw && x360_modes[i].h <= maxh &&
            x360_modes[i].w * x360_modes[i].h >=
            x360_modes[top].w * x360_modes[top].h) {
            top = i;
        }
    }
    memset(e, 0, 256);
    memcpy(e, head, sizeof(head));
    /* established timings: 640x480@60, 1024x768@60 (if they fit) */
    e[0x23] = 0x20;
    e[0x24] = x360_modes[top].w >= 1024 && x360_modes[top].h >= 768 ? 0x08 : 0;
    e[0x25] = 0;
    k = 0;
    for (int i = 0; i < 8; i++) {
        e[0x26 + i * 2] = e[0x27 + i * 2] = 0x01;          /* unused */
    }
    for (int i = 0; i < n && k < 8; i++) {
        const X360Mode *m = &x360_modes[i];
        if (m->std1 && m->w <= x360_modes[top].w && m->h <= x360_modes[top].h) {
            e[0x26 + k * 2] = m->std1;
            e[0x27 + k * 2] = m->std2;
            k++;
        }
    }
    edid_dtd(e + 0x36, &x360_modes[top]);                  /* preferred */
    d = e + 0x48;                                           /* monitor name */
    memcpy(d, "\0\0\0\xfc\0QEMU 360 HDMI\n", 18);
    d = e + 0x5a;                                           /* range limits */
    memcpy(d, "\0\0\0\xfd\0\x17\x3d\x0f\x44\x11\0\x0a      ", 18);
    if (top != 3 && x360_modes[3].w <= x360_modes[top].w &&
        x360_modes[3].h <= x360_modes[top].h) {
        edid_dtd(e + 0x6c, &x360_modes[3]);                 /* also 720p */
    } else {
        memcpy(e + 0x6c, "\0\0\0\x10\0", 5);             /* dummy */
    }
    e[0x7e] = 1;                                            /* extensions */
    edid_sum(e);

    /* CEA-861 extension */
    c = e + 128;
    c[0] = 0x02; c[1] = 0x03;
    c[3] = 0x40;                                            /* basic audio */
    d = c + 4;
    {
        uint8_t vics[8];
        int nv = 0;
        for (int i = 0; i < n; i++) {
            const X360Mode *m = &x360_modes[i];
            if (m->vic && m->w <= x360_modes[top].w &&
                m->h <= x360_modes[top].h) {
                vics[nv++] = m->vic | (i == top ? 0x80 : 0);  /* native */
            }
        }
        *d++ = 0x40 | nv;                                   /* video block */
        for (int i = nv - 1; i >= 0; i--) {
            *d++ = vics[i];
        }
    }
    *d++ = 0x23; *d++ = 0x09; *d++ = 0x07; *d++ = 0x07;     /* LPCM 2ch */
    *d++ = 0x83; *d++ = 0x01; *d++ = 0x00; *d++ = 0x00;     /* speakers */
    *d++ = 0x65; *d++ = 0x03; *d++ = 0x0c; *d++ = 0x00;     /* HDMI VSDB */
    *d++ = 0x10; *d++ = 0x00;
    c[2] = d - c;                                           /* DTDs start */
    edid_sum(c);
    return top;
}

/*
 * Window size from the UI (cocoa sends points).  The console reads the
 * EDID once, at boot, and has no hot plug: the window size at that point
 * picks the HDMI mode, and later resizes only scale the picture.  The EDID
 * is not touched while a DDC read is in progress.
 */
static void x360_ui_info(void *opaque, uint32_t head, QemuUIInfo *info)
{
    Xbox360MachineState *s = opaque;

    if (!info->width || !info->height || getenv("X360_FIXED_EDID") ||
        s->ddc_left) {
        return;
    }
    int top = x360_edid_build(s->edid, info->width, info->height);
    s->edid_w = x360_modes[top].w;
    s->edid_h = x360_modes[top].h;
}

static void ddc_write(Xbox360MachineState *s, uint8_t reg, uint8_t v)
{
    s->ddc_reg[reg] = v;
    if (reg != 0xf3) {
        return;
    }
    switch (v & 0x0f) {
    case 0x02: case 0x04: {                     /* (enhanced) sequential read */
        unsigned seg = (v & 0x0f) == 0x04 ? s->ddc_reg[0xee] : 0;
        s->ddc_left = s->ddc_reg[0xf0] | (s->ddc_reg[0xf1] & 3) << 8;
        s->ddc_pos = seg * 256 + s->ddc_reg[0xef];
        if (s->ddc_reg[0xed] != 0xa0 || getenv("X360_NO_EDID")) {
            s->ddc_left = 0;                    /* nothing else on the bus */
        }
        if (CGETENV("X360_DDCLOG")) {
            fprintf(stderr, "ddc read t=%.1fs dev %02x seg %u off %u len %u\n",
                    qemu_clock_get_ms(QEMU_CLOCK_VIRTUAL) / 1000.0,
                    s->ddc_reg[0xed], seg, s->ddc_reg[0xef], s->ddc_left);
        }
        break;
    }
    default:                                    /* clear FIFO, abort, ... */
        s->ddc_left = 0;
        break;
    }
}

static uint8_t ddc_read(Xbox360MachineState *s, uint8_t reg)
{
    switch (reg) {
    case 0xf2:                                  /* status: idle (+FIFO empty) */
        return s->ddc_left ? 0x00 : 0x02;
    case 0xf4:                                  /* FIFO data */
        if (!s->ddc_left) {
            return 0;
        }
        s->ddc_left--;
        return s->edid[s->ddc_pos++ & 0xff];
    case 0xf5:                                  /* FIFO count (16 deep) */
        return MIN(s->ddc_left, 16);
    }
    return s->ddc_reg[reg];
}

static void smc_command(Xbox360MachineState *s)
{
    const uint8_t *m = s->smc_tx;
    uint8_t r[16];

    /*
     * Every command is answered (unknown ones echo the request), except
     * 0x99 (front-panel LEDs) - as in xenon-emu's SMC.  The kernel waits
     * for replies to e.g. 0x90 (Argon).
     */
    memcpy(r, m, sizeof(r));

    qemu_log_mask(LOG_UNIMP, "xbox360: SMC cmd %02x %02x %02x %02x %02x "
                  "%02x %02x %02x\n", m[0], m[1], m[2], m[3], m[4], m[5],
                  m[6], m[7]);
    switch (m[0]) {
    case 0x01:              /* power-on reason: power button */
        r[1] = 0x11;
        break;
    case 0x82:              /* power: 04 = reboot, 01 = power off */
        /*
         * The dashboard reboots after first-run setup ("go play"), the
         * DashLaunch installer after installing, etc.  Reboot = machine
         * reset: the boot chain runs again from the (saved) NAND.
         */
        if (m[1] == 0x04) {
            info_report("xbox360: SMC: reboot requested");
            save_nand(s);
            qemu_system_reset_request(SHUTDOWN_CAUSE_GUEST_RESET);
            return;
        }
        if (m[1] == 0x01) {
            info_report("xbox360: SMC: power off requested");
            qemu_system_shutdown_request(SHUTDOWN_CAUSE_GUEST_SHUTDOWN);
            return;
        }
        break;
    case 0x04:              /* query RTC */
    case 0x85: {            /* set RTC */
        /*
         * Real-time clock: 40-bit little-endian count of milliseconds
         * since 2001-01-01 00:00 UTC (Free60), runs from the host's UTC
         * clock.  Without it the console believes it is 2001 and Xbox
         * Live's Kerberos KDC answers with KRB_AP_ERR_SKEW.
         */
        int64_t host = g_get_real_time() / 1000 - 978307200000LL;
        if (getenv("X360_RTC_DAYS")) {      /* debug: shift the clock */
            host += (int64_t)atoi(getenv("X360_RTC_DAYS")) * 86400000LL;
        }
        if (m[0] == 0x85) {
            uint64_t t = 0;
            for (int i = 0; i < 5; i++) {
                t |= (uint64_t)m[1 + i] << (8 * i);
            }
            s->rtc_offset_ms = (int64_t)t - host;
            return;                         /* no reply */
        }
        memset(r, 0, sizeof(r));
        r[0] = 0x04;
        uint64_t t = host + s->rtc_offset_ms;
        for (int i = 0; i < 5; i++) {
            r[1 + i] = t >> (8 * i);
        }
        break;
    }
    case 0x0a:              /* tray state: 0x62 = closed (0x60 = open) */
        r[1] = 0x62;
        break;
    case 0x0f:              /* AV pack: HDMI-capable, VGA multi-out */
        r[1] = 0x1f;
        break;
    case 0x11:              /* I2C / SMBus (xenon-emu's SMC model) */
        memcpy(r, m, sizeof(r));            /* reply reuses the request */
        r[1] = 0;
        switch (m[1]) {
        case 0x03:                          /* DDC lock */
        case 0x05:                          /* DDC unlock */
        case 0x20:                          /* I2C write */
            break;
        case 0x21:                          /* DDC write */
            ddc_write(s, m[6], m[7]);
            break;
        case 0x10:                          /* read */
            if (m[5] == 0xf0) {             /* HANA register */
                stl_le_p(r + 4, s->smc_ana[m[6]]);
            } else {                        /* other I2C devices */
                unsigned a = m[6] + (m[3] == 0x8d ? 0x200 : 0x100);
                memset(r + 3, 0, 4);
                if (a == 0x102) {
                    r[3] = 0x53;
                    r[4] = 0x92;
                }
            }
            break;
        case 0x11:                          /* DDC read */
            /* m[2] = byte count (FIFO reads take up to 13 at once) */
            memset(r + 3, 0, sizeof(r) - 3);
            for (unsigned i = 0; i < MAX(m[2], 1) && 3 + i < sizeof(r); i++) {
                r[3 + i] = ddc_read(s, m[6]);
            }
            break;
        case 0x60:                          /* HANA register write */
            s->smc_ana[m[6]] = ldl_le_p(m + 8);
            break;
        case 0x81:                          /* DDC burst write */
            /* DDC_ADDR (0xed) .. DDC_CMD (0xf3) in one message */
            for (unsigned i = 0; m[6] + i <= 0xff && 7 + i < 16; i++) {
                ddc_write(s, m[6] + i, m[7 + i]);
                if (m[6] + i == 0xf3) {
                    break;
                }
            }
            break;
        default:
            r[1] = 1;                       /* failed */
        }
        break;
    case 0x12:              /* SMC version */
        r[1] = 0x41; r[2] = 0x02; r[3] = 0x03;
        break;
    case 0x90:              /* Argon (RF module) request */
        /*
         * Answered by an async event (0x83) with code 0x44, which the
         * kernel's SMI handler routes to the waiting 0x90 caller.  Byte 2
         * bit 6 = error, byte 3 = feature bits (none).
         */
        memset(r, 0, sizeof(r));
        r[0] = 0x83;
        r[1] = 0x44;
        break;
    case 0x99:              /* front-panel LEDs: no reply */
        return;
    default:
        break;
    }
    smc_reply(s, r);
}

static uint64_t smc_read_(Xbox360MachineState *s, hwaddr addr);
static uint64_t smc_read(void *opaque, hwaddr addr, unsigned size)
{
    uint64_t v = smc_read_(opaque, addr);
    static unsigned n;

    if (getenv("X360_SMCLOG") && n++ < 200) {
        qemu_log("smc R %02x -> %08x\n", (unsigned)addr, (uint32_t)v);
    }
    return v;
}

static uint64_t smc_read_(Xbox360MachineState *s, hwaddr addr)
{

    switch (addr) {
    case 0x04:                                  /* TX control */
        return bswap32(4);
    case 0x10: {                                /* RX data (raw) */
        uint8_t *msg;
        uint32_t v;
        if (!s->smc_rx_count) {
            return 0;
        }
        msg = s->smc_rx[s->smc_rx_head];
        v = ldl_be_p(msg + s->smc_rx_pos);
        s->smc_rx_pos += 4;
        if (s->smc_rx_pos == 16) {
            s->smc_rx_pos = 0;
            s->smc_rx_head = (s->smc_rx_head + 1) % ARRAY_SIZE(s->smc_rx);
            s->smc_rx_count--;
        }
        return v;
    }
    case 0x14:                                  /* RX control */
        return s->smc_rx_count ? bswap32(4) : 0;
    }
    return 0;
}

static void smc_write(void *opaque, hwaddr addr, uint64_t val, unsigned size)
{
    Xbox360MachineState *s = opaque;

    if (getenv("X360_SMCLOG")) {
        qemu_log("smc W %02x <- %08x\n", (unsigned)addr, (uint32_t)val);
    }

    switch (addr) {
    case 0x00:                                  /* TX data (raw) */
        if (s->smc_tx_pos < 16) {
            stl_be_p(s->smc_tx + s->smc_tx_pos, val);
            s->smc_tx_pos += 4;
        }
        break;
    case 0x04:                                  /* TX control */
        if (bswap32(val) & 4) {
            s->smc_tx_pos = 0;
            memset(s->smc_tx, 0, sizeof(s->smc_tx));
        } else if (s->smc_tx_pos) {
            /* end of message; unwritten bytes are zero (CB_B sends 4) */
            s->smc_rx_count = 0;                /* old reply is dropped */
            s->smc_rx_pos = 0;
            smc_command(s);
            s->smc_tx_pos = 0;
            /* reply ready: raise the SMI interrupt if the kernel enabled it */
            if (s->smc_rx_count &&
                (s->smc_ctl[(0x5c - 0x50) / 4] & 0xc)) {
                s->smc_ctl[0] = 0x10000000;             /* 0x50: pending */
                x360_route_irq(s, 0x1c, X360_IRQ_SMM);
            }
        }
        break;
    case 0x14:                                  /* RX control */
        if (!(bswap32(val) & 4) && s->smc_rx_pos) {
            /*
             * End of read: a partially read reply is discarded (CB_B reads
             * only 8 bytes of the 0x12 reply; keeping the rest would make
             * every later reply arrive one command late).
             */
            s->smc_rx_pos = 0;
            if (s->smc_rx_count) {
                s->smc_rx_head = (s->smc_rx_head + 1) % ARRAY_SIZE(s->smc_rx);
                s->smc_rx_count--;
            }
        }
        break;
    }
}

/*
 * IR media remote: the SMC reports received IR codes as an async message
 * 83 23 xx code (libxenon's xenon_smc_handle_bulk).  Keyboard keys are
 * mapped to Media Center remote codes, which the dashboard understands.
 * Events are posted only while the SMC FIFO is idle.
 */
static void smc_ir_pump(Xbox360MachineState *s)
{
    uint8_t msg[16] = { 0x83, 0x23 };

    if (!s->ir_count || s->smc_rx_count || s->smc_tx_pos ||
        !(s->smc_ctl[(0x5c - 0x50) / 4] & 0xc)) {
        return;
    }
    s->ir_toggle ^= 0x80;
    msg[2] = s->ir_toggle;
    msg[3] = s->ir_queue[s->ir_head];
    s->ir_head = (s->ir_head + 1) % ARRAY_SIZE(s->ir_queue);
    s->ir_count--;
    memcpy(s->smc_rx[0], msg, 16);
    s->smc_rx_head = 0;
    s->smc_rx_pos = 0;
    s->smc_rx_count = 1;
    s->smc_ctl[0] = 0x10000000;
    x360_route_irq(s, 0x1c, X360_IRQ_SMM);
}

/*
 * Keyboard -> emulated Xbox 360 controller (default) or, with
 * X360_KBD=remote, -> IR media remote.  Controller keys: arrows = D-pad,
 * Enter/A = A, Esc/Backspace/B = B, X, Y, Space = Start, Tab = Back,
 * G/Home = Guide, Q/E = LB/RB, 1/3 = LT/RT.
 */
static bool x360_kbd_pad(QKeyCode q, bool down)
{
    static X360PadInput in;
    uint16_t bit = 0;

    switch (q) {
    case Q_KEY_CODE_UP:
        bit = X360PAD_DUP;
        break;
    case Q_KEY_CODE_DOWN:
        bit = X360PAD_DDOWN;
        break;
    case Q_KEY_CODE_LEFT:
        bit = X360PAD_DLEFT;
        break;
    case Q_KEY_CODE_RIGHT:
        bit = X360PAD_DRIGHT;
        break;
    case Q_KEY_CODE_RET:
    case Q_KEY_CODE_A:
        bit = X360PAD_A;
        break;
    case Q_KEY_CODE_ESC:
    case Q_KEY_CODE_BACKSPACE:
    case Q_KEY_CODE_B:
        bit = X360PAD_B;
        break;
    case Q_KEY_CODE_X:
        bit = X360PAD_X;
        break;
    case Q_KEY_CODE_Y:
        bit = X360PAD_Y;
        break;
    case Q_KEY_CODE_SPC:
        bit = X360PAD_START;
        break;
    case Q_KEY_CODE_TAB:
        bit = X360PAD_BACK;
        break;
    case Q_KEY_CODE_G:
    case Q_KEY_CODE_HOME:
        bit = X360PAD_GUIDE;
        break;
    case Q_KEY_CODE_Q:
        bit = X360PAD_LB;
        break;
    case Q_KEY_CODE_E:
        bit = X360PAD_RB;
        break;
    case Q_KEY_CODE_1:
        in.lt = down ? 255 : 0;
        goto out;
    case Q_KEY_CODE_3:
        in.rt = down ? 255 : 0;
        goto out;
    default:
        return false;
    }
    if (down) {
        in.buttons |= bit;
    } else {
        in.buttons &= ~bit;
    }
out:
    x360pad_set_extra(&in);
    return true;
}

static void x360_kbd_event(DeviceState *dev, QemuConsole *src,
                           QemuInputEvent *evt)
{
    Xbox360MachineState *s = x360_state;
    int code = -1;
    static int remote = -1;

    if (evt->type != INPUT_EVENT_KIND_KEY) {
        return;
    }
    if (remote < 0) {
        const char *e = getenv("X360_KBD");
        remote = (e && !strcmp(e, "remote")) || getenv("X360_NOPAD");
    }
    if (!remote) {
        x360_kbd_pad(qemu_input_linux_to_qcode(evt->key.key), evt->key.down);
        return;
    }
    if (!evt->key.down) {
        return;
    }
    switch (qemu_input_linux_to_qcode(evt->key.key)) {
    case Q_KEY_CODE_UP:
        code = 0x1e;
        break;
    case Q_KEY_CODE_DOWN:
        code = 0x1f;
        break;
    case Q_KEY_CODE_LEFT:
        code = 0x20;
        break;
    case Q_KEY_CODE_RIGHT:
        code = 0x21;
        break;
    case Q_KEY_CODE_RET:
        code = 0x22;
        break; /* OK */
    case Q_KEY_CODE_BACKSPACE:
    case Q_KEY_CODE_ESC:
        code = 0x23;
        break; /* Back */
    case Q_KEY_CODE_A:
        code = 0x66;
        break; /* A */
    case Q_KEY_CODE_B:
        code = 0x67;
        break; /* B */
    case Q_KEY_CODE_X:
        code = 0x68;
        break; /* X */
    case Q_KEY_CODE_Y:
        code = 0x65;
        break; /* Y */
    case Q_KEY_CODE_G:
    case Q_KEY_CODE_HOME:
        code = 0x64;
        break; /* Xbox guide */
    case Q_KEY_CODE_I:
        code = 0x0f;
        break; /* Info */
    case Q_KEY_CODE_SPC:
        code = 0x16;
        break; /* Play */
    default:
        break;
    }
    if (code < 0 || s->ir_count == ARRAY_SIZE(s->ir_queue)) {
        return;
    }
    s->ir_queue[(s->ir_head + s->ir_count++) % ARRAY_SIZE(s->ir_queue)] = code;
    smc_ir_pump(s);
}

static const QemuInputHandler x360_kbd_handler = {
    .name  = "Xbox 360 controller / IR remote (keyboard)",
    .mask  = INPUT_EVENT_MASK_KEY,
    .event = x360_kbd_event,
};

static const MemoryRegionOps smc_ops = {
    .read = smc_read,
    .write = smc_write,
    .endianness = DEVICE_BIG_ENDIAN,
    .valid = { .min_access_size = 4, .max_access_size = 4 },
    .impl = { .min_access_size = 4, .max_access_size = 4 },
};

/* ------------------------------------------------------------------ */
/* SFCX NAND controller, 0xea00c000 (little-endian registers)          */

enum {
    SFCX_CONFIG = 0x00, SFCX_STATUS = 0x04, SFCX_COMMAND = 0x08,
    SFCX_ADDRESS = 0x0c, SFCX_DATA = 0x10, SFCX_LOGICAL = 0x14,
    SFCX_PHYSICAL = 0x18, SFCX_DPHYSADDR = 0x1c, SFCX_MPHYSADDR = 0x20,
};
#define SFCX_ST_PIN_BY_N    0x200
#define SFCX_ST_PIN_WP_N    0x400

static void sfcx_load_page(Xbox360MachineState *s, uint32_t addr)
{
    size_t page = addr / 0x200;

    if (s->nand_raw && page < s->nand_pages) {
        memcpy(s->sfcx_buf, s->nand_raw + page * 0x210, 0x210);
    } else {
        memset(s->sfcx_buf, 0xff, sizeof(s->sfcx_buf));
    }
}

static void sfcx_command(Xbox360MachineState *s, uint32_t cmd)
{
    uint32_t addr = s->sfcx_reg[SFCX_ADDRESS / 4];

    if (cmd >= 2 && cmd <= 8) {
        qemu_log_mask(LOG_UNIMP, "xbox360: SFCX cmd %x addr %08x cfg %08x "
                      "d %08x m %08x\n", cmd, addr,
                      s->sfcx_reg[SFCX_CONFIG / 4],
                      s->sfcx_reg[SFCX_DPHYSADDR / 4],
                      s->sfcx_reg[SFCX_MPHYSADDR / 4]);
    }
    switch (cmd) {
    case 0x00:                  /* page buffer -> data register */
        /*
         * The register is little-endian like the others, so a plain lwz
         * (kernel) sees the buffer bytes in order.
         */
        s->sfcx_reg[SFCX_DATA / 4] =
            s->sfcx_ptr + 4 <= sizeof(s->sfcx_buf) ?
            ldl_le_p(s->sfcx_buf + s->sfcx_ptr) : 0xffffffff;
        s->sfcx_ptr += 4;
        break;
    case 0x01:                  /* data register -> page buffer */
        if (s->sfcx_ptr + 4 <= sizeof(s->sfcx_buf)) {
            stl_le_p(s->sfcx_buf + s->sfcx_ptr, s->sfcx_reg[SFCX_DATA / 4]);
        }
        s->sfcx_ptr += 4;
        break;
    case 0x02:                  /* logical page -> buffer */
    case 0x03:                  /* physical page -> buffer */
        sfcx_load_page(s, addr);
        s->sfcx_ptr = 0;
        break;
    case 0x04: {                /* buffer -> physical page (RAM copy only) */
        size_t page = addr / 0x200;
        if (page < s->nand_pages) {
            memcpy(s->nand_raw + page * 0x210, s->sfcx_buf, 0x210);
            memcpy(s->nand_data + page * 0x200, s->sfcx_buf, 0x200);
            nand_written(s);
        }
        break;
    }
    case 0x05: {                /* block erase */
        /* 16 MiB NANDs use 16K small blocks, bigger ones 128K blocks */
        uint32_t bsz = s->nand_pages > 0x8000 ? 0x20000 : 0x4000;
        size_t first = (addr & ~(bsz - 1)) / 0x200;
        for (size_t p = first; p < first + bsz / 0x200 && p < s->nand_pages;
             p++) {
            memset(s->nand_raw + p * 0x210, 0xff, 0x210);
            memset(s->nand_data + p * 0x200, 0xff, 0x200);
        }
        nand_written(s);
        break;
    }
    case 0x06:                  /* DMA logical -> RAM */
    case 0x07: {                /* DMA physical -> RAM */
        unsigned n = ((s->sfcx_reg[SFCX_CONFIG / 4] >> 6) & 0xf) + 1;
        hwaddr d = s->sfcx_reg[SFCX_DPHYSADDR / 4];
        hwaddr m = s->sfcx_reg[SFCX_MPHYSADDR / 4];
        for (unsigned i = 0; i < n; i++) {
            sfcx_load_page(s, addr + i * 0x200);
            address_space_write(&address_space_memory, d + i * 0x200,
                                MEMTXATTRS_UNSPECIFIED, s->sfcx_buf, 0x200);
            address_space_write(&address_space_memory, m + i * 0x10,
                                MEMTXATTRS_UNSPECIFIED, s->sfcx_buf + 0x200,
                                0x10);
        }
        break;
    }
    case 0x08: {                /* DMA RAM -> physical (RAM copy only) */
        unsigned n = ((s->sfcx_reg[SFCX_CONFIG / 4] >> 6) & 0xf) + 1;
        hwaddr d = s->sfcx_reg[SFCX_DPHYSADDR / 4];
        hwaddr m = s->sfcx_reg[SFCX_MPHYSADDR / 4];
        for (unsigned i = 0; i < n; i++) {
            size_t page = (addr + i * 0x200) / 0x200;
            uint8_t buf[0x210];
            address_space_read(&address_space_memory, d + i * 0x200,
                               MEMTXATTRS_UNSPECIFIED, buf, 0x200);
            address_space_read(&address_space_memory, m + i * 0x10,
                               MEMTXATTRS_UNSPECIFIED, buf + 0x200, 0x10);
            if (page < s->nand_pages) {
                memcpy(s->nand_raw + page * 0x210, buf, 0x210);
                memcpy(s->nand_data + page * 0x200, buf, 0x200);
                nand_written(s);
            }
        }
        break;
    }
    case 0x55:
    case 0xaa:
        break;
    default:
        qemu_log_mask(LOG_UNIMP, "xbox360: SFCX command 0x%x\n", cmd);
    }
}

static void x360_sfcx_done(void *opaque)
{
    Xbox360MachineState *s = opaque;

    s->sfcx_reg[SFCX_STATUS / 4] &= ~1u;
    if (s->sfcx_reg[SFCX_CONFIG / 4] & 0x4) {
        s->sfcx_reg[SFCX_STATUS / 4] |= 0x100;
        x360_route_irq(s, 0x44, 0x18);
    }
}

static uint64_t sfcx_read(void *opaque, hwaddr addr, unsigned size)
{
    Xbox360MachineState *s = opaque;
    uint32_t v = addr / 4 < ARRAY_SIZE(s->sfcx_reg) ? s->sfcx_reg[addr / 4]
                                                    : 0;

    if (addr == SFCX_STATUS) {
        v |= SFCX_ST_PIN_BY_N | SFCX_ST_PIN_WP_N;
    } else if (getenv("X360_SFCXLOG")) {
        qemu_log("sfcx R %02x -> %08x\n", (unsigned)addr, v);
    }
    return bswap32(v);
}

static void sfcx_write(void *opaque, hwaddr addr, uint64_t val, unsigned size)
{
    Xbox360MachineState *s = opaque;
    uint32_t v = bswap32(val);

    switch (addr) {
    case SFCX_STATUS:
        s->sfcx_reg[SFCX_STATUS / 4] &= ~v;     /* write 1 to clear */
        break;
    case SFCX_COMMAND:
        sfcx_command(s, v);
        /*
         * The data moves at once, but completion is reported a little
         * later, as on hardware: STATUS[BUSY] until then, then with
         * CONFIG[INT_EN] STATUS[INT_CP] and the interrupt (vector 0x18,
         * PCI bridge register 0x44).  Completing inside the command write
         * would race with the kernel's flash driver.
         */
        if (v >= 2 && v <= 8) {
            s->sfcx_reg[SFCX_STATUS / 4] |= 1;          /* busy */
            timer_mod(s->sfcx_timer,
                      qemu_clock_get_us(QEMU_CLOCK_VIRTUAL) + 25);
        } else if (s->sfcx_reg[SFCX_CONFIG / 4] & 0x4) {
            s->sfcx_reg[SFCX_STATUS / 4] |= 0x100;
            x360_route_irq(s, 0x44, 0x18);
        }
        break;
    case SFCX_ADDRESS:
        if (getenv("X360_SFCXLOG")) {
            qemu_log("sfcx W addr %08x lr %08" PRIx64 " nip %08" PRIx64 "\n", v,
                     current_cpu ? (uint64_t)cpu_env(current_cpu)->lr : 0,
                     current_cpu ? (uint64_t)cpu_env(current_cpu)->nip : 0);
        }
        s->sfcx_reg[SFCX_ADDRESS / 4] = v;
        /*
         * After a page read the kernel writes a small value (0x200) here to
         * move the buffer pointer to the spare area; full page addresses
         * restart at offset 0.
         */
        s->sfcx_ptr = v < 0x400 ? v : 0;
        break;
    default:
        if (addr / 4 < ARRAY_SIZE(s->sfcx_reg)) {
            s->sfcx_reg[addr / 4] = v;
        }
    }
}

static const MemoryRegionOps sfcx_ops = {
    .read = sfcx_read,
    .write = sfcx_write,
    .endianness = DEVICE_BIG_ENDIAN,
    .valid = { .min_access_size = 4, .max_access_size = 4 },
    .impl = { .min_access_size = 4, .max_access_size = 4 },
};

/* ------------------------------------------------------------------ */
/* Xenos GPU: register file + scan-out of the primary surface          */

/*
 * Memory-controller command path used by CB_B's DRAM training.  CB_B
 * loads 8 data words (0x2030/0x2130), issues a column write through 0x202c
 * (0x01b1cccc = rank 0, 0x03b1cccc = rank 1; bank in bits 15-17; column in
 * bits 0-12) and then reads the pattern back from RAM with the CPU.  The
 * address mapping below was derived from the addresses CB_B 5774 reads back
 * (rank 1 at +256 MiB, 4 bursts of 32 bytes per channel per 256-byte
 * block, channel 1 in the upper half); it is not
 * documented and only needs to be right for the training region.
 */
static void x360_mc_command(Xbox360MachineState *s, uint32_t cmd)
{
    uint8_t buf[32];
    uint32_t col = cmd & 0x1fff, bank = (cmd >> 15) & 7, rank = (cmd >> 25) & 1;
    hwaddr a;

    if (((cmd >> 20) & 0xf) != 0xb || ((cmd >> 16) & 0xf) != 1) {
        return;                                 /* not a column write */
    }
    a = rank * 0x10000000ULL + bank * 0x800 + (col & ~0xfu) * 0x10 +
        (col & 0xc) * 8;
    if (a + 0x80 + sizeof(buf) > X360_RAM_SIZE) {
        return;
    }
    /*
     * channel 0 fills the low 0x80 bytes of each 0x100 block, channel 1
     * the high 0x80 (CB_B reads lanes at +0x08/+0x0c/+0x88/+0x8c)
     */
    for (int ch = 0; ch < 2; ch++) {
        for (int i = 0; i < 8; i++) {
            stl_be_p(buf + i * 4, s->mc_data[ch][i]);
        }
        address_space_write(&address_space_memory, a + ch * 0x80,
                            MEMTXATTRS_UNSPECIFIED, buf, sizeof(buf));
    }
}


/* ------------------------------------------------------------------ */
/* Xenos command processor (PM4)                                       */
/*
 * Register values use the guest's view (what a big-endian stw writes).
 * Packets are big-endian dwords in guest memory.  Semantics follow
 * xenon-emu's CommandProcessor and Xenia's PM4 handling; the ring is run
 * synchronously on CP_RB_WPTR writes and from a 1 ms timer, which resumes
 * packets that wait (WAIT_REG_MEM) on something the CPU has not done yet.
 */
#define XR(idx)             (s->gpu[(idx)])
#define XREG_CP_RB_BASE     0x01C0
#define XREG_CP_RB_CNTL     0x01C1
#define XREG_CP_RB_RPTR_ADDR 0x01C3
#define XREG_CP_RB_RPTR     0x01C4
#define XREG_CP_RB_WPTR     0x01C5
#define XREG_CP_RB_RPTR_WR  0x01C7      /* with RB_CNTL bit 31 (RPTR_WR_ENA) */
#define XREG_CP_ME_CNTL     0x01F6      /* bit 28: ME_HALT */
#define XREG_SCRATCH_UMSK   0x01DC
#define XREG_SCRATCH_ADDR   0x01DD
#define XREG_CP_INT_STATUS  0x01F3
#define XREG_SCRATCH_REG0   0x0578
#define XREG_COHER_SIZE_HOST   0x0A2F
#define XREG_COHER_BASE_HOST   0x0A30
#define XREG_COHER_STATUS_HOST 0x0A31
#define XREG_RB_SAMPLE_COUNT_ADDR 0x2325
#define XE_ZPASS_SAMPLES    1000        /* reported by every occlusion query */
#define X360_IRQ_XPS        0x54

static void iic_raise(Xbox360MachineState *s, int n, unsigned vec);
static bool edram_read(Xbox360MachineState *s, hwaddr addr, uint32_t *v);
static bool edram_write(Xbox360MachineState *s, hwaddr addr, uint32_t v);

static uint32_t xe_swap(uint32_t v, unsigned mode)
{
    switch (mode & 3) {
    case 1:                                     /* 8 in 16 */
        return ((v & 0x00ff00ff) << 8) | ((v >> 8) & 0x00ff00ff);
    case 2:                                     /* 8 in 32 */
        return bswap32(v);
    case 3:                                     /* 16 in 32 */
        return (v << 16) | (v >> 16);
    }
    return v;
}

/* memory dword as the GPU sees it with endian mode `addr & 3` */
static uint32_t xe_mem_read(uint32_t addr)
{
    uint32_t le;

    /* no GPU sync: a WAIT_REG_MEM that is not satisfied yet just retries */
    le = ldl_le_phys(&address_space_memory, (addr & ~3u) & 0x1fffffff);
    return xe_swap(le, addr & 3);
}

/*
 * A CP memory write in program order: earlier GPU work must have landed
 * first (the guest may treat it as a fence) and later CP reads see it.
 */
static void xe_mem_write(uint32_t addr, uint32_t v)
{
    xenos_metal_sync();
    x360_ram_gpu_wrote((addr & ~3u) & 0x1fffffff, 4);
    stl_le_phys(&address_space_memory, (addr & ~3u) & 0x1fffffff,
                xe_swap(v, addr & 3));
}

/*
 * A pure fence (EVENT_WRITE_SHD, scratch write-back, read pointer): only
 * the guest reads it, so it lands on the GPU timeline after the work
 * before it and the command processor does not wait.
 */
static void xe_fence_write(uint32_t addr, uint32_t v)
{
    if (!xenos_metal_mem_write((addr & ~3u) & 0x1fffffff,
                               xe_swap(v, addr & 3))) {
        stl_le_phys(&address_space_memory, (addr & ~3u) & 0x1fffffff,
                    xe_swap(v, addr & 3));
    }
}

static uint32_t xe_reg_read(Xbox360MachineState *s, uint32_t idx)
{
    uint32_t v;

    idx &= 0x7fff;
    if (edram_read(s, idx * 4, &v)) {
        return v;
    }
    switch (idx) {
    case 0x05D0:                                /* RBBM_STATUS: idle */
        return XR(idx) & ~0x80000000u;
    case XREG_COHER_STATUS_HOST:    /* busy until the GPU work is done */
        return qatomic_read(&XR(idx));
    }
    return XR(idx);
}

static void xe_coher_done(void *opaque);

static void xe_regwatch(const char *src, uint32_t idx, uint32_t v);

static void xe_hist_dump(Xbox360MachineState *s, const char *why);

static void xe_reg_write(Xbox360MachineState *s, uint32_t idx, uint32_t v)
{
    idx &= 0x7fff;
    xe_regwatch("cp", idx, v);
    /*
     * Sanity filter: guests do program display registers from the ring, but
     * D1GRPH_ENABLE (0x6100) only ever holds 0/1 and D1MODE_INT_MASK
     * (0x6540) only bits of 0x40000011.  A CP write of anything else means
     * it is executing garbage, which could stop vblank for good.  Drop it
     * and report the first ones.
     */
    if ((idx == 0x6100 / 4 && (v & ~1u)) ||
        (idx == 0x6540 / 4 && (v & ~0x40000011u))) {
        static unsigned n;
        if (n++ < 8) {
            fprintf(stderr, "xenos-cp: dropped bogus write to display reg %04x"
                    " = %08x (rptr %x wptr %x ib %08x+%x)\n", idx * 4, v,
                    s->cp_rptr, XR(XREG_CP_RB_WPTR), s->cp_ib_addr,
                    s->cp_ib_left);
            xe_hist_dump(s, "packets before the bogus display-reg write");
        }
        return;
    }
    if (CGETENV("X360_REGWATCH") &&
        idx == x360_parse_u64(CGETENV("X360_REGWATCH"), 0)) {
        fprintf(
            stderr,
            "   cp state: rb base %08x cntl %08x rptr %x wptr %x ib %08x+%x\n",
            XR(XREG_CP_RB_BASE), XR(XREG_CP_RB_CNTL), s->cp_rptr,
            XR(XREG_CP_RB_WPTR), s->cp_ib_addr, s->cp_ib_left);
    }
    XR(idx) = v;
    edram_write(s, idx * 4, v);
    if (idx >= XREG_SCRATCH_REG0 && idx < XREG_SCRATCH_REG0 + 8) {
        unsigned n = idx - XREG_SCRATCH_REG0;
        if (XR(XREG_SCRATCH_UMSK) & (1u << n)) {
            uint32_t a = (XR(XREG_SCRATCH_ADDR) + n * 4) & 0x1fffffff;
            if (!xenos_metal_mem_write(a, bswap32(v))) {
                stl_be_phys(&address_space_memory, a, v);
            }
        }
    } else if (idx == XREG_COHER_STATUS_HOST) {
        /* the guest made [base, base+size) coherent: new data for the GPU */
        if (x360_tl()) {
            fprintf(stderr,
                    "TL %" PRId64 " coher base %08x size %08x status %08x\n",
                    get_clock() / 1000, XR(XREG_COHER_BASE_HOST),
                    XR(XREG_COHER_SIZE_HOST), v);
        }
        /* (sizes are bytes, as in Xenia; size 0 names no range) */
        x360_ram_gpu_wrote(XR(XREG_COHER_BASE_HOST) & 0x1fffffff,
                           XR(XREG_COHER_SIZE_HOST));
        /*
         * A cache flush/invalidate request: the status stays busy until the
         * GPU work before it has completed (the guest polls the busy bit,
         * e.g. before reading resolve output with the CPU), without making
         * the command processor wait.
         */
        xenos_metal_after(xe_coher_done, s);
    }
}

static void xe_coher_done(void *opaque)
{
    Xbox360MachineState *s = opaque;
    qatomic_and(&XR(XREG_COHER_STATUS_HOST), ~0x80000000u);
}

typedef struct XeCpIrq {
    Xbox360MachineState *s;
    uint32_t mask;
} XeCpIrq;

/* CP INTERRUPT packet (any thread: may run from a GPU completion handler) */
static void xe_cp_irq(void *opaque)
{
    XeCpIrq *irq = opaque;
    Xbox360MachineState *s = irq->s;

    if (x360_tl()) {
        fprintf(stderr, "TL %" PRId64 " irqdone %x\n", get_clock() / 1000,
                irq->mask);
    }
    XR(XREG_CP_INT_STATUS) |= 0x80000000u;
    for (int t = 0; t < X360_NR_THREADS; t++) {
        if (irq->mask & (1u << t)) {
            bool locked = bql_locked();
            if (!locked) {
                bql_lock();
            }
            iic_raise(s, t, X360_IRQ_XPS);
            if (!locked) {
                bql_unlock();
            }
        }
    }
    g_free(irq);
}

/* fetch the next dword of the current stream */
typedef struct XeStream {
    uint32_t base, size, pos;   /* dwords; size 0 = ring (wraps) */
} XeStream;

static uint32_t xe_next(XeStream *st)
{
    uint32_t a = st->base + (st->pos % (st->size ? st->size : 1)) * 4;
    st->pos++;
    return ldl_be_phys(&address_space_memory, a & 0x1fffffff);
}

static void xe_set_constants(Xbox360MachineState *s, uint32_t offset_type,
                             XeStream *st, unsigned n)
{
    uint32_t index = offset_type & 0x7ff;
    switch ((offset_type >> 16) & 0xff) {
    case 0:
        index += 0x4000;
        break; /* ALU */
    case 1:
        index += 0x4800;
        break; /* fetch */
    case 2:
        index += 0x4900;
        break; /* bool */
    case 3:
        index += 0x4908;
        break; /* loop */
    case 4:
        index += 0x2000;
        break; /* registers */
    }
    while (n--) {
        xe_reg_write(s, index++, xe_next(st));
    }
}

static bool xe_compare(unsigned fn, uint32_t v, uint32_t ref)
{
    switch (fn & 7) {
    case 1: return v < ref;
    case 2: return v <= ref;
    case 3: return v == ref;
    case 4: return v != ref;
    case 5: return v >= ref;
    case 6: return v > ref;
    case 7: return true;
    }
    return false;
}

static void xe_draw(Xbox360MachineState *s, uint32_t initiator, XeStream *st,
                    unsigned extra);

/*
 * Execute one packet at st->pos.  Returns false (stream position unchanged)
 * when the packet has to wait; ib_addr and ib_size are set when it is an
 * indirect buffer to run next.
 */
/* recent packets, dumped when the stream goes off the rails (debugging) */
static struct { uint32_t addr, hdr, ib_left, rptr, wptr; } xe_hist[64];
static unsigned xe_hist_n;
static bool xe_hist_dumped;

static void xe_hist_dump(Xbox360MachineState *s, const char *why)
{
    if (xe_hist_dumped) {
        return;
    }
    xe_hist_dumped = true;
    fprintf(stderr,
            "xenos-cp: %s; last packets (addr hdr ib_left rptr wptr):\n", why);
    for (unsigned i = 0; i < 64; i++) {
        unsigned k = (xe_hist_n + i) % 64;
        if (xe_hist[k].hdr || xe_hist[k].addr) {
            fprintf(stderr, "  %08x %08x %5x %5x %5x\n", xe_hist[k].addr,
                    xe_hist[k].hdr, xe_hist[k].ib_left, xe_hist[k].rptr,
                    xe_hist[k].wptr);
        }
    }
}

/*
 * A WAIT_REG_MEM that has not been satisfied for X360_CP_WAIT_MS (default
 * 1000; 0 = wait forever, as the hardware does): give up on it so the GPU
 * keeps going instead of freezing the picture and everything that waits on
 * the GPU.  Returns true to skip the wait.  The first one is described in
 * full (recent packets, the stream around the wait, the awaited memory).
 */
static bool xe_stall_check(Xbox360MachineState *s, XeStream *st, uint32_t start,
                           const uint32_t *d, uint32_t v)
{
    static uint32_t key_addr, key_pos;
    static int64_t since, limit = -1;
    static bool reported;
    static unsigned skipped;
    int64_t now = get_clock();
    uint32_t pos_addr = st->base + (start % (st->size ? st->size : 1)) * 4;

    if (limit < 0) {
        const char *e = getenv("X360_CP_WAIT_MS");
        limit = (e ? atoll(e) : 1000) * 1000000ll;
    }
    if (key_addr != d[1] || key_pos != pos_addr) {
        key_addr = d[1];
        key_pos = pos_addr;
        since = now;
        return false;
    }
    if (!limit || now - since < limit) {
        return false;
    }
    key_addr = key_pos = 0;                 /* the next wait starts afresh */
    if (skipped++ < 20) {
        fprintf(stderr, "xenos-cp: STALL at %08x: WAIT_REG_MEM %s %08x fn %x "
                "(%08x & %08x) vs ref %08x for %" PRId64 " ms, skipped\n",
                pos_addr, (d[0] & 0x10) ? "mem" : "reg", d[1], d[0], v, d[3],
                d[2], limit / 1000000);
    }
    if (reported) {
        return true;
    }
    reported = true;
    fprintf(
        stderr,
        "  ring base %08x cntl %08x rptr %x wptr %x ib %08x+%x me_cntl %08x\n",
        XR(XREG_CP_RB_BASE), XR(XREG_CP_RB_CNTL), s->cp_rptr,
        XR(XREG_CP_RB_WPTR), s->cp_ib_addr, s->cp_ib_left, XR(XREG_CP_ME_CNTL));
    xe_hist_dumped = false;
    xe_hist_dump(s, "packets before the stall");
    fprintf(stderr, "  stream around the wait:");
    for (int i = -24; i < 24; i++) {
        uint32_t a =
            st->base + ((start + i) % (st->size ? st->size : 0x40000000)) * 4;
        if (i % 8 == -24 % 8) {
            fprintf(stderr, "\n   %08x:", a);
        }
        fprintf(stderr, "%s%08x", i == 0 ? " >" : " ",
                ldl_be_phys(&address_space_memory, a & 0x1fffffff));
    }
    fprintf(stderr, "\n  memory at %08x:", d[1] & ~0x1fu);
    for (int i = 0; i < 16; i++) {
        fprintf(stderr, " %08x",
                ldl_be_phys(&address_space_memory,
                            ((d[1] & ~0x1fu) + i * 4) & 0x1fffffff));
    }
    fprintf(stderr, "\n");
    return true;
}

static bool xe_packet(Xbox360MachineState *s, XeStream *st, uint32_t *ib_addr,
                      uint32_t *ib_size)
{
    uint32_t start = st->pos;
    uint32_t h = xe_next(st);
    unsigned type = h >> 30;

    if (xe_hist[(xe_hist_n + 63) % 64].addr !=
            st->base + (start % (st->size ? st->size : 1)) * 4 ||
        xe_hist[(xe_hist_n + 63) % 64].hdr != h) {
        unsigned k = xe_hist_n++ % 64;
        xe_hist[k].addr = st->base + (start % (st->size ? st->size : 1)) * 4;
        xe_hist[k].hdr = h;
        xe_hist[k].ib_left = s->cp_ib_left;
        xe_hist[k].rptr = s->cp_rptr;
        xe_hist[k].wptr = XR(XREG_CP_RB_WPTR);
    }
    if (type == 0 && (((h & 0x7fff) >= 0x1c0 && (h & 0x7fff) <= 0x1c7) ||
                      (h & 0x7fff) == 0x1f6)) {
        xe_hist_dump(s, "command stream writes CP control registers");
    }

    s->cp_packets++;
    if (CGETENV("X360_CPLOG")) {
        uint32_t a = st->base + (start % (st->size ? st->size : 1)) * 4;
        qemu_log("cp %08x: %08x", a, h);
        if (type == 3 || type == 0) {
            unsigned n = ((h >> 16) & 0x3fff) + 1;
            for (unsigned i = 1; i <= MIN(n, 6u); i++) {
                qemu_log(" %08x", ldl_be_phys(&address_space_memory,
                         (a + i * 4) & 0x1fffffff));
            }
        }
        qemu_log("\n");
    }
    switch (type) {
    case 0: {
        unsigned n = ((h >> 16) & 0x3fff) + 1;
        uint32_t base = h & 0x7fff;
        bool one = (h >> 15) & 1;
        for (unsigned i = 0; i < n; i++) {
            xe_reg_write(s, one ? base : base + i, xe_next(st));
        }
        return true;
    }
    case 1: {
        uint32_t a = xe_next(st), b = xe_next(st);
        xe_reg_write(s, h & 0x7ff, a);
        xe_reg_write(s, (h >> 11) & 0x7ff, b);
        return true;
    }
    case 2:
        return true;
    }

    /* type 3 */
    unsigned op = (h >> 8) & 0x7f;
    unsigned n = ((h >> 16) & 0x3fff) + 1;
    uint32_t end = st->pos + n;
    uint32_t d[8] = { 0 };

    if ((h & 1) && !(s->cp_bin_mask & s->cp_bin_select)) {
        st->pos = end;                          /* predicated: bin check */
        return true;
    }
    switch (op) {
    case 0x3F:                                  /* INDIRECT_BUFFER */
    case 0x37:                                  /* INDIRECT_BUFFER_PFD */
        *ib_addr = xe_next(st);
        *ib_size = xe_next(st) & 0xfffff;
        break;
    case 0x3C: {                                /* WAIT_REG_MEM */
        for (int i = 0; i < 5; i++) {
            d[i] = xe_next(st);
        }
        uint32_t v = (d[0] & 0x10) ? xe_mem_read(d[1]) : xe_reg_read(s, d[1]);
        static bool tl_waiting;
        if (!xe_compare(d[0], v & d[3], d[2])) {
            if (x360_tl() && !tl_waiting) {
                fprintf(stderr,
                        "TL %" PRId64
                        " wait %s %08x fn %x val %08x mask %08x ref %08x\n",
                        get_clock() / 1000, (d[0] & 0x10) ? "mem" : "reg", d[1],
                        d[0], v, d[3], d[2]);
                tl_waiting = true;
            }
            if (xe_stall_check(s, st, start, d, v)) {
                qatomic_set(&s->cp_waiting, false);
                break;                          /* timed out: carry on */
            }
            qatomic_set(&s->cp_waiting, true);
            if (CGETENV("X360_FENCELOG")) {
                static uint32_t last;
                if (last != d[1]) {
                    fprintf(stderr,
                            "WAIT %s %08x fn %x val %08x mask %08x ref %08x\n",
                            (d[0] & 0x10) ? "mem" : "reg", d[1], d[0], v, d[3],
                            d[2]);
                    last = d[1];
                }
            }
            st->pos = start;                    /* retry later */
            return false;
        }
        qatomic_set(&s->cp_waiting, false);
        if (x360_tl() && tl_waiting) {
            fprintf(stderr, "TL %" PRId64 " waitdone val %08x\n",
                    get_clock() / 1000, v);
            tl_waiting = false;
        }
        break;
    }
    case 0x45: {                                /* COND_WRITE */
        for (int i = 0; i < 6; i++) {
            d[i] = xe_next(st);
        }
        if (d[0] & 0x10) {
            xenos_metal_sync(); /* compares GPU-written memory */
        }
        uint32_t v = (d[0] & 0x10) ? xe_mem_read(d[1]) : xe_reg_read(s, d[1]);
        if (xe_compare(d[0], v & d[3], d[2])) {
            if (d[0] & 0x100) {
                xe_mem_write(d[4], d[5]);
            } else {
                xe_reg_write(s, d[4], d[5]);
            }
        }
        break;
    }
    case 0x21: {                                /* REG_RMW */
        uint32_t info = xe_next(st), andm = xe_next(st), orm = xe_next(st);
        uint32_t v = xe_reg_read(s, info & 0x1fff);
        v |= (info >> 30) & 1 ? xe_reg_read(s, orm & 0x1fff) : orm;
        v &= (info >> 31) & 1 ? xe_reg_read(s, andm & 0x1fff) : andm;
        xe_reg_write(s, info & 0x1fff, v);
        break;
    }
    case 0x58: {                                /* EVENT_WRITE_SHD */
        uint32_t init = xe_next(st), addr = xe_next(st), val = xe_next(st);
        if (init >> 31) {
            val = s->vbl_count;                 /* swap counter */
        }
        if (x360_tl()) {
            fprintf(stderr, "TL %" PRId64 " evshd %08x\n", get_clock() / 1000,
                    init);
        }
        if (CGETENV("X360_FENCELOG")) {
            fprintf(stderr, "EVSHD %08x %08x = %08x\n", init, addr, val);
        }
        xe_fence_write(addr, val);
        break;
    }
    case 0x3D: {                                /* MEM_WRITE */
        uint32_t addr = xe_next(st);
        for (unsigned i = 1; i < n; i++, addr += 4) {
            xe_mem_write(addr, xe_next(st));
        }
        break;
    }
    case 0x3E: {                                /* REG_TO_MEM */
        uint32_t reg = xe_next(st), addr = xe_next(st);
        xe_mem_write(addr, xe_reg_read(s, reg));
        break;
    }
    case 0x54: {                                /* INTERRUPT */
        XeCpIrq *irq = g_new(XeCpIrq, 1);
        irq->s = s;
        irq->mask = xe_next(st);
        if (x360_tl()) {
            fprintf(stderr, "TL %" PRId64 " irqpkt %x\n", get_clock() / 1000,
                    irq->mask);
        }
        /* raised once the GPU has finished the work before it */
        xenos_metal_after(xe_cp_irq, irq);
        break;
    }
    case 0x2D:                                  /* SET_CONSTANT */
    case 0x55:                                  /* SET_CONSTANT2 */
    case 0x56: {                                /* SET_SHADER_CONSTANTS */
        uint32_t ot = xe_next(st);
        if (op == 0x2D) {
            xe_set_constants(s, ot, st, n - 1);
        } else {
            for (uint32_t i = 0, idx = ot & 0xffff; i < n - 1; i++) {
                xe_reg_write(s, idx++, xe_next(st));
            }
        }
        break;
    }
    case 0x2F: {                                /* LOAD_ALU_CONSTANT */
        uint32_t addr = xe_next(st) & 0x3fffffff, ot = xe_next(st);
        uint32_t cnt = xe_next(st) & 0xfff;
        XeStream lin = { addr, 0x3fffffff, 0 };   /* linear memory */
        xe_set_constants(s, ot, &lin, cnt);
        break;
    }
    case 0x27:                                  /* IM_LOAD */
    case 0x2B: {                                /* IM_LOAD_IMMEDIATE */
        uint32_t t = xe_next(st), ss = xe_next(st);
        unsigned type_ = t & 3 ? 1 : 0, size = ss & 0xffff;
        uint32_t *dst = type_ ? s->xg.ps : s->xg.vs;
        size = MIN(size, ARRAY_SIZE(s->xg.vs));
        if (op == 0x27) {
            for (unsigned i = 0; i < size; i++) {
                dst[i] = ldl_be_phys(&address_space_memory,
                                     ((t & ~3u) + i * 4) & 0x1fffffff);
            }
        } else {
            for (unsigned i = 0; i < size && st->pos < end; i++) {
                dst[i] = xe_next(st);
            }
        }
        if (type_) {
            s->xg.ps_size = size;
        } else {
            s->xg.vs_size = size;
        }
        break;
    }
    case 0x22: {                                /* DRAW_INDX */
        xe_next(st);                            /* viz query */
        uint32_t init = xe_next(st);
        xe_draw(s, init, st, end - st->pos);
        break;
    }
    case 0x36: {                                /* DRAW_INDX_2 */
        uint32_t init = xe_next(st);
        xe_draw(s, init, st, end - st->pos);
        break;
    }
    case 0x50:                                  /* SET_BIN_MASK */
        s->cp_bin_mask = (uint64_t)xe_next(st) << 32;
        s->cp_bin_mask |= xe_next(st);
        break;
    case 0x51:                                  /* SET_BIN_SELECT */
        s->cp_bin_select = (uint64_t)xe_next(st) << 32;
        s->cp_bin_select |= xe_next(st);
        break;
    case 0x60:                                  /* SET_BIN_MASK_LO */
        s->cp_bin_mask = (s->cp_bin_mask & ~0xffffffffull) | xe_next(st);
        break;
    case 0x61:                                  /* SET_BIN_MASK_HI */
        s->cp_bin_mask = (s->cp_bin_mask & 0xffffffffull) |
                         (uint64_t)xe_next(st) << 32;
        break;
    case 0x62:                                  /* SET_BIN_SELECT_LO */
        s->cp_bin_select = (s->cp_bin_select & ~0xffffffffull) | xe_next(st);
        break;
    case 0x63:                                  /* SET_BIN_SELECT_HI */
        s->cp_bin_select = (s->cp_bin_select & 0xffffffffull) |
                           (uint64_t)xe_next(st) << 32;
        break;
    case 0x5A: {                                /* EVENT_WRITE_EXT */
        /*
         * Screen extents of the preceding draws, in 8-pixel units, as six
         * big-endian 16-bit values (min x, max x, min y, max y, min z,
         * max z).  D3D derives the predicated-tiling bin masks from them;
         * report the whole screen (as Xenia does) so every band draws.
         */
        static const uint16_t ext[6] = { 0, 2560 >> 3, 0, 2560 >> 3, 0, 1 };
        xe_next(st);                            /* initiator */
        uint32_t addr = xe_next(st) & ~3u;
        for (int i = 0; i < 6; i++) {
            stw_be_phys(&address_space_memory, (addr + i * 2) & 0x1fffffff,
                        ext[i]);
        }
        break;
    }
    case 0x5B: {                                /* EVENT_WRITE_ZPD */
        /*
         * Occlusion query begin/end: the GPU stores the depth sample
         * counts at RB_SAMPLE_COUNT_ADDR, eight little-endian dwords
         * (Total, ZFail, ZPass, StencilFail; A and B each).  D3D marks
         * the end record by putting 0xFFFFFEED in ZPass A/B (older
         * builds: ZFail A/B) and GetData() spins until the GPU replaces
         * it.  Samples aren't counted here, so the end of a query
         * reports a fixed number of passed samples ("visible").
         */
        uint32_t a = XR(XREG_RB_SAMPLE_COUNT_ADDR) & 0x1ffffffc;
        bool end;

        if (n >= 1) {
            xe_next(st);                        /* initiator */
        }
        if (!a) {
            break;
        }
        end = (ldl_be_phys(&address_space_memory, a + 0x10) == 0xFFFFFEED &&
               ldl_be_phys(&address_space_memory, a + 0x14) == 0xFFFFFEED) ||
              (ldl_be_phys(&address_space_memory, a + 0x08) == 0xFFFFFEED &&
               ldl_be_phys(&address_space_memory, a + 0x0c) == 0xFFFFFEED);
        if (CGETENV("X360_FENCELOG")) {
            fprintf(stderr, "ZPD %08x %s\n", a, end ? "end" : "begin");
        }
        for (int i = 0; i < 8; i++) {
            /* xe_fence_write stores little-endian at a 4-aligned address */
            xe_fence_write(a + i * 4,
                           end && (i == 0 || i == 4) ? XE_ZPASS_SAMPLES : 0);
        }
        break;
    }
    case 0x46:                                  /* EVENT_WRITE */
    case 0x59:                                  /* EVENT_WRITE_CFL */
        if (n >= 1) {
            uint32_t init = xe_next(st);
            if ((init & 0x3f) == 0x16 || (init & 0x3f) == 0x17) {
                /* cache flush events: nothing to do */
            }
        }
        break;
    default:                                    /* NOP, ME_INIT, bins, ... */
        break;
    }
    st->pos = end;
    return true;
}

static void xe_draw(Xbox360MachineState *s, uint32_t initiator, XeStream *st,
                    unsigned extra)
{
    uint32_t imm[256], ib = 0, info = 0;
    unsigned n = 0, srcsel = (initiator >> 6) & 3;

    s->cp_draws++;
    if (srcsel == 0 && extra >= 2) {            /* DMA indices */
        ib = xe_next(st);
        info = xe_next(st);
    } else if (srcsel == 1) {                   /* immediate indices */
        for (n = 0; n < extra && n < ARRAY_SIZE(imm); n++) {
            imm[n] = xe_next(st);
        }
    }
    xenos_draw(&s->xg, initiator, imm, n, ib & 0x1fffffff, info);
}

/*
 * X360_CTL rptr_now=1: report the read pointer when fetched, not after the
 * GPU
 */
static int xe_rptr_now;

static void xe_cp_writeback_rptr(Xbox360MachineState *s)
{
    uint32_t a = XR(XREG_CP_RB_RPTR_ADDR);

    XR(XREG_CP_RB_RPTR) = s->cp_rptr;
    if (a && !(XR(XREG_CP_RB_CNTL) & (1u << 27))) {
        if (xe_rptr_now) {
            /*
             * As on hardware, the CP reports what it has fetched: the
             * packets are parsed and their state captured already, and
             * D3D guards buffer reuse with its own GPU-timeline fences.
             */
            stl_le_phys(&address_space_memory, a & 0x1ffffffc, s->cp_rptr);
        } else {
            xe_fence_write(a, s->cp_rptr);
        }
    }
}

static void xe_cp_run(Xbox360MachineState *s)
{
    uint32_t base = XR(XREG_CP_RB_BASE) & 0x1ffff000;
    uint32_t size = 1u << ((XR(XREG_CP_RB_CNTL) & 0x3f) + 1);   /* dwords */
    uint32_t wptr = XR(XREG_CP_RB_WPTR);
    unsigned budget = 1 << 16;

    int64_t t0;

    /*
     * While the micro-engine is halted the driver reprograms the ring
     * (base, size, read/write pointers); running then would execute the
     * new, still uninitialised ring up to the old write pointer.
     */
    if (!base || s->cp_busy || (XR(XREG_CP_ME_CNTL) & (1u << 28))) {
        return;
    }
    s->cp_busy = true;
    t0 = get_clock();
    size = MAX(size, 2u);
    while (budget--) {
        uint32_t ib_addr = 0, ib_size = 0;
        /*
         * The driver may halt the micro-engine while this loop runs (it does
         * so to reprogram the ring): stop at the next packet, leaving any
         * ring reset pending until it is released.
         */
        if (XR(XREG_CP_ME_CNTL) & (1u << 28)) {
            break;
        }
        if (qatomic_xchg(&s->cp_reset, 0)) {
            s->cp_rptr = s->cp_reset_rptr;
            s->cp_ib_left = 0;
            base = XR(XREG_CP_RB_BASE) & 0x1ffff000;
            size = MAX(1u << ((XR(XREG_CP_RB_CNTL) & 0x3f) + 1), 2u);
        }
        /*
         * After a new ring base, WPTR still holds the old ring's value until
         * the driver writes the new one; running up to it would execute the
         * new, uninitialised ring.  The new ring is empty until then.
         */
        wptr = qatomic_read(&s->cp_wptr_stale) ? s->cp_rptr
                                               : XR(XREG_CP_RB_WPTR);
        if (s->cp_ib_left) {
            XeStream ib = { s->cp_ib_addr, 0x3fffffff, 0 };
            if (!xe_packet(s, &ib, &ib_addr, &ib_size)) {
                break;                          /* waiting inside the IB */
            }
            s->cp_ib_addr += ib.pos * 4;
            s->cp_ib_left = ib.pos >= s->cp_ib_left ? 0 :
                            s->cp_ib_left - ib.pos;
            if (ib_size) {
                /* nested IBs are rare; run them inline */
                XeStream n2 = { ib_addr, 0x3fffffff, 0 };
                while (n2.pos < ib_size) {
                    uint32_t a2 = 0, s2 = 0;
                    if (!xe_packet(s, &n2, &a2, &s2)) {
                        break;
                    }
                }
            }
            continue;
        }
        if (s->cp_rptr == wptr % size) {
            break;
        }
        XeStream rb = { base, size, s->cp_rptr };
        if (!xe_packet(s, &rb, &ib_addr, &ib_size)) {
            break;
        }
        s->cp_rptr = rb.pos % size;
        if (ib_size) {
            s->cp_ib_addr = ib_addr & 0x1fffffff;
            s->cp_ib_left = ib_size;
        }
    }
    xe_cp_writeback_rptr(s);                    /* (on the GPU timeline) */
    xenos_metal_flush();                        /* start the recorded work */
    {
        static double charge = -1;
        int64_t spent = get_clock() - t0;
        if (charge < 0) {
            const char *e = getenv("X360_GPU_CHARGE");
            charge = e ? atof(e) : 1.0 / 12;
        }
        s->cp_ns += spent;
        s->gpu_ns += spent - (int64_t)(spent * charge);
    }
    s->cp_busy = false;
}

/*
 * The command processor (and with it all rendering) runs on its own host
 * thread without the big QEMU lock, like the GPU runs next to the CPU on
 * hardware, so vCPUs that touch device registers do not wait for a frame
 * to finish.  Woken by CP_RB_WPTR writes and every 1 ms (WAIT_REG_MEM
 * polling).  X360_GPU_MAINLOOP=1 runs it from a main-loop timer instead.
 */
static void x360_gpu_kick(Xbox360MachineState *s)
{
    qemu_mutex_lock(&s->gpu_mu);
    s->gpu_kick = true;
    qemu_cond_signal(&s->gpu_cond);
    qemu_mutex_unlock(&s->gpu_mu);
}

static void *x360_gpu_thread_fn(void *opaque)
{
    Xbox360MachineState *s = opaque;

    xenos_metal_on_cp_thread = true;

    for (;;) {
        qemu_mutex_lock(&s->gpu_mu);
        if (!s->gpu_kick && qatomic_read(&s->cp_waiting)) {
            /*
             * A WAIT_REG_MEM is pending (a fence the GPU writes, or an ack
             * the CPU writes): re-check every 50 us instead of every 1 ms.
             * Each frame's swap handshake goes through two such waits, and
             * the coarse polling cost a few ms of the 16.7 ms frame.
             */
            qemu_mutex_unlock(&s->gpu_mu);
            g_usleep(50);
            qemu_mutex_lock(&s->gpu_mu);
        } else if (!s->gpu_kick) {
            qemu_cond_timedwait(&s->gpu_cond, &s->gpu_mu, 1);
        }
        s->gpu_kick = false;
        qemu_mutex_unlock(&s->gpu_mu);
        qatomic_set(&s->cp_in_run, 1);
        /* x360_pre_save sees cp_in_run before the run state is checked */
        smp_mb();
        if (runstate_is_running()) {
            xe_cp_run(s);
        }
        qatomic_store_release(&s->cp_in_run, 0);
    }
    return NULL;
}

static void x360_cp_tick(void *opaque)
{
    Xbox360MachineState *s = opaque;

    xe_cp_run(s);
    timer_mod(s->cp_timer, qemu_clock_get_us(QEMU_CLOCK_VIRTUAL) + 1000);
}

/*
 * EDRAM sideband interface (RB_SIDEBAND_WR_ADDR 0x3c40, RD_ADDR 0x3c44,
 * DATA 0x3c48, BUSY 0x3c4c) and the AZ->BC CRC registers (0x3ca4/0x3ca8)
 * read by the kernel's EDRAM self-test.  Values and CRC sequences as in
 * xenon-emu (taken from hardware).
 */
static const uint32_t edram_crc[4][6] = {
    { 0xEBBCB7D0, 0xB7599E02, 0x0AEA2A7A, 0x2CABD6B8, 0xA5A5A5A5, 0xA5A5A5A5 },
    { 0xE57C27BE, 0x43FA90AA, 0x9D065F66, 0x360A6AD8, 0xA5A5A5A5, 0xA5A5A5A5 },
    { 0xA5A5A5A5, 0xEBBCB7D0, 0xB7599E02, 0x0AEA2A7A, 0x2CABD6B8, 0xA5A5A5A5 },
    { 0xA5A5A5A5, 0xE57C27BE, 0x43FA90AA, 0x9D065F66, 0x360A6AD8, 0xA5A5A5A5 },
};

static uint32_t edram_next(Xbox360MachineState *s, int which)
{
    uint32_t v = edram_crc[which][s->edram_seq[which]];
    s->edram_seq[which] = (s->edram_seq[which] + 1) % 6;
    return v;
}

static bool edram_read(Xbox360MachineState *s, hwaddr addr, uint32_t *v)
{
    switch (addr) {
    case 0x3c48: {
        uint32_t idx = s->edram_rd & 0xffff;
        *v = idx == 0x41 ? edram_next(s, 0) :
             idx == 0x1041 ? edram_next(s, 1) :
             idx == 0x2000 && !s->edram_reg[idx] ? 0x00d10020 :
             s->edram_reg[idx];
        s->edram_rd = 0;
        return true;
    }
    case 0x3c4c:
        *v = 0;
        return true;
    case 0x3ca4:
        *v = bswap32(edram_next(s, 2));
        return true;
    case 0x3ca8:
        *v = bswap32(edram_next(s, 3));
        return true;
    }
    return false;
}

/*
 * The kernel's EDRAM link training compares CRC registers of the
 * GPU<->EDRAM serial link against tables for its test patterns
 * ("qualification", "validation").  The emulated link never corrupts data,
 * so (like xenon-emu's VdIsHSIOTrainingSucceeded hook) make that CRC
 * comparison succeed.  Found by its first instructions:
 *   li r3,1; li r11,0; mr r9,r4; lis r7,0x7fc8; li r10,0x41
 * The data-path checks of the training (render, resolve, compare in RAM)
 * still run on the emulated GPU.
 */
static void x360_patch_edram_crc(Xbox360MachineState *s)
{
    static const uint32_t pat[] = { 0x38600001, 0x39600000, 0x7c892378,
                                    0x3ce07fc8, 0x39400041 };
    const hwaddr lo = 0x40000, hi = 0x400000;
    g_autofree uint8_t *buf = g_malloc(hi - lo);

    s->edram_crc_patched = true;
    address_space_read(&address_space_memory, lo, MEMTXATTRS_UNSPECIFIED, buf,
                       hi - lo);
    for (hwaddr i = 0; i + sizeof(pat) <= hi - lo; i += 4) {
        bool m = true;
        for (int k = 0; k < 5 && m; k++) {
            m = ldl_be_p(buf + i + k * 4) == pat[k];
        }
        if (m) {
            stl_be_phys(&address_space_memory, lo + i + 4,
                        0x4e800020); /* blr */
            info_report("xbox360: EDRAM link CRC check at 0x%" HWADDR_PRIx
                        " forced to succeed", lo + i);
            return;
        }
    }
}

static bool edram_write(Xbox360MachineState *s, hwaddr addr, uint32_t v)
{
    if (!s->edram_crc_patched && addr == 0x3c44 && v == 0x41) {
        x360_patch_edram_crc(s);
    }
    switch (addr) {
    case 0x3c40:
        s->edram_wr = v;
        return true;
    case 0x3c44:
        s->edram_rd = v;
        return true;
    case 0x3c48:
        s->edram_reg[s->edram_wr & 0xffff] = v;
        s->edram_wr = 0;
        return true;
    }
    return false;
}

/*
 * The register file is read without the BQL (the guest polls status,
 * scanline and read pointers); writes and the few reads with side effects
 * (EDRAM / memory controller training at boot) take it.
 * X360_GPU_LOCKED=1: the whole region under the BQL again.
 */
static uint64_t gpu_read(void *opaque, hwaddr addr, unsigned size)
{
    Xbox360MachineState *s = opaque;
    uint32_t v = s->gpu[addr / 4];
    static int gpulog = -1;

    if (gpulog < 0) {
        gpulog = getenv("X360_GPULOG") != NULL;
    }
    if (gpulog) {
        qemu_log("gpu R %04x\n", (unsigned)addr);
    }
    if ((addr >= 0x3c48 && addr <= 0x3ca8) || addr == 0x20a8 ||
        addr == 0x21a8) {
        BQL_LOCK_GUARD();
        if (edram_read(s, addr, &v)) {
            return v;
        }
        v = s->gpu[addr / 4];
    }
    switch (addr) {
    case XREG_CP_RB_RPTR * 4:
        v = qatomic_read(&s->cp_reset) ? s->cp_reset_rptr : s->cp_rptr;
        break;
    case 0x6530:            /* D1MODE_V_COUNTER */
        v = x360_scanline(s, NULL);
        break;
    case 0x6534: {          /* D1MODE_VBLANK_STATUS */
        uint32_t active;
        v = x360_scanline(s, &active) >= active ? 0xffff : 0;
        break;
    }
    case 0x281c:            /* status: idle/ready */
        v |= 2;
        break;
    case 0x20a8:            /* memory controller: 0x2028 field readback */
    case 0x21a8: {
        /*
         * CB_B writes a pad configuration to 0x2028, then selects fields
         * with 0x200 / 0x000 / 0x100 and reassembles them from here; the
         * layout below is what CB_B 5774 checks against what it wrote.
         */
        int ch = addr == 0x21a8;
        uint32_t c = s->mc_cfg[ch], r;
        switch (s->mc_sel[ch] & 0x300) {
        case 0x200:
            r = (c >> 20) & 0xf;
            break;
        case 0x100:
            r = ((c >> 12) & 0xf) | (((c >> 8) & 1) << 4);
            break;
        default:
            r = (~(c >> 16) & 0xf) | (((c >> 9) & 1) << 4);
            break;
        }
        v = bswap32(r);                         /* read with lwbrx */
        break;
    }
    }
    return v;
}

/*
 * skip-bootanim: the kernel asks a helper whether to start the boot
 * animation and skips "\\Device\\Flash\\bootanim.xex" when it returns 0
 * (17559: bl helper; cmplwi r3,0; beq; lis r11,0x8004; lis r5,0x2044;
 * lis r4,0x4000).  Make that call return 0.  The kernel is in RAM by the
 * time the video driver first touches the GPU.
 */
static void x360_patch_bootanim(Xbox360MachineState *s)
{
    static const uint32_t pat[] = { 0x28030000, 0x41820094, 0x3d608004,
                                    0x3ca02044, 0x3c804000 };
    const hwaddr lo = 0x40000, hi = 0x400000;
    g_autofree uint8_t *buf = g_malloc(hi - lo);

    s->bootanim_patched = true;
    address_space_read(&address_space_memory, lo, MEMTXATTRS_UNSPECIFIED, buf,
                       hi - lo);
    for (hwaddr i = 4; i + sizeof(pat) <= hi - lo; i += 4) {
        bool m = (ldl_be_p(buf + i - 4) >> 26) == 18;       /* bl */
        for (int k = 0; k < 5 && m; k++) {
            m = ldl_be_p(buf + i + k * 4) == pat[k];
        }
        if (m) {
            stl_be_phys(&address_space_memory, lo + i - 4, 0x38600000);
            info_report("xbox360: skip-bootanim: patched at 0x%" HWADDR_PRIx,
                        lo + i - 4);
            return;
        }
    }
    warn_report("xbox360: skip-bootanim: launch code not found");
}

/*
 * Controller security (XSM3) under rsa-bypass.  The kernel authenticates
 * USB controllers with a challenge/response whose answer is computed with
 * secret keys inside licensed controllers; the emulated pad doesn't have
 * them.  As with the signature checks, only the two response verifiers are
 * bypassed: their call sites ("mr r4,r31; mr r3,r29; bl verify", preceded
 * by "li r6,40" or "li r6,16" for the payload size) get "li r3,0"
 * (success).  The framing (headers, XOR checksums, identity record) is
 * still checked by the kernel and produced by the device.
 */
static void x360_patch_xsm3(Xbox360MachineState *s)
{
    const hwaddr lo = 0x40000, hi = 0x400000;
    g_autofree uint8_t *buf = g_malloc(hi - lo);
    int n = 0;

    s->xsm3_patched = true;
    address_space_read(&address_space_memory, lo, MEMTXATTRS_UNSPECIFIED, buf,
                       hi - lo);
    for (hwaddr i = 14 * 4; i + 12 <= hi - lo; i += 4) {
        if (ldl_be_p(buf + i) != 0x7fe4fb78 ||
            ldl_be_p(buf + i + 4) != 0x7fa3eb78 ||
            (ldl_be_p(buf + i + 8) >> 26) != 18) {
            continue;
        }
        for (int k = 1; k < 14; k++) {
            uint32_t w = ldl_be_p(buf + i - 4 * k);
            if (w == 0x38c00028 || w == 0x38c00010) {
                stl_be_phys(&address_space_memory, lo + i + 8, 0x38600000);
                info_report("xbox360: rsa-bypass: controller security "
                            "response check at 0x%" HWADDR_PRIx
                            " forced to succeed", lo + i + 8);
                n++;
                break;
            }
        }
    }
    if (n != 2) {
        warn_report("xbox360: controller security checks: %d of 2 found", n);
    }
}

/* X360_REGWATCH=<dword index>: log writes to one GPU register */
static void xe_regwatch(const char *src, uint32_t idx, uint32_t v)
{
    static long w = -2;
    if (w == -2) {
        const char *e = getenv("X360_REGWATCH");
        w = e ? x360_parse_i64(e, 0) : -1;
    }
    if (w >= 0 && idx == (uint32_t)w) {
        CPUState *cs = current_cpu;
        fprintf(stderr, "regwatch %s [%04x] = %08x pc %" PRIx64 "\n", src, idx,
                v, cs ? (uint64_t)cpu_env(cs)->nip : 0);
    }
}

static void gpu_write_locked(void *opaque, hwaddr addr, uint64_t val,
                             unsigned size);

static void gpu_write(void *opaque, hwaddr addr, uint64_t val, unsigned size)
{
    BQL_LOCK_GUARD();
    gpu_write_locked(opaque, addr, val, size);
}

static void gpu_write_locked(void *opaque, hwaddr addr, uint64_t val,
                             unsigned size)
{
    Xbox360MachineState *s = opaque;

    xe_regwatch("mmio", addr / 4, val);


    edram_write(s, addr, val);
    if (addr / 4 >= XREG_SCRATCH_REG0 && addr / 4 < XREG_SCRATCH_REG0 + 8) {
        xe_reg_write(s, addr / 4, val);
    }
    s->gpu[addr / 4] = val;
    if (addr == XREG_CP_RB_WPTR * 4) {
        qatomic_set(&s->cp_wptr_stale, false);
    }
    if (addr == XREG_CP_RB_RPTR_WR * 4 && (XR(XREG_CP_RB_CNTL) & (1u << 31))) {
        /*
         * Read pointer set by the driver (RB_CNTL.RB_RPTR_WR_ENA + this
         * register): how the kernel restarts the same ring when a title
         * takes over the GPU (halt ME, RPTR_WR = 0, WPTR = 0, release).
         */
        qatomic_set(&s->cp_wptr_stale, true);
        s->cp_reset_rptr = (uint32_t)val;
        qatomic_set(&s->cp_reset, 1);
        if (s->gpu_threaded) {
            x360_gpu_kick(s);
        }
    } else if (addr == XREG_CP_RB_BASE * 4) {
        /*
         * New ring: the read pointer restarts at 0.  Applied by the CP
         * thread between packets, so a running xe_cp_run cannot store its
         * old-ring position over the reset.
         */
        qatomic_set(&s->cp_wptr_stale, true);
        s->cp_reset_rptr = 0;
        qatomic_set(&s->cp_reset, 1);
        if (s->gpu_threaded) {
            x360_gpu_kick(s);
        }
    } else if (addr == XREG_CP_RB_WPTR * 4 ||
               (addr == XREG_CP_ME_CNTL * 4 && !(val & (1u << 28)))) {
        /* the CP runs asynchronously to the CPU, as on hardware */
        if (s->gpu_threaded) {
            x360_gpu_kick(s);
        } else {
            timer_mod(s->cp_timer, qemu_clock_get_us(QEMU_CLOCK_VIRTUAL) + 20);
        }
    }
    if (getenv("X360_GPULOG")) {
        qemu_log("gpu W %04x <- %08x\n", (unsigned)addr, (uint32_t)val);
    }
    if (x360_tl() && ((addr / 4 >= 0x1c0 && addr / 4 <= 0x1c7) ||
                      addr / 4 == XREG_CP_ME_CNTL)) {
        fprintf(stderr, "TL %" PRId64 " cpreg w%03x %08x cpu%d rptr %x\n",
                get_clock() / 1000, (unsigned)(addr / 4), (uint32_t)val,
                current_cpu ? current_cpu->cpu_index : -1, s->cp_rptr);
    }
    if (x360_tl() && ((addr >= 0x6500 && addr < 0x6600) || addr == 0x6110)) {
        fprintf(stderr, "TL %" PRId64 " w%04x %08x cpu%d\n", get_clock() / 1000,
                (unsigned)addr, (uint32_t)val,
                current_cpu ? current_cpu->cpu_index : -1);
    }
    switch (addr) {
    case 0x653c:            /* D1MODE_VLINE_STATUS ack */
        if (val & 0x10) {
            s->gpu[0x6544 / 4] &= ~0x00010000u;
        }
        break;
    case 0x6534:            /* D1MODE_VBLANK_STATUS ack */
        if (val & 0x10) {
            s->gpu[0x6544 / 4] &= ~0x00000001u;
        }
        break;
    case 0x7954:            /* ANA indirect write data: completes at once */
        s->gpu[0x7950 / 4] = 0;
        break;
    case 0x6488:            /* DC_LUT_RW_INDEX */
        s->lut_idx = val & 0xff;
        if (CGETENV("X360_LUTLOG")) {
            fprintf(stderr, "LUT index %u (sel %x mode %x)\n", s->lut_idx,
                    s->gpu[0x6480 / 4], s->gpu[0x6484 / 4]);
        }
        break;
    case 0x6490:            /* DC_LUT_PWL_DATA */
    case 0x6494:            /* DC_LUT_30_COLOR */
        if (addr == 0x6494) {
            s->lut[s->lut_idx] = val;
        }
        s->lut_idx = (s->lut_idx + 1) & 0xff;
        s->lut_writes++;
        if (CGETENV("X360_LUTLOG") && (s->lut_idx == 0 || addr == 0x6490)) {
            if (addr == 0x6490) {
                fprintf(stderr, "LUT pwl[%u] %08x\n", (s->lut_idx - 1) & 0xff,
                        (uint32_t)val);
            } else {
                fprintf(stderr, "LUT table:");
                for (int i = 0; i < 256; i += 16) {
                    uint32_t v = s->lut[i];
                    fprintf(stderr, " %d:%u/%u/%u", i, (v >> 20) & 0x3ff,
                            (v >> 10) & 0x3ff, v & 0x3ff);
                }
                fprintf(stderr, " 255:%08x\n", s->lut[255]);
            }
        }
        break;
    case 0x64a0:            /* DC_LUT_AUTOFILL: done immediately */
        if (val & 1) {
            s->gpu[addr / 4] |= 2;
        }
        break;
    case 0x2030:            /* memory controller: DRAM write data */
    case 0x2130: {
        uint32_t *d = s->mc_data[addr == 0x2130];
        memmove(d, d + 1, 7 * sizeof(*d));
        d[7] = val;
        break;
    }
    case 0x2028:            /* memory controller: pad config / readback */
    case 0x2128: {
        uint32_t v = bswap32(val);              /* written with stwbrx */
        int ch = addr == 0x2128;
        if (v & ~0x300u) {
            s->mc_cfg[ch] = v;
        } else {
            s->mc_sel[ch] = v;
        }
        break;
    }
    case 0x202c:            /* memory controller: DRAM command */
        x360_mc_command(s, bswap32(val));   /* written with stwbrx */
        break;
    }
}

static const MemoryRegionOps gpu_ops = {
    .read = gpu_read,
    .write = gpu_write,
    .endianness = DEVICE_BIG_ENDIAN,
    .valid = { .min_access_size = 4, .max_access_size = 4 },
    .impl = { .min_access_size = 4, .max_access_size = 4 },
};

/*
 * Vertical blank, 60 Hz.  When D1MODE_INT_MASK (0x6540) has the vblank bits
 * set, flag D1MODE_VBLANK_VLINE_STATUS (0x6544) and raise the graphics
 * interrupt (IIC vector 0x58) on thread 2; the mask bits are consumed and
 * the kernel's ISR re-arms them (behaviour as in xenon-emu's XGPU).
 */
#define X360_IRQ_GRAPHICS 0x58
#define X360_VBL_NS (1000000000LL / 60)

static void x360_vbl_tick(void *opaque)
{
    Xbox360MachineState *s = opaque;
    uint32_t *mask = &s->gpu[0x6540 / 4];

    s->vbl_count++;
    smc_ir_pump(s);
    if (x360_tl()) {
        static uint64_t lc[5];
        uint64_t c[5];
        xenos_metal_counters(c);
        fprintf(stderr, "TL %" PRId64 " vbl draws %" PRIu64 " decodes %" PRIu64
                " flushes %" PRIu64 " psos %" PRIu64 " texmb %" PRIu64 "\n",
                get_clock() / 1000, c[0] - lc[0], c[1] - lc[1], c[2] - lc[2],
                c[3] - lc[3], c[4] >> 20);
        memcpy(lc, c, sizeof(lc));
    }
    if (s->gpu[0x6110 / 4] != s->flip_base) {      /* new frame shown */
        s->flip_base = s->gpu[0x6110 / 4];
        s->flips++;
        xenos_capture_flip();               /* frame boundary for captures */
        x360_ram_dirty_sync();              /* CPU writes -> texture epochs */
        xenos_metal_new_frame();
        if (x360_tl()) {
            fprintf(stderr, "TL %" PRId64 " flip\n", get_clock() / 1000);
        }
    }
    if (getenv("X360_CTL") && !(s->vbl_count % 120)) {
        /* debugging: runtime switches from a file, "decode_all=0|1" */
        g_autofree char *ctl = NULL;
        if (g_file_get_contents(getenv("X360_CTL"), &ctl, NULL, NULL)) {
            static char last_ctl[64];
            g_strstrip(ctl);
            if (x360_tl() && strncmp(last_ctl, ctl, sizeof(last_ctl) - 1)) {
                fprintf(stderr, "TL %" PRId64 " ctl %s\n", get_clock() / 1000,
                        ctl);
                g_strlcpy(last_ctl, ctl, sizeof(last_ctl));
            }
            const char *d = strstr(ctl, "decode_all=");
            if (d) {
                xenos_metal_decode_all = d[11] == '1';
            }
            d = strstr(ctl, "skipps=");
            if (d) {
                xenos_metal_skip_ps = x360_parse_u64(d + 7, 16);
            }
            d = strstr(ctl, "rptr_now=");
            if (d) {
                xe_rptr_now = d[9] == '1';
            }
            /*
             * capture=<file>[:frames]: frame capture (xenos_capture.c);
             * re-armed whenever the file name changes
             */
            d = strstr(ctl, "capture=");
            if (d) {
                static char last_cap[256];
                char v[256];
                size_t n = strcspn(d + 8, " \t\r\n");
                g_strlcpy(v, d + 8, MIN(n + 1, sizeof(v)));
                if (strcmp(v, last_cap)) {
                    char *c = strchr(v, ':');
                    g_strlcpy(last_cap, v, sizeof(last_cap));
                    if (c) {
                        *c = 0;
                    }
                    xenos_capture_arm(v, c ? atoi(c + 1) : 1);
                    fprintf(stderr, "ctl: capture %s\n", v);
                }
            }
            d = strstr(ctl, "prof=");
            if (d) {
                xenos_metal_prof = d[5] == '1';
            }
            /* dump=N: when N changes, print interrupt state of every thread */
            d = strstr(ctl, "dump=");
            if (d) {
                static int last_dump = -1;
                int v = atoi(d + 5);
                if (last_dump >= 0 && v != last_dump) {
                    fprintf(stderr, "dump: d1 en %08x mask %08x status %08x "
                            "vbl %u\n", s->gpu[0x6100 / 4], s->gpu[0x6540 / 4],
                            s->gpu[0x6544 / 4], s->vbl_count);
                    for (int n = 0; n < X360_NR_THREADS; n++) {
                        CPUState *cs = CPU(s->cpu[n]);
                        CPUPPCState *e = &s->cpu[n]->env;
                        fprintf(stderr, "dump: t%d run %d halted %d iic pend "
                                "%08x insvc %08x ctpr %02x | env pend %08x "
                                "req %08x msr %08" PRIx64 " nip %08" PRIx64
                                " lr %08" PRIx64 "\n", n, s->running[n],
                                cs->halted, s->iic[n].pending,
                                s->iic[n].inservice, (unsigned)s->iic[n].ctpr,
                                qatomic_read(&e->pending_interrupts),
                                qatomic_read(&cs->interrupt_request),
                                (uint64_t)e->msr, (uint64_t)e->nip,
                                (uint64_t)e->lr);
                    }
                }
                last_dump = v;
            }
            /* spin_us=N: spin before a hint streak may sleep (X360_SPIN_US) */
            d = strstr(ctl, "spin_us=");
            if (d) {
                int64_t v = atoi(d + 8) * 1000LL;
                if (v != xenon_spin_ns) {
                    xenon_spin_ns = v;
                    fprintf(stderr, "ctl: spin_us %d\n", atoi(d + 8));
                }
            }
            /* idle_us=N: priority-hint sleep budget (X360_IDLE_US) */
            d = strstr(ctl, "idle_us=");
            if (d) {
                int64_t v = atoi(d + 8) * 1000LL;
                if (v != xenon_idle_budget_ns) {
                    xenon_idle_budget_ns = v;
                    fprintf(stderr, "ctl: idle_us %d\n", atoi(d + 8));
                }
            }
            d = strstr(ctl, "mmio_lf=");
            if (d && (d[8] == '0' || d[8] == '1')) {
                qatomic_set(&tcg_lockless_mmio, d[8] - '0');
            }
            d = strstr(ctl, "eoi_lf=");
            if (d && (d[7] == '0' || d[7] == '1')) {
                qatomic_set(&x360_eoi_lockless, d[7] - '0');
            }
            /* cpuab=0|1: Xenon translation A/B (flushes the TB cache) */
            d = strstr(ctl, "cpuab=");
            if (d && (d[6] == '0' || d[6] == '1') &&
                (d[6] - '0') != xenon_cpu_ab) {
                xenon_cpu_ab = d[6] - '0';
                queue_tb_flush(first_cpu);
                cpu_exit(first_cpu);
                fprintf(stderr, "ctl: cpuab %d\n", xenon_cpu_ab);
            }
            d = strstr(ctl, "vsconc=");
            if (d) {
                xenos_metal_vsconc = d[7] != '0';
            }
            /* framelog=N: describe the next N draws (once per new value) */
            d = strstr(ctl, "framelog=");
            if (d) {
                static long last_fl;
                long v = x360_parse_i64(d + 9, 10);
                if (v != last_fl) {
                    last_fl = v;
                    xenos_metal_framelog = v;
                }
            }
            /* ras=0|1: xrec return ring (retranslates everything) */
            d = strstr(ctl, "ras=");
            if (d) {
                int v = d[4] == '1';
                if (xrec_ras_on >= 0 && v != xrec_ras_on) {
                    xrec_ras_on = v;
                    queue_tb_flush(first_cpu);
                    fprintf(stderr, "ctl: xrec ras %d (tb flush)\n", v);
                }
            }
            d = strstr(ctl, "tl=");
            if (d && (d == ctl || d[-1] == ' ' || d[-1] == '\n')) {
                x360_tl_on = d[3] == '1';
            }
            /* fwd=0|1: xrec forward-branch regions (retranslates everything) */
            d = strstr(ctl, "fwd=");
            if (d) {
                int v = d[4] == '1';
                if (xrec_fwd_on >= 0 && v != xrec_fwd_on) {
                    xrec_fwd_on = v;
                    queue_tb_flush(first_cpu);
                    fprintf(stderr, "ctl: xrec fwd %d (tb flush)\n", v);
                }
            }
            d = strstr(ctl, "tlbieglobal=");
            if (d) {
                xenon_tlbie_global_always = d[12] == '1';
            }
            d = strstr(ctl, "nanosleep=");
            if (d) {
                xenon_idle_nanosleep = d[10] == '1';
            }
            d = strstr(ctl, "pauselog=");
            if (d) {
                xenon_pauselog_on = d[9] == '1';
            }
            d = strstr(ctl, "swlog=");
            if (d) {
                static long last_sw;
                long v = x360_parse_i64(d + 6, 10);
                if (v != last_sw) {
                    last_sw = v;
                    xenos_metal_swlog = v;
                }
            }
            d = strstr(ctl, "hostrt=");
            if (d) {
                xenos_metal_hostrt_live = d[7] == '1';
            }
            /* defs=A,B: extra Metal shader defines (new pipelines) */
            d = strstr(ctl, "defs=");
            if (d) {
                char v[sizeof(xenos_metal_defs)];
                size_t n = strcspn(d + 5, " \t\r\n");
                g_strlcpy(v, d + 5, MIN(n + 1, sizeof(v)));
                if (strcmp(v, xenos_metal_defs)) {
                    g_strlcpy(xenos_metal_defs, v, sizeof(xenos_metal_defs));
                    xenos_metal_defs_gen++;
                    fprintf(stderr, "ctl: shader defines '%s'\n", v);
                }
            }
        }
    }
    if (getenv("X360_PERF") && !(s->vbl_count % 120)) {
        static uint64_t last_flips, last_draws;
        static int64_t last_ms, last_cp;
        int64_t now = qemu_clock_get_ms(QEMU_CLOCK_REALTIME);
        char mstat[2048];
        xenos_metal_stats(mstat, sizeof(mstat));
        if (last_ms) {
            double dt = (now - last_ms) / 1000.0;
            fprintf(
                stderr,
                "perf: %.1f fps (guest %u vbl), %.0f draws/s, cp busy %.0f%%,"
                " sw draws %" PRIu64 ", %s\n",
                (s->flips - last_flips) / dt, 120,
                (s->xg.draws - last_draws) / dt,
                (s->cp_ns - last_cp) / 1e7 / dt, s->xg.sw_draws, mstat);
            {
                fprintf(stderr, "perf jmpcache/s: miss %.0f page-clears %.0f\n",
                        qatomic_xchg(&x360_jc_stat[1], 0) / dt,
                        qatomic_xchg(&x360_jc_clears, 0) / dt);
            }
            fprintf(stderr, "perf audio: loops %.1f/s host %.0f B/s\n",
                    qatomic_xchg(&xma_stat[5], 0) / dt,
                    qatomic_xchg(&xma_stat[6], 0) / dt);
            fprintf(stderr,
                    "perf xma/s: kicks %.0f packets %.0f samples %.0f errors "
                    "%.0f peak %u\n",
                    qatomic_xchg(&xma_stat[3], 0) / dt,
                    qatomic_xchg(&xma_stat[0], 0) / dt,
                    qatomic_xchg(&xma_stat[1], 0) / dt,
                    qatomic_xchg(&xma_stat[2], 0) / dt,
                    (unsigned)qatomic_xchg(&xma_stat[4], 0));
            {
                fprintf(stderr, "perf fpsoft/s:");
                for (int i = 0; i < 32; i++) {
                    uint64_t c = qatomic_xchg(&xfp_soft_why[i], 0);
                    if (c) {
                        fprintf(stderr, " #%d=%.0f", i, c / dt);
                    }
                }
                fprintf(stderr, "\n");
            }
            {
                fprintf(stderr, "perf vmx128-fallback/s:");
                for (int k = 0; k < 6; k++) {
                    int best = -1;
                    uint64_t bv = 0;
                    for (int i = 0; i < xenon_vmx128_nnames; i++) {
                        uint64_t v = qatomic_read(&xenon_vmx128_cnt[i]);
                        if (v > bv) {
                            bv = v;
                            best = i;
                        }
                    }
                    if (best < 0) {
                        break;
                    }
                    fprintf(stderr, " %s=%.0f", xenon_vmx128_names[best],
                            bv / dt);
                    qatomic_set(&xenon_vmx128_cnt[best], 0);
                }
                memset(xenon_vmx128_cnt, 0, sizeof(xenon_vmx128_cnt));
                fprintf(stderr, "\n");
            }
            {
                static uint64_t prev[8][16];
                fprintf(stderr, "perf cpu/s:");
                for (int c = 0; c < X360_NR_THREADS; c++) {
                    fprintf(stderr, " | c%d", c);
                    for (int k = 0; k < XS_N; k++) {
                        uint64_t v = qatomic_read(&x360_stats[c][k]);
                        uint64_t d = v - prev[c][k];
                        prev[c][k] = v;
                        if (d / dt >= 100) {
                            fprintf(stderr, " %s %.0fk", x360_stat_names[k],
                                    d / dt / 1000);
                        }
                    }
                }
                fprintf(stderr, "\n");
                {
                    /* X360_XREC_COUNT=1: guest MIPS per vCPU (xrec blocks) */
                    static uint64_t pic[16];
                    CPUState *cs;
                    bool any = false;
                    CPU_FOREACH(cs) {
                        uint64_t v = qatomic_read(&cpu_env(cs)->xrec_icnt);
                        any |= v != 0;
                    }
                    if (any) {
                        static uint64_t pbc[16];
                        fprintf(stderr, "perf mips (insns/block):");
                        CPU_FOREACH(cs) {
                            uint64_t v = qatomic_read(&cpu_env(cs)->xrec_icnt);
                            uint64_t b = qatomic_read(&cpu_env(cs)->xrec_bcnt);
                            uint64_t dv = v - pic[cs->cpu_index & 15];
                            uint64_t db = b - pbc[cs->cpu_index & 15];
                            fprintf(stderr, " c%d %.0f (%.1f)", cs->cpu_index,
                                    dv / dt / 1e6, db ? (double)dv / db : 0.0);
                            pic[cs->cpu_index & 15] = v;
                            pbc[cs->cpu_index & 15] = b;
                        }
                        fprintf(stderr, "\n");
                        /* block exits per s by kind (see xstat in xrec.c) */
                        static uint64_t pxs[16][8];
                        static const char *kn[8] = {"chain",  "xpage",  "indir",
                                                    "jcmiss", "rashit", "loop",
                                                    "",       ""};
                        fprintf(stderr, "perf xexit/s (k):");
                        CPU_FOREACH(cs) {
                            CPUPPCState *e = cpu_env(cs);
                            fprintf(stderr, " |c%d", cs->cpu_index);
                            for (int k = 0; k < 6; k++) {
                                uint64_t v = qatomic_read(&e->xrec_xstat[k]);
                                fprintf(stderr, " %s %.0f", kn[k],
                                        (v - pxs[cs->cpu_index & 15][k]) / dt /
                                            1e3);
                                pxs[cs->cpu_index & 15][k] = v;
                            }
                        }
                        fprintf(stderr, "\n");
                    }
                }
                fprintf(stderr, "perf nochain/s:");
                for (int c = 0; c < X360_NR_THREADS; c++) {
                    fprintf(stderr, " | c%d", c);
                    for (int k = 0; k < 4; k++) {
                        int b = -1;
                        for (int i = 0; i < 64; i++) {
                            if (x360_nochain_cnt[c][i] &&
                                (b < 0 || x360_nochain_cnt[c][i] >
                                              x360_nochain_cnt[c][b])) {
                                b = i;
                            }
                        }
                        if (b < 0) {
                            break;
                        }
                        fprintf(stderr, " %08" PRIx64 "=%.0fk",
                                x360_nochain_pc[c][b],
                                x360_nochain_cnt[c][b] / dt / 1000);
                        x360_nochain_cnt[c][b] = 0;
                    }
                    memset(x360_nochain_cnt[c], 0, sizeof(x360_nochain_cnt[c]));
                }
                fprintf(stderr, "\n");
            }
            fprintf(stderr,
                    "perf iic/s: r %.0f w %.0f locked r %.0f w %.0f eoi %.0f\n",
                    qatomic_xchg(&x360_iic_acc[0], 0) / dt,
                    qatomic_xchg(&x360_iic_acc[1], 0) / dt,
                    qatomic_xchg(&x360_iic_locked[0], 0) / dt,
                    qatomic_xchg(&x360_iic_locked[1], 0) / dt,
                    qatomic_xchg(&x360_iic_locked[2], 0) / dt);
            fprintf(stderr, "perf irq/s:");
            for (int t = 0; t < X360_NR_THREADS; t++) {
                for (int v = 0; v < 32; v++) {
                    uint32_t c = qatomic_xchg(&x360_irq_stats[t][v], 0);
                    if (c / dt >= 50) {
                        fprintf(stderr, " t%d:v%02x=%.0f", t, v * 4, c / dt);
                    }
                }
            }
            fprintf(stderr, "\n");
        }
        last_ms = now;
        last_flips = s->flips;
        last_draws = s->xg.draws;
        last_cp = s->cp_ns;
    }
    if (getenv("X360_GPUDBG") && !(s->vbl_count % 120)) {
        qemu_log("xenos: display");
        for (unsigned r = 0x6100; r < 0x6160; r += 4) {
            if (s->gpu[r / 4]) {
                qemu_log(" %04x=%08x", r, s->gpu[r / 4]);
            }
        }
        qemu_log(" virt %" PRId64 " cp %" PRId64 " hidden %" PRId64
                 " flips %" PRIu64,
                 qemu_clock_get_ms(QEMU_CLOCK_VIRTUAL), s->cp_ns / 1000000,
                 s->gpu_ns / 1000000, s->flips);
        qemu_log(" px %" PRIu64 " colored %" PRIu64 " killed %" PRIu64
                 " drawms %" PRId64, s->xg.pixels, s->xg.colored, s->xg.killed,
                 s->xg.draw_ns / 1000000);
        qemu_log(
            " draws %" PRIu64 " resolves %" PRIu64 " rptr %x wptr %x ib %x+%x"
            " pkts %" PRIu64 " scratch %08x %08x\n",
            s->xg.draws, s->xg.resolves, s->cp_rptr, s->gpu[XREG_CP_RB_WPTR],
            s->cp_ib_addr, s->cp_ib_left, s->cp_packets,
            s->gpu[XREG_SCRATCH_REG0], s->gpu[XREG_SCRATCH_REG0 + 1]);
    }
    if (*mask & 0x40000011) {
        s->gpu[0x6544 / 4] |= 0x00010011;      /* vline | vblank */
        *mask &= ~0x40000011u;
        if (x360_tl()) {
            fprintf(stderr, "TL %" PRId64 " vblraise run %d pend %08x\n",
                    get_clock() / 1000, s->running[2], s->iic[2].pending);
        }
        iic_raise(s, 2, X360_IRQ_GRAPHICS);
    }
    /*
     * 60 Hz on a fixed grid: the next deadline follows the previous one,
     * not the (late) moment this tick ran, so lateness does not accumulate.
     * Resync only when more than a frame behind.
     */
    {
        int64_t now = qemu_clock_get_ns(QEMU_CLOCK_VIRTUAL);
        s->vbl_next += X360_VBL_NS;
        if (s->vbl_next <= now - X360_VBL_NS ||
            s->vbl_next > now + X360_VBL_NS) {
            s->vbl_next = now + X360_VBL_NS;
        }
        timer_mod_ns(s->vbl_timer, s->vbl_next);
    }
}

static bool gpu_gfx_update(void *opaque)
{
    Xbox360MachineState *s = opaque;
    uint32_t base = s->gpu[0x6110 / 4] & (X360_RAM_SIZE - 1);
    int w = s->gpu[0x6134 / 4], h = s->gpu[0x6138 / 4];
    /* tiles follow the surface pitch (D1GRPH_PITCH), not the visible width */
    int pitch = s->gpu[0x6120 / 4] & 0x3fff;
    int tw = ((pitch ? MAX(pitch, w) : w) + 31) & ~31;
    int th = h;
    /*
     * Only the viewport (D1MODE_VIEWPORT_START/SIZE) is displayed: e.g. an
     * 852x480 viewport in an 864-wide surface leaves 12 columns of stale
     * memory past it.
     */
    uint32_t vps = s->gpu[0x6580 / 4], vpz = s->gpu[0x6584 / 4];
    int vx = vps >> 16, vy = vps & 0xffff, vw = vpz >> 16, vh = vpz & 0xffff;
    if (vw > 0 && vh > 0 && vx + vw <= w && vy + vh <= h) {
        w = vw;
        h = vh;
    } else {
        vx = vy = 0;
    }
    DisplaySurface *ds;
    size_t fbsize;

    if (CGETENV("X360_NOGFX")) {            /* debugging: no display copy */
        return true;
    }

    if (!(s->gpu[0x6100 / 4] & 1) || w <= 0 || h <= 0 || w > 2048 ||
        h > 2048) {
        w = 640;
        h = 480;
        base = 0;
        vx = vy = 0;
    }
    ds = qemu_console_surface(s->con);
    if (!ds || surface_width(ds) != w || surface_height(ds) != h) {
        qemu_console_resize(s->con, w, h);
        ds = qemu_console_surface(s->con);
    }
    if (!base) {
        memset(surface_data(ds), 0, surface_stride(ds) * h);
        qemu_console_update_full(s->con);
        return true;
    }
    fbsize = (size_t)tw * ((th + 31) & ~31) * 4;
    if ((size_t)base + fbsize > X360_RAM_SIZE) {
        return true;
    }
    {
        /*
         * De-tile straight from guest RAM, without the BQL: this runs on
         * the UI thread for every display refresh, and holding the BQL
         * through the copy would stall every vCPU that needs it (interrupt
         * delivery, MMIO).  Only this thread touches the surface; the guest
         * may change the front buffer meanwhile, which at worst shows a
         * torn frame.  X360_GFX_BQL=1 keeps the BQL held.
         */
        static int keep_bql = -1;
        const uint8_t *ram = memory_region_get_ram_ptr(MACHINE(s)->ram);
        const uint32_t *src = (const uint32_t *)(ram + base);
        uint8_t *dst = surface_data(ds);
        int stride = surface_stride(ds);
        bool unlocked = false;

        if (keep_bql < 0) {
            keep_bql = getenv("X360_GFX_BQL") != NULL;
        }
        if (!keep_bql && bql_locked()) {
            bql_unlock();
            unlocked = true;
        }
        for (int oy = 0; oy < h; oy++) {
            uint32_t *row = (uint32_t *)(dst + oy * stride) - vx;
            int y = oy + vy;
            /* 32x32 tiled layout used by libxenon's console and D3D */
            size_t ybase = (size_t)(y >> 5) * 32 * tw + ((y & 1) << 2) +
                           (((y & 31) >> 1) << 6);
            size_t yx = (y & 8) << 2;
            for (int x = vx & ~3; x < vx + w; x += 4) {
                size_t i = (ybase + ((size_t)(x >> 5) << 10) +
                            (((x & 31) >> 2) << 3)) ^ yx;
                const uint32_t *q = &src[i];
                for (int k = 0; k < 4; k++) {
                    if (x + k >= vx && x + k < vx + w) {
                        row[x + k] = le32_to_cpu(q[k]) & 0xffffff; /* B,G,R,x */
                    }
                }
            }
        }
        if (unlocked) {
            bql_lock();
        }
    }
    qemu_console_update_full(s->con);
    return true;
}

static const GraphicHwOps gpu_gfx_ops = {
    .gfx_update = gpu_gfx_update,
    .ui_info = x360_ui_info,
};

/* ------------------------------------------------------------------ */
/* fuses, POST                                                         */

static uint64_t fuse_read(void *opaque, hwaddr addr, unsigned size)
{
    Xbox360MachineState *s = opaque;
    unsigned line = addr / X360_FUSE_STRIDE;
    unsigned off = addr % X360_FUSE_STRIDE;
    uint64_t v = line < X360_FUSE_LINES ? s->fuse[line] : 0;

    if (off >= 8) {
        return 0;
    }
    /* big-endian sub-word extraction */
    return extract64(v, (8 - off - size) * 8, size * 8);
}

static void fuse_write(void *opaque, hwaddr addr, uint64_t val, unsigned size)
{
    qemu_log_mask(LOG_GUEST_ERROR, "xbox360: fuse write @0x%" HWADDR_PRIx
                  " = 0x%" PRIx64 " ignored\n", addr, val);
}

static const MemoryRegionOps fuse_ops = {
    .read = fuse_read,
    .write = fuse_write,
    .endianness = DEVICE_BIG_ENDIAN,
    .valid = { .min_access_size = 1, .max_access_size = 8 },
    .impl = { .min_access_size = 1, .max_access_size = 8 },
};

/* debug: NAND window as MMIO, logging reads (X360_NANDLOG=1) */
static uint64_t nandlog_read(void *opaque, hwaddr addr, unsigned size)
{
    Xbox360MachineState *s = opaque;
    uint64_t v = 0;

    for (unsigned i = 0; i < size; i++) {
        v = (v << 8) |
            (addr + i < s->nand_size ? s->nand_data[addr + i] : 0xff);
    }
    if ((addr & 0xff) == 0 || addr < 0x100) {
        qemu_log("nand R %08x size %u (cpu %d)\n", (unsigned)addr, size,
                 current_cpu ? current_cpu->cpu_index : -1);
    }
    return v;
}

static void nandlog_write(void *opaque, hwaddr addr, uint64_t val,
                          unsigned size)
{
}

static const MemoryRegionOps nandlog_ops = {
    .read = nandlog_read,
    .write = nandlog_write,
    .endianness = DEVICE_BIG_ENDIAN,
    .valid = { .min_access_size = 1, .max_access_size = 8 },
    .impl = { .min_access_size = 1, .max_access_size = 8 },
};

static uint64_t post_read(void *opaque, hwaddr addr, unsigned size)
{
    Xbox360MachineState *s = opaque;
    return s->last_post;
}

static void post_write(void *opaque, hwaddr addr, uint64_t val, unsigned size)
{
    Xbox360MachineState *s = opaque;
    uint8_t code = size == 8 ? val >> 56 : val >> ((size - 1) * 8);

    if (code == 0x70 && s->rsa_bypass && !s->xsm3_patched) {
        x360_patch_xsm3(s);
    }
    if (code == 0x70 && s->skip_bootanim && !s->bootanim_patched) {
        x360_patch_bootanim(s);                 /* kernel video init */
    }
    if (val != s->last_post) {
        if (getenv("X360_POSTSP") && current_cpu) {
            CPUPPCState *e = cpu_env(current_cpu);
            info_report("xbox360: POST 0x%02x (cpu %d nip %08" PRIx64
                        " srr0 %08" PRIx64 " sprg1 %08" PRIx64
                        " hsprg1 %08" PRIx64 ")", code,
                        current_cpu->cpu_index, (uint64_t)e->nip,
                        (uint64_t)e->spr[SPR_SRR0], (uint64_t)e->spr[SPR_SPRG1],
                        (uint64_t)e->spr[SPR_HSPRG1]);
        } else {
            info_report("xbox360: POST 0x%02x", code);
        }
    }
    s->last_post = val;
}

static uint64_t cpuspeed_read(void *opaque, hwaddr addr, unsigned size)
{
    Xbox360MachineState *s = opaque;
    return s->cpuspeed_val;
}

static void cpuspeed_write(void *opaque, hwaddr addr, uint64_t val,
                           unsigned size)
{
    Xbox360MachineState *s = opaque;
    s->cpuspeed_val = val;
}

/*
 * Hardware RNG at 0x200_0002_6000: +0 status (bit 63 = busy),
 * +8 random data.  CB_A/CB_B poll the status, read the data and reject
 * values with an implausible bit count, so plain host randomness works.
 */
static uint64_t rng_read(void *opaque, hwaddr addr, unsigned size)
{
    uint64_t v;

    if (addr == 0) {
        return 0;      /* never busy */
    }
    {
        /*
         * deterministic (xorshift64*) so boots are reproducible;
         * X360_RNGSEED picks another sequence
         */
        static uint64_t st;
        if (!st) {
            const char *e = getenv("X360_RNGSEED");
            st = e ? x360_parse_u64(e, 0) | 1 : 0x9e3779b97f4a7c15ull;
        }
        st ^= st >> 12; st ^= st << 25; st ^= st >> 27;
        v = st * 0x2545f4914f6cdd1dull;
    }
    return v;
}

static void rng_write(void *opaque, hwaddr addr, uint64_t val, unsigned size)
{
}

/* Debug (X360_SOCLOG=1): log accesses to SoC 0x60000-0x60fff with PCs. */
static uint64_t x360_socdbg_read(void *opaque, hwaddr addr, unsigned size)
{
    CPUState *cs = current_cpu;
    fprintf(stderr, "socdbg R %05" HWADDR_PRIx " cpu%d nip %08" PRIx64 "\n",
            0x60000 + addr, cs ? cs->cpu_index : -1,
            cs ? (uint64_t)cpu_env(cs)->nip : 0);
    return 0;
}

static void x360_socdbg_write(void *opaque, hwaddr addr, uint64_t val,
                              unsigned size)
{
    CPUState *cs = current_cpu;
    CPUPPCState *e = cs ? cpu_env(cs) : NULL;
    fprintf(stderr, "socdbg W %05" HWADDR_PRIx " = %016" PRIx64 " cpu%d nip "
            "%08" PRIx64 " lr %08" PRIx64 " hrmor %" PRIx64 " msr %" PRIx64
            "\n", 0x60000 + addr, val, cs ? cs->cpu_index : -1,
            e ? (uint64_t)e->nip : 0, e ? (uint64_t)e->lr : 0,
            e ? (uint64_t)e->spr[SPR_HRMOR] : 0, e ? (uint64_t)e->msr : 0);
}

static const MemoryRegionOps x360_socdbg_ops = {
    .read = x360_socdbg_read,
    .write = x360_socdbg_write,
    .endianness = DEVICE_BIG_ENDIAN,
};

static const MemoryRegionOps rng_ops = {
    .read = rng_read,
    .write = rng_write,
    .endianness = DEVICE_BIG_ENDIAN,
    .valid = { .min_access_size = 8, .max_access_size = 8 },
    .impl = { .min_access_size = 8, .max_access_size = 8 },
};

/* plain 64-bit read/write register; opaque points at the value */
static uint64_t reg64_read(void *opaque, hwaddr addr, unsigned size)
{
    return *(uint64_t *)opaque;
}

static void reg64_write(void *opaque, hwaddr addr, uint64_t val,
                        unsigned size)
{
    *(uint64_t *)opaque = val;
}

static const MemoryRegionOps reg64_ops = {
    .read = reg64_read,
    .write = reg64_write,
    .endianness = DEVICE_BIG_ENDIAN,
    .valid = { .min_access_size = 8, .max_access_size = 8 },
    .impl = { .min_access_size = 8, .max_access_size = 8 },
};

static const MemoryRegionOps cpuspeed_ops = {
    .read = cpuspeed_read,
    .write = cpuspeed_write,
    .endianness = DEVICE_BIG_ENDIAN,
    .valid = { .min_access_size = 8, .max_access_size = 8 },
    .impl = { .min_access_size = 8, .max_access_size = 8 },
};

static uint64_t pciunimp_read(void *opaque, hwaddr addr, unsigned size)
{
    qemu_log_mask(LOG_UNIMP, "xbox360: PCI space read  (size %u) @0x%08"
                  HWADDR_PRIx "\n", size, addr + 0xC0000000);
    return 0;
}

static void pciunimp_write(void *opaque, hwaddr addr, uint64_t val,
                           unsigned size)
{
    qemu_log_mask(LOG_UNIMP, "xbox360: PCI space write (size %u) @0x%08"
                  HWADDR_PRIx " = 0x%" PRIx64 "\n", size,
                  addr + 0xC0000000, val);
}

static const MemoryRegionOps pciunimp_ops = {
    .read = pciunimp_read,
    .write = pciunimp_write,
    .endianness = DEVICE_BIG_ENDIAN,
    .valid = { .min_access_size = 1, .max_access_size = 8 },
};

/*
 * PCI configuration space at 0xd0000000: device N at N << 15, function F
 * at F << 12.  Little-endian.  Only identification is modelled.
 */
static void pcicfg_add(Xbox360MachineState *s, int dev, uint16_t vendor,
                       uint16_t device, uint8_t rev, uint32_t class_code)
{
    uint8_t *c = s->pcicfg_space[dev];

    s->pcicfg_present[dev] = true;
    stw_le_p(c + 0x00, vendor);
    stw_le_p(c + 0x02, device);
    c[0x08] = rev;
    c[0x09] = class_code;
    c[0x0a] = class_code >> 8;
    c[0x0b] = class_code >> 16;
}

static uint64_t pcicfg_read(void *opaque, hwaddr addr, unsigned size)
{
    Xbox360MachineState *s = opaque;
    unsigned dev = (addr >> 15) & 0x3f, fn = (addr >> 12) & 7;
    unsigned reg = addr & 0xff;

    if (addr >= 0x200000 || fn || !s->pcicfg_present[dev]) {
        return size == 4 ? 0xffffffff : (1ULL << (size * 8)) - 1;
    }
    return ldn_le_p(s->pcicfg_space[dev] + reg, size);
}

static void pcicfg_write(void *opaque, hwaddr addr, uint64_t val,
                         unsigned size)
{
    Xbox360MachineState *s = opaque;
    unsigned dev = (addr >> 15) & 0x3f, fn = (addr >> 12) & 7;
    unsigned reg = addr & 0xff;

    if (addr >= 0x200000 || fn || !s->pcicfg_present[dev] || reg < 0x04) {
        return;
    }
    stn_le_p(s->pcicfg_space[dev] + reg, size, val);
    if (getenv("X360_PCILOG")) {
        fprintf(stderr, "pcicfg W dev %02x reg %02x <- %08x (%u)\n", dev, reg,
                (uint32_t)val, size);
    }

    /* BAR0 moves the device's registers (CB_B maps Xenos at 0xE4000000) */
    if (reg == 0x10 && size == 4 && val >= 0xC0000000u &&
        (dev == 1 || dev == 2)) {
        MemoryRegion *mr = dev == 1 ? &s->biu : &s->gpumr;
        memory_region_set_address(mr, (val & ~0xffffu) - 0xC0000000u);
    }
}

static const MemoryRegionOps pcicfg_ops = {
    .read = pcicfg_read,
    .write = pcicfg_write,
    .endianness = DEVICE_LITTLE_ENDIAN,
    .valid = { .min_access_size = 1, .max_access_size = 4 },
    .impl = { .min_access_size = 1, .max_access_size = 4 },
};

/* SATA controllers: interrupts through bridge registers 0x14 / 0x18 */
#define X360_IRQ_SATA_HDD 0x20
#define X360_IRQ_SATA_ODD 0x24

static void x360_sata_dvd_irq(void *opaque)
{
    x360_route_irq(opaque, 0x14, X360_IRQ_SATA_ODD);
}

static void x360_sata_hdd_irq(void *opaque)
{
    x360_route_irq(opaque, 0x18, X360_IRQ_SATA_HDD);
}

/* Fast Ethernet controller at 0xEA001400: see xbox360_enet.c. */
#define X360_IRQ_ENET 0x4C

static void x360_enet_irq(void *opaque)
{
    x360_route_irq(opaque, 0x38, X360_IRQ_ENET);
}

/*
 * Audio controller (0xEA001600), little-endian registers as used by
 * libxenon's sound driver: +0 descriptor list base (32 x {addr,
 * 0x80000000|len}), +4 bits 0-4 = descriptor being played (advanced by the
 * hardware), bits 8-12 = last valid descriptor, +8 control, +0xc config.
 * Nothing is played; the read position advances in real time (48 kHz,
 * 16-bit stereo) and the audio interrupt (bridge reg 0x40, IIC 0x44) is
 * raised per descriptor, so code that paces itself on audio keeps going.
 */
#define X360_IRQ_AUDIO 0x44

/*
 * Host output: each finished descriptor's PCM (48 kHz 16-bit stereo) goes
 * into a FIFO that QEMU's default audio backend (CoreAudio on macOS)
 * drains.  X360_NOAUDIO=1 keeps the host silent; X360_AUD_ENDIAN=le|be
 * picks the sample byte order (default le: the retail kernel writes
 * little-endian 16-bit stereo); X360_AUDDUMP=<file> appends
 * the raw descriptor data for inspection.
 */
#define AUD_FIFO (1u << 18)                 /* bytes, ~1.4 s */
static AudioBackend *aud_be;
static SWVoiceOut *aud_voice;
static uint8_t aud_fifo[AUD_FIFO];
static uint32_t aud_fr, aud_fw;             /* free-running byte counters */

static void x360_aud_out(void *opaque, int avail)
{
    while (avail > 0 && aud_fw != aud_fr) {
        uint32_t r = aud_fr % AUD_FIFO;
        uint32_t n = MIN(MIN((uint32_t)avail, aud_fw - aud_fr), AUD_FIFO - r);
        size_t done = audio_be_write(aud_be, aud_voice, aud_fifo + r, n);
        if (!done) {
            break;
        }
        aud_fr += done;
        avail -= done;
        qatomic_add(&xma_stat[6], done);
    }
}

static void x360_aud_push(uint32_t addr, uint32_t len)
{
    static FILE *dump;
    static int dump_init;
    uint8_t buf[4096];

    if (!dump_init) {
        dump_init = 1;
        if (getenv("X360_AUDDUMP")) {
            dump = fopen(getenv("X360_AUDDUMP"), "ab");
        }
    }
    while (len) {
        uint32_t n = MIN(len, sizeof(buf));
        address_space_read(&address_space_memory, addr, MEMTXATTRS_UNSPECIFIED,
                           buf, n);
        if (dump) {
            fwrite(buf, 1, n, dump);
        }
        if (aud_voice) {
            if (aud_fw - aud_fr + n > AUD_FIFO) {
                aud_fr = aud_fw + n - AUD_FIFO;     /* overrun: drop oldest */
            }
            for (uint32_t i = 0; i < n; i++) {
                aud_fifo[(aud_fw + i) % AUD_FIFO] = buf[i];
            }
            aud_fw += n;
        }
        addr += n;
        len -= n;
    }
}

static void x360_aud_init_host(Xbox360MachineState *s)
{
    Error *err = NULL;
    const char *e = getenv("X360_AUD_ENDIAN");
    struct audsettings as = {
        .freq = 48000, .nchannels = 2, .fmt = AUDIO_FORMAT_S16,
        .big_endian = e && !strcmp(e, "be"),
    };

    if (getenv("X360_NOAUDIO")) {
        return;
    }
    aud_be = audio_get_default_audio_be(&err);
    if (!aud_be) {
        error_free(err);
        return;
    }
    aud_voice =
        audio_be_open_out(aud_be, NULL, "xbox360", s, x360_aud_out, &as);
    if (aud_voice) {
        audio_be_set_active_out(aud_be, aud_voice, true);
    }
}

/*
 * Two output channels (registers 0x00-0x0c and 0x10-0x1c), each:
 *   +0 descriptor list base (32 x {addr, 0x80000000 | len}, little-endian)
 *   +4 bits 0-4 descriptor being played (hardware), 8-12 last valid
 *   +8 control/status: bit 24 run; bit 3 descriptor done (the interrupt
 *      cause the retail kernel's ISR checks before calling its render
 *      clients), bit 4 underrun, bit 2 stopped; bits 2-4 write-1-to-clear
 *   +c configuration (libxenon also polls bit 31 here as "done")
 * Channel 0 is the one played on the host.
 */
static void x360_aud_tick(void *opaque)
{
    Xbox360MachineState *s = opaque;
    int64_t now = qemu_clock_get_us(QEMU_CLOCK_VIRTUAL);
    bool irq = false;

    for (int ch = 0; ch < 2; ch++) {
        uint32_t *r = &s->aud_reg[ch * 4];
        unsigned cur = r[1] & 0x1f;
        bool running = r[2] & 0x01000000;

        if (r[0] && running && now >= s->aud_next[ch]) {
            uint32_t d = (r[0] & 0x1fffffff) + cur * 8;
            uint32_t len = ldl_le_phys(&address_space_memory, d + 4) & 0xffffff;
            uint32_t buf = ldl_le_phys(&address_space_memory, d) & 0x1fffffff;
            if (ch == 0 && len && len <= 0x100000) {
                x360_aud_push(buf, len);
            }
            cur = (cur + 1) & 0x1f;
            r[1] = (r[1] & ~0x1fu) | cur;
            r[2] |= 0x8;                            /* descriptor done */
            r[3] |= 1u << 31;                       /* (libxenon) */
            irq = true;
            if (!len || len > 0x100000) {
                len = 0x1000;
            }
            s->aud_next[ch] = MAX(s->aud_next[ch] +
                                  (int64_t)len * 1000000 / (48000 * 4),
                                  now - 20000);
        } else if (!running) {
            s->aud_next[ch] = now;
        }
    }
    if (irq) {
        x360_route_irq(s, 0x40, X360_IRQ_AUDIO);
    }
    timer_mod(s->aud_timer, now + 1000);
}

static uint64_t aud_read(void *opaque, hwaddr addr, unsigned size)
{
    Xbox360MachineState *s = opaque;
    uint32_t v = s->aud_reg[(addr >> 2) & 0xf];

    if (CGETENV("X360_AUDLOG")) {
        CPUPPCState *ce = current_cpu ? cpu_env(current_cpu) : NULL;
        uint32_t caller = 0, b0 = 0;
        if (ce && (uint32_t)ce->nip == 0x8012f1bcu) {
            /* XAudioSubmitRenderDriverFrame (17559): caller LR in frame */
            uint8_t t[4];
            if (!cpu_memory_rw_debug(current_cpu, ce->gpr[1] + 168, t, 4, 0)) {
                caller = ldl_be_p(t);
            }
            if (!cpu_memory_rw_debug(current_cpu, ce->gpr[29] + 64, t, 4, 0)) {
                b0 = ldl_be_p(t);
            }
        }
        fprintf(stderr,
                "aud R %02x -> %08x pc %08" PRIx64 " lr %08" PRIx64
                " caller %08x buf %08" PRIx64 " w16 %08x\n",
                (unsigned)addr, v, ce ? (uint64_t)ce->nip : 0,
                ce ? (uint64_t)ce->lr : 0, caller,
                ce ? (uint64_t)ce->gpr[29] : 0, b0);
    }
    return v;
}

static void aud_write_locked(void *opaque, hwaddr addr, uint64_t val,
                             unsigned size);

/* reads are lockless (the guest polls these); writes take the BQL */
static void aud_write(void *opaque, hwaddr addr, uint64_t val, unsigned size)
{
    BQL_LOCK_GUARD();
    aud_write_locked(opaque, addr, val, size);
}

static void aud_write_locked(void *opaque, hwaddr addr, uint64_t val,
                             unsigned size)
{
    Xbox360MachineState *s = opaque;
    unsigned r = (addr >> 2) & 0xf;

    if (CGETENV("X360_AUDLOG")) {
        CPUPPCState *ce = current_cpu ? cpu_env(current_cpu) : NULL;
        fprintf(stderr,
                "aud W %02x <- %08x pc %08" PRIx64 " lr %08" PRIx64 "\n",
                (unsigned)addr, (uint32_t)val, ce ? (uint64_t)ce->nip : 0,
                ce ? (uint64_t)ce->lr : 0);
    }
    if (r == 1 || r == 5) {
        /* only the 'last valid' field is software-written */
        s->aud_reg[r] = (s->aud_reg[r] & 0x1f) | (val & ~0x1fu);
        return;
    }
    if (r == 2 || r == 6) {
        /* status bits 2-4 are write-1-to-clear, the rest plain */
        uint32_t w1c = 0x1cu;
        s->aud_reg[r] = (val & ~w1c) | (s->aud_reg[r] & w1c & ~val);
        return;
    }
    if ((r == 3 || r == 7) && (val & (1u << 31))) {
        s->aud_reg[r] &= ~(1u << 31);               /* ack */
        val &= ~(1u << 31);
        s->aud_reg[r] = (s->aud_reg[r] & (1u << 31)) | val;
        return;
    }
    s->aud_reg[r] = val;
}

static const MemoryRegionOps aud_ops = {
    .read = aud_read,
    .write = aud_write,
    .endianness = DEVICE_LITTLE_ENDIAN,
    .valid = { .min_access_size = 4, .max_access_size = 4 },
    .impl = { .min_access_size = 4, .max_access_size = 4 },
};

/*
 * XMA decoder (registers at 0xEA001800 = index 0x600, little-endian; layout
 * and context format as in Xenia's apu/xma_*).  Contexts are 64-byte
 * big-endian records in guest memory at ContextArrayAddress.  Kick (0x650+)
 * starts the given contexts, Lock (0x690+) stops them, Clear (0x6a0+)
 * resets their buffer state.
 *
 * Audio is decoded with FFmpeg's xma2 decoder (xbox360_xma.c), one decoder
 * per context fed its 2 KB packets in order; the PCM (16-bit big-endian,
 * interleaved when stereo) goes into the context's output ring of 256-byte
 * blocks, and the input offsets/valid bits advance as the hardware's
 * would.  PCM that does not fit waits in a per-context queue.  Without
 * FFmpeg (or with X360_XMA_SILENT=1) every frame decodes as 512 samples of
 * silence, which still keeps the sound engine's clock running.
 * Not done: loop points (loop_count/loop_start/loop_end).
 */
#define XMA_REG(i)          (s->xma_reg[(i) - 0x600])
#define XMA_PEND_MAX        (64 * 512 * 2 * 2)  /* 64 stereo frames */

static uint8_t *xma_pend[X360_XMA_CONTEXTS];
static unsigned xma_pend_len[X360_XMA_CONTEXTS];
/* after a loop jump: drop decoded frames starting before this bit offset */
static int64_t xma_skip_before[X360_XMA_CONTEXTS];

static void xma_clear_state(unsigned id)
{
    if (id < X360_XMA_CONTEXTS) {
        x360_xma_reset(id);
        xma_pend_len[id] = 0;
        xma_skip_before[id] = -1;
    }
}

static void xma_process(Xbox360MachineState *s, unsigned id)
{
    static const unsigned rates[4] = { 24000, 32000, 44100, 48000 };
    static int real = -1;
    uint32_t base = XMA_REG(0x600) & 0x1fffffff;
    uint32_t a = base + id * 64, d[10];

    if (!base || id >= X360_XMA_CONTEXTS) {
        return;
    }
    if (real < 0) {
        real = x360_xma_available() && !getenv("X360_XMA_SILENT");
    }
    for (int i = 0; i < 10; i++) {
        d[i] = ldl_be_phys(&address_space_memory, a + i * 4);
    }
#define BITS(w, lo, n)      ((d[w] >> (lo)) & ((1u << (n)) - 1))
#define SETB(w, lo, n, v)   (d[w] = (d[w] & ~(((1u << (n)) - 1) << (lo))) | \
                                    (((v) & ((1u << (n)) - 1)) << (lo)))
    bool out_valid = BITS(1, 31, 1), stereo = BITS(1, 29, 1);
    unsigned rate = rates[BITS(1, 27, 2)];
    unsigned blocks = BITS(0, 22, 5);               /* 256-byte blocks */
    unsigned wr = BITS(0, 27, 5), rd = BITS(9, 0, 5);
    unsigned frame_blocks = 4 << stereo;            /* 512 samples x 2 B */
    uint32_t out = d[7] & 0x1fffffff;

    if (CGETENV("X360_XMALOG")) {
        fprintf(stderr,
                "xma ctx %u proc d0 %08x d1 %08x d2 %08x d4 %08x d9 %08x"
                " wr %u rd %u blocks %u pend %u\n",
                id, d[0], d[1], d[2], d[4], d[9], wr, rd, blocks,
                xma_pend_len[id]);
    }
    if (!out_valid || !blocks) {
        return;
    }
    if (!xma_pend[id]) {
        xma_pend[id] = g_malloc(XMA_PEND_MAX);
        xma_skip_before[id] = -1;
    }
    /*
     * Loops that decode nothing in between (loop_start outside the buffer)
     * would spin here for the whole guard, resetting the decoder each time
     * with the BQL held.  After a couple, treat the buffer as used up.
     */
    int idle_loops = 0;
    for (int guard = 0; guard < 4096; guard++) {
        unsigned used = (wr + blocks - rd) % blocks;
        unsigned space = blocks - 1 - used;

        /* queued PCM first, whole 256-byte blocks */
        while (space && xma_pend_len[id] >= 256) {
            address_space_write(&address_space_memory, out + wr * 256,
                                MEMTXATTRS_UNSPECIFIED, xma_pend[id], 256);
            memmove(xma_pend[id], xma_pend[id] + 256, xma_pend_len[id] - 256);
            xma_pend_len[id] -= 256;
            wr = (wr + 1) % blocks;
            space--;
        }
        if (xma_pend_len[id] >= 256) {
            break;                                  /* output ring full */
        }
        if (!BITS(0, 20, 1) && !BITS(0, 21, 1)) {
            if (!xma_pend_len[id]) {
                SETB(1, 31, 1, 0);                  /* nothing to decode */
            }
            break;
        }

        unsigned cur = BITS(4, 31, 1);
        unsigned valid = cur ? BITS(0, 21, 1) : BITS(0, 20, 1);
        unsigned npk = cur ? BITS(1, 0, 12) : BITS(0, 0, 12);
        uint32_t in = (cur ? d[6] : d[5]) & 0x1fffffff;
        uint32_t off = BITS(2, 0, 26);
        unsigned pkt = off / (2048 * 8);

        if (!valid) {
            SETB(4, 31, 1, cur ^ 1);                /* other buffer */
            SETB(2, 0, 26, 32);
            continue;
        }
        bool loop_ok = BITS(0, 12, 8) && BITS(3, 0, 26) < BITS(4, 0, 26);
#define XMA_LOOP() do {                                                   \
            unsigned lc_ = BITS(0, 12, 8);                                 \
            SETB(2, 0, 26, BITS(3, 0, 26));         /* to loop_start */    \
            if (lc_ < 255) {                        /* 255 = forever */    \
                SETB(0, 12, 8, lc_ - 1);                                   \
            }                                                              \
            x360_xma_reset(id);                                            \
            xma_skip_before[id] = BITS(3, 0, 26);                          \
            qatomic_inc(&xma_stat[5]);                                     \
        } while (0)
        if (idle_loops > 16) {
            break;                  /* this context keeps looping: next tick */
        }
        if (idle_loops < 2 && (pkt >= npk || !npk) && loop_ok && npk) {
            XMA_LOOP();             /* buffer ran out before loop_end */
            idle_loops++;
            continue;
        }
        if (idle_loops < 2 && loop_ok &&
            (int64_t)pkt * 2048 * 8 >= (int64_t)BITS(4, 0, 26)) {
            XMA_LOOP();             /* already past loop_end */
            idle_loops++;
            continue;
        }
        if (idle_loops >= 2) {
            idle_loops++;           /* fall through: buffer consumed / decode */
        }
        if (pkt >= npk || !npk) {
            /* buffer consumed: invalidate it and swap */
            if (cur) {
                SETB(0, 21, 1, 0);
            } else {
                SETB(0, 20, 1, 0);
            }
            SETB(4, 31, 1, cur ^ 1);
            SETB(2, 0, 26, 32);
            continue;
        }

        uint8_t packet[X360_XMA_PACKET];
        address_space_read(&address_space_memory, in + pkt * 2048,
                           MEMTXATTRS_UNSPECIFIED, packet, sizeof(packet));
        unsigned ch = stereo ? 2 : 1;
        unsigned room = (XMA_PEND_MAX - xma_pend_len[id]) / (2 * ch);
        int n = real ? x360_xma_decode(id, packet, stereo, rate,
                                       xma_pend[id] + xma_pend_len[id], room)
                     : -1;
        qatomic_inc(&xma_stat[0]);
        if (n > 0 && CGETENV("X360_XMALOG")) {
            fprintf(
                stderr,
                "xma ctx %u decoded %d out %08x blocks %u in %08x rate %u %s\n",
                id, n, out, blocks, in, rate, stereo ? "stereo" : "mono");
        }
        if (n > 0) {
            idle_loops = 0;
            qatomic_add(&xma_stat[1], n);
            const uint8_t *q = xma_pend[id] + xma_pend_len[id];
            for (int i = 0; i < n * (int)ch; i++) {
                int v = abs((int16_t)(q[i * 2] << 8 | q[i * 2 + 1]));
                if (v > (int)xma_stat[4]) {
                    xma_stat[4] = v;
                }
            }
        }
        bool looped = false;
        if (n > 0 && n % 512 == 0) {
            /*
             * Frame-accurate looping: FFmpeg returns, in order, the frame
             * continued from the previous packet (if it had one and the
             * decoder was not reset) and the frames that start and end in
             * this packet, 512 samples each.  Trim to loop_end / from
             * loop_start using their bit positions in the buffer.
             */
            uint32_t st[64], en[64], first;
            bool split;
            unsigned k =
                x360_xma_packet_frames(packet, st, en, 64, &first, &split);
            unsigned nf = n / 512, lo = 0, hi = nf, extra = nf > k ? 1 : 0;
            int64_t pbase = (int64_t)pkt * 2048 * 8;
            if (nf == k || nf == k + 1) {
                for (unsigned f = 0; f < nf; f++) {
                    int64_t fs =
                        extra && f == 0 ? pbase - 1 : pbase + st[f - extra];
                    int64_t fe =
                        extra && f == 0 ? pbase + first : pbase + en[f - extra];
                    if (xma_skip_before[id] >= 0 && fs < xma_skip_before[id]) {
                        lo = f + 1;
                    }
                    if (loop_ok && BITS(4, 0, 26) > pbase &&
                        BITS(4, 0, 26) <= pbase + 2048 * 8 &&
                        fe > (int64_t)BITS(4, 0, 26) && hi == nf) {
                        hi = f;                     /* past loop_end */
                        looped = true;
                    }
                }
                if (loop_ok && !looped && BITS(4, 0, 26) > pbase &&
                    BITS(4, 0, 26) <= pbase + 2048 * 8) {
                    looped = true;                  /* loop_end at packet end */
                }
            }
            xma_skip_before[id] = -1;
            lo = MIN(lo, hi);
            unsigned fb = 512 * 2 * ch;
            uint8_t *base_p = xma_pend[id] + xma_pend_len[id];
            memmove(base_p, base_p + lo * fb, (hi - lo) * fb);
            n = (hi - lo) * 512;
            if (n == 0) {
                n = -2;                             /* nothing kept */
            }
        }
        if (n == -2) {
            n = 0;
        }
        if (n < 0) {
            qatomic_inc(&xma_stat[2]);
            /* no decoder (or a bad packet): its frames as silence */
            unsigned frames = ldl_be_p(packet) >> 26;
            unsigned bytes = MIN(frames * frame_blocks * 256,
                                 XMA_PEND_MAX - xma_pend_len[id]);
            memset(xma_pend[id] + xma_pend_len[id], 0, bytes);
            xma_pend_len[id] += bytes;
            if (real) {
                x360_xma_reset(id);
            }
        } else {
            xma_pend_len[id] += n * 2 * ch;
        }
        if (looped) {
            XMA_LOOP();
            continue;
        }
        {
            /* next packet of this stream (header byte 3: packets to skip) */
            unsigned skip = packet[3];
            unsigned next = pkt + 1 + (pkt + 1 + skip <= npk ? skip : 0);
            SETB(2, 0, 26, next * 2048 * 8 + 32);
        }
    }
#undef XMA_LOOP
    SETB(0, 27, 5, wr);
    for (int i = 0; i < 10; i++) {
        stl_be_phys(&address_space_memory, a + i * 4, d[i]);
    }
#undef BITS
#undef SETB
}

static void x360_xma_tick(void *opaque)
{
    Xbox360MachineState *s = opaque;

    for (unsigned g = 0; g < 10; g++) {
        uint32_t m = s->xma_pending[g];
        s->xma_pending[g] = 0;
        for (unsigned b = 0; m; b++, m >>= 1) {
            if (m & 1) {
                xma_process(s, g * 32 + b);
            }
        }
    }
}

static uint64_t xma_read(void *opaque, hwaddr addr, unsigned size)
{
    Xbox360MachineState *s = opaque;
    unsigned r = 0x600 + addr / 4;

    if (CGETENV("X360_XMALOG")) {
        fprintf(stderr, "xma R %03x\n", r);
    }
    if (r == 0x606) {                               /* current context */
        return 0;
    }
    if (r == 0x607) {                               /* next context */
        return bswap32(1);
    }
    return bswap32(XMA_REG(r));
}

static void xma_write_locked(void *opaque, hwaddr addr, uint64_t val,
                             unsigned size);

/* reads are lockless (the guest polls these); writes take the BQL */
static void xma_write(void *opaque, hwaddr addr, uint64_t val, unsigned size)
{
    BQL_LOCK_GUARD();
    xma_write_locked(opaque, addr, val, size);
}

static void xma_write_locked(void *opaque, hwaddr addr, uint64_t val,
                             unsigned size)
{
    Xbox360MachineState *s = opaque;
    unsigned r = 0x600 + addr / 4;
    uint32_t v = bswap32(val);

    if (CGETENV("X360_XMALOG")) {
        fprintf(stderr, "xma W %03x <- %08x\n", r, v);
    }
    if (r >= 0x650 && r <= 0x659) {                 /* kick */
        s->xma_pending[r - 0x650] |= v;
        qatomic_inc(&xma_stat[3]);
        timer_mod(s->xma_timer, qemu_clock_get_us(QEMU_CLOCK_VIRTUAL) + 20);
        return;
    }
    if (r >= 0x690 && r <= 0x699) {                 /* lock (disable) */
        s->xma_pending[r - 0x690] &= ~v;
        return;
    }
    if (r >= 0x6a0 && r <= 0x6a9) {                 /* clear */
        uint32_t base = XMA_REG(0x600) & 0x1fffffff;
        for (unsigned b = 0; v && base; b++, v >>= 1) {
            if (v & 1) {
                uint32_t a = base + ((r - 0x6a0) * 32 + b) * 64;
                xma_clear_state((r - 0x6a0) * 32 + b);
                uint32_t d0 = ldl_be_phys(&address_space_memory, a);
                uint32_t d1 = ldl_be_phys(&address_space_memory, a + 4);
                uint32_t d9 = ldl_be_phys(&address_space_memory, a + 36);
                d0 &= ~((3u << 20) | (31u << 27));  /* inputs, write off */
                d1 &= ~(1u << 31);                  /* output valid */
                d9 &= ~31u;                         /* read offset */
                stl_be_phys(&address_space_memory, a, d0);
                stl_be_phys(&address_space_memory, a + 4, d1);
                stl_be_phys(&address_space_memory, a + 36, d9);
            }
        }
        return;
    }
    XMA_REG(r) = v;
}

static const MemoryRegionOps xma_ops = {
    .read = xma_read,
    .write = xma_write,
    .endianness = DEVICE_BIG_ENDIAN,
    .valid = { .min_access_size = 4, .max_access_size = 4 },
    .impl = { .min_access_size = 4, .max_access_size = 4 },
};

/*
 * USB host controllers (no devices attached): OHCI0 0xEA002000, EHCI0
 * 0xEA003000, OHCI1 0xEA004000, EHCI1 0xEA005000 with 4/5 ports.  Register
 * behaviour follows xenon-emu's OHCI/EHCI models: capability values,
 * readback, self-clearing resets, write-1-to-clear status.
 */
/*
 * OHCI0 is QEMU's OHCI model (sysbus) with an Xbox 360 wired controller on
 * port 0; its interrupt is level-triggered, routed through bridge register
 * 0x20 to IIC vector 0x2C (xenon-emu's PRIO_OHCI_0).
 */
static void x360_ohci0_irq(void *opaque, int n, int level)
{
    Xbox360MachineState *s = opaque;

    s->ohci0_level = level;
    if (level) {
        x360_route_irq(s, 0x20, X360_IRQ_OHCI0);
    }
}

static void x360_ehci0_irq(void *opaque, int n, int level)
{
    Xbox360MachineState *s = opaque;

    if (getenv("X360_EHCILOG") && level != s->ehci0_level) {
        uint32_t r = s->pcibr_reg[0x24 / 4];
        int t = ctz32((r >> 8) & 0x3f);
        fprintf(stderr, "ehci0 irq %d at %.3f ms route %08x t%d run %d "
                "pend %08x insvc %08x ctpr %02x\n", level,
                g_get_monotonic_time() / 1000.0, r, t, s->running[t],
                s->iic[t].pending, s->iic[t].inservice,
                (unsigned)s->iic[t].ctpr);
    }
    s->ehci0_level = level;
    if (level) {
        x360_route_irq(s, 0x24, X360_IRQ_EHCI0);
    }
}

#define TYPE_XBOX360_EHCI "xbox360-ehci-usb"

static void x360_ehci_class_init(ObjectClass *oc, const void *data)
{
    SysBusEHCIClass *sec = SYS_BUS_EHCI_CLASS(oc);

    sec->capsbase = 0x0;
    sec->opregbase = 0x20;
    sec->portscbase = 0x44;
    sec->portnr = 4;
}

static const TypeInfo x360_ehci_info = {
    .name       = TYPE_XBOX360_EHCI,
    .parent     = TYPE_SYS_BUS_EHCI,
    .class_init = x360_ehci_class_init,
};

static uint64_t usb_read(void *opaque, hwaddr addr, unsigned size)
{
    struct X360Usb *u = opaque;
    unsigned off = addr & 0x3fc;

    if (u->ehci) {
        switch (off) {
        case 0x00: return (0x0100 << 16) | 0x20;    /* HCIVERSION 1.0 */
        case 0x04: return (u->ports & 0xf) | (1 << 16);
        case 0x08: return 0x6;
        case 0x24: return 0x1000 | u->reg[off / 4]; /* USBSTS: HCHalted */
        }
    } else {
        switch (off) {
        case 0x00: return 0x10;                     /* HcRevision 1.0 */
        case 0x48: return (1 << 24) | u->ports;     /* HcRhDescriptorA */
        }
        if (off >= 0x54) {
            return 0;                               /* port status: empty */
        }
    }
    return u->reg[off / 4];
}

static void usb_write(void *opaque, hwaddr addr, uint64_t val, unsigned size)
{
    struct X360Usb *u = opaque;
    unsigned off = addr & 0x3fc;

    qemu_log_mask(CPU_LOG_INT, "usb%s W %03x <- %08x\n",
                  u->ehci ? "e" : "o", off, (uint32_t)val);
    if (u->ehci) {
        switch (off) {
        case 0x20:                                  /* USBCMD */
            u->reg[off / 4] = val & ~2u;            /* HCRESET completes */
            return;
        case 0x24:                                  /* USBSTS: W1C */
            u->reg[off / 4] &= ~val;
            return;
        }
    } else {
        switch (off) {
        case 0x08:                                  /* HcCommandStatus */
            u->reg[off / 4] = val & ~1u;            /* HCR completes */
            return;
        case 0x0c:                                  /* HcInterruptStatus */
            u->reg[off / 4] &= ~val;
            return;
        case 0x10:                                  /* HcInterruptEnable */
            u->reg[0x10 / 4] |= val;
            return;
        case 0x14:                                  /* HcInterruptDisable */
            u->reg[0x10 / 4] &= ~val;
            return;
        }
        if (off >= 0x54) {
            return;
        }
    }
    u->reg[off / 4] = val;
}

static const MemoryRegionOps usb_ops = {
    .read = usb_read,
    .write = usb_write,
    .endianness = DEVICE_LITTLE_ENDIAN,
    /* CAPLENGTH is an 8-bit register: byte reads must work */
    .valid = { .min_access_size = 1, .max_access_size = 4 },
    .impl = { .min_access_size = 4, .max_access_size = 4 },
};


static const MemoryRegionOps post_ops = {
    .read = post_read,
    .write = post_write,
    .endianness = DEVICE_BIG_ENDIAN,
    .valid = { .min_access_size = 1, .max_access_size = 8 },
    .impl = { .min_access_size = 8, .max_access_size = 8 },
};

/* ------------------------------------------------------------------ */
/* boot                                                                */

/*
 * Emulated reset glitch.  CB_A decrypts CB_B with the CPU key from the
 * fuses, SHA-1s it and compares against the hash it carries
 * ("addi r4,r31,<off>; bl memcmp; mr r29,r3").  The result is checked
 * several times and folded into CB_A's jump target, so instead of forcing
 * the compare we store CB_B's real hash where CB_A looks for it.  That
 * has the effect an RGH chip has on hardware: CB_A runs a CB_B it would
 * otherwise reject.
 */
static bool x360_glitch_cbb(Xbox360MachineState *s, uint8_t *cba,
                            uint32_t asize, uint32_t cb_off)
{
    uint32_t hoff = 0, boff = cb_off + asize, bsize;
    uint8_t msg[48], cpukey[16];
    g_autoptr(QCryptoHmac) hmac = NULL;
    g_autofree uint8_t *kb = NULL, *cbb = NULL, *sha = NULL;
    size_t klen, slen;
    struct iovec iov[2];

    for (uint32_t i = 0; i + 12 <= asize; i += 4) {
        if ((ldl_be_p(cba + i) & 0xffff0000) == 0x389f0000 &&
            (ldl_be_p(cba + i + 4) >> 26) == 18 &&
            ldl_be_p(cba + i + 8) == 0x7c7d1b78) {
            hoff = ldl_be_p(cba + i) & 0xffff;
            break;
        }
    }
    if (!hoff || hoff + 20 > asize || boff + 0x140 > s->nand_size) {
        return false;
    }
    bsize = (ldl_be_p(s->nand_data + boff + 0x0c) + 15) & ~15u;
    if (bsize < 0x140 || boff + bsize > s->nand_size) {
        return false;
    }

    stq_be_p(cpukey, s->fuse[3] | s->fuse[4]);
    stq_be_p(cpukey + 8, s->fuse[5] | s->fuse[6]);
    memcpy(msg, s->nand_data + boff + 0x10, 16);     /* CB_B salt */
    memcpy(msg + 16, cpukey, 16);
    memcpy(msg + 32, cba, 16);                       /* CB_A header */
    msg[32 + 6] = msg[32 + 7] = 0;                   /* flags cleared */

    hmac = qcrypto_hmac_new(QCRYPTO_HASH_ALGO_SHA1, cba + 0x10, 16,
                            &error_fatal);
    if (qcrypto_hmac_bytes(hmac, (const char *)msg, sizeof(msg), &kb, &klen,
                           &error_fatal) < 0) {
        return false;
    }
    cbb = g_memdup2(s->nand_data + boff, bsize);
    rc4(kb, 16, cbb + 0x20, bsize - 0x20);

    iov[0].iov_base = cbb;
    iov[0].iov_len = 16;
    iov[1].iov_base = cbb + 0x140;
    iov[1].iov_len = bsize - 0x140;
    if (qcrypto_hash_bytesv(QCRYPTO_HASH_ALGO_SHA1, iov, 2, &sha, &slen,
                            &error_fatal) < 0 || slen != 20) {
        return false;
    }
    if (memcmp(cba + hoff, sha, 20) == 0) {
        info_report("xbox360: glitch: CB_B hash already matches");
    } else {
        memcpy(cba + hoff, sha, 20);
        info_report("xbox360: glitch: CB_B (build %u) hash written to "
                    "CB_A+0x%x", lduw_be_p(cbb + 2), hoff);
    }
    return true;
}

static bool hle_1bl(Xbox360MachineState *s)
{
    uint32_t cb_off = ldl_be_p(s->nand_data + 0x08);
    const uint8_t *hdr = s->nand_data + cb_off;
    g_autoptr(QCryptoHmac) hmac = NULL;
    g_autofree uint8_t *digest = NULL;
    g_autofree uint8_t *cb = NULL;
    size_t dlen;
    uint32_t entry, size;

    if (cb_off + 0x20 > s->nand_size || hdr[0] != 'C' || hdr[1] != 'B') {
        error_report("xbox360: no CB at NAND offset 0x%x", cb_off);
        return false;
    }
    entry = ldl_be_p(hdr + 0x08);
    size = ldl_be_p(hdr + 0x0c);
    if (size > X360_SRAM_SIZE || cb_off + size > s->nand_size ||
        entry >= size) {
        error_report("xbox360: CB_A size 0x%x / entry 0x%x out of range",
                     size, entry);
        return false;
    }

    cb = g_memdup2(hdr, size);
    hmac = qcrypto_hmac_new(QCRYPTO_HASH_ALGO_SHA1, s->onebl_key, 16,
                            &error_fatal);
    if (qcrypto_hmac_bytes(hmac, cb + 0x10, 0x10, &digest, &dlen,
                           &error_fatal) < 0) {
        return false;
    }
    /* CB_A expects its RC4 key in place of the salt. */
    memcpy(cb + 0x10, digest, 0x10);
    rc4(digest, 0x10, cb + 0x20, size - 0x20);

    if (s->glitch && !x360_glitch_cbb(s, cb, size, cb_off)) {
        warn_report("xbox360: glitch: could not patch CB_B hash");
    }

    address_space_write(&address_space_memory, X360_SRAM_BASE,
                        MEMTXATTRS_UNSPECIFIED, cb, size);

    x360_set_entry(s->cpu[0], 0, X360_EA_REALMODE | X360_SRAM_BASE | entry,
                   X360_SOC_BASE);
    s->cpu[0]->env.gpr[1] =
        X360_EA_REALMODE | (X360_SRAM_BASE + X360_SRAM_SIZE - 0x100);
    /*
     * CD enables data relocation and uses segment 0 without creating an SLB
     * entry for it (it only adds ESID 1), while loading 64K-page TLB
     * entries for VSID 0.  Presumably the real 1BL leaves ESID 0 -> VSID 0
     * (large page) in the SLB; inferred, not documented.
     */
    ppc_store_slb(s->cpu[0], 0, SLB_ESID_V, SLB_VSID_L);

    /* The 1BL passes CB_A the NAND offset of the next loader (CB_B). */
    s->cpu[0]->env.gpr[31] = cb_off + size;

    info_report("xbox360: HLE 1BL: CB_A build %u (0x%x bytes) decrypted "
                "into SRAM, jumping to 0x%016" PRIx64,
                lduw_be_p(hdr + 2), size, (uint64_t)s->cpu[0]->env.nip);
    return true;
}

static uint64_t x360_elf_translate(void *opaque, uint64_t addr)
{
    return addr & 0x0fffffffffffffffULL & (X360_RAM_SIZE - 1);
}

static void load_kernel(Xbox360MachineState *s, const char *file)
{
    uint64_t entry, lo, hi;
    ssize_t sz;

    sz = load_elf(file, NULL, x360_elf_translate, NULL, &entry, &lo, &hi,
                  NULL, ELFDATA2MSB, EM_PPC64, 0, 0);
    if (sz < 0) {
        sz = load_elf(file, NULL, x360_elf_translate, NULL, &entry, &lo,
                      &hi, NULL, ELFDATA2MSB, EM_PPC, 0, 0);
    }
    if (sz >= 0) {
        if (!(entry >> 63)) {
            entry = X360_EA_REALMODE | (entry & 0xffffffffULL);
        }
        info_report("xbox360: loaded ELF %s, entry 0x%016" PRIx64, file,
                    entry);
    } else {
        sz = load_image_targphys(file, X360_XELL_LOAD,
                                 X360_RAM_SIZE - X360_XELL_LOAD,
                                 &error_fatal);
        entry = X360_EA_REALMODE | X360_XELL_LOAD;
        info_report("xbox360: loaded raw image %s (%zd bytes) at 0x%"
                    PRIx64, file, sz, (uint64_t)X360_XELL_LOAD);
    }
    s->kernel_entry = entry;
}

static void xbox360_reset(void *opaque)
{
    Xbox360MachineState *s = opaque;

    s->rsa_patched = false;
    s->rsa_hv_patched = false;
    s->rgh_applied = false;
    s->bootanim_patched = false;
    s->edram_crc_patched = false;
    s->xsm3_patched = false;

    /*
     * An SMC reboot power-cycles the board, so DRAM does not keep the last
     * boot's hypervisor and CD: left in place, the "NN" header at RAM 0
     * and "CD" at 0x04000000 would trip the RGH/rsa-bypass hooks before the
     * new boot chain has loaded its own copies.
     */
    memset(memory_region_get_ram_ptr(MACHINE(s)->ram), 0, X360_RAM_SIZE);

    for (int i = 0; i < X360_NR_THREADS; i++) {
        CPUState *cs = CPU(s->cpu[i]);
        CPUPPCState *env = &s->cpu[i]->env;

        cpu_reset(cs);
        /* nor the Xenon software TLB (cpu_reset leaves it alone) */
        memset(env->xenon_tlb, 0, sizeof(env->xenon_tlb));
        xenon_tlb_index_reset(env);
        env->xenon_tlb_rr = 0;
        env->xenon_last_miss_vpn = 0;
        x360_set_entry(s->cpu[i], i, 0x100, X360_SOC_BASE);
        s->running[i] = i == 0;
        s->powered[i] = i == 0;
        cs->halted = i != 0;
        memset(&s->iic[i], 0, sizeof(s->iic[i]));
    }
    /*
     * Southbridge interrupt routes back to disabled: kept from the last
     * boot, a device interrupt (USB, SMC, clock) would "power on" a parked
     * thread via 1BL before the new hypervisor exists.
     */
    memset(s->pcibr_reg, 0, sizeof(s->pcibr_reg));
    x360_update_ctrl(s, 0);
    s->last_post = 0;
    s->cpuspeed_val = 0x382c00000000b001ULL;    /* full speed (ratio 1) */
    memset(s->gpu, 0, sizeof(s->gpu));
    s->gpu[0x0210 / 4] = 9;            /* GPU PLL: 500 MHz */
    s->gpu[0x0284 / 4] = 0x00000007;   /* MEM PLL */
    s->gpu[0x0248 / 4] = 0x00000004;   /* FSB PLL */
    /*
     * HANA reset state (fat consoles) plus xenon-emu's board ID poke: it
     * writes 0x21 (Falcon/Jasper) to byte 0xFE of the table's little-endian
     * memory image, i.e. bits 16-23 of register 0x3F.
     */
    memcpy(s->smc_ana, x360_fat_hana_reset, sizeof(s->smc_ana));
    s->smc_ana[0x3f] = (s->smc_ana[0x3f] & ~0xff0000u) | (0x21u << 16);

    if (s->have_kernel) {
        /* Enter like a JTAG/RGH console hands over: HRMOR 0, real mode. */
        x360_set_entry(s->cpu[0], 0, s->kernel_entry, 0);
        return;
    }
    if (s->have_onebl_key && hle_1bl(s)) {
        return;
    }
    warn_report("xbox360: no onebl-key or -kernel given; CPU parked at the "
                "reset vector");
}

/* ------------------------------------------------------------------ */
/* machine                                                             */

/* ------------------------------------------------------------------ */
/* snapshots (migrate to a file and -incoming it)                       */

static const VMStateDescription vmstate_x360_iic = {
    .name = "xbox360-iic",
    .version_id = 1,
    .minimum_version_id = 1,
    .fields = (const VMStateField[]) {
        VMSTATE_UINT64(self_mask, Xbox360IIC),
        VMSTATE_UINT64(ctpr, Xbox360IIC),
        VMSTATE_UINT32(pending, Xbox360IIC),
        VMSTATE_UINT32(inservice, Xbox360IIC),
        VMSTATE_UINT64(reg70, Xbox360IIC),
        VMSTATE_END_OF_LIST()
    },
};

static const VMStateDescription vmstate_x360_usb = {
    .name = "xbox360-usbregs",
    .version_id = 1,
    .minimum_version_id = 1,
    .fields = (const VMStateField[]) {
        VMSTATE_UINT32_ARRAY(reg, struct X360Usb, 0x100),
        VMSTATE_END_OF_LIST()
    },
};

static int x360_pre_save(void *opaque)
{
    Xbox360MachineState *s = opaque;

    /* the VM is stopped: let a command-processor run already under way end */
    if (s->gpu_threaded) {
        int64_t t0 = get_clock();
        while (qatomic_load_acquire(&s->cp_in_run)) {
            bql_unlock();
            g_usleep(200);
            bql_lock();
            if (get_clock() - t0 > 5 * NANOSECONDS_PER_SECOND) {
                error_report(
                    "xbox360: command processor busy, retry the snapshot");
                return -EBUSY;
            }
        }
    }
    xenos_metal_mig_pre_save();
    s->nand_raw_len = s->nand_raw ? s->nand_pages * 0x210 : 0;
    return 0;
}

static int x360_post_load(void *opaque, int version_id)
{
    Xbox360MachineState *s = opaque;

    for (int n = 0; n < X360_NR_THREADS; n++) {
        iic_update(s, n);
    }
    for (unsigned i = 0; i < X360_XMA_CONTEXTS; i++) {
        x360_xma_reset(i);
        g_free(xma_pend[i]);
        xma_pend[i] = NULL;
        xma_pend_len[i] = 0;
        xma_skip_before[i] = 0;
    }
    aud_fr = aud_fw = 0;
    x360_epoch++;
    xenos_metal_mig_post_load();
    if (s->gpu_threaded) {
        qemu_mutex_lock(&s->gpu_mu);
        s->gpu_kick = true;
        qemu_cond_signal(&s->gpu_cond);
        qemu_mutex_unlock(&s->gpu_mu);
    }
    return 0;
}

static const VMStateDescription vmstate_x360_machine = {
    .name = "xbox360-machine",
    .version_id = 1,
    .minimum_version_id = 1,
    .pre_save = x360_pre_save,
    .post_load = x360_post_load,
    .fields = (const VMStateField[]) {
        VMSTATE_BOOL_ARRAY(running, Xbox360MachineState, X360_NR_THREADS),
        VMSTATE_BOOL_ARRAY(powered, Xbox360MachineState, X360_NR_THREADS),
        VMSTATE_STRUCT_ARRAY(iic, Xbox360MachineState, X360_NR_THREADS, 1,
                             vmstate_x360_iic, Xbox360IIC),
        VMSTATE_UINT64_ARRAY(iic_misc, Xbox360MachineState, 0x2000 / 8),
        VMSTATE_UINT32_ARRAY(xma_reg, Xbox360MachineState, 0x100),
        VMSTATE_UINT32_ARRAY(xma_pending, Xbox360MachineState, 10),
        VMSTATE_TIMER_PTR(xma_timer, Xbox360MachineState),
        VMSTATE_TIMER_PTR(sfcx_timer, Xbox360MachineState),
        VMSTATE_UINT32_ARRAY(aud_reg, Xbox360MachineState, 0x10),
        VMSTATE_TIMER_PTR(aud_timer, Xbox360MachineState),
        VMSTATE_INT64_ARRAY(aud_next, Xbox360MachineState, 2),
        VMSTATE_STRUCT_ARRAY(usb, Xbox360MachineState, 4, 1,
                             vmstate_x360_usb, struct X360Usb),
        VMSTATE_UINT32_ARRAY(pcibr_reg, Xbox360MachineState, 64),
        VMSTATE_UINT32_ARRAY(smc_ctl, Xbox360MachineState, 8),
        VMSTATE_INT64(rtc_offset_ms, Xbox360MachineState),
        VMSTATE_TIMER_PTR(clk_timer, Xbox360MachineState),
        VMSTATE_INT64(clk_next, Xbox360MachineState),
        VMSTATE_UINT32(clk_pending, Xbox360MachineState),
        VMSTATE_INT64(gpu_ns, Xbox360MachineState),
        VMSTATE_UINT32(flip_base, Xbox360MachineState),
        VMSTATE_UINT64(flips, Xbox360MachineState),
        VMSTATE_INT64(cp_ns, Xbox360MachineState),
        VMSTATE_TIMER_PTR(vbl_timer, Xbox360MachineState),
        VMSTATE_INT64(vbl_next, Xbox360MachineState),
        VMSTATE_UINT32(vbl_count, Xbox360MachineState),
        VMSTATE_UINT64(secmode_val, Xbox360MachineState),
        VMSTATE_UINT32(nand_raw_len, Xbox360MachineState),
        VMSTATE_VBUFFER_UINT32(nand_raw, Xbox360MachineState, 0, NULL,
                               nand_raw_len),
        VMSTATE_UINT32_ARRAY(sfcx_reg, Xbox360MachineState, 0x40),
        VMSTATE_UINT8_ARRAY(sfcx_buf, Xbox360MachineState, 0x210),
        VMSTATE_UINT32(sfcx_ptr, Xbox360MachineState),
        VMSTATE_UINT8_2DARRAY(pcicfg_space, Xbox360MachineState, 0x40, 256),
        VMSTATE_BOOL_ARRAY(pcicfg_present, Xbox360MachineState, 0x40),
        VMSTATE_UINT64(cpuspeed_val, Xbox360MachineState),
        VMSTATE_UINT8_ARRAY(smc_tx, Xbox360MachineState, 16),
        VMSTATE_UINT32(smc_tx_pos, Xbox360MachineState),
        VMSTATE_UINT8_2DARRAY(smc_rx, Xbox360MachineState, 8, 16),
        VMSTATE_UINT32(smc_rx_head, Xbox360MachineState),
        VMSTATE_UINT32(smc_rx_count, Xbox360MachineState),
        VMSTATE_UINT32(smc_rx_pos, Xbox360MachineState),
        VMSTATE_UINT8_ARRAY(ir_queue, Xbox360MachineState, 32),
        VMSTATE_UINT32(ir_head, Xbox360MachineState),
        VMSTATE_UINT32(ir_count, Xbox360MachineState),
        VMSTATE_UINT32(ir_toggle, Xbox360MachineState),
        VMSTATE_UINT32_ARRAY(smc_ana, Xbox360MachineState, 256),
        VMSTATE_UINT8_ARRAY(ddc_reg, Xbox360MachineState, 256),
        VMSTATE_UINT16(ddc_pos, Xbox360MachineState),
        VMSTATE_UINT16(ddc_left, Xbox360MachineState),
        VMSTATE_UINT32_ARRAY(gpu, Xbox360MachineState, 0x8000),
        VMSTATE_UINT32_ARRAY(lut, Xbox360MachineState, 256),
        VMSTATE_UINT32(lut_idx, Xbox360MachineState),
        VMSTATE_UINT32(lut_writes, Xbox360MachineState),
        VMSTATE_UINT32(cp_rptr, Xbox360MachineState),
        VMSTATE_INT32(cp_reset, Xbox360MachineState),
        VMSTATE_BOOL(cp_wptr_stale, Xbox360MachineState),
        VMSTATE_UINT32(cp_reset_rptr, Xbox360MachineState),
        VMSTATE_UINT32(cp_ib_addr, Xbox360MachineState),
        VMSTATE_UINT32(cp_ib_left, Xbox360MachineState),
        VMSTATE_BOOL(cp_busy, Xbox360MachineState),
        VMSTATE_BOOL(cp_waiting, Xbox360MachineState),
        VMSTATE_UINT32_ARRAY(xg.vs, Xbox360MachineState, 0x1000),
        VMSTATE_UINT32_ARRAY(xg.ps, Xbox360MachineState, 0x1000),
        VMSTATE_UINT32(xg.vs_size, Xbox360MachineState),
        VMSTATE_UINT32(xg.ps_size, Xbox360MachineState),
        VMSTATE_BUFFER_POINTER_UNSAFE(xg.edram, Xbox360MachineState, 0,
                                      XENOS_EDRAM_SIZE),
        VMSTATE_UINT64(cp_bin_mask, Xbox360MachineState),
        VMSTATE_UINT64(cp_bin_select, Xbox360MachineState),
        VMSTATE_BOOL(edram_crc_patched, Xbox360MachineState),
        VMSTATE_UINT32_ARRAY(edram_reg, Xbox360MachineState, 0x10000),
        VMSTATE_UINT32(edram_wr, Xbox360MachineState),
        VMSTATE_UINT32(edram_rd, Xbox360MachineState),
        VMSTATE_UINT32_ARRAY(edram_seq, Xbox360MachineState, 4),
        VMSTATE_UINT32_2DARRAY(mc_data, Xbox360MachineState, 2, 8),
        VMSTATE_UINT32_ARRAY(mc_cfg, Xbox360MachineState, 2),
        VMSTATE_UINT32_ARRAY(mc_sel, Xbox360MachineState, 2),
        VMSTATE_UINT32(uart_cfg, Xbox360MachineState),
        VMSTATE_UINT64(last_post, Xbox360MachineState),
        VMSTATE_BOOL(bootanim_patched, Xbox360MachineState),
        VMSTATE_BOOL(xsm3_patched, Xbox360MachineState),
        VMSTATE_BOOL(rsa_patched, Xbox360MachineState),
        VMSTATE_BOOL(rsa_hv_patched, Xbox360MachineState),
        VMSTATE_BOOL(rgh_applied, Xbox360MachineState),
        VMSTATE_BOOL(ohci0_level, Xbox360MachineState),
        VMSTATE_BOOL(ehci0_level, Xbox360MachineState),
        VMSTATE_END_OF_LIST()
    },
};

static void xbox360_init(MachineState *machine)
{
    Xbox360MachineState *s = XBOX360_MACHINE(machine);
    MemoryRegion *sysmem = get_system_memory();
    uint32_t *stub;

    x360_state = s;
    s->have_kernel = machine->kernel_filename != NULL;

    if (!s->nand_path && !s->have_kernel) {
        error_report("xbox360: give a NAND dump (-M xbox360,nand=FILE) "
                     "and/or a homebrew image (-kernel FILE)");
        exit(1);
    }
    if (s->onebl_key_hex) {
        if (!parse_hex16(s->onebl_key_hex, s->onebl_key, &error_fatal)) {
            exit(1);
        }
        s->have_onebl_key = true;
    }
    if (s->nand_path) {
        load_nand(s);
    }
    load_fuses(s);

    for (int i = 0; i < X360_NR_THREADS; i++) {
        s->cpu[i] = POWERPC_CPU(cpu_create(machine->cpu_type));
        cpu_ppc_tb_init(&s->cpu[i]->env, X360_TB_FREQ);
    }
    ppc_xenon_ctrl_hook = x360_ctrl_hook;
    ppc_xenon_hrmor_hook = x360_hrmor_hook;

    /* Catch-all for the SoC / PCI space so unknown accesses are logged. */
    create_unimplemented_device("xbox360-soc", X360_SOC_BASE, 4 * GiB);

    memory_region_add_subregion(sysmem, 0, machine->ram);
    /*
     * Physical 0x1xx_xxxx_xxxx (hashed) and 0x3xx_xxxx_xxxx (encrypted) are
     * DRAM seen through the security engine, with the key selected by bits
     * 32-39; the low 32 bits are the DRAM address (0x2xx is the SoC).  CB_B
     * and the hypervisor run from there.  No hashing or encryption is modelled:
     * each 4 GiB slot is a plain alias of RAM.  The memory controller only
     * decodes the DRAM bits of the low word, so RAM repeats every 512 MiB
     * across the slot: the kernel hands out encrypted pages with bit 30 set
     * (e.g. RA 0x300_41bd0000 for an MmAllocatePhysicalMemoryEx page that
     * DashLaunch plugins build HV syscall stubs in).
     */
    memory_region_transaction_begin();
    memory_region_init(&s->ram_mirror, NULL, "xbox360.ram-mirror", 4 * GiB);
    for (int m = 0; m < ARRAY_SIZE(s->ram_mirror_part); m++) {
        g_autofree char *name = g_strdup_printf("xbox360.ram-mirror.%d", m);
        memory_region_init_alias(&s->ram_mirror_part[m], NULL, name,
                                 machine->ram, 0, X360_RAM_SIZE);
        memory_region_add_subregion(&s->ram_mirror, (uint64_t)m * X360_RAM_SIZE,
                                    &s->ram_mirror_part[m]);
    }
    for (int r = 0; r < 2; r++) {
        for (int i = 0; i < 256; i++) {
            g_autofree char *name =
                g_strdup_printf("xbox360.ram-%s-%02x", r ? "enc" : "hash", i);
            memory_region_init_alias(&s->ram_prot[r][i], NULL, name,
                                     &s->ram_mirror, 0, 4 * GiB);
            memory_region_add_subregion(
                sysmem,
                (r ? 0x30000000000ULL : 0x10000000000ULL) + ((uint64_t)i << 32),
                &s->ram_prot[r][i]);
        }
    }
    memory_region_transaction_commit();

    /* HLE stub ROM: every vector is "b ." so faults are easy to spot. */
    memory_region_init_rom(&s->rom, NULL, "xbox360.1bl", X360_ROM_SIZE,
                           &error_fatal);
    stub = memory_region_get_ram_ptr(&s->rom);
    for (unsigned i = 0; i < X360_ROM_SIZE / 4; i++) {
        stub[i] = cpu_to_be32(0x48000000);
    }
    /*
     * CD reads a 32-bit offset at ROM+0xfc; there the real 1BL holds its
     * RSA-2048 public key (0x110 bytes), and at offset+0x148 the 1BL key
     * (16 bytes), which CD uses to decrypt CF/CG.  We have no public key
     * (zeros: signature checks fail unless rsa-bypass=on) but do place the
     * 1BL key.
     */
    /* the hypervisor requires the offset to be <= 0x5e98 and 8-aligned */
    stub[0xfc / 4] = cpu_to_be32(0x5000);
    memset(&stub[0x5000 / 4], 0, X360_ROM_SIZE - 0x5000);
    if (s->have_onebl_key) {
        memcpy((uint8_t *)stub + 0x5000 + 0x148, s->onebl_key, 16);
    }
    memory_region_add_subregion(sysmem, X360_ROM_BASE, &s->rom);

    memory_region_init_ram(&s->sram, NULL, "xbox360.sram", X360_SRAM_SIZE,
                           &error_fatal);
    memory_region_add_subregion(sysmem, X360_SRAM_BASE, &s->sram);
    /*
     * CB_A enters CB_B at real-mode EA 0x02000000 + entry (HRMOR still
     * 0x200_0000_0000) while CB_B addresses its data at the usual SRAM
     * address, so SRAM must also appear at 0x200_0200_0000.  Inferred
     * from CB_A's hand-off code, not from documentation.
     */
    memory_region_init_alias(&s->sram_alias, NULL, "xbox360.sram-alias",
                             &s->sram, 0, X360_SRAM_SIZE);
    memory_region_add_subregion_overlap(sysmem, X360_SOC_BASE + 0x02000000,
                                        &s->sram_alias, 1);

    memory_region_init_io(&s->fuses, NULL, &fuse_ops, s, "xbox360.fuses",
                          X360_FUSE_LINES * X360_FUSE_STRIDE);
    memory_region_add_subregion(sysmem, X360_FUSE_BASE, &s->fuses);

    memory_region_init_io(&s->iicmr, NULL, &iic_ops, s, "xbox360.iic",
                          X360_IIC_SIZE);
    memory_region_add_subregion(sysmem, X360_IIC_BASE, &s->iicmr);
    memory_region_enable_lockless_io(&s->iicmr);

    /* CPU speed/VID register (0x61188): report full speed already set. */
    /*
     * 0x200_0006_1000: CB_B requires bit 61 (0x2000000000000000) here,
     * apparently a secure/retail-mode status bit.  Value inferred from
     * CB_B's checks.
     */
    if (getenv("X360_SOCLOG")) {
        static MemoryRegion dbg;
        memory_region_init_io(&dbg, NULL, &x360_socdbg_ops, s,
                              "xbox360.socdbg", 0x1000);
        memory_region_add_subregion_overlap(sysmem,
                                            X360_SOC_BASE + 0x00060000ULL,
                                            &dbg, 1);
    }
    memory_region_init_io(&s->rng, NULL, &rng_ops, s, "xbox360.rng", 0x10);
    memory_region_add_subregion(sysmem, X360_SOC_BASE + 0x00026000ULL,
                                &s->rng);

    s->secmode_val = 0x2000000000000000ULL;
    memory_region_init_io(&s->secmode, NULL, &reg64_ops, &s->secmode_val,
                          "xbox360.secmode", 8);
    memory_region_add_subregion(sysmem, X360_SOC_BASE + 0x00061000ULL,
                                &s->secmode);
    memory_region_init_io(&s->cpuspeed, NULL, &cpuspeed_ops, s,
                          "xbox360.cpuspeed", 8);
    memory_region_add_subregion(sysmem, X360_SOC_BASE + 0x61188,
                                &s->cpuspeed);

    memory_region_init_io(&s->post, NULL, &post_ops, s, "xbox360.post", 8);
    memory_region_add_subregion(sysmem, X360_POST_BASE, &s->post);

    memory_region_init(&s->pcispace, NULL, "xbox360.pci", X360_PCI_SIZE);
    memory_region_init_io(&s->pciunimp, NULL, &pciunimp_ops, s,
                          "xbox360.pci-unimp", X360_PCI_SIZE);
    memory_region_add_subregion_overlap(&s->pcispace, 0, &s->pciunimp, -100);
    memory_region_add_subregion_overlap(sysmem, X360_PCI_BASE, &s->pcispace,
                                        10);
    memory_region_init_alias(&s->pcialias, NULL, "xbox360.pci-alias",
                             &s->pcispace, 0, X360_PCI_SIZE);
    memory_region_add_subregion(sysmem, X360_PCI_ALIAS, &s->pcialias);

    /* PCI config: host bridge (Jasper rev 0x60), Xenos (Jasper 0x5831) */
    /*
     * Board identity.  A 16 MiB small-block NAND means a pre-Jasper image
     * (Falcon CB 5774 accepts only Xenos families 0x5811/0x5821), so look
     * like a Falcon: bridge revision < 0x60 and Xenos 0x5821.  Otherwise
     * a Jasper (bridge >= 0x60, Xenos 0x5831).  PCI 0:1's real ID is not
     * known; CB_B only checks that bits 4-7 of it give the GPU family.
     */
    {
        bool falcon = s->nand_data && s->nand_size <= 16 * MiB;
        uint16_t xenos = falcon ? 0x5821 : 0x5831;

        pcicfg_add(s, 0x00, 0x1414, 0x5800, falcon ? 0x50 : 0x60, 0x060000);
        pcicfg_add(s, 0x01, 0x1414, xenos, 0x01, 0x058000);
        pcicfg_add(s, 0x02, 0x1414, xenos, 0x01, 0x030000);
        /* southbridge (bus 1): SATA controllers, DVD (dev 1) and HDD (dev 2) */
        pcicfg_add(s, 0x21, 0x1414, 0x5802, 0x00, 0x010600);
        pcicfg_add(s, 0x22, 0x1414, 0x5803, 0x00, 0x010600);
        stl_le_p(s->pcicfg_space[0x21] + 0x10, 0xEA001200);
        stl_le_p(s->pcicfg_space[0x21] + 0x14, 0xEA001220);
        stl_le_p(s->pcicfg_space[0x22] + 0x10, 0xEA001300);
        stl_le_p(s->pcicfg_space[0x22] + 0x14, 0xEA001320);
        info_report("xbox360: board identity: %s (Xenos %04x)",
                    falcon ? "Falcon" : "Jasper", xenos);
    }
    stl_le_p(s->pcicfg_space[1] + 0x10, 0xE0000000);
    stl_le_p(s->pcicfg_space[2] + 0x10, 0xEC800000);
    memory_region_init_io(&s->pcicfg, NULL, &pcicfg_ops, s, "xbox360.pcicfg",
                          0x01000000);
    memory_region_add_subregion(&s->pcispace, 0xD0000000 - 0xC0000000,
                                &s->pcicfg);

    /*
     * SATA: 0xea001200 DVD drive ("-drive if=none,id=x360dvd,media=cdrom,
     * file=<iso>", an empty tray without it), 0xea001300 hard disk
     * ("-drive if=none,id=x360hdd,format=raw,file=<image>", no disk
     * without it).  See xbox360_sata.c.
     */
    for (int i = 0; i < 2; i++) {
        BlockBackend *blk = blk_by_name(i ? "x360hdd" : "x360dvd");
        MemoryRegion *mr;
        s->sata_dev[i] = x360_sata_new(
            i ? "xbox360.sata-hdd" : "xbox360.sata-dvd", i == 0, blk,
            i ? x360_sata_hdd_irq : x360_sata_dvd_irq, s, &mr);
        memory_region_add_subregion(&s->pcispace,
                                    0xEA001200 + i * 0x100 - 0xC0000000, mr);
        if (blk) {
            info_report("xbox360: SATA %s attached (%s)",
                        i ? "hard disk" : "DVD drive", blk_name(blk));
        }
    }
    if (s->dvd_key_hex) {
        uint8_t k[16];
        if (!parse_hex16(s->dvd_key_hex, k, &error_fatal)) {
            exit(1);
        }
        x360_sata_set_dvd_key(s->sata_dev[0], k);
    }

    memory_region_init_io(&s->uart, NULL, &uart_ops, s, "xbox360.uart",
                          0x20);
    memory_region_add_subregion(&s->pcispace, X360_UART_BASE - X360_PCI_BASE,
                                    &s->uart);
    qemu_chr_fe_init(&s->serial, serial_hd(0), &error_fatal);
    qemu_chr_fe_set_handlers(&s->serial, uart_can_receive, uart_receive,
                             NULL, NULL, s, NULL, true);

    memory_region_init_io(&s->smc, NULL, &smc_ops, s, "xbox360.smc", 0x20);
    memory_region_add_subregion(&s->pcispace, X360_SMC_BASE - X360_PCI_BASE,
                                    &s->smc);
    memory_region_init_io(&s->smcctl, NULL, &smcctl_ops, s,
                          "xbox360.smc-ctl", 0x20);
    memory_region_add_subregion(&s->pcispace, 0xEA001050 - 0xC0000000,
                                &s->smcctl);
    memory_region_init_io(&s->pcibr, NULL, &pcibr_ops, s, "xbox360.pcibr",
                          0x100);
    memory_region_add_subregion(&s->pcispace, 0xEA000000 - 0xC0000000,
                                &s->pcibr);
    memory_region_init_io(&s->audio, NULL, &aud_ops, s, "xbox360.audio", 0x40);
    if (!getenv("X360_AUD_LOCKED")) {
        memory_region_enable_lockless_io(&s->audio);
    }
    memory_region_add_subregion(&s->pcispace, 0xEA001600 - 0xC0000000,
                                &s->audio);
    s->sfcx_timer = timer_new_us(QEMU_CLOCK_VIRTUAL, x360_sfcx_done, s);
    memory_region_init_io(&s->xma, NULL, &xma_ops, s, "xbox360.xma", 0x400);
    if (!getenv("X360_AUD_LOCKED")) {
        memory_region_enable_lockless_io(&s->xma);
    }
    memory_region_add_subregion(&s->pcispace, 0xEA001800 - 0xC0000000,
                                &s->xma);
    s->xma_timer = timer_new_us(QEMU_CLOCK_VIRTUAL, x360_xma_tick, s);
    s->aud_timer = timer_new_us(QEMU_CLOCK_VIRTUAL, x360_aud_tick, s);
    x360_aud_init_host(s);
    timer_mod(s->aud_timer, qemu_clock_get_us(QEMU_CLOCK_VIRTUAL) + 1000);
    {
        MemoryRegion *mr;
        s->enet = x360_enet_new(&mr, x360_enet_irq, s);
        memory_region_add_subregion(&s->pcispace, 0xEA001400 - 0xC0000000,
                                    mr);
    }
    USBBus *ohci0_bus, *ehci0_bus = NULL;
    {
        DeviceState *d = qdev_new(TYPE_SYSBUS_OHCI);
        SysBusDevice *sbd = SYS_BUS_DEVICE(d);

        qdev_prop_set_uint32(d, "num-ports", 4);
        sysbus_realize_and_unref(sbd, &error_fatal);
        memory_region_add_subregion(&s->pcispace, 0xEA002000 - 0xC0000000,
                                    sysbus_mmio_get_region(sbd, 0));
        sysbus_connect_irq(sbd, 0,
                           qemu_allocate_irq(x360_ohci0_irq, s, 0));
        if (!getenv("X360_NOPAD")) {
            USBDevice *pad = USB_DEVICE(qdev_new("usb-x360pad"));
            const char *port = getenv("X360_PADPORT");
            qdev_prop_set_string(DEVICE(pad), "port", port ? port : "1");
            if (getenv("X360_PADPCAP")) {
                qdev_prop_set_string(DEVICE(pad), "pcap",
                                     getenv("X360_PADPCAP"));
            }
            usb_realize_and_unref(pad, &SYSBUS_OHCI(d)->ohci.bus,
                                  &error_fatal);
        }
        ohci0_bus = &SYSBUS_OHCI(d)->ohci.bus;
    }
    /*
     * EHCI0 (0xEA003000, USB 2.0 for the ports OHCI0 serves at full
     * speed) is QEMU's EHCI model: capability registers at 0, operational
     * registers at 0x20 (CONFIGFLAG 0x60, PORTSC 0x64..), 4 ports, no
     * companion (the pad stays on OHCI0).  Interrupt through bridge
     * register 0x24 to IIC vector 0x30.  X360_EHCI_STUB=1 restores the
     * register stub.
     */
    if (!getenv("X360_EHCI_STUB")) {
        DeviceState *d = qdev_new(TYPE_XBOX360_EHCI);
        SysBusDevice *sbd = SYS_BUS_DEVICE(d);

        /*
         * Poll the async schedule at least every 5 ms when idle (QEMU's
         * default backs off to 65 ms); the kernel's mass-storage driver
         * needs several schedule passes per command (IOC, async-advance
         * doorbell, requeue).
         */
        qdev_prop_set_uint32(d, "maxframes",
                             getenv("X360_EHCI_MAXFRAMES") ?
                             atoi(getenv("X360_EHCI_MAXFRAMES")) : 8);

        sysbus_realize_and_unref(sbd, &error_fatal);
        memory_region_add_subregion(&s->pcispace, 0xEA003000 - 0xC0000000,
                                    sysbus_mmio_get_region(sbd, 0));
        sysbus_connect_irq(sbd, 0, qemu_allocate_irq(x360_ehci0_irq, s, 0));
        ehci0_bus = &SYS_BUS_EHCI(d)->ehci.bus;
    }
    /*
     * USB stick: "-drive if=none,id=x360usb,file=<image>,format=raw"
     * plugs a high-speed mass-storage device (QEMU's usb-storage,
     * bulk-only) into EHCI0 port 2 (X360_USBPORT), like a flash drive in
     * a front port.  X360_USBOHCI=1 puts it on OHCI0 at full speed
     * instead.  A second stick, "-drive if=none,id=x360usb2,...", goes in
     * EHCI0 port 3.
     */
    for (int n = 0; n < 2; n++) {
        BlockBackend *blk = blk_by_name(n ? "x360usb2" : "x360usb");
        if (blk) {
            USBDevice *ms = USB_DEVICE(qdev_new("usb-storage"));
            const char *port = n ? "3" : getenv("X360_USBPORT");
            bool on_ohci = getenv("X360_USBOHCI") || !ehci0_bus;
            qdev_prop_set_string(DEVICE(ms), "port", port ? port : "2");
            /* flash drives report RMB=1 in INQUIRY */
            qdev_prop_set_bit(DEVICE(ms), "removable",
                              !getenv("X360_USBFIXED"));
            qdev_prop_set_drive_err(DEVICE(ms), "drive", blk, &error_fatal);
            usb_realize_and_unref(ms, on_ohci ? ohci0_bus : ehci0_bus,
                                  &error_fatal);
            info_report("xbox360: USB mass storage on %s port %s",
                        on_ohci ? "OHCI0" : "EHCI0", port ? port : "2");
        }
    }
    for (int i = 1; i < 4; i++) {
        struct X360Usb *u = &s->usb[i];
        if (i == 1 && ehci0_bus) {
            continue;
        }
        u->ehci = i & 1;
        u->ports = i < 2 ? 4 : 5;
        memory_region_init_io(&u->mr, NULL, &usb_ops, u,
                              u->ehci ? "xbox360.ehci" : "xbox360.ohci",
                              0x1000);
        memory_region_add_subregion(&s->pcispace,
                                    0xEA002000 + i * 0x1000 - 0xC0000000,
                                    &u->mr);
    }
    xenos_init(&s->xg, s->gpu);
    xenos_set_ram(memory_region_get_ram_ptr(machine->ram), X360_RAM_SIZE);
    x360_ram_track_init(machine->ram);
    xenos_metal_init(&s->xg, memory_region_get_ram_ptr(machine->ram),
                     X360_RAM_SIZE);
    s->cp_bin_mask = s->cp_bin_select = ~0ull;
    s->cp_timer = timer_new_us(QEMU_CLOCK_VIRTUAL, x360_cp_tick, s);
    s->gpu_threaded = !getenv("X360_GPU_MAINLOOP");
    if (s->gpu_threaded) {
        qemu_mutex_init(&s->gpu_mu);
        qemu_cond_init(&s->gpu_cond);
        qemu_thread_create(&s->gpu_thread, "xenos-cp", x360_gpu_thread_fn, s,
                           QEMU_THREAD_DETACHED);
    } else {
        timer_mod(s->cp_timer, qemu_clock_get_us(QEMU_CLOCK_VIRTUAL) + 1000);
    }
    s->vbl_timer = timer_new_ns(QEMU_CLOCK_VIRTUAL, x360_vbl_tick, s);
    s->vbl_next = qemu_clock_get_ns(QEMU_CLOCK_VIRTUAL) + X360_VBL_NS;
    timer_mod_ns(s->vbl_timer, s->vbl_next);
    s->clk_timer = timer_new_ms(QEMU_CLOCK_VIRTUAL, x360_clk_tick, s);
    timer_mod(s->clk_timer, qemu_clock_get_ms(QEMU_CLOCK_VIRTUAL) + 1);

    if (s->nand_data && s->nand_size <= 16 * MiB) {
        /* Pre-Jasper small-block 16 MiB (e.g. Falcon/Zephyr image) */
        s->sfcx_reg[SFCX_CONFIG / 4] = (1 << 19) | (4 << 21) | (1 << 4);
    } else {
        /* Jasper big-block (256 MiB) controller configuration */
        s->sfcx_reg[SFCX_CONFIG / 4] =
            (2 << 17) | (1 << 19) | (4 << 21) | (2 << 4);
    }
    memory_region_init_io(&s->sfcx, NULL, &sfcx_ops, s, "xbox360.sfcx",
                          0x100);
    memory_region_add_subregion(&s->pcispace, X360_SFCX_BASE - X360_PCI_BASE,
                                    &s->sfcx);

    memory_region_init_io(&s->gpumr, NULL, &gpu_ops, s, "xbox360.xenos",
                          X360_GPU_SIZE);
    if (!getenv("X360_GPU_LOCKED")) {
        memory_region_enable_lockless_io(&s->gpumr);
    }
    memory_region_add_subregion(&s->pcispace, X360_GPU_BASE - X360_PCI_BASE,
                                    &s->gpumr);
    /* display: a 1080p HDMI TV without a window; the window sets its size */
    {
        int top = x360_edid_build(s->edid, 1920, 1080);
        s->edid_w = x360_modes[top].w;
        s->edid_h = x360_modes[top].h;
    }
    s->con = qemu_graphic_console_create(NULL, 0, &gpu_gfx_ops, s);
    qemu_input_handler_activate(
        qemu_input_handler_register(NULL, &x360_kbd_handler));

    /*
     * PCI 0:1 (GPU host interface / memory bus unit).  Its registers are
     * not understood yet; a plain read/write register file lets CB_B's
     * write-then-read-back init script run.
     */
    memory_region_init_ram(&s->biu, NULL, "xbox360.biu", 32 * MiB,
                           &error_fatal);
    memory_region_add_subregion(&s->pcispace, 0xE0000000u - 0xC0000000u,
                                &s->biu);

    if (s->nand_path && getenv("X360_NANDLOG")) {
        memory_region_init_io(&s->nand, NULL, &nandlog_ops, s, "xbox360.nand",
                              pow2ceil(s->nand_size));
        memory_region_add_subregion(&s->pcispace,
                                    X360_NAND_BASE - X360_PCI_BASE, &s->nand);
    } else if (s->nand_path) {
        memory_region_init_rom(&s->nand, NULL, "xbox360.nand",
                               pow2ceil(s->nand_size), &error_fatal);
        memcpy(memory_region_get_ram_ptr(&s->nand), s->nand_data,
               s->nand_size);
        memory_region_add_subregion(&s->pcispace,
                                    X360_NAND_BASE - X360_PCI_BASE, &s->nand);
    }

    if (s->have_kernel) {
        load_kernel(s, machine->kernel_filename);
    }

    qemu_register_reset(xbox360_reset, s);
    vmstate_register(NULL, 0, &vmstate_x360_machine, s);
}

#define X360_STR_PROP(field)                                                \
    static char *get_##field(Object *o, Error **e)                          \
    {                                                                       \
        return g_strdup(XBOX360_MACHINE(o)->field);                         \
    }                                                                       \
    static void set_##field(Object *o, const char *v, Error **e)            \
    {                                                                       \
        Xbox360MachineState *s = XBOX360_MACHINE(o);                        \
        g_free(s->field);                                                   \
        s->field = g_strdup(v);                                             \
    }

X360_STR_PROP(nand_path)
X360_STR_PROP(onebl_key_hex)
X360_STR_PROP(cpu_key_hex)
X360_STR_PROP(dvd_key_hex)
X360_STR_PROP(fuses_path)
X360_STR_PROP(rgh_patches)

static bool get_rsa_bypass(Object *obj, Error **errp)
{
    return XBOX360_MACHINE(obj)->rsa_bypass;
}

static void set_rsa_bypass(Object *obj, bool value, Error **errp)
{
    XBOX360_MACHINE(obj)->rsa_bypass = value;
}

static bool get_glitch(Object *obj, Error **errp)
{
    return XBOX360_MACHINE(obj)->glitch;
}

static void set_glitch(Object *obj, bool value, Error **errp)
{
    XBOX360_MACHINE(obj)->glitch = value;
}

static bool get_skip_bootanim(Object *obj, Error **errp)
{
    return XBOX360_MACHINE(obj)->skip_bootanim;
}

static void set_skip_bootanim(Object *obj, bool value, Error **errp)
{
    XBOX360_MACHINE(obj)->skip_bootanim = value;
}

static void xbox360_class_init(ObjectClass *oc, const void *data)
{
    MachineClass *mc = MACHINE_CLASS(oc);
    static const char * const valid_cpu_types[] = {
        POWERPC_CPU_TYPE_NAME("xenon"),
        NULL,
    };

    mc->desc = "Microsoft Xbox 360 (Xenon)";
    mc->init = xbox360_init;
    mc->default_cpu_type = POWERPC_CPU_TYPE_NAME("xenon");
    mc->valid_cpu_types = valid_cpu_types;
    mc->default_ram_id = "xbox360.ram";
    mc->default_ram_size = X360_RAM_SIZE;
    mc->max_cpus = X360_NR_THREADS;
    mc->default_cpus = X360_NR_THREADS;
    mc->min_cpus = X360_NR_THREADS;

    object_class_property_add_str(oc, "nand", get_nand_path, set_nand_path);
    object_class_property_set_description(oc, "nand",
        "Your console's NAND dump (with or without ECC)");
    object_class_property_add_str(oc, "onebl-key", get_onebl_key_hex,
                                  set_onebl_key_hex);
    object_class_property_set_description(oc, "onebl-key",
        "1BL key (32 hex digits) used to decrypt CB_A");
    object_class_property_add_str(oc, "dvd-key", get_dvd_key_hex,
                                  set_dvd_key_hex);
    object_class_property_set_description(oc, "dvd-key",
        "The console's DVD key (32 hex digits, key vault +0x100) for the "
        "DVD drive's authentication");
    object_class_property_add_str(oc, "cpu-key", get_cpu_key_hex,
                                  set_cpu_key_hex);
    object_class_property_set_description(oc, "cpu-key",
        "Console CPU key (32 hex digits); fills fuse lines 3-6");
    object_class_property_add_str(oc, "fuses", get_fuses_path,
                                  set_fuses_path);
    object_class_property_set_description(oc, "fuses",
        "Text file with the 12 fuse lines (e.g. XeLL output)");
    object_class_property_add_bool(oc, "skip-bootanim", get_skip_bootanim,
                                   set_skip_bootanim);
    object_class_property_set_description(oc, "skip-bootanim",
        "Don't start the boot animation (bootanim.xex)");
    object_class_property_add_bool(oc, "glitch", get_glitch, set_glitch);
    object_class_property_set_description(oc, "glitch",
        "Emulate an RGH glitch: let CB_A accept a modified CB_B");
    object_class_property_add_bool(oc, "rsa-bypass", get_rsa_bypass,
                                   set_rsa_bypass);
    object_class_property_set_description(oc, "rsa-bypass",
        "No 1BL public key: make CD's RSA signature checks pass");
    object_class_property_add_str(oc, "rgh-patches", get_rgh_patches,
                                  set_rgh_patches);
    object_class_property_set_description(oc, "rgh-patches",
        "Emulated RGH: xeBuild kernel/HV patch file (e.g. xeBuild/17559/bin/"
        "patches_g2falcon.bin) applied before the hypervisor starts");
}

static const TypeInfo xbox360_machine_info = {
    .name          = TYPE_XBOX360_MACHINE,
    .parent        = TYPE_MACHINE,
    .instance_size = sizeof(Xbox360MachineState),
    .class_init    = xbox360_class_init,
};

static void xbox360_register_types(void)
{
    type_register_static(&xbox360_machine_info);
    type_register_static(&x360_ehci_info);
}

type_init(xbox360_register_types);

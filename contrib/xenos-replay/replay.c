/*
 * xenos-replay: replay a Xenos frame capture (hw/ppc/xenos_capture.c)
 * outside the emulator, through the same renderers, and dump what every
 * resolve produced (and optionally the render target after every draw).
 *
 *   xenos-replay [options] capture.xcap outdir
 *     --soft           use the software renderer (default: Metal)
 *     --every          dump render target 0 (and depth, if tested) after
 *                      every draw
 *     --range A-B      only dump for draws A..B (indices in report.txt)
 *     --captured-mem   also load memory that resolves wrote in the capture
 *                      (default: recompute it, so resolve bugs show)
 *     --repeat N       replay the frame N times and time each pass (GPU
 *                      profiling; no images unless --range is given)
 *     -v               renderer logging
 *
 * Output: outdir/report.txt (one line per draw/resolve with its state)
 * and PNGs: NNNN_resolve_<dst>.png (the resolved image as stored in
 * memory), NNNN_src.png (the EDRAM surface it was resolved from) and,
 * with --every, NNNN_rt0.png.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */

#include "qemu/osdep.h"
#include "qemu/bswap.h"
#include "qemu/log.h"
#include "qemu/timer.h"
#include "system/memory.h"
#include "xenos_gpu.h"
#include "xenos_metal.h"
#include "xenos_capture.h"
#include <stdarg.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <zlib.h>

#define RAM_SIZE (512u << 20)

int replay_verbose;
AddressSpace address_space_memory;
static uint8_t *ram;
static bool soft;

void qemu_log(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
}

uint32_t ldl_le_phys(AddressSpace *as, uint64_t a)
{
    return ldl_le_p(ram + (a & (RAM_SIZE - 1) & ~3ull));
}

uint32_t ldl_be_phys(AddressSpace *as, uint64_t a)
{
    return bswap32(ldl_le_phys(as, a));
}

void stl_le_phys(AddressSpace *as, uint64_t a, uint32_t v)
{
    stl_le_p(ram + (a & (RAM_SIZE - 1) & ~3ull), v);
}

/*
 * RAM write tracking per 4K page, as in the emulator: memory loaded from
 * the capture (CPU writes) and GPU writes bump the page's epoch.
 * XR_DIRTY_ALL=1: everything counts as freshly written.
 */
static uint32_t replay_epoch = 1;
static uint32_t page_epoch[(512u << 20) >> 12];
uint32_t x360_ram_epoch_now(void) { return replay_epoch; }
static void replay_mark(uint32_t addr, uint32_t len)
{
    if (!len) {
        return;
    }
    replay_epoch++;
    addr &= (512u << 20) - 1;
    for (uint32_t p = addr >> 12; p <= ((addr + len - 1) >> 12) &&
         p < G_N_ELEMENTS(page_epoch); p++) {
        page_epoch[p] = replay_epoch;
    }
}
uint32_t x360_ram_written_epoch(uint32_t addr, uint32_t len)
{
    if (getenv("XR_DIRTY_ALL")) {
        return replay_epoch++;
    }
    uint32_t e = 0;
    addr &= (512u << 20) - 1;
    for (uint32_t p = addr >> 12; len && p <= ((addr + len - 1) >> 12) &&
         p < G_N_ELEMENTS(page_epoch); p++) {
        e = MAX(e, page_epoch[p]);
    }
    return e;
}
void x360_ram_gpu_wrote(uint32_t addr, uint32_t len) { replay_mark(addr, len); }
/* the capture replays CPU writes as page marks: same as dirty tracking */
bool x360_ram_tracks_cpu(void) { return true; }

/* the emulator's capture hooks are not used here */
void xenos_capture_set_ram(void *ptr, uint32_t size) {}
void xenos_capture_flip(void) {}
void xenos_capture_resolve(XenosGPU *g, int x0, int y0, int x1, int y1) {}
void xenos_capture_draw(XenosGPU *g, uint32_t initiator, const uint32_t *imm,
                        unsigned nimm, uint32_t index_base, uint32_t index_info)
{
}

/* ------------------------------------------------------------------ */
/* PNG                                                                 */

static void png_chunk(FILE *f, const char *type, const uint8_t *d, uint32_t n)
{
    uint8_t h[8] = {n >> 24, n >> 16, n >> 8,  n,
                    type[0], type[1], type[2], type[3]};
    fwrite(h, 8, 1, f);
    if (n) {
        fwrite(d, n, 1, f);
    }
    uLong crc = crc32(0, h + 4, 4);
    crc = crc32(crc, d, n);
    uint8_t c[4] = { crc >> 24, crc >> 16, crc >> 8, crc };
    fwrite(c, 4, 1, f);
}

static void write_png(const char *path, const uint8_t *rgb, unsigned w,
                      unsigned h)
{
    size_t raw_n = (size_t)(w * 3 + 1) * h;
    uint8_t *raw = g_malloc(raw_n);
    for (unsigned y = 0; y < h; y++) {
        raw[y * (w * 3 + 1)] = 0;
        memcpy(raw + y * (w * 3 + 1) + 1, rgb + (size_t)y * w * 3, w * 3);
    }
    uLongf zn = compressBound(raw_n);
    uint8_t *z = g_malloc(zn);
    compress2(z, &zn, raw, raw_n, 6);
    FILE *f = fopen(path, "wb");
    if (f) {
        static const uint8_t sig[8] = { 137, 80, 78, 71, 13, 10, 26, 10 };
        uint8_t ihdr[13] = {w >> 24, w >> 16, w >> 8, w, h >> 24,
                            h >> 16, h >> 8,  h,      8, 2,
                            0,       0,       0};
        fwrite(sig, 8, 1, f);
        png_chunk(f, "IHDR", ihdr, 13);
        png_chunk(f, "IDAT", z, zn);
        png_chunk(f, "IEND", NULL, 0);
        fclose(f);
    }
    g_free(raw);
    g_free(z);
}

/* ------------------------------------------------------------------ */
/* decoding                                                            */

static float half(uint32_t h)
{
    uint32_t s = (h >> 15) & 1, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    float v = e == 0 ? ldexpf(m, -24) : ldexpf(m | 0x400, (int)e - 25);
    return s ? -v : v;
}

static uint8_t to8(float v)
{
    v = isnan(v) ? 0 : v < 0 ? 0 : v > 1 ? 1 : v;
    return (uint8_t)lrintf(v * 255);
}

static uint32_t gswap(uint32_t v, unsigned e)
{
    switch (e & 3) {
    case 1: return ((v & 0x00ff00ff) << 8) | ((v >> 8) & 0x00ff00ff);
    case 2: return bswap32(v);
    case 3: return (v << 16) | (v >> 16);
    }
    return v;
}

/* EDRAM sample address, Metal layout (MSAA-aware, 64bpp = 40x16 tiles) */
static uint32_t edram_mtl(uint32_t base, uint32_t pitch_s, uint32_t xs,
                          uint32_t ys, bool wide)
{
    uint32_t tiles_x = ((pitch_s + 79) / 80) * (wide ? 2 : 1),
             tw = wide ? 40 : 80;
    uint32_t tile = base + (ys >> 4) * tiles_x + xs / tw;
    uint32_t in = (ys & 15) * tw + xs % tw;
    return (tile * 1280 + in * (wide ? 2 : 1)) % (XENOS_EDRAM_SIZE / 4);
}

/* software renderer layout (one sample per pixel) */
static uint32_t edram_soft(uint32_t base, uint32_t pitch, int x, int y,
                           bool wide)
{
    uint32_t tiles_x = (pitch + 79) / 80;
    uint32_t tile =
        base + (y / 16) * tiles_x * (wide ? 2 : 1) + (x / 80) * (wide ? 2 : 1);
    uint32_t in = ((y % 16) * 80 + (x % 80)) * (wide ? 2 : 1);
    return (tile * 1280 + in) % (XENOS_EDRAM_SIZE / 4);
}

static void rt_rgb(unsigned fmt, uint32_t w0, uint32_t w1, uint8_t *o)
{
    float c[4] = { 0, 0, 0, 1 };
    switch (fmt) {
    case 0: case 1:
        for (int i = 0; i < 3; i++) {
            c[i] = ((w0 >> (i * 8)) & 0xff) / 255.0f;
        }
        break;
    case 2: case 10: case 3: case 12:
        for (int i = 0; i < 3; i++) {
            c[i] = ((w0 >> (i * 10)) & 0x3ff) / 1023.0f;
        }
        break;
    case 4: case 5:
        c[0] = (int16_t)(w0 & 0xffff) / 1024.0f;
        c[1] = (int16_t)(w0 >> 16) / 1024.0f;
        c[2] = fmt == 5 ? (int16_t)(w1 & 0xffff) / 1024.0f : 0;
        break;
    case 6: case 7:
        c[0] = half(w0 & 0xffff); c[1] = half(w0 >> 16);
        c[2] = fmt == 7 ? half(w1 & 0xffff) : 0;
        break;
    case 14: case 15:
        memcpy(&c[0], &w0, 4);
        if (fmt == 15) {
            memcpy(&c[1], &w1, 4);
        }
        break;
    }
    for (int i = 0; i < 3; i++) {
        o[i] = to8(c[i]);
    }
}

/* an EDRAM colour (or depth, ci < 0) surface, sample 0 of each pixel */
static void dump_edram(const char *path, XenosGPU *g, uint32_t ci, bool depth,
                       unsigned w, unsigned h)
{
    uint32_t *R = g->regs, si = R[0x2000];
    unsigned pitch = si & 0x3fff, ms = (si >> 16) & 3;
    unsigned sxn = ms >= 2 ? 2 : 1, syn = ms >= 1 ? 2 : 1;
    unsigned fmt = (ci >> 16) & 0xf;
    bool wide = !depth && (fmt == 5 || fmt == 7 || fmt == 15);
    if (!w || !h || w > 8192 || h > 8192) {
        return;
    }
    uint8_t *rgb = g_malloc0((size_t)w * h * 3);
    for (unsigned y = 0; y < h; y++) {
        for (unsigned x = 0; x < w; x++) {
            uint32_t a = soft ? edram_soft(ci & 0xfff, pitch, x, y, wide)
                              : edram_mtl(ci & 0xfff, pitch * sxn, x * sxn,
                                          y * syn, wide);
            uint32_t w0 = g->edram[a],
                     w1 = wide ? g->edram[(a + 1) % (XENOS_EDRAM_SIZE / 4)] : 0;
            uint8_t *o = rgb + ((size_t)y * w + x) * 3;
            if (depth) {
                o[0] = o[1] = o[2] = (uint8_t)(w0 >> 24);
            } else {
                rt_rgb(fmt, w0, w1, o);
            }
        }
    }
    write_png(path, rgb, w, h);
    g_free(rgb);
}

/* a resolve destination as stored in memory (tiled) */
static void dump_resolved(const char *path, uint32_t base, unsigned pitch,
                          unsigned height, unsigned fmt, unsigned endian)
{
    unsigned lb;
    switch (fmt) {
    case 2:
    case 8:
    case 9:
        lb = 0;
        break;
    case 3:
    case 4:
    case 10:
    case 15:
    case 24:
    case 30:
        lb = 1;
        break;
    case 26:
    case 32:
    case 37:
        lb = 3;
        break;
    default:
        lb = 2;
    }
    if (!pitch || !height || pitch > 8192 || height > 8192) {
        return;
    }
    uint8_t *rgb = g_malloc0((size_t)pitch * height * 3);
    for (unsigned y = 0; y < height; y++) {
        for (unsigned x = 0; x < pitch; x++) {
            uint32_t a = base + (xenos_tiled_offset(x, y, pitch, lb) << lb);
            uint32_t v = gswap(ldl_le_phys(NULL, a & ~3u), endian);
            uint32_t v1 = gswap(ldl_le_phys(NULL, (a + 4) & ~3u), endian);
            uint8_t *o = rgb + ((size_t)y * pitch + x) * 3;
            switch (fmt) {
            case 4: {
                uint32_t h = (v >> ((a & 2) * 8)) & 0xffff;
                o[0] = to8((h & 31) / 31.0f);
                o[1] = to8(((h >> 5) & 63) / 63.0f);
                o[2] = to8((h >> 11) / 31.0f);
                break;
            }
            case 2: case 8: case 9:
                o[0] = o[1] = o[2] = (v >> ((a & 3) * 8)) & 0xff;
                break;
            case 7:
                for (int i = 0; i < 3; i++) {
                    o[i] = to8(((v >> (i * 10)) & 0x3ff) / 1023.0f);
                }
                break;
            case 32:
                o[0] = to8(half(v & 0xffff)); o[1] = to8(half(v >> 16));
                o[2] = to8(half(v1 & 0xffff));
                break;
            case 36: {
                float f;
                memcpy(&f, &v, 4);
                o[0] = o[1] = o[2] = to8(f);
                break;
            }
            default:
                for (int i = 0; i < 3; i++) {
                    o[i] = (v >> (i * 8)) & 0xff;
                }
            }
        }
    }
    write_png(path, rgb, pitch, height);
    g_free(rgb);
}

/* ------------------------------------------------------------------ */

static uint32_t hash32(const uint32_t *c, unsigned n)
{
    uint64_t h = 1469598103934665603ull;
    for (unsigned i = 0; i < n; i++) {
        h = (h ^ c[i]) * 1099511628211ull;
    }
    return (uint32_t)(h ^ n);
}

static void usage(void)
{
    fprintf(stderr, "usage: xenos-replay [--soft] [--every] [--range A-B] "
            "[--captured-mem] [--repeat N] [-v] capture.xcap outdir\n");
    exit(2);
}

int main(int argc, char **argv)
{
    bool every = false, captured_mem = false;
    long from = 0, to = LONG_MAX;
    int repeat = 0;
    bool range = false;
    const char *in = NULL, *out = NULL;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--soft")) {
            soft = true;
        } else if (!strcmp(argv[i], "--every")) {
            every = true;
        } else if (!strcmp(argv[i], "--captured-mem")) {
            captured_mem = true;
        } else if (!strcmp(argv[i], "--range") && i + 1 < argc) {
            sscanf(argv[++i], "%ld-%ld", &from, &to);
            range = true;
        } else if (!strcmp(argv[i], "--repeat") && i + 1 < argc) {
            repeat = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "-v")) {
            replay_verbose = 1;
        } else if (!in) {
            in = argv[i];
        } else if (!out) {
            out = argv[i];
        } else {
            usage();
        }
    }
    if (!in || !out) {
        usage();
    }
    /* mapped, not read: a full game frame can be several GB */
    GMappedFile *mf = g_mapped_file_new(in, FALSE, NULL);
    gchar *data = mf ? g_mapped_file_get_contents(mf) : NULL;
    gsize len = mf ? g_mapped_file_get_length(mf) : 0;
    if (!data || len < 8 || memcmp(data, "XCAP", 4)) {
        fprintf(stderr, "xenos-replay: %s is not a capture\n", in);
        return 1;
    }
    mkdir(out, 0755);
    ram = mmap(NULL, RAM_SIZE, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE,
               -1, 0);
    static uint32_t regs[0x8000];
    static XenosGPU g;
    xenos_init(&g, regs);
    xenos_set_ram(ram, RAM_SIZE);
    if (!soft && !xenos_metal_init(&g, ram, RAM_SIZE)) {
        fprintf(stderr, "xenos-replay: Metal unavailable, using software\n");
        soft = true;
    }
    char *rp = g_strdup_printf("%s/report.txt", out);
    FILE *rep = fopen(rp, "w");
    g_free(rp);

    if (repeat && !range) {
        from = 1;
        to = 0;                             /* no images */
    }
    long draw = 0;
    int64_t t0 = get_clock();
    for (int pass = 0; pass < MAX(repeat, 1); pass++) {
        int64_t tp = get_clock();
        draw = 0;
        if (pass) {
            rep = fopen("/dev/null", "w");
        }
        for (size_t pos = 8; pos + 8 <= len;) {
            uint32_t type, n;
            memcpy(&type, data + pos, 4);
            memcpy(&n, data + pos + 4, 4);
            const uint8_t *p = (const uint8_t *)data + pos + 8;
            pos += 8 + n;
            switch (type) {
            case XCAP_EDRAM:
                memcpy(g.edram, p, MIN(n, (uint32_t)XENOS_EDRAM_SIZE));
                break;
            case XCAP_REGS:
                memcpy(&regs[0x2000], p, 1024 * 4);
                memcpy(&regs[0x4000], p + 1024 * 4, 0xa00 * 4);
                break;
            case XCAP_SHADER: {
                uint32_t kind;
                memcpy(&kind, p, 4);
                unsigned nw = MIN((n - 4) / 4, 0x1000u);
                memcpy(kind ? g.ps : g.vs, p + 4, nw * 4);
                if (kind) {
                    g.ps_size = nw;
                } else {
                    g.vs_size = nw;
                }
                break;
            }
            case XCAP_MEM: {
                uint32_t addr, flags;
                memcpy(&addr, p, 4);
                memcpy(&flags, p + 4, 4);
                if (!(flags & 1) || captured_mem) {
                    xenos_metal_sync();
                    memcpy(ram + (addr & (RAM_SIZE - 1)), p + 8,
                           MIN(n - 8, RAM_SIZE - (addr & (RAM_SIZE - 1))));
                    replay_mark(addr,
                                MIN(n - 8, RAM_SIZE - (addr & (RAM_SIZE - 1))));
                }
                break;
            }
            case XCAP_FRAME: {
                uint32_t fr;
                memcpy(&fr, p, 4);
                fprintf(rep, "---- frame %u ----\n", fr);
                xenos_metal_new_frame();
                break;
            }
            case XCAP_DRAW: {
                uint32_t h[4];
                memcpy(h, p, 16);
                const uint32_t *imm = (const uint32_t *)(p + 16);
                uint32_t *R = regs;
                unsigned mode = R[0x2208] & 7;
                bool dump = draw >= from && draw <= to;
                char name[300];

                fprintf(rep,
                        "%04ld %s prim %u n %u mode %u ms %u pitch %u ci %08x "
                        "%08x di %08x "
                        "dc %08x cmask %04x blend %08x vte %03x scis %08x-%08x "
                        "woff %08x "
                        "vs %08x ps %08x",
                        draw, mode == 6 ? "RESOLVE" : "draw   ", h[0] & 0x3f,
                        h[0] >> 16, mode, (R[0x2000] >> 16) & 3,
                        R[0x2000] & 0x3fff, R[0x2001], R[0x2003], R[0x2002],
                        R[0x2200], R[0x2104] & 0xffff, R[0x2201], R[0x2206],
                        R[0x2081], R[0x2082], R[0x2080],
                        hash32(g.vs, g.vs_size), hash32(g.ps, g.ps_size));
                if (mode == 6) {
                    fprintf(rep, " copy %08x dst %08x pitch %08x info %08x",
                            R[0x2318], R[0x2319], R[0x231a], R[0x231b]);
                    if (dump) {
                        xenos_metal_sync();
                        unsigned src = R[0x2318] & 7;
                        uint32_t ci = R[src == 0  ? 0x2001
                                        : src < 4 ? 0x2002 + src
                                                  : 0x2002];
                        unsigned w = R[0x2000] & 0x3fff,
                                 hh = (R[0x2082] >> 16) & 0x7fff;
                        snprintf(name, sizeof(name), "%s/%04ld_src.png", out,
                                 draw);
                        dump_edram(name, &g, ci, src >= 4, w, MIN(hh, 2048u));
                    }
                }
                fprintf(rep, "\n");
                xenos_draw(&g, h[0], imm, h[3], h[1], h[2]);
                /* XR_PEEK=<edram word index> */
                if (getenv("XR_PEEK") && dump) {
                    long v = 0;

                    xenos_metal_sync();
                    sscanf(getenv("XR_PEEK"), "%li", &v);
                    unsigned a = v;
                    fprintf(stderr, "peek %04ld @%x:", draw, a);
                    for (unsigned k = 0; k < 8; k++) {
                        fprintf(stderr, " %08x",
                                g.edram[(a + k) % (XENOS_EDRAM_SIZE / 4)]);
                    }
                    fprintf(stderr, "\n");
                }
                if (dump && mode == 6 && R[0x2319] &&
                    ((R[0x2318] >> 20) & 3) != 3) {
                    xenos_metal_sync();
                    uint32_t dp = R[0x231a], info = R[0x231b];
                    snprintf(name, sizeof(name), "%s/%04ld_resolve_%08x.png",
                             out, draw, R[0x2319]);
                    dump_resolved(name, R[0x2319] & 0x1fffffff, dp & 0x3fff,
                                  (dp >> 16) & 0x3fff, (info >> 7) & 0x3f,
                                  info & 7);
                } else if (dump && every && mode != 6) {
                    xenos_metal_sync();
                    unsigned w = R[0x2000] & 0x3fff,
                             hh = (R[0x2082] >> 16) & 0x7fff;
                    snprintf(name, sizeof(name), "%s/%04ld_rt0.png", out, draw);
                    dump_edram(name, &g, R[0x2001], false, w, MIN(hh, 2048u));
                    if (R[0x2200] & 6) {
                        snprintf(name, sizeof(name), "%s/%04ld_depth.png", out,
                                 draw);
                        dump_edram(name, &g, R[0x2002], true, w,
                                   MIN(hh, 2048u));
                    }
                }
                draw++;
                break;
            }
            }
        }
        xenos_metal_sync();
        fclose(rep);
        if (repeat) {
            char sp[1024] = "";
            xenos_metal_stats(sp, sizeof(sp));
            fprintf(stderr, "pass %d: %.1f ms  %s\n", pass,
                    (get_clock() - tp) / 1e6, sp);
        }
    }
    char st[1024] = "";
    xenos_metal_stats(st, sizeof(st));
    fprintf(stderr, "xenos-replay: %ld draws in %.1f ms (%s) %s\n", draw,
            (get_clock() - t0) / 1e6, soft ? "software" : "metal", st);
    return 0;
}

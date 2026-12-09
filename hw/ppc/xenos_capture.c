/*
 * Xenos frame capture: records what the GPU is asked to do so that frames
 * can be replayed and inspected outside the emulator (contrib/xenos-replay).
 *
 *   X360_CAPTURE=<file>[,at=<seconds>][,frames=<n>]
 *
 * Capture starts at the first frame flip (a new front buffer shown) at
 * least <at> seconds after the first draw and stops after <n> flips
 * (default 1).  The file is a sequence of records:
 *
 *   u32 type, u32 length in bytes, payload
 *
 *   XCAP_EDRAM   the 10 MiB EDRAM at capture start
 *   XCAP_REGS    registers 0x2000-0x23ff then 0x4000-0x49ff (dwords)
 *   XCAP_SHADER  u32 kind (0 = vertex, 1 = pixel), microcode dwords
 *   XCAP_MEM     u32 address, u32 flags, data (guest physical memory)
 *                flags bit 0: the range was written by a resolve during the
 *                capture (a replay recomputes it instead of loading it)
 *   XCAP_DRAW    u32 initiator, index_base, index_info, nimm, imm[nimm]
 *   XCAP_FRAME   u32 frame number (a flip)
 *
 * A draw's records (registers, shaders, memory it can read: index buffer,
 * the vertex buffers and textures named by the fetch constants its shaders
 * use) precede its XCAP_DRAW.  Unchanged state and memory are not repeated.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */

#include "qemu/osdep.h"
#include "qemu/timer.h"
#include "qemu/atomic.h"
#include "xenos_gpu.h"
#include "xenos_metal.h"
#include "xenos_capture.h"

static struct {
    bool parsed, active, done;
    FILE *f;
    char *path;
    double at;
    int frames, frame;
    int64_t t0;
    uint32_t regs[1024 + 0xa00];
    bool have_regs;
    uint32_t vs[0x1000], ps[0x1000];
    unsigned vs_n, ps_n;
    bool have_vs, have_ps;
    GHashTable *mem;                    /* (addr << 32 | len) -> content hash */
    GArray *gpu_written;                /* pairs of (start, end) */
    uint64_t draws, bytes;
} cap;

static uint8_t *cap_ram;
static uint32_t cap_ram_size;

void xenos_capture_set_ram(void *ptr, uint32_t size)
{
    cap_ram = ptr;
    cap_ram_size = size;
}

static void parse(void)
{
    const char *e = getenv("X360_CAPTURE");

    cap.parsed = true;
    cap.t0 = get_clock();
    if (!e || !*e) {
        cap.done = true;
        return;
    }
    char **v = g_strsplit(e, ",", -1);
    cap.path = g_strdup(v[0]);
    cap.frames = 1;
    for (char **p = v + 1; *p; p++) {
        if (g_str_has_prefix(*p, "at=")) {
            cap.at = atof(*p + 3);
        } else if (g_str_has_prefix(*p, "frames=")) {
            cap.frames = MAX(atoi(*p + 7), 1);
        }
    }
    g_strfreev(v);
}

static void rec(uint32_t type, const void *a, uint32_t alen, const void *b,
                uint32_t blen)
{
    uint32_t h[2] = { type, alen + blen };
    fwrite(h, sizeof(h), 1, cap.f);
    if (alen) {
        fwrite(a, alen, 1, cap.f);
    }
    if (blen) {
        fwrite(b, blen, 1, cap.f);
    }
    cap.bytes += sizeof(h) + alen + blen;
}

static uint64_t fnv(const uint8_t *p, size_t n)
{
    uint64_t h = 1469598103934665603ull;
    const uint64_t *q = (const uint64_t *)p;
    size_t i;
    for (i = 0; i + 8 <= n; i += 8) {
        h = (h ^ *q++) * 1099511628211ull;
    }
    for (; i < n; i++) {
        h = (h ^ p[i]) * 1099511628211ull;
    }
    return h;
}

static bool gpu_written(uint32_t a, uint32_t end)
{
    for (unsigned i = 0; i < cap.gpu_written->len; i += 2) {
        uint32_t s = g_array_index(cap.gpu_written, uint32_t, i);
        uint32_t t = g_array_index(cap.gpu_written, uint32_t, i + 1);
        if (a < t && s < end) {
            return true;
        }
    }
    return false;
}

static void mem_range(uint32_t addr, uint32_t len)
{
    addr &= 0x1fffffff;
    if (!len || !cap_ram || addr >= cap_ram_size) {
        return;
    }
    len = MIN(len, cap_ram_size - addr);
    len = MIN(len, 32u << 20);
    uint64_t key = (uint64_t)addr << 32 | len;
    uint64_t h = fnv(cap_ram + addr, len);
    gpointer old;
    if (g_hash_table_lookup_extended(cap.mem, &key, NULL, &old) &&
        *(uint64_t *)old == h) {
        return;
    }
    uint64_t *k = g_new(uint64_t, 1), *hv = g_new(uint64_t, 1);
    *k = key;
    *hv = h;
    g_hash_table_replace(cap.mem, k, hv);
    uint32_t hdr[2] = { addr, gpu_written(addr, addr + len) ? 1u : 0u };
    rec(XCAP_MEM, hdr, sizeof(hdr), cap_ram + addr, len);
}

static unsigned tex_bytes_per_block(unsigned fmt, bool *block)
{
    *block = false;
    switch (fmt) {
    case 2: case 8: case 9: return 1;
    case 3: case 4: case 5: case 10: case 11: case 13: case 15:
    case 24: case 27: case 30: return 2;
    case 18:
    case 58:
    case 59:
    case 60:
        *block = true;
        return 8;
    case 19:
    case 20:
    case 49:
        *block = true;
        return 16;
    case 26: case 29: case 32: case 34: case 37: return 8;
    case 35: case 38: return 16;
    }
    return 4;
}

/* memory a draw can read: indices, vertex buffers, textures (base level) */
static void draw_memory(XenosGPU *g, uint32_t initiator, uint32_t index_base)
{
    uint32_t *R = g->regs;
    unsigned srcsel = (initiator >> 6) & 3, count = initiator >> 16;

    if (srcsel == 0 && index_base) {
        mem_range(index_base, count * (((initiator >> 11) & 1) ? 4 : 2));
    }
    for (int k = 0; k < 2; k++) {
        const uint32_t *c = k ? g->ps : g->vs;
        unsigned n = k ? g->ps_size : g->vs_size;
        for (unsigned i = 0; i + 2 < n; i += 3) {
            const uint32_t *w = &c[i];
            unsigned op = w[0] & 0x1f;
            /*
             * candidate fetch: any slot that decodes as a fetch (ALU slots
             * may alias, which only costs a few extra bytes)
             */
            if (op == 0 && ((w[0] >> 19) & 1)) {        /* vertex fetch */
                unsigned slot = ((w[0] >> 20) & 0x1f) * 3 + ((w[0] >> 25) & 3);
                uint32_t f0 = R[0x4800 + slot * 2], f1 = R[0x4801 + slot * 2];
                if ((f0 & 3) == 3) {
                    mem_range(f0 & ~3u, ((f1 >> 2) & 0xffffff) * 4);
                }
            } else if (op == 1) {                       /* texture fetch */
                unsigned slot = (w[0] >> 20) & 0x1f;
                const uint32_t *f = &R[0x4800 + slot * 6];
                if ((f[0] & 3) != 2) {
                    continue;
                }
                bool block;
                unsigned fmt = f[1] & 0x3f,
                         bpb = tex_bytes_per_block(fmt, &block);
                unsigned w_ = (f[2] & 0x1fff) + 1,
                         h = ((f[2] >> 13) & 0x1fff) + 1;
                unsigned pitch = ((f[0] >> 22) & 0x1ff) * 32;
                if (!pitch) {
                    pitch = (w_ + 31) & ~31u;
                }
                if (block) {
                    pitch = (pitch + 3) / 4;
                    h = (h + 3) / 4;
                }
                pitch = (pitch + 31) & ~31u;
                h = (h + 31) & ~31u;
                mem_range(f[1] & 0xfffff000, pitch * h * bpb);
            }
        }
    }
}

static void begin(XenosGPU *g)
{
    cap.f = fopen(cap.path, "wb");
    if (!cap.f) {
        fprintf(stderr, "xenos-capture: cannot write %s\n", cap.path);
        cap.done = true;
        return;
    }
    fwrite("XCAP\1\0\0\0", 8, 1, cap.f);
    cap.mem =
        g_hash_table_new_full(g_int64_hash, g_int64_equal, g_free, g_free);
    cap.gpu_written = g_array_new(false, false, sizeof(uint32_t));
    xenos_metal_sync();
    rec(XCAP_EDRAM, g->edram, XENOS_EDRAM_SIZE, NULL, 0);
    cap.active = true;
    fprintf(stderr, "xenos-capture: recording %d frame(s) to %s\n", cap.frames,
            cap.path);
}

static void end(void)
{
    fclose(cap.f);
    cap.active = false;
    cap.done = true;
    fprintf(stderr, "xenos-capture: wrote %s (%" PRIu64 " draws, %.1f MiB)\n",
            cap.path, cap.draws, cap.bytes / 1048576.0);
}

static int pending_flips;

void xenos_capture_flip(void)
{
    qatomic_inc(&pending_flips);
}

/* X360_CTL capture=<file>[:frames]: (re)arm a capture at runtime */
static char *armed_path;
static int armed_frames;

void xenos_capture_arm(const char *path, int frames)
{
    char *p = g_strdup(path);
    armed_frames = MAX(frames, 1);
    g_free(qatomic_xchg(&armed_path, p));
}

static void xenos_capture_swap(XenosGPU *g)
{
    if (!cap.parsed) {
        parse();
    }
    if (!cap.active && qatomic_read(&armed_path)) {
        char *p = qatomic_xchg(&armed_path, NULL);
        g_free(cap.path);
        cap.path = p;
        cap.frames = armed_frames;
        cap.frame = 0;
        cap.at = 0;
        cap.done = false;
        cap.have_regs = cap.have_vs = cap.have_ps = false;
        cap.draws = cap.bytes = 0;
        if (cap.mem) {
            g_hash_table_destroy(cap.mem);
            cap.mem = NULL;
        }
        if (cap.gpu_written) {
            g_array_free(cap.gpu_written, true);
            cap.gpu_written = NULL;
        }
    }
    if (cap.done) {
        return;
    }
    if (!cap.active) {
        if ((get_clock() - cap.t0) / 1e9 >= cap.at) {
            begin(g);
        }
        return;
    }
    uint32_t fr = cap.frame++;
    rec(XCAP_FRAME, &fr, 4, NULL, 0);
    if (cap.frame >= cap.frames) {
        end();
    }
}

void xenos_capture_draw(XenosGPU *g, uint32_t initiator, const uint32_t *imm,
                        unsigned nimm, uint32_t index_base, uint32_t index_info)
{
    if (qatomic_xchg(&pending_flips, 0)) {
        xenos_capture_swap(g);
    }
    if (!cap.active) {
        return;
    }
    xenos_metal_sync();                 /* memory as the GPU will see it */

    uint32_t now[1024 + 0xa00];
    memcpy(now, &g->regs[0x2000], 1024 * 4);
    memcpy(now + 1024, &g->regs[0x4000], 0xa00 * 4);
    if (!cap.have_regs || memcmp(now, cap.regs, sizeof(now))) {
        memcpy(cap.regs, now, sizeof(now));
        cap.have_regs = true;
        rec(XCAP_REGS, now, sizeof(now), NULL, 0);
    }
    if (!cap.have_vs || cap.vs_n != g->vs_size ||
        memcmp(cap.vs, g->vs, g->vs_size * 4)) {
        uint32_t kind = 0;
        memcpy(cap.vs, g->vs, g->vs_size * 4);
        cap.vs_n = g->vs_size;
        cap.have_vs = true;
        rec(XCAP_SHADER, &kind, 4, g->vs, g->vs_size * 4);
    }
    if (!cap.have_ps || cap.ps_n != g->ps_size ||
        memcmp(cap.ps, g->ps, g->ps_size * 4)) {
        uint32_t kind = 1;
        memcpy(cap.ps, g->ps, g->ps_size * 4);
        cap.ps_n = g->ps_size;
        cap.have_ps = true;
        rec(XCAP_SHADER, &kind, 4, g->ps, g->ps_size * 4);
    }
    draw_memory(g, initiator, index_base);
    uint32_t hdr[4] = { initiator, index_base, index_info, nimm };
    rec(XCAP_DRAW, hdr, sizeof(hdr), imm, nimm * 4);
    cap.draws++;
}

void xenos_capture_resolve(XenosGPU *g, int x0, int y0, int x1, int y1)
{
    if (!cap.active || !g->regs[0x2319] || x1 <= x0 || y1 <= y0) {
        return;
    }
    /* the tiled destination rows the rectangle touches (32-row tiles) */
    uint32_t dp = g->regs[0x231a];
    uint32_t pitch = MAX(((dp & 0x3fff) + 31) & ~31u, 32u);
    uint32_t rows = ((uint32_t)(y1 - (y0 & ~31)) + 31) & ~31u;
    bool block;
    unsigned bpp = tex_bytes_per_block((g->regs[0x231b] >> 7) & 0x3f, &block);
    uint32_t a = g->regs[0x2319] & 0x1fffffff;
    uint32_t e = a + pitch * rows * bpp;
    g_array_append_val(cap.gpu_written, a);
    g_array_append_val(cap.gpu_written, e);
}

/*
 * Xenos (Xbox 360 GPU) software renderer: shader microcode interpreter,
 * rasteriser, EDRAM and resolve.
 *
 * Educational model.  Instruction layouts follow freedreno's a2xx headers
 * (as used by xenon-emu, GPL-2); operand/swizzle semantics follow the
 * documented Xenos/R500 behaviour.  Registers are indexed by dword (the CP
 * register index) and hold the guest's value.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */

#include "qemu/osdep.h"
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

#include "qemu/bswap.h"
#include "qemu/log.h"
#include "system/address-spaces.h"
#include "system/memory.h"
#include "qemu/thread.h"
#include "qemu/timer.h"
#include "xenos_gpu.h"
#include "xenos_metal.h"
#include "xenos_capture.h"
#include <math.h>

#define R(i)        (g->regs[(i)])

static bool xenos_dbg(void)
{
    static int v = -1;
    if (v < 0) {
        v = getenv("X360_GPUDBG") != NULL;
    }
    return v;
}

/* direct host pointer to guest RAM (set by xenos_init), else NULL */
static uint8_t *ram_ptr;
static uint32_t ram_size;

/* ------------------------------------------------------------------ */
/* memory                                                              */

static uint32_t gswap(uint32_t v, unsigned e)
{
    switch (e & 3) {
    case 1: return ((v & 0x00ff00ff) << 8) | ((v >> 8) & 0x00ff00ff);
    case 2: return bswap32(v);
    case 3: return (v << 16) | (v >> 16);
    }
    return v;
}

/* 32-bit word as the GPU reads it: little-endian memory, then endian swap */
static uint32_t mem32(uint32_t addr, unsigned endian)
{
    uint32_t v;
    addr &= 0x1fffffff;
    if (ram_ptr && addr + 4 <= ram_size) {
        v = ldl_le_p(ram_ptr + addr);
    } else {
        v = ldl_le_phys(&address_space_memory, addr);
    }
    return gswap(v, endian);
}

static void wmem32(uint32_t addr, unsigned endian, uint32_t v)
{
    addr &= 0x1fffffff;
    if (ram_ptr && addr + 4 <= ram_size) {
        stl_le_p(ram_ptr + addr, gswap(v, endian));
        return;
    }
    stl_le_phys(&address_space_memory, addr, gswap(v, endian));
}

/* ------------------------------------------------------------------ */
/* helpers                                                             */

static float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static float half2f(uint16_t h)
{
    uint32_t s = (h >> 15) & 1, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    float v;
    if (e == 0) {
        v = ldexpf((float)m, -24);
    } else if (e == 31) {
        v = m ? NAN : INFINITY;
    } else {
        v = ldexpf((float)(m | 0x400), (int)e - 25);
    }
    return s ? -v : v;
}

static uint16_t f2half(float f)
{
    uint32_t u = f2u(f), s = (u >> 16) & 0x8000;
    int e = ((u >> 23) & 0xff) - 127 + 15;
    uint32_t m = u & 0x7fffff;
    if (((u >> 23) & 0xff) == 0xff) {
        return s | 0x7c00 | (m ? 0x200 : 0);
    }
    if (e >= 31) {
        return s | 0x7c00;
    }
    if (e <= 0) {
        if (e < -10) {
            return s;
        }
        m |= 0x800000;
        return s | (m >> (14 - e));
    }
    return s | (e << 10) | (m >> 13);
}

static float clamp01(float v)
{
    return v < 0 ? 0 : v > 1 ? 1 : (v != v ? 0 : v);
}

/* Xbox 360 2D tiled layout (as in UModel / Xenia): element index */
static uint32_t tiled_offset(uint32_t x, uint32_t y, uint32_t pitch,
                             uint32_t log_bpb)
{
    uint32_t aw = (pitch + 31) & ~31u;
    uint32_t macro = ((x >> 5) + (y >> 5) * (aw >> 5)) << (log_bpb + 7);
    uint32_t micro = ((x & 7) + ((y & 0xe) << 2)) << log_bpb;
    uint32_t off = macro + ((micro & ~0xfu) << 1) + (micro & 0xf) +
                   ((y & 1) << 4);
    return (((off & ~0x1ffu) << 3) + ((y & 16) << 7) + ((off & 0x1c0) << 2) +
            (((((y & 8) >> 2) + (x >> 3)) & 3) << 6) + (off & 0x3f)) >> log_bpb;
}

uint32_t xenos_tiled_offset(uint32_t x, uint32_t y, uint32_t pitch,
                            uint32_t log_bpb)
{
    return tiled_offset(x, y, pitch, log_bpb);
}

/* ------------------------------------------------------------------ */
/* shader interpreter                                                  */

typedef struct Vec4 { float v[4]; } Vec4;

/* pre-decoded ALU source operand (decoded once per shader upload) */
typedef struct SrcDec {
    uint8_t sel, reg, neg, cslot, sw[4];
} SrcDec;

#define XENOS_MAX_SLOTS (0x1000 / 3 + 1)
static SrcDec vs_dec[XENOS_MAX_SLOTS][3], ps_dec[XENOS_MAX_SLOTS][3];
static uint32_t vs_seen[0x1000], ps_seen[0x1000];
static unsigned vs_seen_n = ~0u, ps_seen_n = ~0u;

static void decode_srcs(const uint32_t *code, unsigned n, SrcDec (*dec)[3])
{
    for (unsigned slot = 0; (slot + 1) * 3 <= n; slot++) {
        const uint32_t *w = &code[slot * 3];
        for (int k = 0; k < 3; k++) {
            SrcDec *d = &dec[slot][k];
            uint32_t swz;
            switch (k) {
            case 0:
                d->reg = w[2] >> 16 & 0xff; d->sel = (w[2] >> 31) & 1;
                swz = (w[1] >> 16) & 0xff; d->neg = (w[1] >> 26) & 1;
                d->cslot = 0;
                break;
            case 1:
                d->reg = w[2] >> 8 & 0xff; d->sel = (w[2] >> 30) & 1;
                swz = (w[1] >> 8) & 0xff; d->neg = (w[1] >> 25) & 1;
                d->cslot = (w[2] >> 31) & 1;
                break;
            default:
                d->reg = w[2] & 0xff; d->sel = (w[2] >> 29) & 1;
                swz = w[1] & 0xff; d->neg = (w[1] >> 24) & 1;
                d->cslot = ((w[2] >> 31) & 1) || ((w[2] >> 30) & 1);
                break;
            }
            for (int i = 0; i < 4; i++) {
                d->sw[i] = (((swz >> (i * 2)) & 3) + i) & 3;
            }
        }
    }
}

/* re-decode only when the uploaded microcode changed */
static void refresh_decode(XenosGPU *g)
{
    if (vs_seen_n != g->vs_size ||
        memcmp(vs_seen, g->vs, g->vs_size * 4)) {
        decode_srcs(g->vs, g->vs_size, vs_dec);
        memcpy(vs_seen, g->vs, g->vs_size * 4);
        vs_seen_n = g->vs_size;
    }
    if (ps_seen_n != g->ps_size ||
        memcmp(ps_seen, g->ps, g->ps_size * 4)) {
        decode_srcs(g->ps, g->ps_size, ps_dec);
        memcpy(ps_seen, g->ps, g->ps_size * 4);
        ps_seen_n = g->ps_size;
    }
}

typedef struct ShaderCtx {
    XenosGPU *g;
    const uint32_t *code;
    unsigned ncode;
    const SrcDec (*dec)[3];
    bool pixel;
    Vec4 r[128];            /* temporaries */
    Vec4 exp[64];           /* exports: VS 0-15 interp, 62 pos; PS 0-3 col */
    float ps;               /* previous scalar result */
    bool pred;
    int a0;                 /* address register */
    int aL;                 /* loop counter */
    bool killed;
    unsigned last_stride, last_slot;
} ShaderCtx;

static void ctx_init(ShaderCtx *c, unsigned nregs, bool pixel)
{
    /*
     * clear only the temporaries the program uses (SQ_PROGRAM_CNTL
     * VS/PS_REGS) and the exports it can write
     */
    (void)nregs;    /* shaders may read registers beyond VS/PS_REGS */
    memset(c->r, 0, sizeof(Vec4) * 64);
    if (pixel) {
        memset(c->exp, 0, sizeof(Vec4) * 4);
        memset(&c->exp[61], 0, sizeof(Vec4));
    } else {
        memset(c->exp, 0, sizeof(Vec4) * 16);
        memset(&c->exp[62], 0, sizeof(Vec4) * 2);
    }
    c->pixel = pixel;                   /* selects the constant bank */
    c->ps = 0;
    c->pred = false;
    c->a0 = c->aL = 0;
    c->killed = false;
    c->last_stride = c->last_slot = 0;
}

static Vec4 read_const(ShaderCtx *c, unsigned idx)
{
    Vec4 o;
    unsigned base = 0x4000 + ((c->pixel ? 256 : 0) + (idx & 255)) * 4;
    for (int i = 0; i < 4; i++) {
        o.v[i] = u2f(c->g->regs[base + i]);
    }
    return o;
}

static Vec4 src_operand(ShaderCtx *c, const uint32_t *w, int n,
                        unsigned slot_idx)
{
    const SrcDec *d = &c->dec[slot_idx][n - 1];
    Vec4 o;
    const float *v;
    float tmp[4];

    if (d->sel) {
        unsigned idx = d->reg & 0x3f;
        if (d->reg & 0x40) {
            idx = (idx + c->a0) & 0x7f;
        }
        v = c->r[idx & 0x7f].v;
        if (d->reg & 0x80) {
            for (int i = 0; i < 4; i++) {
                tmp[i] = fabsf(v[i]);
            }
            v = tmp;
        }
    } else {
        int idx = d->reg;
        bool c0rel = (w[1] >> 31) & 1, c1rel = (w[1] >> 30) & 1;
        if ((d->cslot == 0 && c0rel) || (d->cslot == 1 && c1rel)) {
            idx = (((w[1] >> 29) & 1) ? d->reg : 0) + c->a0;
        }
        memcpy(tmp, &c->g->regs[0x4000 + ((c->pixel ? 256 : 0) +
                                          (idx & 255)) * 4], 16);
        if ((w[0] >> 7) & 1) {
            for (int i = 0; i < 4; i++) {
                tmp[i] = fabsf(tmp[i]);
            }
        }
        v = tmp;
    }
    if (d->neg) {
        for (int i = 0; i < 4; i++) {
            o.v[i] = -v[d->sw[i]];
        }
    } else {
        for (int i = 0; i < 4; i++) {
            o.v[i] = v[d->sw[i]];
        }
    }
    return o;
}

static float xmul(float a, float b)
{
    /* Xenos: 0 * anything (including inf/nan) = 0 */
    if (a == 0 || b == 0) {
        return 0;
    }
    return a * b;
}

static void write_masked(Vec4 *d, const Vec4 *s, unsigned mask, bool clamp)
{
    for (int i = 0; i < 4; i++) {
        if (mask & (1 << i)) {
            d->v[i] = clamp ? clamp01(s->v[i]) : s->v[i];
        }
    }
}

static void alu(ShaderCtx *c, const uint32_t *w, unsigned slot)
{
    unsigned vdst = w[0] & 0x3f, vrel = (w[0] >> 6) & 1;
    unsigned sdst = (w[0] >> 8) & 0x3f, srel = (w[0] >> 14) & 1;
    unsigned export = (w[0] >> 15) & 1;
    unsigned vmask = (w[0] >> 16) & 0xf, smask = (w[0] >> 20) & 0xf;
    unsigned vclamp = (w[0] >> 24) & 1, sclamp = (w[0] >> 25) & 1;
    unsigned sop = (w[0] >> 26) & 0x3f, vop = (w[2] >> 24) & 0x1f;
    bool pred_sel = (w[1] >> 28) & 1, pred_cond = (w[1] >> 27) & 1;
    Vec4 vres = { { 0 } };
    float sres = c->ps;
    bool do_vec = vmask || (export && srel), do_sc = smask || !vmask;

    if (pred_sel && c->pred != pred_cond) {
        return;
    }
    if (do_vec) {
        Vec4 a = src_operand(c, w, 1, slot), b = src_operand(c, w, 2, slot), s3;
        switch (vop) {
        case 0:
            for (int i = 0; i < 4; i++) {
                vres.v[i] = a.v[i] + b.v[i];
            }
            break;
        case 1:
            for (int i = 0; i < 4; i++) {
                vres.v[i] = xmul(a.v[i], b.v[i]);
            }
            break;
        case 2:
            for (int i = 0; i < 4; i++) {
                vres.v[i] = a.v[i] >= b.v[i] ? a.v[i] : b.v[i];
            }
            break;
        case 3:
            for (int i = 0; i < 4; i++) {
                vres.v[i] = a.v[i] < b.v[i] ? a.v[i] : b.v[i];
            }
            break;
        case 4:
            for (int i = 0; i < 4; i++) {
                vres.v[i] = a.v[i] == b.v[i];
            }
            break;
        case 5:
            for (int i = 0; i < 4; i++) {
                vres.v[i] = a.v[i] > b.v[i];
            }
            break;
        case 6:
            for (int i = 0; i < 4; i++) {
                vres.v[i] = a.v[i] >= b.v[i];
            }
            break;
        case 7:
            for (int i = 0; i < 4; i++) {
                vres.v[i] = a.v[i] != b.v[i];
            }
            break;
        case 8:
            for (int i = 0; i < 4; i++) {
                vres.v[i] = a.v[i] - floorf(a.v[i]);
            }
            break;
        case 9:
            for (int i = 0; i < 4; i++) {
                vres.v[i] = truncf(a.v[i]);
            }
            break;
        case 10:
            for (int i = 0; i < 4; i++) {
                vres.v[i] = floorf(a.v[i]);
            }
            break;
        case 11:
            s3 = src_operand(c, w, 3, slot);
            for (int i = 0; i < 4; i++) {
                vres.v[i] = xmul(a.v[i], b.v[i]) + s3.v[i];
            }
            break;
        case 12: case 13: case 14:
            s3 = src_operand(c, w, 3, slot);
            for (int i = 0; i < 4; i++) {
                bool t = vop == 12   ? a.v[i] == 0
                         : vop == 13 ? a.v[i] >= 0
                                     : a.v[i] > 0;
                vres.v[i] = t ? b.v[i] : s3.v[i];
            }
            break;
        case 15: {
            float d = xmul(a.v[0], b.v[0]) + xmul(a.v[1], b.v[1]) +
                      xmul(a.v[2], b.v[2]) + xmul(a.v[3], b.v[3]);
            for (int i = 0; i < 4; i++) {
                vres.v[i] = d;
            }
            break;
        }
        case 16: {
            float d = xmul(a.v[0], b.v[0]) + xmul(a.v[1], b.v[1]) +
                      xmul(a.v[2], b.v[2]);
            for (int i = 0; i < 4; i++) {
                vres.v[i] = d;
            }
            break;
        }
        case 17: {
            s3 = src_operand(c, w, 3, slot);
            float d = xmul(a.v[0], b.v[0]) + xmul(a.v[1], b.v[1]) + s3.v[0];
            for (int i = 0; i < 4; i++) {
                vres.v[i] = d;
            }
            break;
        }
        case 18: {                              /* CUBE */
            float x = a.v[2], y = a.v[3], z = a.v[0];
            float ax = fabsf(x), ay = fabsf(y), az = fabsf(z), ma, sc, tc, f;
            if (az >= ax && az >= ay) {
                ma = z; f = z < 0 ? 5 : 4; sc = z < 0 ? -x : x; tc = -y;
            } else if (ay >= ax) {
                ma = y; f = y < 0 ? 3 : 2; sc = x; tc = y < 0 ? -z : z;
            } else {
                ma = x; f = x < 0 ? 1 : 0; sc = x < 0 ? z : -z; tc = -y;
            }
            vres.v[0] = tc; vres.v[1] = sc; vres.v[2] = 2 * ma; vres.v[3] = f;
            break;
        }
        case 19: {
            float m = a.v[0];
            for (int i = 1; i < 4; i++) {
                if (a.v[i] > m) {
                    m = a.v[i];
                }
            }
            for (int i = 0; i < 4; i++) {
                vres.v[i] = m;
            }
            break;
        }
        case 20: case 21: case 22: case 23: {   /* PRED_SET*_PUSH */
            bool t;
            if (vop == 20) {
                t = a.v[3] == 0 && b.v[3] == 0;
            } else if (vop == 21) {
                t = a.v[3] == 0 && b.v[3] != 0;
            } else if (vop == 22) {
                t = a.v[3] == 0 && b.v[3] > 0;
            } else {
                t = a.v[3] == 0 && b.v[3] >= 0;
            }
            c->pred = t;
            float r = t ? 0 : a.v[0] + 1;
            for (int i = 0; i < 4; i++) {
                vres.v[i] = r;
            }
            break;
        }
        case 24: case 25: case 26: case 27: {   /* KILL* */
            bool k = false;
            for (int i = 0; i < 4; i++) {
                k |= vop == 24   ? a.v[i] == b.v[i]
                     : vop == 25 ? a.v[i] > b.v[i]
                     : vop == 26 ? a.v[i] >= b.v[i]
                                 : a.v[i] != b.v[i];
            }
            if (k) {
                c->killed = true;
            }
            for (int i = 0; i < 4; i++) {
                vres.v[i] = k;
            }
            break;
        }
        case 28:                                /* DST */
            vres.v[0] = 1; vres.v[1] = xmul(a.v[1], b.v[1]);
            vres.v[2] = a.v[2]; vres.v[3] = b.v[3];
            break;
        case 29:                                /* MOVA */
            c->a0 = (int)floorf(a.v[3] + 0.5f);
            vres = a;
            break;
        default:
            vres = a;
        }
    }
    if (do_sc) {
        uint32_t swz = w[1] & 0xff;
        Vec4 s = src_operand(c, w, 3, slot);
        float a = s.v[3], b = s.v[0];   /* 'a' = w slot, 'b' = x slot */
        (void)swz;
        switch (sop) {
        case 0:
            sres = a + b;
            break;
        case 1:
            sres = a + c->ps;
            break;
        case 2:
            sres = xmul(a, b);
            break;
        case 3:
            sres = xmul(a, c->ps);
            break;
        case 4:
            sres = (c->ps == -FLT_MAX || isinf(c->ps) || isnan(c->ps) ||
                    isinf(b) || isnan(b) || b <= 0)
                       ? -FLT_MAX
                       : xmul(a, c->ps);
            break;
        case 5:
            sres = a >= b ? a : b;
            break;
        case 6:
            sres = a < b ? a : b;
            break;
        case 7:
            sres = a == 0;
            break;
        case 8:
            sres = a > 0;
            break;
        case 9:
            sres = a >= 0;
            break;
        case 10:
            sres = a != 0;
            break;
        case 11:
            sres = a - floorf(a);
            break;
        case 12:
            sres = truncf(a);
            break;
        case 13:
            sres = floorf(a);
            break;
        case 14:
            sres = exp2f(a);
            break;
        case 15:
            sres = a == 0 ? -FLT_MAX : log2f(a);
            break;
        case 16:
            sres = log2f(a);
            break;
        case 17:
            sres = a == 0 ? FLT_MAX : 1 / a;
            break;
        case 18:
            sres = a == 0 ? 0 : 1 / a;
            break;
        case 19:
            sres = 1 / a;
            break;
        case 20:
            sres = a == 0 ? FLT_MAX : 1 / sqrtf(a);
            break;
        case 21:
            sres = a == 0 ? 0 : 1 / sqrtf(a);
            break;
        case 22:
            sres = 1 / sqrtf(a);
            break;
        case 23:
            c->a0 = (int)floorf(a + 0.5f);
            sres = a;
            break;
        case 24:
            c->a0 = (int)floorf(a);
            sres = a;
            break;
        case 25:
            sres = a - b;
            break;
        case 26:
            sres = a - c->ps;
            break;
        case 27:
            c->pred = a == 0;
            sres = c->pred ? 0 : 1;
            break;
        case 28:
            c->pred = a != 0;
            sres = c->pred ? 0 : 1;
            break;
        case 29:
            c->pred = a > 0;
            sres = c->pred ? 0 : 1;
            break;
        case 30:
            c->pred = a >= 0;
            sres = c->pred ? 0 : 1;
            break;
        case 31:
            sres = a == 1 ? 0 : (a == 0 ? 1 : a);
            c->pred = sres == 0;
            break;
        case 32:
            sres = a - 1;
            c->pred = sres <= 0;
            if (sres < 0) {
                sres = 0;
            }
            c->pred = sres == 0;
            break;
        case 33:
            sres = FLT_MAX;
            c->pred = false;
            break;
        case 34:
            sres = a;
            c->pred = a == 0;
            break;
        case 35:
            if (a == 0) {
                c->killed = true;
            }
            sres = c->killed;
            break;
        case 36:
            if (a > 0) {
                c->killed = true;
            }
            sres = c->killed;
            break;
        case 37:
            if (a >= 0) {
                c->killed = true;
            }
            sres = c->killed;
            break;
        case 38:
            if (a != 0) {
                c->killed = true;
            }
            sres = c->killed;
            break;
        case 39:
            if (a == 1) {
                c->killed = true;
            }
            sres = c->killed;
            break;
        case 40:
            sres = sqrtf(a);
            break;
        case 42: case 43: case 44: case 45: case 46: case 47: {
            /*
             * operand 1: constant src3_reg component 'a';
             * operand 2: temp register built from the swizzle bits
             */
            uint32_t sw = w[1] & 0xff;
            uint32_t s3 = sw & ~0x3cu;
            uint32_t regb = (sop & 1) | (sw & 0x3c) | (((w[2] >> 29) & 1) << 1);
            Vec4 k = read_const(c, w[2] & 0xff);
            float ka = k.v[((s3 >> 6) + 3) & 3];
            if ((w[0] >> 7) & 1) {
                ka = fabsf(ka);
            }
            if ((w[1] >> 24) & 1) {
                ka = -ka;
            }
            float rb = c->r[regb & 0x7f].v[s3 & 3];
            sres = sop <= 43 ? xmul(ka, rb) : sop <= 45 ? ka + rb : ka - rb;
            break;
        }
        case 48:
            sres = sinf(a);
            break;
        case 49:
            sres = cosf(a);
            break;
        case 50:
            sres = c->ps;
            break;
        default:
            sres = a;
            break;
        }
        c->ps = sres;
    }

    if (export) {
        Vec4 *e = &c->exp[vdst & 0x3f];
        for (int i = 0; i < 4; i++) {
            unsigned m = 1u << i;
            if (vmask & m) {
                e->v[i] = (smask & m) ? 1.0f :
                          (vclamp ? clamp01(vres.v[i]) : vres.v[i]);
            } else if (smask & m) {
                e->v[i] = sclamp ? clamp01(sres) : sres;
            } else if (srel) {
                e->v[i] = 0;
            }
        }
    } else {
        if (do_vec && vmask) {
            unsigned d = vrel ? (vdst + c->a0) & 0x7f : vdst;
            write_masked(&c->r[d], &vres, vmask, vclamp);
        }
        if (do_sc && smask) {
            Vec4 sv = { { sres, sres, sres, sres } };
            unsigned d = srel ? (sdst + c->a0) & 0x7f : sdst;
            write_masked(&c->r[d], &sv, smask, sclamp);
        }
    }
}

/* ---- vertex fetch ---- */

static void vfetch(ShaderCtx *c, const uint32_t *w)
{
    XenosGPU *g = c->g;
    unsigned src = (w[0] >> 5) & 0x3f, dst = (w[0] >> 12) & 0x3f;
    unsigned slot = ((w[0] >> 20) & 0x1f) * 3 + ((w[0] >> 25) & 3);
    unsigned srcsel = (w[0] >> 30) & 3;
    unsigned dswz = w[1] & 0xfff, fmt = (w[1] >> 16) & 0x3f;
    bool is_signed = (w[1] >> 12) & 1, unnorm = (w[1] >> 13) & 1;
    int exp_adj = ((int32_t)(w[1] << 2)) >> 26;     /* bits 24..29 signed */
    unsigned stride = w[2] & 0xff;
    int32_t offset = ((int32_t)(w[2] << 1)) >> 9;   /* bits 8..30 signed */
    bool mini = (w[1] >> 30) & 1;
    uint32_t f0, f1;
    if (mini) {
        slot = c->last_slot;                    /* mini fetch: same buffer */
    } else {
        c->last_slot = slot;
    }
    f0 = R(0x4800 + slot * 2);
    f1 = R(0x4800 + slot * 2 + 1);
    uint32_t base = f0 & ~3u;
    unsigned endian = f1 & 3;
    float index = c->r[src & 0x7f].v[srcsel];
    float out[4] = { 0, 0, 0, 1 };
    uint32_t a;
    float scale = ldexpf(1.0f, exp_adj);

    if (stride && !mini) {
        c->last_stride = stride;
    } else {
        stride = c->last_stride;
    }
    a = base + ((uint32_t)(int32_t)index * stride + offset) * 4;

#define NORM(v, bits, sgn)                                                 \
    (unnorm  ? (float)(v)                                                  \
     : (sgn) ? fmaxf((float)(v) / (float)((1 << ((bits) - 1)) - 1), -1.0f) \
             : (float)(v) / (float)((1u << (bits)) - 1))
    switch (fmt) {
    case 36:
        out[0] = u2f(mem32(a, endian));
        break;
    case 37: case 57: case 38: {
        int n = fmt == 37 ? 2 : fmt == 57 ? 3 : 4;
        for (int i = 0; i < n; i++) {
            out[i] = u2f(mem32(a + i * 4, endian));
        }
        break;
    }
    case 6: {                                   /* 8_8_8_8 */
        uint32_t v = mem32(a, endian);
        for (int i = 0; i < 4; i++) {
            uint32_t b = (v >> (i * 8)) & 0xff;
            out[i] = is_signed ? NORM((int8_t)b, 8, 1) : NORM(b, 8, 0);
        }
        break;
    }
    case 7: {                                   /* 2_10_10_10 */
        uint32_t v = mem32(a, endian);
        for (int i = 0; i < 3; i++) {
            uint32_t b = (v >> (i * 10)) & 0x3ff;
            out[i] = is_signed ? NORM(((int32_t)(b << 22)) >> 22, 10, 1)
                               : NORM(b, 10, 0);
        }
        out[3] =
            is_signed ? NORM(((int32_t)v) >> 30, 2, 1) : NORM(v >> 30, 2, 0);
        break;
    }
    case 25: case 26: {                         /* 16_16(_16_16) */
        int n = fmt == 25 ? 2 : 4;
        for (int i = 0; i < n; i++) {
            uint32_t v = mem32(a + (i / 2) * 4, endian);
            uint32_t b = (v >> ((i & 1) * 16)) & 0xffff;
            out[i] = is_signed ? NORM((int16_t)b, 16, 1) : NORM(b, 16, 0);
        }
        break;
    }
    case 31: case 32: {                         /* 16_16(_16_16)_FLOAT */
        int n = fmt == 31 ? 2 : 4;
        for (int i = 0; i < n; i++) {
            uint32_t v = mem32(a + (i / 2) * 4, endian);
            out[i] = half2f((v >> ((i & 1) * 16)) & 0xffff);
        }
        break;
    }
    case 33: case 34: case 35: {                /* 32, 32_32, 32x4 ints */
        int n = fmt - 32;
        n = n == 1 ? 1 : n == 2 ? 2 : 4;
        for (int i = 0; i < n; i++) {
            uint32_t v = mem32(a + i * 4, endian);
            out[i] = is_signed ? (unnorm ? (float)(int32_t)v
                                         : (float)(int32_t)v / 2147483647.0f)
                               : (unnorm ? (float)v : (float)v / 4294967295.0f);
        }
        break;
    }
    default:
        qemu_log_mask(LOG_UNIMP, "xenos: vfetch format %u\n", fmt);
    }
#undef NORM
    for (int i = 0; i < 4; i++) {
        out[i] *= scale;
    }
    Vec4 *d = &c->r[dst & 0x7f];
    for (int i = 0; i < 4; i++) {
        unsigned s = (dswz >> (i * 3)) & 7;
        if (s < 4) {
            d->v[i] = out[s];
        } else if (s == 4) {
            d->v[i] = 0;
        } else if (s == 5) {
            d->v[i] = 1;
        }
    }
}

/* ---- texture fetch ---- */

typedef struct TexInfo {
    uint32_t base, pitch, width, height, fmt, endian, swizzle;
    bool tiled, is_signed;
    unsigned clamp[3];
} TexInfo;

static void tex_info(XenosGPU *g, unsigned slot, TexInfo *t)
{
    const uint32_t *f = &g->regs[0x4800 + slot * 6];
    t->tiled = f[0] >> 31;
    t->pitch = ((f[0] >> 22) & 0x1ff) * 32;
    t->clamp[0] = (f[0] >> 10) & 7;
    t->clamp[1] = (f[0] >> 13) & 7;
    t->clamp[2] = (f[0] >> 16) & 7;
    t->is_signed = ((f[0] >> 2) & 3) == 1;
    t->fmt = f[1] & 0x3f;
    t->endian = (f[1] >> 6) & 3;
    t->base = f[1] & 0xfffff000;
    t->width = (f[2] & 0x1fff) + 1;
    t->height = ((f[2] >> 13) & 0x1fff) + 1;
    t->swizzle = (f[3] >> 1) & 0xfff;
    if (!t->pitch) {
        t->pitch = (t->width + 31) & ~31u;
    }
}

static unsigned fmt_bpp_log2(unsigned fmt, bool *block)
{
    *block = false;
    switch (fmt) {
    case 2: case 8: case 9: return 0;                   /* 8 */
    case 3: case 4: case 5: case 10: case 13: case 15:
    case 24: case 27: case 30: return 1;                /* 16 bpp */
    case 18:
    case 60:
    case 58:
    case 59:
        *block = true;
        return 3; /* DXT1: 8B/blk */
    case 19:
    case 20:
    case 49:
        *block = true;
        return 4; /* DXT2-5: 16B/blk */
    case 26: case 29: case 32: case 34: case 37: return 3;
    case 35: case 38: return 4;
    default: return 2;
    }
}

static void unpack_565(uint16_t c, float *o)
{
    o[0] = ((c >> 11) & 31) / 31.0f;
    o[1] = ((c >> 5) & 63) / 63.0f;
    o[2] = (c & 31) / 31.0f;
}

/* fetch one texel as RGBA (component 0..3 = the format's x,y,z,w) */
static void texel(const TexInfo *t, int x, int y, float *o)
{
    bool block;
    unsigned lb = fmt_bpp_log2(t->fmt, &block);
    uint32_t bx = block ? x / 4 : x, by = block ? y / 4 : y;
    uint32_t bpitch = block ? (t->pitch + 3) / 4 : t->pitch;
    uint32_t idx =
        t->tiled ? tiled_offset(bx, by, bpitch, lb) : by * bpitch + bx;
    uint32_t a = t->base + (idx << lb);

    o[0] = o[1] = o[2] = 0; o[3] = 1;
    switch (t->fmt) {
    case 6: case 14: {                          /* 8_8_8_8 */
        uint32_t v = mem32(a, t->endian);
        for (int i = 0; i < 4; i++) {
            uint32_t b = (v >> (i * 8)) & 0xff;
            o[i] = t->is_signed ? fmaxf((int8_t)b / 127.0f, -1) : b / 255.0f;
        }
        break;
    }
    case 2: case 8: case 9: {                   /* 8 */
        uint32_t v = mem32(a & ~3u, t->endian);
        o[0] = ((v >> ((a & 3) * 8)) & 0xff) / 255.0f;
        break;
    }
    case 10: case 3: case 4: case 5: case 15: case 13: case 24: case 30: {
        uint32_t v = mem32(a & ~3u, t->endian);
        uint16_t h = (v >> ((a & 2) * 8)) & 0xffff;
        switch (t->fmt) {
        case 10:
            o[0] = (h & 0xff) / 255.0f;
            o[1] = (h >> 8) / 255.0f;
            break;
        case 4:
            o[0] = (h & 31) / 31.0f;
            o[1] = ((h >> 5) & 63) / 63.0f;
            o[2] = (h >> 11) / 31.0f;
            break;
        case 3:
            o[0] = (h & 31) / 31.0f;
            o[1] = ((h >> 5) & 31) / 31.0f;
            o[2] = ((h >> 10) & 31) / 31.0f;
            o[3] = h >> 15;
            break;
        case 15:
            for (int i = 0; i < 4; i++) {
                o[i] = ((h >> (i * 4)) & 15) / 15.0f;
            }
            break;
        case 24:
            o[0] = h / 65535.0f;
            break;
        case 30:
            o[0] = half2f(h);
            break;
        default:
            o[0] = (h & 31) / 31.0f;
            o[1] = ((h >> 5) & 31) / 31.0f;
            o[2] = ((h >> 10) & 63) / 63.0f;
            break;
        }
        break;
    }
    case 7: {                                   /* 2_10_10_10 */
        uint32_t v = mem32(a, t->endian);
        for (int i = 0; i < 3; i++) {
            o[i] = ((v >> (i * 10)) & 0x3ff) / 1023.0f;
        }
        o[3] = (v >> 30) / 3.0f;
        break;
    }
    case 32: {                                  /* 16_16_16_16_FLOAT */
        uint32_t v0 = mem32(a, t->endian), v1 = mem32(a + 4, t->endian);
        o[0] = half2f(v0 & 0xffff); o[1] = half2f(v0 >> 16);
        o[2] = half2f(v1 & 0xffff); o[3] = half2f(v1 >> 16);
        break;
    }
    case 31: {
        uint32_t v = mem32(a, t->endian);
        o[0] = half2f(v & 0xffff); o[1] = half2f(v >> 16);
        break;
    }
    case 36:
        o[0] = u2f(mem32(a, t->endian));
        break;
    case 18: case 19: case 20: case 49: {       /* DXT1/3/5, DXN */
        uint32_t cb = a + (t->fmt == 18 ? 0 : 8);
        uint32_t w0 = mem32(cb, t->endian), w1 = mem32(cb + 4, t->endian);
        uint16_t c0 = w0 & 0xffff, c1 = w0 >> 16;
        unsigned sel = (w1 >> (((y & 3) * 4 + (x & 3)) * 2)) & 3;
        float p0[3], p1[3];
        unpack_565(c0, p0); unpack_565(c1, p1);
        if (t->fmt == 49) {
            /* DXN: two BC4 blocks (R in first 8 bytes, G in second) */
            for (int ch = 0; ch < 2; ch++) {
                uint32_t q0 = mem32(a + ch * 8, t->endian),
                         q1 = mem32(a + ch * 8 + 4, t->endian);
                uint64_t bits = ((uint64_t)q1 << 32 | q0) >> 16;
                float e0 = (q0 & 0xff) / 255.0f,
                      e1 = ((q0 >> 8) & 0xff) / 255.0f;
                unsigned k = (bits >> (((y & 3) * 4 + (x & 3)) * 3)) & 7;
                float v;
                if (e0 > e1) {
                    v = k == 0   ? e0
                        : k == 1 ? e1
                                 : ((8 - k) * e0 + (k - 1) * e1) / 7;
                } else {
                    v = k == 0   ? e0
                        : k == 1 ? e1
                        : k == 6 ? 0
                        : k == 7 ? 1
                                 : ((6 - k) * e0 + (k - 1) * e1) / 5;
                }
                o[ch] = v;
            }
            o[2] = 0; o[3] = 1;
            break;
        }
        for (int i = 0; i < 3; i++) {
            float v;
            if (c0 > c1 || t->fmt != 18) {
                v = sel == 0   ? p0[i]
                    : sel == 1 ? p1[i]
                    : sel == 2 ? (2 * p0[i] + p1[i]) / 3
                               : (p0[i] + 2 * p1[i]) / 3;
            } else {
                v = sel == 0 ? p0[i] : sel == 1 ? p1[i] :
                    sel == 2 ? (p0[i] + p1[i]) / 2 : 0;
            }
            o[i] = v;
        }
        o[3] = (t->fmt == 18 && c0 <= c1 && sel == 3) ? 0 : 1;
        if (t->fmt == 19) {
            uint32_t aw = mem32(a + ((y & 3) >= 2 ? 4 : 0), t->endian);
            o[3] = ((aw >> (((y & 1) * 4 + (x & 3)) * 4)) & 15) / 15.0f;
        } else if (t->fmt == 20) {
            uint32_t q0 = mem32(a, t->endian), q1 = mem32(a + 4, t->endian);
            uint64_t bits = ((uint64_t)q1 << 32 | q0) >> 16;
            float e0 = (q0 & 0xff) / 255.0f, e1 = ((q0 >> 8) & 0xff) / 255.0f;
            unsigned k = (bits >> (((y & 3) * 4 + (x & 3)) * 3)) & 7;
            if (e0 > e1) {
                o[3] = k == 0   ? e0
                       : k == 1 ? e1
                                : ((8 - k) * e0 + (k - 1) * e1) / 7;
            } else {
                o[3] = k == 0   ? e0
                       : k == 1 ? e1
                       : k == 6 ? 0
                       : k == 7 ? 1
                                : ((6 - k) * e0 + (k - 1) * e1) / 5;
            }
        }
        break;
    }
    default:
        qemu_log_mask(LOG_UNIMP, "xenos: texture format %u\n", t->fmt);
        o[0] = 1; o[1] = 0; o[2] = 1;
    }
}

static int wrap_coord(int v, int size, unsigned mode)
{
    switch (mode) {
    case 0:                                     /* wrap */
        v %= size;
        return v < 0 ? v + size : v;
    case 1: {                                   /* mirror */
        int p = size * 2;
        v %= p;
        if (v < 0) {
            v += p;
        }
        return v >= size ? p - 1 - v : v;
    }
    default:                                    /* clamp variants */
        return v < 0 ? 0 : v >= size ? size - 1 : v;
    }
}

static void tfetch(ShaderCtx *c, const uint32_t *w)
{
    unsigned src = (w[0] >> 5) & 0x3f, dst = (w[0] >> 12) & 0x3f;
    unsigned slot = (w[0] >> 20) & 0x1f, denorm = (w[0] >> 25) & 1;
    unsigned sswz = (w[0] >> 26) & 0x3f, dswz = w[1] & 0xfff;
    unsigned mag = (w[1] >> 12) & 3;
    int offx = ((int32_t)(w[2] << 11)) >> 27,
        offy = ((int32_t)(w[2] << 6)) >> 27;
    TexInfo t;
    float uv[3], res[4] = { 0, 0, 0, 1 }, comp[4];
    Vec4 *s = &c->r[src & 0x7f];

    tex_info(c->g, slot, &t);
    for (int i = 0; i < 3; i++) {
        uv[i] = s->v[(sswz >> (i * 2)) & 3];
    }
    if (mag == 3) {
        mag = (c->g->regs[0x4800 + slot * 6 + 3] >> 19) & 3;
    }
    float fx = denorm ? uv[0] : uv[0] * t.width;
    float fy = denorm ? uv[1] : uv[1] * t.height;
    fx += offx * 0.5f;
    fy += offy * 0.5f;
    if (mag == 1) {                             /* bilinear */
        float x0 = fx - 0.5f, y0 = fy - 0.5f;
        int ix = (int)floorf(x0), iy = (int)floorf(y0);
        float ax = x0 - ix, ay = y0 - iy, t00[4], t10[4], t01[4], t11[4];
        int xa = wrap_coord(ix, t.width, t.clamp[0]);
        int xb = wrap_coord(ix + 1, t.width, t.clamp[0]);
        int ya = wrap_coord(iy, t.height, t.clamp[1]);
        int yb = wrap_coord(iy + 1, t.height, t.clamp[1]);
        texel(&t, xa, ya, t00); texel(&t, xb, ya, t10);
        texel(&t, xa, yb, t01); texel(&t, xb, yb, t11);
        for (int i = 0; i < 4; i++) {
            comp[i] = (t00[i] * (1 - ax) + t10[i] * ax) * (1 - ay) +
                      (t01[i] * (1 - ax) + t11[i] * ax) * ay;
        }
    } else {
        int ix = wrap_coord((int)floorf(fx), t.width, t.clamp[0]);
        int iy = wrap_coord((int)floorf(fy), t.height, t.clamp[1]);
        texel(&t, ix, iy, comp);
    }
    {
        static int dbg;
        if (xenos_dbg() && dbg < 24) {
            dbg++;
            qemu_log("xenos: tfetch slot %u src r%u (%f %f) fx %f fy %f mag %u "
                     "-> %f %f %f %f fmt %u tiled %d pitch %u %ux%u sw %03x dsw %03x\n",
                     slot, src, uv[0], uv[1], fx, fy, mag, comp[0], comp[1],
                     comp[2], comp[3], t.fmt, t.tiled, t.pitch, t.width,
                     t.height, t.swizzle, dswz);
        }
    }
    /* fetch-constant swizzle, then instruction destination swizzle */
    for (int i = 0; i < 4; i++) {
        unsigned sw = (t.swizzle >> (i * 3)) & 7;
        res[i] = sw < 4 ? comp[sw] : sw == 4 ? 0 : 1;
    }
    Vec4 *d = &c->r[dst & 0x7f];
    for (int i = 0; i < 4; i++) {
        unsigned sw = (dswz >> (i * 3)) & 7;
        if (sw < 4) {
            d->v[i] = res[sw];
        } else if (sw == 4) {
            d->v[i] = 0;
        } else if (sw == 5) {
            d->v[i] = 1;
        }
    }
}

/* ---- control flow ---- */

static void exec_block(ShaderCtx *c, uint32_t addr, unsigned count,
                       uint32_t seq, bool cond_pred, bool pred_cond)
{
    for (unsigned i = 0; i < count; i++) {
        unsigned s = (seq >> (i * 2)) & 3;
        unsigned slot = addr + i;
        const uint32_t *w;
        if ((slot + 1) * 3 > c->ncode) {
            return;
        }
        w = &c->code[slot * 3];
        if (s & 1) {
            unsigned op = w[0] & 0x1f;
            bool psel = (w[1] >> 31) & 1;
            bool pcond = (w[2] >> 31) & 1;
            if (psel && c->pred != pcond) {
                continue;
            }
            if (op == 0) {
                vfetch(c, w);
            } else if (op == 1) {
                tfetch(c, w);
            }
        } else {
            alu(c, w, slot);
        }
    }
}

static bool bool_const(ShaderCtx *c, unsigned idx)
{
    return (c->g->regs[0x4900 + (idx >> 5)] >> (idx & 31)) & 1;
}

static void run_shader(ShaderCtx *c)
{
    unsigned pc = 0, steps = 0;
    unsigned call_stack[8], csp = 0;
    struct { unsigned start, count, i, step, aL_saved; } loops[4];
    int lsp = 0;

    while (steps++ < 4096) {
        unsigned pair = pc / 2, half = pc & 1;
        if (pair * 3 + 2 >= c->ncode) {
            return;
        }
        const uint32_t *w = &c->code[pair * 3];
        uint32_t d0, d1;
        if (!half) {
            d0 = w[0];
            d1 = w[1] & 0xffff;
        } else {
            d0 = (w[1] >> 16) | (w[2] << 16);
            d1 = w[2] >> 16;
        }
        unsigned opc = (d1 >> 12) & 0xf;
        pc++;
        switch (opc) {
        case 0:                                 /* NOP */
            break;
        case 1: case 2: case 3: case 4: case 5: case 6: case 13: case 14: {
            uint32_t addr = d0 & 0xfff, count = (d0 >> 12) & 7;
            uint32_t seq = (d0 >> 16) & 0xfff;
            bool cond = (d1 >> 10) & 1;
            unsigned bool_addr = (d1 >> 2) & 0xff;
            bool run = true;
            if (opc == 3 || opc == 4 || opc == 13 || opc == 14) {
                run = bool_const(c, bool_addr) == cond;
            } else if (opc == 5 || opc == 6) {
                run = c->pred == cond;
            }
            if (run) {
                exec_block(c, addr, count, seq, false, false);
            }
            if (opc == 2 || opc == 4 || opc == 6 || opc == 14) {
                return;                         /* *_END */
            }
            break;
        }
        case 7: {                               /* LOOP_START */
            unsigned id = (d0 >> 16) & 0x1f;
            uint32_t lc = c->g->regs[0x4908 + id];
            unsigned cnt = lc & 0xff;
            if (lsp < 4) {
                loops[lsp].count = cnt;
                loops[lsp].i = 0;
                loops[lsp].start = pc;
                loops[lsp].step = (lc >> 16) & 0xff;
                loops[lsp].aL_saved = c->aL;
                c->aL = (lc >> 8) & 0xff;
                if (cnt == 0) {
                    pc = d0 & 0x1fff;           /* skip past LOOP_END */
                    c->aL = loops[lsp].aL_saved;
                } else {
                    lsp++;
                }
            }
            break;
        }
        case 8:                                 /* LOOP_END */
            if (lsp > 0) {
                int l = lsp - 1;
                loops[l].i++;
                c->aL += (int8_t)loops[l].step;
                if (loops[l].i < loops[l].count) {
                    pc = loops[l].start;
                } else {
                    c->aL = loops[l].aL_saved;
                    lsp--;
                }
            }
            break;
        case 9: case 11: {                      /* COND_CALL / COND_JMP */
            uint32_t target = d0 & 0x1fff;
            bool force = (d0 >> 13) & 1, predj = (d0 >> 14) & 1;
            bool cond = (d1 >> 10) & 1;
            unsigned bool_addr = (d1 >> 2) & 0xff;
            bool take = force || (predj ? c->pred == cond :
                                          bool_const(c, bool_addr) == cond);
            if (take) {
                if (opc == 9 && csp < 8) {
                    call_stack[csp++] = pc;
                }
                pc = target;
            }
            break;
        }
        case 10:                                /* RETURN */
            if (csp) {
                pc = call_stack[--csp];
            } else {
                return;
            }
            break;
        case 12: case 15:                       /* ALLOC, MARK_VS_FETCH_DONE */
            break;
        }
    }
}

/* ------------------------------------------------------------------ */
/* rasteriser                                                          */

#define EDRAM_TILE_W   80
#define EDRAM_TILE_H   16

/* 32-bit EDRAM sample address for (x,y) of a surface */
static uint32_t edram_addr(uint32_t base_tile, uint32_t pitch, int x, int y,
                           bool wide)
{
    uint32_t tiles_x = (pitch + EDRAM_TILE_W - 1) / EDRAM_TILE_W;
    uint32_t tile = base_tile + (y / EDRAM_TILE_H) * tiles_x * (wide ? 2 : 1) +
                    (x / EDRAM_TILE_W) * (wide ? 2 : 1);
    uint32_t in = ((y % EDRAM_TILE_H) * EDRAM_TILE_W + (x % EDRAM_TILE_W)) *
                  (wide ? 2 : 1);
    return (tile * EDRAM_TILE_W * EDRAM_TILE_H + in) % (XENOS_EDRAM_SIZE / 4);
}

/* depth: the 40-sample halves of each tile are swapped (xenos_common.metal) */
static uint32_t edram_daddr(uint32_t base_tile, uint32_t pitch, int x, int y)
{
    int c = x % EDRAM_TILE_W;
    return edram_addr(base_tile, pitch, x - c + (c < 40 ? c + 40 : c - 40), y,
                      false);
}

typedef struct VtxOut {
    float pos[4];           /* screen x, y, z, 1/w */
    float attr[16][4];
} VtxOut;

static unsigned num_interp(XenosGPU *g)
{
    /* SQ_PROGRAM_CNTL: VS_EXPORT_COUNT bits 20..23 (+1) */
    uint32_t pc = R(0x2180);
    unsigned n = ((pc >> 20) & 0xf) + 1;
    return n > 16 ? 16 : n;
}

static void run_vs(XenosGPU *g, uint32_t index, VtxOut *o)
{
    /* hot per-pixel local: skip -ftrivial-auto-var-init zeroing */
    QEMU_UNINITIALIZED ShaderCtx c;

    ctx_init(&c, (R(0x2180) & 0x3f) + 1, false);
    c.g = g;
    c.code = g->vs;
    c.ncode = g->vs_size;
    c.dec = (const SrcDec (*)[3])vs_dec;
    c.r[0].v[0] = (float)index;
    c.exp[62].v[3] = 1;
    run_shader(&c);

    float x = c.exp[62].v[0], y = c.exp[62].v[1], z = c.exp[62].v[2];
    float w = c.exp[62].v[3];
    uint32_t vte = R(0x2206);                   /* PA_CL_VTE_CNTL */
    bool xy_div = !((vte >> 8) & 1), z_div = !((vte >> 9) & 1);
    /* vtx_w0_fmt: 1 = the shader exported W, 0 = it exported 1/W */
    bool w_not_recip = (vte >> 10) & 1;
    float W = w_not_recip ? w : (w != 0 ? 1.0f / w : 1.0f);
    float rw = W != 0 ? 1.0f / W : 1.0f;
    if (xy_div) {
        x *= rw;
        y *= rw;
    }
    if (z_div) {
        z *= rw;
    }
    if (vte & 1) {
        x *= u2f(R(0x210f)); /* x scale */
    }
    if (vte & 2) {
        x += u2f(R(0x2110)); /* x offset */
    }
    if (vte & 4) {
        y *= u2f(R(0x2111));
    }
    if (vte & 8) {
        y += u2f(R(0x2112));
    }
    if (vte & 16) {
        z *= u2f(R(0x2113));
    }
    if (vte & 32) {
        z += u2f(R(0x2114));
    }
    o->pos[0] = x;
    o->pos[1] = y;
    o->pos[2] = z;
    o->pos[3] = rw;
    for (int i = 0; i < 16; i++) {
        memcpy(o->attr[i], c.exp[i].v, sizeof(o->attr[i]));
    }
}

static void color_to_edram(XenosGPU *g, uint32_t fmt, const float *c,
                           uint32_t *dst, bool wide)
{
    switch (fmt) {
    case 0:
    case 1:
    default: { /* 8_8_8_8 (+gamma) */
        uint32_t v = 0;
        for (int i = 0; i < 4; i++) {
            v |= (uint32_t)lrintf(clamp01(c[i]) * 255.0f) << (i * 8);
        }
        dst[0] = v;
        break;
    }
    case 2:
    case 3: { /* 2_10_10_10 (+float) */
        uint32_t v = 0;
        for (int i = 0; i < 3; i++) {
            v |= (uint32_t)lrintf(clamp01(c[i]) * 1023.0f) << (i * 10);
        }
        v |= (uint32_t)lrintf(clamp01(c[3]) * 3.0f) << 30;
        dst[0] = v;
        break;
    }
    case 4:
    case 6: { /* 16_16, 16_16_FLOAT */
        dst[0] = fmt == 6 ? f2half(c[0]) | (uint32_t)f2half(c[1]) << 16 :
                 (uint32_t)lrintf(clamp01(c[0]) * 65535) |
                 (uint32_t)lrintf(clamp01(c[1]) * 65535) << 16;
        break;
    }
    case 15: /* 32_32_FLOAT */
        dst[0] = f2u(c[0]);
        if (wide) {
            dst[1] = f2u(c[1]);
        }
        break;
    case 5:
    case 7: /* 16_16_16_16 (+float) */
        if (fmt == 7) {
            dst[0] = f2half(c[0]) | (uint32_t)f2half(c[1]) << 16;
            if (wide) {
                dst[1] = f2half(c[2]) | (uint32_t)f2half(c[3]) << 16;
            }
        } else {
            dst[0] = (uint32_t)lrintf(clamp01(c[0]) * 65535) |
                     (uint32_t)lrintf(clamp01(c[1]) * 65535) << 16;
            if (wide) {
                dst[1] = (uint32_t)lrintf(clamp01(c[2]) * 65535) |
                         (uint32_t)lrintf(clamp01(c[3]) * 65535) << 16;
            }
        }
        break;
    case 14: /* 32_FLOAT */
        dst[0] = f2u(c[0]);
        break;
    }
}

static void edram_to_color(uint32_t fmt, const uint32_t *src, float *c,
                           bool wide)
{
    switch (fmt) {
    case 0:
    case 1:
    default:
        for (int i = 0; i < 4; i++) {
            c[i] = ((src[0] >> (i * 8)) & 0xff) / 255.0f;
        }
        break;
    case 2:
    case 3:
        for (int i = 0; i < 3; i++) {
            c[i] = ((src[0] >> (i * 10)) & 0x3ff) / 1023.0f;
        }
        c[3] = (src[0] >> 30) / 3.0f;
        break;
    case 4:
    case 6:
        c[0] =
            fmt == 6 ? half2f(src[0] & 0xffff) : (src[0] & 0xffff) / 65535.0f;
        c[1] = fmt == 6 ? half2f(src[0] >> 16) : (src[0] >> 16) / 65535.0f;
        c[2] = 0; c[3] = 1;
        break;
    case 15:
        c[0] = u2f(src[0]); c[1] = wide ? u2f(src[1]) : 0; c[2] = 0; c[3] = 1;
        break;
    case 5:
    case 7:
        if (fmt == 7) {
            c[0] = half2f(src[0] & 0xffff); c[1] = half2f(src[0] >> 16);
            c[2] = wide ? half2f(src[1] & 0xffff) : 0;
            c[3] = wide ? half2f(src[1] >> 16) : 1;
        } else {
            c[0] = (src[0] & 0xffff) / 65535.0f;
            c[1] = (src[0] >> 16) / 65535.0f;
            c[2] = wide ? (src[1] & 0xffff) / 65535.0f : 0;
            c[3] = wide ? (src[1] >> 16) / 65535.0f : 1;
        }
        break;
    case 14:
        c[0] = u2f(src[0]); c[1] = c[2] = 0; c[3] = 1;
        break;
    }
}

static bool fmt_wide(uint32_t fmt)
{
    return fmt == 5 || fmt == 7 || fmt == 15;   /* 64bpp formats */
}

static float blend_factor(unsigned f, const float *src, const float *dst,
                          const float *k, int i)
{
    switch (f) {
    case 0:
        return 0;
    case 1:
        return 1;
    case 4:
        return src[i];
    case 5:
        return 1 - src[i];
    case 6:
        return src[3];
    case 7:
        return 1 - src[3];
    case 8:
        return dst[i];
    case 9:
        return 1 - dst[i];
    case 10:
        return dst[3];
    case 11:
        return 1 - dst[3];
    case 12:
        return k[i];
    case 13:
        return 1 - k[i];
    case 14:
        return k[3];
    case 15:
        return 1 - k[3];
    case 16:
        return fminf(src[3], 1 - dst[3]);
    }
    return 1;
}

static void blend(XenosGPU *g, unsigned rt, const float *src, float *dst)
{
    uint32_t bc = R(rt == 0 ? 0x2201 : 0x2209 + rt - 1);   /* RB_BLENDCONTROL */
    float k[4] = {u2f(R(0x2105)), u2f(R(0x2106)), u2f(R(0x2107)),
                  u2f(R(0x2108))};
    unsigned csrc = bc & 0x1f, cop = (bc >> 5) & 7, cdst = (bc >> 8) & 0x1f;
    unsigned asrc = (bc >> 16) & 0x1f, aop = (bc >> 21) & 7,
             adst = (bc >> 24) & 0x1f;
    float out[4];

    for (int i = 0; i < 4; i++) {
        unsigned fs = i < 3 ? csrc : asrc, fd = i < 3 ? cdst : adst;
        unsigned op = i < 3 ? cop : aop;
        float s = src[i] * blend_factor(fs, src, dst, k, i);
        float d = dst[i] * blend_factor(fd, src, dst, k, i);
        switch (op) {
        case 0:
            out[i] = s + d;
            break;
        case 1:
            out[i] = s - d;
            break;
        case 2:
            out[i] = fminf(src[i], dst[i]);
            break;
        case 3:
            out[i] = fmaxf(src[i], dst[i]);
            break;
        case 4:
            out[i] = d - s;
            break;
        default:
            out[i] = s + d;
        }
    }
    memcpy(dst, out, sizeof(out));
}

static bool depth_test(XenosGPU *g, int x, int y, float z)
{
    uint32_t dc = R(0x2200);                    /* RB_DEPTHCONTROL */
    uint32_t di = R(0x2002);                    /* RB_DEPTH_INFO */
    uint32_t si = R(0x2000);
    bool zen = (dc >> 1) & 1, zw = (dc >> 2) & 1;
    unsigned func = (dc >> 4) & 7;
    uint32_t a, cur, nz;
    bool pass;

    if (!zen) {
        return true;
    }
    a = edram_daddr(di & 0xfff, si & 0x3fff, x, y);
    cur = g->edram[a] >> 8;
    nz = (uint32_t)lrintf(clamp01(z) * 16777215.0f);
    switch (func) {
    case 0:
        pass = false;
        break;
    case 1:
        pass = nz < cur;
        break;
    case 2:
        pass = nz == cur;
        break;
    case 3:
        pass = nz <= cur;
        break;
    case 4:
        pass = nz > cur;
        break;
    case 5:
        pass = nz != cur;
        break;
    case 6:
        pass = nz >= cur;
        break;
    default:
        pass = true;
    }
    if (pass && zw) {
        g->edram[a] = (nz << 8) | (g->edram[a] & 0xff);
    }
    return pass;
}

static void shade_pixel(XenosGPU *g, int x, int y, const VtxOut *const v[3],
                        const float *bary, unsigned ninterp, bool persp)
{
    /* hot per-pixel local: skip -ftrivial-auto-var-init zeroing */
    QEMU_UNINITIALIZED ShaderCtx c;
    float z = 0, wsum = 0, b[3];
    uint32_t si = R(0x2000), pitch = si & 0x3fff;

    for (int i = 0; i < 3; i++) {
        b[i] = persp ? bary[i] * v[i]->pos[3] : bary[i];
        wsum += b[i];
        z += bary[i] * v[i]->pos[2];
    }
    if (wsum != 0) {
        for (int i = 0; i < 3; i++) {
            b[i] /= wsum;
        }
    }
    if (!depth_test(g, x, y, z)) {
        return;
    }
    ctx_init(&c, ((R(0x2180) >> 8) & 0x3f) + 1, true);
    c.g = g;
    c.pixel = true;
    c.code = g->ps;
    c.ncode = g->ps_size;
    c.dec = (const SrcDec (*)[3])ps_dec;
    for (unsigned k = 0; k < ninterp; k++) {
        for (int i = 0; i < 4; i++) {
            c.r[k].v[i] = b[0] * v[0]->attr[k][i] + b[1] * v[1]->attr[k][i] +
                          b[2] * v[2]->attr[k][i];
        }
    }
    if ((R(0x2180) >> 18) & 1) {
        /*
         * SQ_PROGRAM_CNTL.param_gen: pixel position in the register named
         * by SQ_CONTEXT_MISC.param_gen_pos
         */
        unsigned reg = (R(0x2181) >> 8) & 0x7f;
        c.r[reg].v[0] = x + ((R(0x2302) & 1) ? 0.5f : 0.0f);
        c.r[reg].v[1] = y + ((R(0x2302) & 1) ? 0.5f : 0.0f);
        c.r[reg].v[2] = 0;
        c.r[reg].v[3] = 0;
    }
    run_shader(&c);
    if (c.killed) {
        g->killed++;
        return;
    }
    if (c.exp[0].v[0] != 0 || c.exp[0].v[1] != 0 || c.exp[0].v[2] != 0) {
        g->colored++;
    }
    {
        /* RB_COLORCONTROL alpha test against RB_ALPHA_REF */
        uint32_t cc = R(0x2202);
        if (cc & 8) {
            float a = c.exp[0].v[3], ref = u2f(R(0x210e));
            bool pass;
            switch (cc & 7) {
            case 0:
                pass = false;
                break;
            case 1:
                pass = a < ref;
                break;
            case 2:
                pass = a == ref;
                break;
            case 3:
                pass = a <= ref;
                break;
            case 4:
                pass = a > ref;
                break;
            case 5:
                pass = a != ref;
                break;
            case 6:
                pass = a >= ref;
                break;
            default:
                pass = true;
            }
            if (!pass) {
                return;
            }
        }
    }
    if ((R(0x2208) & 7) == 5) {
        return;                                 /* depth-only pass */
    }
    /* write colour targets 0..3 */
    for (unsigned rt = 0; rt < 4; rt++) {
        static const uint16_t ci_reg[4] = { 0x2001, 0x2003, 0x2004, 0x2005 };
        uint32_t ci = R(ci_reg[rt]);
        uint32_t mask = (R(0x2104) >> (rt * 4)) & 0xf;
        if (!mask || (rt > 0 && !ci)) {
            continue;
        }
        uint32_t fmt = (ci >> 16) & 0xf;
        bool wide = fmt_wide(fmt);
        uint32_t a = edram_addr(ci & 0xfff, pitch, x, y, wide);
        float dst[4], src[4];
        memcpy(src, c.exp[rt].v, sizeof(src));
        edram_to_color(fmt, &g->edram[a], dst, wide);
        uint32_t bc = R(rt == 0 ? 0x2201 : 0x2209 + rt - 1);
        if (bc != 0x00010001) {                    /* not src*1 + dst*0 */
            blend(g, rt, src, dst);
        } else {
            memcpy(dst, src, sizeof(dst));
        }
        float old[4];
        edram_to_color(fmt, &g->edram[a], old, wide);
        for (int i = 0; i < 4; i++) {
            if (!(mask & (1 << i))) {
                dst[i] = old[i];
            }
        }
        uint32_t tmp[2] = {
            g->edram[a], wide ? g->edram[(a + 1) % (XENOS_EDRAM_SIZE / 4)] : 0};
        color_to_edram(g, fmt, dst, tmp, wide);
        g->edram[a] = tmp[0];
        if (wide) {
            g->edram[(a + 1) % (XENOS_EDRAM_SIZE / 4)] = tmp[1];
        }
    }
}

static float edgef(const float *a, const float *b, float px, float py)
{
    float e = (b[0] - a[0]) * (py - a[1]) - (b[1] - a[1]) * (px - a[0]);

    return e;
}

static bool edge_tl(const float *a, const float *b, float area)
{
    float dx = b[0] - a[0], dy = b[1] - a[1];
    if (area < 0) {
        dx = -dx; dy = -dy;
    }
    /*
     * y grows downwards: a top edge is horizontal going left, a left edge
     * goes down
     */
    return (dy == 0 && dx < 0) || dy > 0;
}

typedef struct RasterJob {
    XenosGPU *g;
    const VtxOut *v[3];
    float area, pc;
    int x0, y0, x1, y1, ox, oy;
    unsigned ninterp;
    bool persp;
} RasterJob;

static void raster_rows(const RasterJob *j, int k, int n)
{
    const VtxOut *v0 = j->v[0], *v1 = j->v[1], *v2 = j->v[2];
    float area = j->area;

    /*
     * absolute row ownership: screen row y belongs to thread y mod n, so
     * every pixel is always handled by the same thread, in draw order
     */
    int first = j->y0 + (((k - j->y0) % n) + n) % n;
    for (int y = first; y < j->y1; y += n) {
        for (int x = j->x0; x < j->x1; x++) {
            float px = x + j->pc, py = y + j->pc, bary[3];
            float w0 = edgef(v1->pos, v2->pos, px, py);
            float w1 = edgef(v2->pos, v0->pos, px, py);
            float w2 = edgef(v0->pos, v1->pos, px, py);
            if (area < 0) {
                w0 = -w0; w1 = -w1; w2 = -w2;
            }
            if (w0 < 0 || w1 < 0 || w2 < 0) {
                continue;
            }
            /* top-left rule: on an edge, keep only top/left edges */
            if ((w0 == 0 && !edge_tl(v1->pos, v2->pos, area)) ||
                (w1 == 0 && !edge_tl(v2->pos, v0->pos, area)) ||
                (w2 == 0 && !edge_tl(v0->pos, v1->pos, area))) {
                continue;
            }
            if (area < 0) {
                w0 = -w0; w1 = -w1; w2 = -w2;
            }
            bary[0] = w0 / area; bary[1] = w1 / area; bary[2] = w2 / area;
            if (x + j->ox < 0 || y + j->oy < 0) {
                continue;
            }
            shade_pixel(j->g, x + j->ox, y + j->oy, j->v, bary, j->ninterp,
                        j->persp);
        }
    }
}

/*
 * Worker pool: big triangles are split by row (interleaved) across host
 * threads.  Each pixel belongs to exactly one thread and triangles are
 * still processed in order, so results match the serial path.
 */
#define XENOS_MAX_WORKERS 16
static struct {
    int n;
    QemuThread th[XENOS_MAX_WORKERS];
    QemuSemaphore go[XENOS_MAX_WORKERS], done;
    RasterJob *jobs;                /* triangles of the current draw */
    VtxOut *corners;                /* storage for rect-list corners */
    unsigned njobs, cap;
    uint64_t area;
} pool;

static void run_jobs(int k, int n)
{
    for (unsigned i = 0; i < pool.njobs; i++) {
        raster_rows(&pool.jobs[i], k, n);
    }
}

static void *raster_worker(void *opaque)
{
    int k = (intptr_t)opaque;

    for (;;) {
        qemu_sem_wait(&pool.go[k]);
        run_jobs(k + 1, pool.n + 1);
        qemu_sem_post(&pool.done);
    }
    return NULL;
}

/* rasterise all queued triangles of a draw, rows split across threads */
static void flush_jobs(void)
{
    if (!pool.njobs) {
        return;
    }
    if (pool.n == 0 || pool.area < 4096) {
        run_jobs(0, 1);
    } else {
        for (int k = 0; k < pool.n; k++) {
            qemu_sem_post(&pool.go[k]);
        }
        run_jobs(0, pool.n + 1);
        for (int k = 0; k < pool.n; k++) {
            qemu_sem_wait(&pool.done);
        }
    }
    pool.njobs = 0;
    pool.area = 0;
}

static void pool_start(void)
{
    long cpus = sysconf(_SC_NPROCESSORS_ONLN);
    const char *e = getenv("X360_GPU_THREADS");

    pool.n = e ? atoi(e) : (int)MIN(MAX(cpus - 2, 0), XENOS_MAX_WORKERS);
    pool.n = MIN(MAX(pool.n, 0), XENOS_MAX_WORKERS);
    qemu_sem_init(&pool.done, 0);
    for (intptr_t k = 0; k < pool.n; k++) {
        qemu_sem_init(&pool.go[k], 0);
        qemu_thread_create(&pool.th[k], "xenos-raster", raster_worker,
                           (void *)k, QEMU_THREAD_DETACHED);
    }
}

static void raster_tri(XenosGPU *g, const VtxOut *v0, const VtxOut *v1,
                       const VtxOut *v2, unsigned ninterp)
{
    RasterJob j = { .g = g, .v = { v0, v1, v2 }, .ninterp = ninterp };
    uint32_t tl = R(0x2081), br = R(0x2082);   /* window scissor */
    uint32_t woff = R(0x2080);                  /* PA_SC_WINDOW_OFFSET */

    j.area = edgef(v0->pos, v1->pos, v2->pos[0], v2->pos[1]);
    j.ox = ((int32_t)(woff << 17)) >> 17;
    j.oy = ((int32_t)(woff << 1)) >> 17;
    j.persp = true;                     /* 1/W interpolation; W = 1 for 2D */
    /* PA_SU_VTX_CNTL.pix_center: 0 = D3D (centres on integers), 1 = +0.5 */
    j.pc = (R(0x2302) & 1) ? 0.5f : 0.0f;
    if (j.area == 0 || !isfinite(j.area)) {
        return;
    }
    {
        uint32_t mode = R(0x2205);              /* PA_SU_SC_MODE_CNTL cull */
        bool cull_front = mode & 1, cull_back = (mode >> 1) & 1;
        bool ccw_front = !((mode >> 2) & 1);
        bool front = ccw_front ? j.area < 0 : j.area > 0;
        if ((front && cull_front) || (!front && cull_back)) {
            return;
        }
        if (!((mode >> 16) & 1)) {              /* window offset disabled */
            j.ox = j.oy = 0;
        }
    }
    /*
     * bounds and scissor in screen space; the window offset only moves
     * the EDRAM destination
     */
    float minx = fminf(fminf(v0->pos[0], v1->pos[0]), v2->pos[0]);
    float maxx = fmaxf(fmaxf(v0->pos[0], v1->pos[0]), v2->pos[0]);
    float miny = fminf(fminf(v0->pos[1], v1->pos[1]), v2->pos[1]);
    float maxy = fmaxf(fmaxf(v0->pos[1], v1->pos[1]), v2->pos[1]);
    j.x0 = MAX((int)floorf(minx), (int)(tl & 0x7fff));
    j.y0 = MAX((int)floorf(miny), (int)((tl >> 16) & 0x7fff));
    j.x1 = MIN(MIN((int)ceilf(maxx), (int)(br & 0x7fff)), 8192);
    j.y1 = MIN(MIN((int)ceilf(maxy), (int)((br >> 16) & 0x7fff)), 8192);
    if (j.x1 <= j.x0 || j.y1 <= j.y0) {
        return;
    }
    g->pixels += (uint64_t)(j.x1 - j.x0) * (j.y1 - j.y0) / 2;
    if (pool.njobs == pool.cap) {
        pool.cap = pool.cap ? pool.cap * 2 : 1024;
        pool.jobs = g_renew(RasterJob, pool.jobs, pool.cap);
    }
    pool.jobs[pool.njobs++] = j;
    pool.area += (uint64_t)(j.x1 - j.x0) * (j.y1 - j.y0);
}

/* ------------------------------------------------------------------ */
/* resolve: EDRAM -> memory                                            */

static void do_resolve(XenosGPU *g, int rx0, int ry0, int rx1, int ry1)
{
    uint32_t cc = R(0x2318);                    /* RB_COPY_CONTROL */
    uint32_t dbase = R(0x2319);
    uint32_t dpitch = R(0x231a) & 0x3fff, dheight = (R(0x231a) >> 16) & 0x3fff;
    uint32_t dinfo = R(0x231b);
    uint32_t si = R(0x2000), pitch = si & 0x3fff;
    unsigned src_sel = cc & 7, cmd = (cc >> 20) & 3;
    bool clear_color = (cc >> 8) & 1, clear_depth = (cc >> 9) & 1;
    unsigned dendian = dinfo & 7, dfmt = (dinfo >> 7) & 0x3f;
    bool dswap = (dinfo >> 24) & 1;
    uint32_t ci = R(src_sel == 0 ? 0x2001 : src_sel == 1 ? 0x2003 :
                    src_sel == 2 ? 0x2004 : src_sel == 3 ? 0x2005 : 0x2002);
    uint32_t sfmt = (ci >> 16) & 0xf;
    bool wide = src_sel < 4 && fmt_wide(sfmt);
    uint32_t woff = R(0x231c);                  /* RB_COPY_DEST_PIXEL_OFFSET */
    /*
     * 0x231c is not a destination offset (the guest keeps 0xfff there);
     * banded resolves move RB_COPY_DEST_BASE instead
     */
    int dox = 0, doy = 0;

    g->resolves++;
    unsigned dbg_written = 0, dbg_nz = 0;
    if (xenos_dbg()) {
        uint32_t tb = R(0x4801) & 0xfffff000;
        qemu_log("xenos: tex %08x:", tb);
        for (int i = 0; i < 128; i++) {
            uint32_t v = ldl_be_phys(&address_space_memory, tb + i * 4);
            if (v) {
                qemu_log(" [%x]=%08x", i * 4, v);
            }
        }
        qemu_log("\n");
        qemu_log(
            "xenos: resolve %d,%d-%d,%d cc %08x dst %08x pitch %08x info %08x "
            "ci %08x si %08x\n",
            rx0, ry0, rx1, ry1, cc, dbase, R(0x231a), dinfo, ci, si);
    }
    if (cmd != 3 && dbase) {
        bool block;
        unsigned lb = fmt_bpp_log2(dfmt, &block);
        for (int y = ry0; y < ry1; y++) {
            for (int x = rx0; x < rx1; x++) {
                /*
                 * the destination base is aligned down to a 32x32 tile;
                 * keep the rectangle's offset inside that tile
                 */
                int dx = x - (rx0 & ~31) + dox, dy = y - (ry0 & ~31) + doy;
                float c[4];
                if (dx < 0 || dy < 0 || (dpitch && dx >= (int)dpitch) ||
                    (dheight && dy >= (int)dheight)) {
                    continue;
                }
                uint32_t a = src_sel >= 4
                                 ? edram_daddr(ci & 0xfff, pitch, x, y)
                                 : edram_addr(ci & 0xfff, pitch, x, y, wide);
                if (src_sel >= 4) {             /* depth */
                    c[0] = (g->edram[a] >> 8) / 16777215.0f;
                    c[1] = c[2] = 0; c[3] = 1;
                } else {
                    edram_to_color(sfmt, &g->edram[a], c, wide);
                }
                if (dswap) {
                    float t = c[0]; c[0] = c[2]; c[2] = t;
                }
                uint32_t idx = tiled_offset(dx, dy, dpitch ? dpitch : 32, lb);
                uint32_t addr = dbase + (idx << lb);
                switch (dfmt) {
                case 6:
                default: {
                    uint32_t v = 0;
                    for (int i = 0; i < 4; i++) {
                        v |= (uint32_t)lrintf(clamp01(c[i]) * 255.0f)
                             << (i * 8);
                    }
                    dbg_written++;
                    dbg_nz += v != 0;
                    wmem32(addr, dendian, v);
                    break;
                }
                case 7: {
                    uint32_t v = 0;
                    for (int i = 0; i < 3; i++) {
                        v |= (uint32_t)lrintf(clamp01(c[i]) * 1023.0f)
                             << (i * 10);
                    }
                    v |= (uint32_t)lrintf(clamp01(c[3]) * 3.0f) << 30;
                    wmem32(addr, dendian, v);
                    break;
                }
                case 32:
                    wmem32(addr, dendian,
                           f2half(c[0]) | (uint32_t)f2half(c[1]) << 16);
                    wmem32(addr + 4, dendian,
                           f2half(c[2]) | (uint32_t)f2half(c[3]) << 16);
                    break;
                case 36:
                    wmem32(addr, dendian, f2u(c[0]));
                    break;
                }
            }
        }
    }
    if (xenos_dbg()) {
        unsigned nz = 0, tot = 0;
        for (int y = ry0; y < ry1; y += 7) {
            for (int x = rx0; x < rx1; x += 7) {
                uint32_t a = edram_addr(ci & 0xfff, pitch, x, y, wide);
                nz += g->edram[a] != 0; tot++;
            }
        }
        qemu_log("xenos: resolve src nonzero %u/%u written %u nz %u woff %08x "
                 "cmd %u fmt %u\n", nz, tot, dbg_written, dbg_nz, woff, cmd,
                 dfmt);
    }
    if (xenos_dbg() && dbase && 0) {
        qemu_log("xenos: out %08x:", dbase);
        for (int i = 0; i < 256; i++) {
            uint32_t v = ldl_be_phys(&address_space_memory, dbase + i * 4);
            if (v) {
                qemu_log(" [%x]=%08x", i * 4, v);
            }
        }
        qemu_log("\n");
    }
    if (clear_color || clear_depth) {
        uint32_t cc_hi = R(0x231e), cc_lo = R(0x231f); /* RB_COLOR_CLEAR(_LO) */
        uint32_t dcl = R(0x231d);                        /* RB_DEPTH_CLEAR */
        uint32_t di = R(0x2002);
        for (int y = ry0; y < ry1; y++) {
            for (int x = rx0; x < rx1; x++) {
                if (clear_color && src_sel < 4) {
                    uint32_t a = edram_addr(ci & 0xfff, pitch, x, y, wide);
                    g->edram[a] = cc_lo;
                    if (wide) {
                        g->edram[(a + 1) % (XENOS_EDRAM_SIZE / 4)] = cc_hi;
                    }
                }
                if (clear_depth) {
                    uint32_t a = edram_daddr(di & 0xfff, pitch, x, y);
                    g->edram[a] = dcl;
                }
            }
        }
    }
}

/* ------------------------------------------------------------------ */
/* draw entry                                                          */

static void xenos_draw_(XenosGPU *g, uint32_t initiator, const uint32_t *imm,
                        unsigned nimm, uint32_t index_base,
                        uint32_t index_info);

void xenos_draw(XenosGPU *g, uint32_t initiator, const uint32_t *imm,
                unsigned nimm, uint32_t index_base, uint32_t index_info)
{
    int64_t t0 = get_clock();
    xenos_capture_draw(g, initiator, imm, nimm, index_base, index_info);
    xenos_draw_(g, initiator, imm, nimm, index_base, index_info);
    g->draw_ns += get_clock() - t0;
}

static void xenos_draw_(XenosGPU *g, uint32_t initiator, const uint32_t *imm,
                        unsigned nimm, uint32_t index_base, uint32_t index_info)
{
    unsigned prim = initiator & 0x3f, srcsel = (initiator >> 6) & 3;
    bool idx32 = (initiator >> 11) & 1;
    unsigned count = initiator >> 16;
    unsigned edram_mode = R(0x2208) & 7;        /* RB_MODECONTROL */
    unsigned ninterp = num_interp(g);
    VtxOut *vo;

    g->draws++;
    if (CGETENV("X360_GPUSTAT")) {   /* census of draw states */
        static GHashTable *h;
        char key[160];
        if (!h) {
            h = g_hash_table_new_full(g_str_hash, g_str_equal, g_free, NULL);
        }
        snprintf(key, sizeof(key),
                 "prim %u src %u mode %u surf %08x ci %08x di %08x dc %08x cc "
                 "%08x bc %08x vte %03x sc %08x cl %08x ms %08x",
                 prim, srcsel, edram_mode, R(0x2000) & 0x30000,
                 R(0x2001) & 0xfff0000, R(0x2002) & 0x10000, R(0x2200),
                 R(0x2202) & 0x1f, R(0x2201), R(0x2206), R(0x2205) & 0x1b0007,
                 R(0x2204) & 0x90000, R(0x2104));
        if (!g_hash_table_contains(h, key)) {
            g_hash_table_add(h, g_strdup(key));
            fprintf(stderr, "GPUSTAT %s\n", key);
        }
    }
    refresh_decode(g);
    if (CGETENV("X360_SHDUMP")) {    /* dump each unique shader */
        static GHashTable *seen;
        const char *dir = CGETENV("X360_SHDUMP");
        if (!seen) {
            seen = g_hash_table_new_full(g_str_hash, g_str_equal, g_free, NULL);
        }
        for (int k = 0; k < 2; k++) {
            const uint32_t *c = k ? g->ps : g->vs;
            unsigned n = k ? g->ps_size : g->vs_size;
            uint32_t h = 2166136261u;
            for (unsigned i = 0; i < n; i++) {
                h = (h ^ c[i]) * 16777619u;
            }
            char *name =
                g_strdup_printf("%s/%s_%08x.bin", dir, k ? "ps" : "vs", h);
            if (!g_hash_table_contains(seen, name)) {
                g_file_set_contents(name, (const char *)c, n * 4, NULL);
                g_hash_table_add(seen, name);
            } else {
                g_free(name);
            }
        }
    }
    if (xenos_dbg() && g->draws < 40 && prim != 1) {
        qemu_log("xenos: vs:");
        for (unsigned i = 0; i < g->vs_size; i++) {
            qemu_log(" %08x", g->vs[i]);
        }
        qemu_log("\nxenos: ps:");
        for (unsigned i = 0; i < g->ps_size; i++) {
            qemu_log(" %08x", g->ps[i]);
        }
        qemu_log("\n");
    }
    if (xenos_dbg()) {
        qemu_log("xenos: draw init %08x mode %u px %" PRIu64
                 " woff %08x scis %08x %08x "
                 "mode %08x vte %08x sscis %08x %08x\n",
                 initiator, edram_mode, g->pixels, R(0x2080), R(0x2081),
                 R(0x2082), R(0x2205), R(0x2206), R(0x200e), R(0x200f));
    }
    if (edram_mode == 6) {
        /*
         * copy (resolve): the rectangle is drawn as a rect list; run the
         * (pass-through) vertex shader for its three corners
         */
        float xs[3], ys[3];
        VtxOut q[3];
        for (int i = 0; i < 3; i++) {
            run_vs(g, i, &q[i]);
            xs[i] = q[i].pos[0]; ys[i] = q[i].pos[1];
        }
        float minx = fminf(fminf(xs[0], xs[1]), xs[2]);
        float maxx = fmaxf(fmaxf(xs[0], xs[1]), xs[2]);
        float miny = fminf(fminf(ys[0], ys[1]), ys[2]);
        float maxy = fmaxf(fmaxf(ys[0], ys[1]), ys[2]);
        uint32_t woff = R(0x2080);
        int ox = ((int32_t)(woff << 17)) >> 17,
            oy = ((int32_t)(woff << 1)) >> 17;
        if (!((R(0x2205) >> 16) & 1)) {
            ox = oy = 0;
        }
        if (isfinite(minx) && isfinite(maxy)) {
            int rx0 = MAX(0, (int)lrintf(minx) + ox),
                ry0 = MAX(0, (int)lrintf(miny) + oy);
            int rx1 = MIN(8192, (int)lrintf(maxx) + ox),
                ry1 = MIN(8192, (int)lrintf(maxy) + oy);
            xenos_capture_resolve(g, rx0, ry0, rx1, ry1);
            if (xenos_metal_enabled()) {
                xenos_metal_resolve(g, rx0, ry0, rx1, ry1);
            } else {
                do_resolve(g, rx0, ry0, rx1, ry1);
            }
        }
        return;
    }
    if (xenos_metal_enabled()) {
        if (xenos_metal_draw(g, initiator, imm, nimm, index_base, index_info)) {
            return;
        }
        xenos_metal_sync();                     /* software fallback */
        g->sw_draws++;
    }
    if (count == 0 || count > 1 << 20) {
        return;
    }
    vo = g_new0(VtxOut, count + 1 + count / 3 + 1);   /* + rect corners */
    for (unsigned i = 0; i < count; i++) {
        uint32_t idx;
        if (srcsel == 2) {
            idx = i;
        } else if (srcsel == 1) {
            idx = idx32 ? (i < nimm ? imm[i] : 0)
                        : ((i / 2 < nimm)
                               ? (imm[i / 2] >> ((i & 1) * 16)) & 0xffff
                               : 0);
        } else {
            unsigned e = (index_info >> 30) & 3;
            if (idx32) {
                idx = mem32(index_base + i * 4, e);
            } else {
                /* half-word chosen by address: the base may be 2 mod 4 */
                uint32_t a = index_base + i * 2, hi = (a >> 1) & 1;
                uint32_t wv = mem32(a & ~3u, e);
                idx = (wv >> (hi * 16)) & 0xffff;
                if (e == 1 || e == 2) {         /* swapped halves */
                    wv = ldl_be_phys(&address_space_memory,
                                     (a & ~3u) & 0x1fffffff);
                    idx = hi ? wv & 0xffff : wv >> 16;
                }
            }
        }
        idx += R(0x2102);                       /* VGT_INDX_OFFSET */
        run_vs(g, idx, &vo[i]);
    }
    switch (prim) {
    case 4: /* triangle list */
        for (unsigned i = 0; i + 2 < count; i += 3) {
            raster_tri(g, &vo[i], &vo[i + 1], &vo[i + 2], ninterp);
        }
        break;
    case 5: /* fan */
        for (unsigned i = 1; i + 1 < count; i++) {
            raster_tri(g, &vo[0], &vo[i], &vo[i + 1], ninterp);
        }
        break;
    case 6: /* strip */
        for (unsigned i = 0; i + 2 < count; i++) {
            if (i & 1) {
                raster_tri(g, &vo[i + 1], &vo[i], &vo[i + 2], ninterp);
            } else {
                raster_tri(g, &vo[i], &vo[i + 1], &vo[i + 2], ninterp);
            }
        }
        break;
    case 8: /* rectangle list */
        for (unsigned i = 0; i + 2 < count; i += 3) {
            VtxOut *d = &vo[count + 1 + i / 3];
            /*
             * fourth corner: mirror the right-angle vertex across the
             * diagonal (the longest edge), as Xenia does
             */
            float l[3];
            for (int e = 0; e < 3; e++) {
                const float *p0 = vo[i + (e + 1) % 3].pos,
                            *p1 = vo[i + (e + 2) % 3].pos;
                l[e] = (p1[0] - p0[0]) * (p1[0] - p0[0]) +
                       (p1[1] - p0[1]) * (p1[1] - p0[1]);
            }
            int c = (l[0] >= l[1] && l[0] >= l[2]) ? 0 : l[1] >= l[2] ? 1 : 2;
            VtxOut *vc = &vo[i + c], *va = &vo[i + (c + 1) % 3],
                   *vb = &vo[i + (c + 2) % 3];
            for (int k = 0; k < 4; k++) {
                d->pos[k] = va->pos[k] + vb->pos[k] - vc->pos[k];
            }
            for (int a = 0; a < 16; a++) {
                for (int k = 0; k < 4; k++) {
                    d->attr[a][k] =
                        va->attr[a][k] + vb->attr[a][k] - vc->attr[a][k];
                }
            }
            raster_tri(g, vc, va, vb, ninterp);
            raster_tri(g, vb, va, d, ninterp);
        }
        break;
    case 13: /* quad list */
        for (unsigned i = 0; i + 3 < count; i += 4) {
            raster_tri(g, &vo[i], &vo[i + 1], &vo[i + 2], ninterp);
            raster_tri(g, &vo[i], &vo[i + 2], &vo[i + 3], ninterp);
        }
        break;
    default:
        qemu_log_mask(LOG_UNIMP, "xenos: primitive type %u\n", prim);
    }
    flush_jobs();
    g_free(vo);
}

void xenos_set_ram(void *ptr, uint32_t size)
{
    ram_ptr = ptr;
    ram_size = size;
    xenos_capture_set_ram(ptr, size);
}

void xenos_init(XenosGPU *g, uint32_t *regs)
{
    memset(g, 0, sizeof(*g));
    g->regs = regs;
    g->edram = g_malloc0(XENOS_EDRAM_SIZE);
    pool_start();
}

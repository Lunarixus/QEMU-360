/*
 * Xenos shader microcode -> Metal Shading Language.
 *
 * Produces the body of guest_main() for xenos_common.metal: the guest's
 * control flow becomes either straight-line code (shaders without jumps,
 * calls or loops, the common case) or a switch over control-flow indices
 * inside a loop.  ALU, vertex fetch and texture fetch semantics follow
 * Xenia's reference interpreter (shader_interpreter.cc): Direct3D 9
 * multiplication (0 * anything = 0), NaN-propagation of min/max, the
 * scalar operand selection rules, predicate/kill/address-register side
 * effects and export masks.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */

#include "qemu/osdep.h"
#include "xenos_translate.h"

typedef struct Tx {
    GString *s;
    const uint32_t *code;
    unsigned nslots;            /* 96-bit instruction slots */
    bool pixel;
    bool mx;                    /* writes eM#: memory export */
    XenosShaderInfo *info;
} Tx;

/* host texture binding for (slot, filter), -1 if none */
static int tex_binding(Tx *t, unsigned slot, unsigned filter)
{
    if (!t->info || !t->info->hw_tex) {
        return -1;
    }
    for (unsigned k = 0; k < t->info->ntex; k++) {
        if (t->info->tex_slot[k] == slot && t->info->tex_filter[k] == filter) {
            return k;
        }
    }
    return -1;
}

#define OUT(...) g_string_append_printf(t->s, __VA_ARGS__)

static const char comp[] = "xyzw";

/* ------------------------------------------------------------------ */
/* operands                                                            */

/* ALU source n (1..3) as a float4 expression */
static void alu_src(Tx *t, GString *o, const uint32_t *w, int n)
{
    unsigned reg, swz, neg, sel;
    bool c0rel = (w[1] >> 31) & 1, c1rel = (w[1] >> 30) & 1;
    bool a0rel = (w[1] >> 29) & 1, abs_c = (w[0] >> 7) & 1;
    bool sel1 = (w[2] >> 31) & 1, sel2 = (w[2] >> 30) & 1;
    bool addressed;

    switch (n) {
    case 1:
        reg = (w[2] >> 16) & 0xff; swz = (w[1] >> 16) & 0xff;
        neg = (w[1] >> 26) & 1; sel = sel1;
        addressed = c0rel;
        break;
    case 2:
        reg = (w[2] >> 8) & 0xff; swz = (w[1] >> 8) & 0xff;
        neg = (w[1] >> 25) & 1; sel = sel2;
        addressed = sel1 ? c0rel : c1rel;
        break;
    default:
        reg = w[2] & 0xff; swz = w[1] & 0xff;
        neg = (w[1] >> 24) & 1; sel = (w[2] >> 29) & 1;
        addressed = (sel1 && sel2) ? c0rel : c1rel;
        break;
    }
    GString *b = g_string_new(NULL);
    if (sel) {
        if (reg & 0x40) {
            g_string_printf(b, "r[(%u + aL) & 127]", reg & 0x3f);
        } else {
            g_string_printf(b, "r[%u]", reg & 0x3f);
        }
        if (reg & 0x80) {
            g_string_prepend(b, "fabs(");
            g_string_append(b, ")");
        }
    } else {
        if (addressed) {
            g_string_printf(b, "xconst(st, %s, %u + %s)",
                            t->pixel ? "true" : "false", reg,
                            a0rel ? "a0" : "aL");
        } else {
            g_string_printf(b, "xconst(st, %s, %u)",
                            t->pixel ? "true" : "false", reg);
        }
        if (abs_c) {
            g_string_prepend(b, "fabs(");
            g_string_append(b, ")");
        }
    }
    g_string_append(o, neg ? "-(" : "(");
    g_string_append(o, b->str);
    g_string_append_printf(o, ").");
    for (int i = 0; i < 4; i++) {
        g_string_append_c(o, comp[(((swz >> (i * 2)) & 3) + i) & 3]);
    }
    g_string_free(b, true);
}

static void dest_ref(GString *o, unsigned reg, bool rel)
{
    if (rel) {
        g_string_append_printf(o, "r[(%u + aL) & 127]", reg & 0x3f);
    } else {
        g_string_append_printf(o, "r[%u]", reg & 0x3f);
    }
}

/* ------------------------------------------------------------------ */
/* ALU                                                                 */

static int vec_operands(unsigned vop)
{
    return (vop == 11 || vop == 12 || vop == 13 || vop == 14 || vop == 17) ? 3
                                                                           : 2;
}

static void emit_export(Tx *t, unsigned dst, unsigned mask_v, unsigned mask_s,
                        unsigned mask_1, unsigned mask_0)
{
    unsigned all = mask_v | mask_s | mask_1 | mask_0;
    const char *target = NULL;
    char buf[32];

    if (!all) {
        return;
    }
    if (t->pixel) {
        if (dst < 4) {
            snprintf(buf, sizeof(buf), "io.o[%u]", dst);
            target = buf;
            t->info->written |= 1u << dst;
            OUT("io.written |= %uu;\n", 1u << dst);
        } else if (dst == 61) {
            if (all & 1) {
                t->info->zexport = true;
                OUT("io.depth = %s; io.written |= 65536u;\n",
                    (mask_v & 1) ? "vr.x" : (mask_s & 1) ? "sr" :
                    (mask_1 & 1) ? "1.0f" : "0.0f");
            }
            return;
        }
    }
    if (t->mx && dst == 32) {
        target = "mx.ea";                       /* export address */
    } else if (t->mx && dst >= 33 && dst <= 37) {
        snprintf(buf, sizeof(buf), "mx.em[%u]", dst - 33);
        target = buf;
        OUT("mx.w |= %uu;\n", 1u << (dst - 33));
    } else if (!t->pixel) {
        if (dst < 16) {
            snprintf(buf, sizeof(buf), "io.o[%u]", dst);
            target = buf;
            OUT("io.written |= %uu;\n", 1u << dst);
        } else if (dst == 62) {
            target = "io.pos";
        } else if (dst == 63) {
            target = "io.misc";
        }
    }
    if (!target) {
        if (getenv("X360_EXPLOG")) {
            fprintf(stderr, "xenos: dropped export dst %u (%s)\n", dst,
                    t->pixel ? "ps" : "vs");
        }
        return;
    }
    for (int i = 0; i < 4; i++) {
        unsigned b = 1u << i;
        if (mask_v & b) {
            OUT("%s.%c = vr.%c;\n", target, comp[i], comp[i]);
        } else if (mask_s & b) {
            OUT("%s.%c = sr;\n", target, comp[i]);
        } else if (mask_1 & b) {
            OUT("%s.%c = 1.0f;\n", target, comp[i]);
        } else if (mask_0 & b) {
            OUT("%s.%c = 0.0f;\n", target, comp[i]);
        }
    }
}

static void emit_alu(Tx *t, const uint32_t *w)
{
    unsigned vdst = w[0] & 0x3f, sdst = (w[0] >> 8) & 0x3f;
    bool vrel = (w[0] >> 6) & 1, srel = (w[0] >> 14) & 1;
    bool exp = (w[0] >> 15) & 1;
    unsigned vmask = (w[0] >> 16) & 0xf, smask = (w[0] >> 20) & 0xf;
    bool vclamp = (w[0] >> 24) & 1, sclamp = (w[0] >> 25) & 1;
    unsigned sop = (w[0] >> 26) & 0x3f, vop = (w[2] >> 24) & 0x1f;
    bool predicated = (w[1] >> 28) & 1, pcond = (w[1] >> 27) & 1;
    unsigned vres_mask = exp ? vmask & ~smask : vmask;
    unsigned sres_mask = exp ? smask & ~vmask : smask;
    bool vstate = (vop >= 20 && vop <= 27) || vop == 29;
    bool do_vec = vres_mask || vstate;
    int nops = vec_operands(vop);
    GString *e = g_string_new(NULL);

    OUT("{\n");
    if (predicated) {
        OUT("if (p == %s) {\n", pcond ? "true" : "false");
    }

    /* vector op */
    OUT("float4 vr = float4(0.0f);\n");
    if (do_vec) {
        for (int n = 1; n <= nops; n++) {
            g_string_truncate(e, 0);
            alu_src(t, e, w, n);
            OUT("float4 s%d = %s;\n", n, e->str);
        }
        switch (vop) {
        case 0:
            OUT("vr = s1 + s2;\n");
            break;
        case 1:
            OUT("vr = xmul4(s1, s2);\n");
            break;
        case 2:
            OUT("vr = xmax4(s1, s2);\n");
            break;
        case 3:
            OUT("vr = xmin4(s1, s2);\n");
            break;
        case 4:
            OUT("vr = float4(s1 == s2);\n");
            break;
        case 5:
            OUT("vr = float4(s1 > s2);\n");
            break;
        case 6:
            OUT("vr = float4(s1 >= s2);\n");
            break;
        case 7:
            OUT("vr = float4(s1 != s2);\n");
            break;
        case 8:
            OUT("vr = s1 - floor(s1);\n");
            break;
        case 9:
            OUT("vr = trunc(s1);\n");
            break;
        case 10:
            OUT("vr = floor(s1);\n");
            break;
        case 11:
            OUT("vr = xmul4(s1, s2) + s3;\n");
            break;
        case 12:
            OUT("vr = select(s3, s2, s1 == 0.0f);\n");
            break;
        case 13:
            OUT("vr = select(s3, s2, s1 >= 0.0f);\n");
            break;
        case 14:
            OUT("vr = select(s3, s2, s1 > 0.0f);\n");
            break;
        case 15:
            OUT("vr = float4(((xmul(s1.x, s2.x) + xmul(s1.y, s2.y)) + "
                "xmul(s1.z, s2.z)) + xmul(s1.w, s2.w));\n");
            break;
        case 16:
            OUT("vr = float4((xmul(s1.x, s2.x) + xmul(s1.y, s2.y)) + "
                "xmul(s1.z, s2.z));\n");
            break;
        case 17:
            OUT("vr = float4((xmul(s1.x, s2.x) + xmul(s1.y, s2.y)) + s3.x);\n");
            break;
        case 18:
            OUT("vr = xcube(s1);\n");
            break;
        case 19:
            OUT("vr = float4(xmax4c(s1));\n");
            break;
        case 20: case 21: case 22: case 23: {
            static const char *const cmp[4] = { "== 0.0f", "!= 0.0f", "> 0.0f",
                                                ">= 0.0f" };
            const char *c = cmp[vop - 20];
            OUT("p = s1.w == 0.0f && s2.w %s;\n", c);
            OUT("vr = float4((s1.x == 0.0f && s2.x %s) ? 0.0f : s1.x + "
                "1.0f);\n",
                c);
            break;
        }
        case 24: case 25: case 26: case 27: {
            static const char *const op[4] = { "==", ">", ">=", "!=" };
            t->info->kills |= t->pixel;
            OUT("{ bool k = any(s1 %s s2); vr = float4(k ? 1.0f : 0.0f);%s }\n",
                op[vop - 24], t->pixel ? " if (k) { io.killed = true; }" : "");
            break;
        }
        case 28:
            OUT("vr = float4(1.0f, xmul(s1.y, s2.y), s1.z, s2.w);\n");
            break;
        case 29:
            OUT("a0 = xmova(s1.w, true); vr = xmax4(s1, s2);\n");
            break;
        default:
            OUT("vr = s1;\n");
        }
        if (vclamp) {
            OUT("vr = saturate(vr);\n");
        }
    }

    /* scalar op (always executed: it updates the previous scalar) */
    {
        unsigned swz = w[1] & 0xff;
        bool sel3 = (w[2] >> 29) & 1;
        unsigned reg3 = w[2] & 0xff;
        bool neg3 = (w[1] >> 24) & 1;
        bool two = sop == 0 || sop == 2 || sop == 4 || sop == 5 || sop == 6 ||
                   sop == 23 || sop == 24 || sop == 25;
        bool zero_ops = sop == 33 || sop == 41 || sop >= 50;
        bool const_ops = sop >= 42 && sop <= 47;

        if (const_ops) {
            /* c#.w (src3 constant) and r#.x (temp from the swizzle bits) */
            bool c0rel = (w[1] >> 31) & 1, c1rel = (w[1] >> 30) & 1;
            bool a0rel = (w[1] >> 29) & 1, abs_c = (w[0] >> 7) & 1;
            bool sel1 = (w[2] >> 31) & 1, sel2 = (w[2] >> 30) & 1;
            bool addressed = (sel1 && sel2) ? c0rel : c1rel;
            unsigned treg = (sop & 1) | ((unsigned)sel3 << 1) | (swz & 0x3c);
            unsigned ca = (((swz >> 6) & 3) + 3) & 3;
            unsigned cb = (swz & 3) & 3;
            OUT("float sa = %s%sxconst(st, %s, %u%s%s).%c%s;\n",
                neg3 ? "-" : "", abs_c ? "fabs(" : "",
                t->pixel ? "true" : "false", reg3, addressed ? " + " : "",
                addressed ? (a0rel ? "a0" : "aL") : "", comp[ca],
                abs_c ? ")" : "");
            OUT("float sb = %sr[%u].%c;\n", neg3 ? "-" : "", treg & 0x7f,
                comp[cb]);
        } else if (!zero_ops) {
            g_string_truncate(e, 0);
            /* the src3 operand without its own negate/swizzle handling */
            GString *b = g_string_new(NULL);
            if (sel3) {
                if (reg3 & 0x40) {
                    g_string_printf(b, "r[(%u + aL) & 127]", reg3 & 0x3f);
                } else {
                    g_string_printf(b, "r[%u]", reg3 & 0x3f);
                }
                if (reg3 & 0x80) {
                    g_string_prepend(b, "fabs(");
                    g_string_append(b, ")");
                }
            } else {
                bool c0rel = (w[1] >> 31) & 1, c1rel = (w[1] >> 30) & 1;
                bool a0rel = (w[1] >> 29) & 1, abs_c = (w[0] >> 7) & 1;
                bool sel1 = (w[2] >> 31) & 1, sel2 = (w[2] >> 30) & 1;
                bool addressed = (sel1 && sel2) ? c0rel : c1rel;
                g_string_printf(b, "xconst(st, %s, %u%s%s)",
                                t->pixel ? "true" : "false", reg3,
                                addressed ? " + " : "",
                                addressed ? (a0rel ? "a0" : "aL") : "");
                if (abs_c) {
                    g_string_prepend(b, "fabs(");
                    g_string_append(b, ")");
                }
            }
            unsigned ca = (((swz >> 6) & 3) + 3) & 3;
            unsigned bi = nops == 3 ? 2 : 0;
            unsigned cb = (((swz >> (bi * 2)) & 3) + bi) & 3;
            OUT("float4 s3v = %s;\n", b->str);
            OUT("float sa = %ss3v.%c;\n", neg3 ? "-" : "", comp[ca]);
            if (two) {
                OUT("float sb = %ss3v.%c;\n", neg3 ? "-" : "", comp[cb]);
            }
            g_string_free(b, true);
        }
        switch (sop) {
        case 0:
            OUT("ps = sa + sb;\n");
            break;
        case 1:
            OUT("ps = sa + ps;\n");
            break;
        case 2:
            OUT("ps = xmul(sa, sb);\n");
            break;
        case 3:
            OUT("ps = xmul(sa, ps);\n");
            break;
        case 4:
            OUT("ps = (ps == -FLT_MAX || !isfinite(ps) || !isfinite(sb) || "
                "sb <= 0.0f) ? -FLT_MAX : xmul(sa, ps);\n");
            break;
        case 5:
            OUT("ps = xmax(sa, sb);\n");
            break;
        case 6:
            OUT("ps = xmin(sa, sb);\n");
            break;
        case 7:
            OUT("ps = sa == 0.0f ? 1.0f : 0.0f;\n");
            break;
        case 8:
            OUT("ps = sa > 0.0f ? 1.0f : 0.0f;\n");
            break;
        case 9:
            OUT("ps = sa >= 0.0f ? 1.0f : 0.0f;\n");
            break;
        case 10:
            OUT("ps = sa != 0.0f ? 1.0f : 0.0f;\n");
            break;
        case 11:
            OUT("ps = sa - floor(sa);\n");
            break;
        case 12:
            OUT("ps = trunc(sa);\n");
            break;
        case 13:
            OUT("ps = floor(sa);\n");
            break;
        case 14:
            OUT("ps = exp2(sa);\n");
            break;
        case 15:
            OUT("ps = log2(sa); ps = ps == -INFINITY ? -FLT_MAX : ps;\n");
            break;
        case 16:
            OUT("ps = log2(sa);\n");
            break;
        case 17:
            OUT("ps = clampmax(1.0f / sa, FLT_MAX, -FLT_MAX);\n");
            break;
        case 18:
            OUT("ps = 1.0f / sa; ps = ps == INFINITY ? 0.0f : ps == -INFINITY "
                "? -0.0f : ps;\n");
            break;
        case 19:
            OUT("ps = 1.0f / sa;\n");
            break;
        case 20:
            OUT("ps = clampmax(1.0f / sqrt(sa), FLT_MAX, -FLT_MAX);\n");
            break;
        case 21:
            OUT("ps = 1.0f / sqrt(sa); ps = ps == INFINITY ? 0.0f : ps == "
                "-INFINITY ? -0.0f : ps;\n");
            break;
        case 22:
            OUT("ps = 1.0f / sqrt(sa);\n");
            break;
        case 23:
            OUT("a0 = xmova(sa, true); ps = xmax(sa, sb);\n");
            break;
        case 24:
            OUT("a0 = xmova(sa, false); ps = xmax(sa, sb);\n");
            break;
        case 25:
            OUT("ps = sa - sb;\n");
            break;
        case 26:
            OUT("ps = sa - ps;\n");
            break;
        case 27:
            OUT("p = sa == 0.0f; ps = p ? 0.0f : 1.0f;\n");
            break;
        case 28:
            OUT("p = sa != 0.0f; ps = p ? 0.0f : 1.0f;\n");
            break;
        case 29:
            OUT("p = sa > 0.0f; ps = p ? 0.0f : 1.0f;\n");
            break;
        case 30:
            OUT("p = sa >= 0.0f; ps = p ? 0.0f : 1.0f;\n");
            break;
        case 31:
            OUT("p = sa == 1.0f; ps = p ? 0.0f : (sa == 0.0f ? 1.0f : sa);\n");
            break;
        case 32:
            OUT("{ float nc = sa - 1.0f; p = nc <= 0.0f; ps = p ? 0.0f : nc; "
                "}\n");
            break;
        case 33:
            OUT("p = false; ps = FLT_MAX;\n");
            break;
        case 34:
            OUT("p = sa == 0.0f; ps = p ? 0.0f : sa;\n");
            break;
        case 35: case 36: case 37: case 38: case 39: {
            static const char *const c[5] = {"sa == 0.0f", "sa > 0.0f",
                                             "sa >= 0.0f", "sa != 0.0f",
                                             "sa == 1.0f"};
            t->info->kills |= t->pixel;
            OUT("{ bool k = %s; ps = k ? 1.0f : 0.0f;%s }\n", c[sop - 35],
                t->pixel ? " if (k) { io.killed = true; }" : "");
            break;
        }
        case 40:
            OUT("ps = sqrt(sa);\n");
            break;
        case 42:
        case 43:
            OUT("ps = xmul(sa, sb);\n");
            break;
        case 44:
        case 45:
            OUT("ps = sa + sb;\n");
            break;
        case 46:
        case 47:
            OUT("ps = sa - sb;\n");
            break;
        case 48:
            OUT("ps = sin(sa);\n");
            break;
        case 49:
            OUT("ps = cos(sa);\n");
            break;
        default:
            break; /* retain_prev, invalid */
        }
        OUT("float sr = %s;\n", sclamp ? "saturate(ps)" : "ps");
    }

    /* results */
    if (exp) {
        unsigned m1 = vmask & smask;
        unsigned m0 = srel ? (0xf & ~(vmask | smask)) : 0;
        emit_export(t, vdst, vres_mask, sres_mask, m1, m0);
    } else {
        if (vres_mask) {
            g_string_truncate(e, 0);
            dest_ref(e, vdst, vrel);
            for (int i = 0; i < 4; i++) {
                if (vres_mask & (1u << i)) {
                    OUT("%s.%c = vr.%c;\n", e->str, comp[i], comp[i]);
                }
            }
        }
        if (sres_mask) {
            g_string_truncate(e, 0);
            dest_ref(e, sdst, srel);
            for (int i = 0; i < 4; i++) {
                if (sres_mask & (1u << i)) {
                    OUT("%s.%c = sr;\n", e->str, comp[i]);
                }
            }
        }
    }
    OUT("(void)vr; (void)sr;\n");
    if (predicated) {
        OUT("}\n");
    }
    OUT("}\n");
    g_string_free(e, true);
}

/* ------------------------------------------------------------------ */
/* fetch                                                               */

static void emit_fetch_dest(Tx *t, unsigned dst, bool rel, unsigned dswz,
                            const char *val)
{
    GString *d = g_string_new(NULL);
    dest_ref(d, dst, rel);
    for (int i = 0; i < 4; i++) {
        unsigned s = (dswz >> (i * 3)) & 7;
        if (s < 4) {
            OUT("%s.%c = %s.%c;\n", d->str, comp[i], val, comp[s]);
        } else if (s == 5) {
            OUT("%s.%c = 1.0f;\n", d->str, comp[i]);
        } else if (s != 7) {
            OUT("%s.%c = 0.0f;\n", d->str, comp[i]);
        }
    }
    g_string_free(d, true);
}

static void emit_fetch(Tx *t, const uint32_t *w)
{
    unsigned op = w[0] & 0x1f;
    unsigned src = (w[0] >> 5) & 0x3f, dst = (w[0] >> 12) & 0x3f;
    bool src_rel = (w[0] >> 11) & 1, dst_rel = (w[0] >> 18) & 1;
    bool predicated = (w[1] >> 31) & 1, pcond = (w[2] >> 31) & 1;
    GString *sr = g_string_new(NULL);

    dest_ref(sr, src, src_rel);
    OUT("{\n");
    if (predicated) {
        OUT("if (p == %s) {\n", pcond ? "true" : "false");
    }
    if (op == 0) {                              /* vertex fetch */
        unsigned slot = ((w[0] >> 20) & 0x1f) * 3 + ((w[0] >> 25) & 3);
        unsigned sswz = (w[0] >> 30) & 3;
        unsigned dswz = w[1] & 0xfff, fmt = (w[1] >> 16) & 0x3f;
        bool sgn = (w[1] >> 12) & 1, norm = !((w[1] >> 13) & 1);
        bool nozero = (w[1] >> 14) & 1, rounded = (w[1] >> 15) & 1;
        int exp_adj = ((int32_t)(w[1] << 2)) >> 26;
        bool mini = (w[1] >> 30) & 1;
        unsigned stride = w[2] & 0xff;
        int32_t offset = ((int32_t)(w[2] << 1)) >> 9;
        if (!mini) {
            OUT("vfs = %uu;\n", slot);
            OUT("vfa = int(%uu) * int(floor(%s.%c%s)) + int(reg(st, 0x4800u + "
                "%uu) >> 2);\n",
                stride, sr->str, comp[sswz], rounded ? " + 0.5f" : "",
                slot * 2);
        }
        OUT("float4 f = vfetch(ram, st, vfs, vfa + (%d), %uu, %s, %s, %s, "
            "%d);\n",
            offset, fmt, sgn ? "true" : "false", norm ? "true" : "false",
            nozero ? "true" : "false", exp_adj);
        emit_fetch_dest(t, dst, dst_rel, dswz, "f");
    } else if (op == 1) {                       /* texture fetch */
        unsigned slot = (w[0] >> 20) & 0x1f;
        bool denorm = (w[0] >> 25) & 1;
        unsigned sswz = (w[0] >> 26) & 0x3f, dswz = w[1] & 0xfff;
        unsigned mag = (w[1] >> 12) & 3;
        int offx = ((int32_t)(w[2] << 11)) >> 27,
            offy = ((int32_t)(w[2] << 6)) >> 27;
        int b = tex_binding(t, slot, mag);
        if (b >= 0) {
            OUT("float4 f = tfetch_hw(tex[%d], smp[%d], st, %uu, float3(%s.%c, "
                "%s.%c, %s.%c), %s, %d, %d);\n",
                b, b, slot, sr->str, comp[sswz & 3], sr->str,
                comp[(sswz >> 2) & 3], sr->str, comp[(sswz >> 4) & 3],
                denorm ? "true" : "false", offx, offy);
        } else {
            OUT("float4 f = tfetch(ram, st, %uu, float2(%s.%c, %s.%c), %s, "
                "%uu, %d, %d);\n",
                slot, sr->str, comp[sswz & 3], sr->str, comp[(sswz >> 2) & 3],
                denorm ? "true" : "false", mag, offx, offy);
        }
        emit_fetch_dest(t, dst, dst_rel, dswz, "f");
    } else if (op >= 2 && op <= 5) { /* get border/LOD/gradients/weights */
        OUT("float4 f = float4(0.0f);\n");
        emit_fetch_dest(t, dst, dst_rel, w[1] & 0xfff, "f");
    }
    if (predicated) {
        OUT("}\n");
    }
    OUT("}\n");
    g_string_free(sr, true);
}

/* ------------------------------------------------------------------ */
/* control flow                                                        */

static void cf_decode(const uint32_t *code, unsigned idx, uint32_t *d0,
                      uint32_t *d1)
{
    const uint32_t *w = &code[(idx >> 1) * 3];
    if (idx & 1) {
        *d0 = (w[1] >> 16) | (w[2] << 16);
        *d1 = w[2] >> 16;
    } else {
        *d0 = w[0];
        *d1 = w[1] & 0xffff;
    }
}

static void emit_exec_body(Tx *t, uint32_t d0)
{
    unsigned addr = d0 & 0xfff, count = (d0 >> 12) & 7,
             seq = (d0 >> 16) & 0xfff;
    for (unsigned i = 0; i < count; i++) {
        unsigned slot = addr + i;
        if (slot >= t->nslots) {
            break;
        }
        const uint32_t *w = &t->code[slot * 3];
        if ((seq >> (i * 2)) & 1) {
            emit_fetch(t, w);
        } else {
            emit_alu(t, w);
        }
    }
}

/* highest temporary used, and whether any register is relatively addressed */
static void scan_regs(Tx *t, unsigned ncf, unsigned *max_reg, bool *rel)
{
    *max_reg = 0;
    *rel = false;
    for (unsigned c = 0; c < ncf; c++) {
        uint32_t d0, d1;
        cf_decode(t->code, c, &d0, &d1);
        unsigned opc = (d1 >> 12) & 0xf;
        if (!((opc >= 1 && opc <= 6) || opc == 13 || opc == 14)) {
            continue;
        }
        unsigned addr = d0 & 0xfff, count = (d0 >> 12) & 7,
                 seq = (d0 >> 16) & 0xfff;
        for (unsigned i = 0; i < count && addr + i < t->nslots; i++) {
            const uint32_t *w = &t->code[(addr + i) * 3];
            if ((seq >> (i * 2)) & 1) {
                unsigned src = (w[0] >> 5) & 0x3f, dst = (w[0] >> 12) & 0x3f;
                *max_reg = MAX(*max_reg, MAX(src, dst));
                *rel |= ((w[0] >> 11) & 1) || ((w[0] >> 18) & 1);
            } else {
                bool exp = (w[0] >> 15) & 1;
                if (!exp) {
                    /*
                     * on exports these bits mean something else (the
                     * export register / the constant-0 write mask)
                     */
                    *max_reg = MAX(*max_reg, w[0] & 0x3f);
                    *rel |= (w[0] >> 6) & 1;
                    *max_reg = MAX(*max_reg, (w[0] >> 8) & 0x3f);
                    *rel |= (w[0] >> 14) & 1;
                }
                unsigned regs[3] = {(w[2] >> 16) & 0xff, (w[2] >> 8) & 0xff,
                                    w[2] & 0xff};
                bool sels[3] = {(w[2] >> 31) & 1, (w[2] >> 30) & 1,
                                (w[2] >> 29) & 1};
                for (int k = 0; k < 3; k++) {
                    if (sels[k]) {
                        *max_reg = MAX(*max_reg, regs[k] & 0x3f);
                        *rel |= (regs[k] & 0x40) != 0;
                    }
                }
                /* scalar-constant ops read a temp encoded in the swizzle */
                unsigned sop = (w[0] >> 26) & 0x3f;
                if (sop >= 42 && sop <= 47) {
                    unsigned treg =
                        (sop & 1) | (((w[2] >> 29) & 1) << 1) | (w[1] & 0x3c);
                    *max_reg = MAX(*max_reg, treg);
                }
            }
        }
    }
}

/* collect the (slot, filter) pairs of a pixel shader's texture fetches */
static void scan_textures(Tx *t, unsigned ncf)
{
    XenosShaderInfo *in = t->info;
    in->ntex = 0;
    in->hw_tex = t->pixel;
    for (unsigned c = 0; c < ncf && in->hw_tex; c++) {
        uint32_t d0, d1;
        cf_decode(t->code, c, &d0, &d1);
        unsigned opc = (d1 >> 12) & 0xf;
        if (!((opc >= 1 && opc <= 6) || opc == 13 || opc == 14)) {
            continue;
        }
        unsigned addr = d0 & 0xfff, count = (d0 >> 12) & 7,
                 seq = (d0 >> 16) & 0xfff;
        for (unsigned i = 0; i < count && addr + i < t->nslots; i++) {
            const uint32_t *w = &t->code[(addr + i) * 3];
            if (!((seq >> (i * 2)) & 1) || (w[0] & 0x1f) != 1) {
                continue;
            }
            unsigned slot = (w[0] >> 20) & 0x1f, filt = (w[1] >> 12) & 3;
            bool have = false;
            for (unsigned k = 0; k < in->ntex; k++) {
                have |= in->tex_slot[k] == slot && in->tex_filter[k] == filt;
            }
            if (have) {
                continue;
            }
            if (in->ntex == 16) {
                in->hw_tex = false;             /* too many: memory fetch */
                break;
            }
            in->tex_slot[in->ntex] = slot;
            in->tex_filter[in->ntex] = filt;
            in->ntex++;
        }
    }
    if (!in->hw_tex) {
        in->ntex = 0;
    }
}

/* number of control-flow instructions; *complex: jumps, calls or loops */
static unsigned cf_count(const uint32_t *code, unsigned nslots, bool *complex)
{
    unsigned ncf = 0, min_exec = nslots;

    *complex = false;
    /* control flow occupies the slots before the first exec'd slot */
    for (unsigned c = 0; c / 2 < min_exec && c / 2 < nslots; c++) {
        uint32_t d0, d1;
        cf_decode(code, c, &d0, &d1);
        unsigned opc = (d1 >> 12) & 0xf;
        if ((opc >= 1 && opc <= 6) || opc == 13 || opc == 14) {
            if (((d0 >> 12) & 7) && (d0 & 0xfff) < min_exec) {
                min_exec = d0 & 0xfff;
            }
        } else if (opc >= 7 && opc <= 11) {
            *complex = true;
        }
        ncf = c + 1;
    }
    if (ncf / 2 > min_exec) {
        ncf = min_exec * 2;
    }
    return ncf;
}

/*
 * Memory export: the eM# registers written (bit n = eM<n>) and the float
 * constants holding the streams eA is built from.  The shader validator
 * requires eA to be written by `mad eA, index, scale, c#` with the stream
 * constant as the last operand, which is what is recognised here.
 */
static unsigned scan_memexport(const uint32_t *code, unsigned nslots,
                               unsigned ncf, XenosMemExport *mx)
{
    unsigned em = 0;

    if (mx) {
        mx->nstreams = 0;
    }
    for (unsigned c = 0; c < ncf; c++) {
        uint32_t d0, d1;
        cf_decode(code, c, &d0, &d1);
        unsigned opc = (d1 >> 12) & 0xf;
        if (!((opc >= 1 && opc <= 6) || opc == 13 || opc == 14)) {
            continue;
        }
        unsigned addr = d0 & 0xfff, count = (d0 >> 12) & 7,
                 seq = (d0 >> 16) & 0xfff;
        for (unsigned i = 0; i < count && addr + i < nslots; i++) {
            const uint32_t *w = &code[(addr + i) * 3];
            if (((seq >> (i * 2)) & 1) || !((w[0] >> 15) & 1)) {
                continue;                       /* fetch, or not an export */
            }
            unsigned dst = w[0] & 0x3f;
            unsigned vmask = (w[0] >> 16) & 0xf, smask = (w[0] >> 20) & 0xf;
            if (dst >= 33 && dst <= 37 && (vmask | smask)) {
                em |= 1u << (dst - 33);
            }
            if (dst != 32 || !mx || mx->nstreams == XENOS_MAX_MX_STREAMS) {
                continue;
            }
            bool sel1 = (w[2] >> 31) & 1, sel2 = (w[2] >> 30) & 1;
            bool sel3 = (w[2] >> 29) & 1;
            bool c0rel = (w[1] >> 31) & 1, c1rel = (w[1] >> 30) & 1;
            bool addressed = (sel1 && sel2) ? c0rel : c1rel;
            bool mad = ((w[2] >> 24) & 0x1f) == 11;
            bool plain = !((w[1] >> 24) & 1) && !((w[0] >> 7) & 1) &&
                         (w[1] & 0xff) == 0;    /* no negate, abs, swizzle */
            if (mad && vmask == 0xf && !smask && !((w[0] >> 24) & 1) &&
                !sel3 && !addressed && plain) {
                unsigned k = w[2] & 0xff, n;
                for (n = 0; n < mx->nstreams && mx->stream[n] != k; n++) {
                }
                if (n == mx->nstreams) {
                    mx->stream[mx->nstreams++] = k;
                }
            }
        }
    }
    if (mx) {
        mx->em = em;
    }
    return em;
}

void xenos_memexport_scan(const uint32_t *code, unsigned ndwords,
                          XenosMemExport *mx)
{
    bool complex;
    unsigned nslots = ndwords / 3;
    scan_memexport(code, nslots, cf_count(code, nslots, &complex), mx);
}

/* the end of the guest program (or an alloc): write the open export */
static void emit_mx_flush(Tx *t)
{
    if (t->mx) {
        OUT("xe_memexport(ram, mx, %s);\n", t->pixel ? "io.killed" : "false");
    }
}

static void emit_return(Tx *t)
{
    emit_mx_flush(t);
    OUT("return;\n");
}

static void emit_alloc(Tx *t, uint32_t d1)
{
    if (t->mx) {
        emit_mx_flush(t);
        if (((d1 >> 9) & 3) == 3) {
            OUT("mx.ea = float4(0.0f);\n");     /* alloc export */
        }
    }
}

char *xenos_msl_translate(const uint32_t *code, unsigned ndwords, bool pixel,
                          XenosShaderInfo *info)
{
    XenosShaderInfo dummy;
    if (info) {
        info->written = 0;
        info->zexport = false;
        info->kills = false;
    }
    Tx tx = { .s = g_string_new(NULL), .code = code, .nslots = ndwords / 3,
              .pixel = pixel, .info = info ? info : &dummy };
    Tx *t = &tx;
    bool complex;
    unsigned ncf = cf_count(code, tx.nslots, &complex);

    unsigned max_reg;
    bool rel;
    scan_regs(t, ncf, &max_reg, &rel);
    scan_textures(t, ncf);
    tx.mx = scan_memexport(code, tx.nslots, ncf, NULL) != 0;
    unsigned nr = rel ? 128 : MAX(max_reg + 1, pixel ? 16u : 1u);

    if (pixel) {
        OUT("static void guest_main(thread XeIO &io, XE_RAM ram,\n"
            "                       device const uint *st,\n"
            "                       array<texture2d<float>, 16> tex,\n"
            "                       array<sampler, 16> smp)\n{\n"
            "(void)tex; (void)smp;\n");
    } else {
        OUT("static void guest_main(thread XeIO &io, XE_RAM ram,\n"
            "                       device const uint *st)\n{\n");
    }
    if (tx.mx) {
        OUT("XeMx mx;\nmx.ea = float4(0.0f); mx.w = 0u;\n"
            "for (int i = 0; i < 5; i++) { mx.em[i] = float4(0.0f); }\n");
    }
    OUT("float4 r[%u];\n", nr);
    OUT("for (int i = 0; i < %u; i++) { r[i] = float4(0.0f); }\n", nr);
    OUT("float ps = 0.0f; bool p = false; int a0 = 0; int aL = 0;\n");
    OUT("int vfa = 0; uint vfs = 0u;\n");
    OUT("(void)ps; (void)p; (void)a0; (void)aL; (void)vfa; (void)vfs; "
        "(void)ram;\n");
    if (pixel) {
        OUT("{ uint ni = min(((reg(st, 0x2180u) >> 20) & 0xfu) + 1u, 16u);\n");
        OUT("for (uint i = 0u; i < %uu; i++) { if (i < ni) { r[i] = io.in[i]; "
            "} } }\n",
            MIN(nr, 16u));
        /* constant indices only: a dynamic index would spill r[] */
        OUT("if ((reg(st, 0x2180u) >> 18) & 1u) {\n"
            "  uint pg = (reg(st, 0x2181u) >> 8) & 0x7fu;\n"
            "  for (uint i = 0u; i < %uu; i++) { if (i == pg) { r[i] = float4(io.ppos, 0.0f, 0.0f); } }\n}\n",
            nr);
    } else {
        OUT("r[0].x = float(io.vindex);\n");
    }

    if (!complex) {
        for (unsigned c = 0; c < ncf; c++) {
            uint32_t d0, d1;
            cf_decode(code, c, &d0, &d1);
            unsigned opc = (d1 >> 12) & 0xf;
            bool cond = (d1 >> 10) & 1;
            unsigned bool_addr = (d1 >> 2) & 0xff;
            bool end = opc == 2 || opc == 4 || opc == 6 || opc == 14;
            switch (opc) {
            case 1: case 2:
                emit_exec_body(t, d0);
                if (end) {
                    emit_return(t);
                }
                break;
            case 3: case 4: case 13: case 14:
                OUT("if (xbool(st, %uu) == %s) {\n", bool_addr,
                    cond ? "true" : "false");
                emit_exec_body(t, d0);
                if (end) {
                    emit_return(t);
                }
                OUT("}\n");
                break;
            case 5: case 6:
                OUT("if (p == %s) {\n", cond ? "true" : "false");
                emit_exec_body(t, d0);
                if (end) {
                    emit_return(t);
                }
                OUT("}\n");
                break;
            case 12:
                emit_alloc(t, d1);
                break;
            default:
                break;
            }
        }
        emit_mx_flush(t);
        OUT("}\n");
        return g_string_free(tx.s, false);
    }

    /* general control flow: switch over CF indices */
    OUT("uint pc = 0u; uint cstk[4]; int csp = 0;\n");
    OUT("uint lit[4] = { 0u, 0u, 0u, 0u }; uint lcn[4] = { 0u, 0u, 0u, 0u }; "
        "int ld = 0;\n");
    OUT("for (uint guard = 0u; guard < 65536u; guard++) {\n");
    OUT("switch (pc) {\n");
    for (unsigned c = 0; c < ncf; c++) {
        uint32_t d0, d1;
        cf_decode(code, c, &d0, &d1);
        unsigned opc = (d1 >> 12) & 0xf;
        bool cond = (d1 >> 10) & 1;
        unsigned bool_addr = (d1 >> 2) & 0xff;
        bool end = opc == 2 || opc == 4 || opc == 6 || opc == 14;
        OUT("case %uu: {\n", c);
        switch (opc) {
        case 1: case 2:
            emit_exec_body(t, d0);
            if (end) {
                emit_return(t);
            }
            break;
        case 3: case 4: case 13: case 14:
            OUT("if (xbool(st, %uu) == %s) {\n", bool_addr,
                cond ? "true" : "false");
            emit_exec_body(t, d0);
            if (end) {
                emit_return(t);
            }
            OUT("}\n");
            break;
        case 5: case 6:
            OUT("if (p == %s) {\n", cond ? "true" : "false");
            emit_exec_body(t, d0);
            if (end) {
                emit_return(t);
            }
            OUT("}\n");
            break;
        case 7: {                               /* LOOP_START */
            unsigned target = d0 & 0x1fff, id = (d0 >> 16) & 0x1f;
            bool repeat = (d0 >> 13) & 1;
            OUT("if (ld < 4) {\n"
                "  uint lc = reg(st, 0x4908u + %uu);\n"
                "  lcn[ld] = lc;%s\n"
                "  if (lit[ld] >= (lc & 0xffu)) { pc = %uu; break; }\n"
                "  ld++;\n"
                "  aL = clamp(int(lit[ld - 1]) * (int(lc << 8) >> 24) + int((lc >> 8) & 0xffu), -256, 256);\n"
                "} else { pc = %uu; break; }\n",
                id, repeat ? "" : " lit[ld] = 0u;", target, target);
            break;
        }
        case 8: {                               /* LOOP_END */
            unsigned target = d0 & 0x1fff;
            bool pbreak = (d0 >> 21) & 1;
            OUT("if (ld > 0) {\n"
                "  uint lc = lcn[ld - 1];\n"
                "  lit[ld - 1]++;\n"
                "  if (lit[ld - 1] < (lc & 0xffu)%s) {\n"
                "    aL = clamp(int(lit[ld - 1]) * (int(lc << 8) >> 24) + int((lc >> 8) & 0xffu), -256, 256);\n"
                "    pc = %uu; break;\n"
                "  }\n"
                "  ld--;\n"
                "  if (ld > 0) { uint l2 = lcn[ld - 1];\n"
                "    aL = clamp(int(lit[ld - 1]) * (int(l2 << 8) >> 24) + int((l2 >> 8) & 0xffu), -256, 256); }\n"
                "  else { aL = 0; }\n"
                "}\n",
                pbreak ? (cond ? " && !(p == true)" : " && !(p == false)") : "",
                target);
            break;
        }
        case 9: case 11: {                      /* COND_CALL, COND_JMP */
            unsigned target = d0 & 0x1fff;
            bool uncond = (d0 >> 13) & 1, pred = (d0 >> 14) & 1;
            if (uncond) {
                OUT("if (true) {\n");
            } else if (pred) {
                OUT("if (p == %s) {\n", cond ? "true" : "false");
            } else {
                OUT("if (xbool(st, %uu) == %s) {\n", bool_addr,
                    cond ? "true" : "false");
            }
            if (opc == 9) {
                OUT("  if (csp < 4) { cstk[csp++] = %uu; pc = %uu; break; }\n",
                    c + 1, target);
            } else {
                OUT("  pc = %uu; break;\n", target);
            }
            OUT("}\n");
            break;
        }
        case 10:                                /* RETURN */
            OUT("if (csp > 0) { pc = cstk[--csp]; break; }\n");
            break;
        case 12:
            emit_alloc(t, d1);
            break;
        default: /* NOP, MARK_VS_FETCH_DONE */
            break;
        }
        OUT("pc = %uu; break;\n}\n", c + 1);
    }
    OUT("default:\n");
    emit_return(t);
    OUT("}\n}\n");
    emit_mx_flush(t);
    OUT("}\n");
    return g_string_free(tx.s, false);
}

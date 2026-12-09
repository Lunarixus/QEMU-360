/*
 * Xbox 360 "Xenon" VMX128 extension.
 *
 * VMX128 extends AltiVec with 128 vector registers (VR0-31 are the normal
 * AltiVec registers) and a set of new instructions in major opcodes 4, 5
 * and 6, plus the Cell "unaligned" vector loads/stores in opcode 31.
 *
 * Encodings, operand layouts and semantics follow Xenia's PPC frontend and
 * x64 backend (ppc_opcode_lookup_gen.cc, ppc_decode_data.h,
 * ppc_emit_altivec.cc, x64_seq_vector.cc); see the comments per op.
 *
 * Everything runs in one runtime-decoding helper: simple and easy to check
 * against Xenia, at the cost of speed.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */

#include "qemu/osdep.h"
#include "cpu.h"
#include "exec/helper-proto.h"
#include "accel/tcg/cpu-ldst.h"
#include "accel/tcg/probe.h"
#include "fpu/softfloat.h"
#include "qemu/log.h"
#include "internal.h"

#include "xenon_vmx128.h"

/*
 * Standard AltiVec opcode-4 encodings (Xenia's table), so that vsldoi128
 * is only matched when nothing else is.
 */
static const uint16_t av_vx[] = {
    0x0, 0x2, 0x4, 0x8, 0xa, 0xc, 0xe, 0x40, 0x42, 0x44, 0x48, 0x4a, 0x4c,
    0x4e, 0x80, 0x82, 0x84, 0x8c, 0x8e, 0xce, 0x102, 0x104, 0x108, 0x10a,
    0x10c, 0x10e, 0x142, 0x144, 0x148, 0x14a, 0x14c, 0x14e, 0x180, 0x182,
    0x184, 0x18a, 0x18c, 0x18e, 0x1c4, 0x1ca, 0x1ce, 0x200, 0x202, 0x204,
    0x208, 0x20a, 0x20c, 0x20e, 0x240, 0x242, 0x244, 0x248, 0x24a, 0x24c,
    0x24e, 0x280, 0x282, 0x284, 0x28a, 0x28c, 0x28e, 0x2c4, 0x2ca, 0x2ce,
    0x300, 0x302, 0x304, 0x308, 0x30a, 0x30c, 0x30e, 0x340, 0x342, 0x344,
    0x348, 0x34a, 0x34c, 0x34e, 0x380, 0x382, 0x384, 0x38a, 0x38c, 0x3ca,
    0x3ce, 0x400, 0x402, 0x404, 0x40a, 0x40c, 0x440, 0x442, 0x444, 0x44a,
    0x44c, 0x480, 0x482, 0x484, 0x4c4, 0x502, 0x504, 0x542, 0x580, 0x582,
    0x600, 0x604, 0x608, 0x640, 0x644, 0x648, 0x680, 0x688, 0x700, 0x708,
    0x740, 0x780, 0x788,
};
static const uint16_t av_vc[] = {
    0x6, 0x46, 0x86, 0xc6, 0x1c6, 0x206, 0x246, 0x286, 0x2c6, 0x306, 0x346,
    0x386, 0x3c6,
};

static bool in_list(const uint16_t *l, size_t n, uint32_t v)
{
    for (size_t i = 0; i < n; i++) {
        if (l[i] == v) {
            return true;
        }
    }
    return false;
}

int xenon_vmx128_op(uint32_t insn)
{
    uint32_t k;

    switch (insn >> 26) {
    case 4:
        switch (insn & 0x7f3) {
        case 0x003: return X_LVSL;
        case 0x043: return X_LVSR;
        case 0x083: return X_LVEWX;
        case 0x0c3: case 0x2c3: return X_LVX;      /* lvx128, lvxl128 */
        case 0x183: return X_STVEWX;
        case 0x1c3: case 0x3c3: return X_STVX;     /* stvx128, stvxl128 */
        case 0x403: case 0x603: return X_LVLX;
        case 0x443: case 0x643: return X_LVRX;
        case 0x503: case 0x703: return X_STVLX;
        case 0x543: case 0x743: return X_STVRX;
        }
        if (in_list(av_vx, ARRAY_SIZE(av_vx), insn & 0x7ff) ||
            in_list(av_vc, ARRAY_SIZE(av_vc), insn & 0x3ff) ||
            ((insn & 0x3f) >= 0x20 && (insn & 0x3f) <= 0x2f)) {
            return -1;                              /* plain AltiVec */
        }
        return (insn & 0x10) ? X_VSLDOI : -1;
    case 5:
        if (!((insn >> 9) & 1) && !((insn >> 4) & 1)) {
            return X_VPERM;
        }
        k = ((insn >> 6) & 0xf) << 2 | ((insn >> 4) & 1);
        switch (k) {
        case 0x01: return X_VADDFP;
        case 0x05: return X_VSUBFP;
        case 0x09: return X_VMULFP;
        case 0x0d: return X_VMADDFP;
        case 0x11: return X_VMADDCFP;
        case 0x15: return X_VNMSUBFP;
        case 0x19: return X_VMSUM3FP;
        case 0x1d: return X_VMSUM4FP;
        case 0x20: return X_VPKSHSS;
        case 0x21: return X_VAND;
        case 0x24: return X_VPKSHUS;
        case 0x25: return X_VANDC;
        case 0x28: return X_VPKSWSS;
        case 0x29: return X_VNOR;
        case 0x2c: return X_VPKSWUS;
        case 0x2d: return X_VOR;
        case 0x30: return X_VPKUHUM;
        case 0x31: return X_VXOR;
        case 0x34: return X_VPKUHUS;
        case 0x35: return X_VSEL;
        case 0x38: return X_VPKUWUM;
        case 0x39: return X_VSLO;
        case 0x3c: return X_VPKUWUS;
        case 0x3d: return X_VSRO;
        }
        return -1;
    case 6:
        if ((((insn >> 9) & 3) << 5 | ((insn >> 4) & 3)) == 0x21) {
            return X_VPERMWI;
        }
        k = ((insn >> 8) & 7) << 4 | ((insn >> 4) & 3);
        if (k == 0x61) {
            return X_VPKD3D;
        }
        if (k == 0x71) {
            return X_VRLIMI;
        }
        switch ((insn >> 4) & 0x7f) {
        case 0x23: return X_VCFPSXWS;
        case 0x27: return X_VCFPUXWS;
        case 0x2b: return X_VCSXWFP;
        case 0x2f: return X_VCUXWFP;
        case 0x33: return X_VRFIM;
        case 0x37: return X_VRFIN;
        case 0x3b: return X_VRFIP;
        case 0x3f: return X_VRFIZ;
        case 0x63: return X_VREFP;
        case 0x67: return X_VRSQRTEFP;
        case 0x6b: return X_VEXPTEFP;
        case 0x6f: return X_VLOGEFP;
        case 0x73: return X_VSPLTW;
        case 0x77: return X_VSPLTISW;
        case 0x7f: return X_VUPKD3D;
        }
        switch (((insn >> 7) & 7) << 3 | ((insn >> 4) & 1)) {
        case 0x00: return X_VCMPEQFP;
        case 0x08: return X_VCMPGEFP;
        case 0x10: return X_VCMPGTFP;
        case 0x18: return X_VCMPBFP;
        case 0x20: return X_VCMPEQUW;
        }
        switch (((insn >> 6) & 0xf) << 2 | ((insn >> 4) & 1)) {
        case 0x05: return X_VRLW;
        case 0x0d: return X_VSLW;
        case 0x15: return X_VSRAW;
        case 0x1d: return X_VSRW;
        case 0x28: return X_VMAXFP;
        case 0x2c: return X_VMINFP;
        case 0x30: return X_VMRGHW;
        case 0x34: return X_VMRGLW;
        case 0x38: return X_VUPKHSB;
        case 0x3c: return X_VUPKLSB;
        }
        return -1;
    case 31:
        switch ((insn >> 1) & 0x3ff) {
        case 0x207: case 0x307: return X31_LVLX;
        case 0x227: case 0x327: return X31_LVRX;
        case 0x287: case 0x387: return X31_STVLX;
        case 0x2a7: case 0x3a7: return X31_STVRX;
        }
        return -1;
    }
    return -1;
}

/* ---------------------------------------------------------------------- */

static ppc_avr_t *vr(CPUPPCState *env, unsigned n)
{
    return n < 32 ? cpu_avr_ptr(env, n) : &env->vmx128[n - 32];
}

/* ISA-order word access */
#define W(v, i) ((v).VsrW(i))

static target_ulong vmx_ea(CPUPPCState *env, uint32_t insn)
{
    unsigned ra = (insn >> 16) & 31, rb = (insn >> 11) & 31;
    target_ulong ea = (ra ? env->gpr[ra] : 0) + env->gpr[rb];

    if (!(env->msr & (1ULL << MSR_SF))) {
        ea = (uint32_t)ea;
    }
    return ea;
}

static void ld16(CPUPPCState *env, target_ulong ea, uint8_t *b, uintptr_t ra)
{
    for (int i = 0; i < 4; i++) {
        stl_be_p(b + i * 4, cpu_ldl_be_data_ra(env, ea + i * 4, ra));
    }
}

static void to_vec(ppc_avr_t *v, const uint8_t *b)
{
    for (int i = 0; i < 16; i++) {
        v->VsrB(i) = b[i];
    }
}

/*
 * Xenos half floats: no inf/NaN, exponent 31 is a normal number, no
 * denormals (Xenia's float_to_xenos_half / xenos_half_to_float).
 */
static uint16_t f2xh(uint32_t f)
{
    uint32_t a = f & 0x7fffffffu, r;

    if (a >= 0x47ffe000u) {
        r = 0x7fff;
    } else if (a < 0x38800000u) {
        r = 0;
    } else {
        r = ((a + 0xc8000000u) >> 13) & 0x7fff;
    }
    return r | ((f >> 16) & 0x8000);
}

static uint32_t xh2f(uint16_t h)
{
    uint32_t m = h & 0x3ff, e = (h >> 10) & 0x1f,
             s = (uint32_t)(h & 0x8000) << 16;

    if (!e) {
        return s;
    }
    return s | ((e + 112) << 23) | (m << 13);
}

static uint32_t clampf(uint32_t v, uint32_t lo, uint32_t hi, uint32_t nan)
{
    /* comparisons on these biased encodings are integer-ordered */
    if ((v & 0x7fffffffu) > 0x7f800000u) {
        return nan;
    }
    if ((int32_t)v < (int32_t)lo) {
        return lo;
    }
    if ((int32_t)v > (int32_t)hi) {
        return hi;
    }
    return v;
}

/*
 * vpkd3d128 pack formats (Xenia x64_seq_vector.cc PACK).  Returns the
 * packed result in ISA words; 32-bit formats land in word 3, 64-bit ones
 * in words 2-3.
 */
static bool d3d_pack(unsigned type, const uint32_t s[4], uint32_t o[4])
{
    uint32_t c[4];

    o[0] = o[1] = o[2] = o[3] = 0;
    switch (type) {
    case 0:     /* D3DCOLOR: clamp to [3.0, 3.0+255ulp], NaN -> 3.0 */
        for (int i = 0; i < 4; i++) {
            c[i] = clampf(s[i], 0x40400000u, 0x404000ffu, 0x40400000u);
        }
        o[3] = (c[3] & 0xff) << 24 | (c[0] & 0xff) << 16 |
               (c[1] & 0xff) << 8 | (c[2] & 0xff);
        return true;
    case 1:     /* NORMSHORT2 */
    case 4:     /* NORMSHORT4 */
        for (int i = 0; i < 4; i++) {
            c[i] = clampf(s[i], 0x403f8001u, 0x40407fffu, 0x403f8000u) &
                   0xffff;
        }
        if (type == 1) {
            o[3] = c[0] << 16 | c[1];
        } else {
            o[2] = c[0] << 16 | c[1];
            o[3] = c[2] << 16 | c[3];
        }
        return true;
    case 2: {   /* NORMPACKED32 2_10_10_10 (w_z_y_x) */
        static const uint32_t lo[4] = { 0x403ffe01, 0x403ffe01, 0x403ffe01,
                                        0x40400000 };
        static const uint32_t hi[4] = { 0x404001ff, 0x404001ff, 0x404001ff,
                                        0x40400003 };
        static const uint32_t nan[4] = { 0x403ffe00, 0x403ffe00, 0x403ffe00,
                                         0x40400000 };
        for (int i = 0; i < 4; i++) {
            c[i] = clampf(s[i], lo[i], hi[i], nan[i]);
        }
        o[3] = (c[0] & 0x3ff) | (c[1] & 0x3ff) << 10 | (c[2] & 0x3ff) << 20 |
               (c[3] & 3) << 30;
        return true;
    }
    case 3:     /* FLOAT16_2 */
        o[3] = (uint32_t)f2xh(s[0]) << 16 | f2xh(s[1]);
        return true;
    case 5:     /* FLOAT16_4 */
        o[2] = (uint32_t)f2xh(s[0]) << 16 | f2xh(s[1]);
        o[3] = (uint32_t)f2xh(s[2]) << 16 | f2xh(s[3]);
        return true;
    case 6: {   /* NORMPACKED64 4_20_20_20 (w_z_y_x) */
        static const uint32_t lo[4] = { 0x40380001, 0x40380001, 0x40380001,
                                        0x40400000 };
        static const uint32_t hi[4] = { 0x4047ffff, 0x4047ffff, 0x4047ffff,
                                        0x4040000f };
        static const uint32_t nan[4] = { 0x40380000, 0x40380000, 0x40380000,
                                         0x40400000 };
        uint64_t p;
        for (int i = 0; i < 4; i++) {
            c[i] = clampf(s[i], lo[i], hi[i], nan[i]);
        }
        p = (uint64_t)(c[0] & 0xfffff) | (uint64_t)(c[1] & 0xfffff) << 20 |
            (uint64_t)(c[2] & 0xfffff) << 40 | (uint64_t)(c[3] & 0xf) << 60;
        o[2] = p >> 32;
        o[3] = (uint32_t)p;
        return true;
    }
    }
    return false;
}

static uint32_t sext(uint32_t v, int bits)
{
    return (uint32_t)((int32_t)(v << (32 - bits)) >> (32 - bits));
}

/* vupkd3d128 unpack formats (Xenia x64_seq_vector.cc UNPACK). */
static bool d3d_unpack(unsigned type, const uint32_t s[4], uint32_t o[4])
{
    switch (type) {
    case 0:     /* D3DCOLOR: ARGB in word 3 -> 1.0 | byte, RGBA */
        o[0] = 0x3f800000u | ((s[3] >> 16) & 0xff);
        o[1] = 0x3f800000u | ((s[3] >> 8) & 0xff);
        o[2] = 0x3f800000u | (s[3] & 0xff);
        o[3] = 0x3f800000u | (s[3] >> 24);
        return true;
    case 1:     /* NORMSHORT2 */
        o[0] = 0x40400000u + sext(s[3] >> 16, 16);
        o[1] = 0x40400000u + sext(s[3] & 0xffff, 16);
        o[2] = 0;
        o[3] = 0x3f800000u;
        for (int i = 0; i < 2; i++) {
            if (o[i] == 0x403f8000u) {
                o[i] = 0x7fc00000u;
            }
        }
        return true;
    case 4:     /* NORMSHORT4 */
        o[0] = 0x40400000u + sext(s[2] >> 16, 16);
        o[1] = 0x40400000u + sext(s[2] & 0xffff, 16);
        o[2] = 0x40400000u + sext(s[3] >> 16, 16);
        o[3] = 0x40400000u + sext(s[3] & 0xffff, 16);
        for (int i = 0; i < 4; i++) {
            if (o[i] == 0x403f8000u) {
                o[i] = 0x7fc00000u;
            }
        }
        return true;
    case 2:     /* NORMPACKED32 */
        o[0] = 0x40400000u + sext(s[3] & 0x3ff, 10);
        o[1] = 0x40400000u + sext((s[3] >> 10) & 0x3ff, 10);
        o[2] = 0x40400000u + sext((s[3] >> 20) & 0x3ff, 10);
        o[3] = 0x3f800000u + (s[3] >> 30);
        for (int i = 0; i < 3; i++) {
            if (o[i] == 0x403ffe00u) {
                o[i] = 0x7fc00000u;
            }
        }
        return true;
    case 3:     /* FLOAT16_2 */
        o[0] = xh2f(s[3] >> 16);
        o[1] = xh2f(s[3] & 0xffff);
        o[2] = 0;
        o[3] = 0x3f800000u;
        return true;
    case 5:     /* FLOAT16_4 */
        o[0] = xh2f(s[2] >> 16);
        o[1] = xh2f(s[2] & 0xffff);
        o[2] = xh2f(s[3] >> 16);
        o[3] = xh2f(s[3] & 0xffff);
        return true;
    case 6: {   /* NORMPACKED64 */
        uint64_t p = (uint64_t)s[2] << 32 | s[3];
        o[0] = 0x40400000u + sext(p & 0xfffff, 20);
        o[1] = 0x40400000u + sext((p >> 20) & 0xfffff, 20);
        o[2] = 0x40400000u + sext((p >> 40) & 0xfffff, 20);
        o[3] = 0x3f800000u + ((p >> 60) & 0xf);
        for (int i = 0; i < 3; i++) {
            if (o[i] == 0x40380000u) {
                o[i] = 0x7fc00000u;
            }
        }
        return true;
    }
    }
    return false;
}

/*
 * vpkd3d128 merge: for each output word, (0 = old VD, 1 = packed) and the
 * source word, indexed [pack-1][shift][word] (Xenia's permute masks).
 */
static const uint8_t pkd3d_ctl[3][4][4][2] = {
    {   /* pack 1: 32-bit */
        { {0, 0}, {0, 1}, {0, 2}, {1, 3} },
        { {0, 0}, {0, 1}, {1, 3}, {0, 3} },
        { {0, 0}, {1, 3}, {0, 2}, {0, 3} },
        { {1, 3}, {0, 1}, {0, 2}, {0, 3} },
    },
    {   /* pack 2: 64-bit */
        { {0, 0}, {0, 1}, {1, 2}, {1, 3} },
        { {0, 0}, {1, 2}, {1, 3}, {0, 3} },
        { {1, 2}, {1, 3}, {0, 2}, {0, 3} },
        { {1, 3}, {0, 1}, {0, 2}, {0, 3} },
    },
    {   /* pack 3: 64-bit */
        { {0, 0}, {0, 1}, {1, 2}, {1, 3} },
        { {0, 0}, {1, 2}, {1, 3}, {0, 3} },
        { {1, 2}, {1, 3}, {0, 2}, {0, 3} },
        { {0, 0}, {0, 1}, {0, 2}, {1, 2} },
    },
};

static void vcmp_cr6(CPUPPCState *env, const ppc_avr_t *r)
{
    bool all = true, none = true;

    for (int i = 0; i < 4; i++) {
        if (W(*r, i)) {
            none = false;
        } else {
            all = false;
        }
    }
    env->crf[6] = (all ? 8 : 0) | (none ? 2 : 0);
}

static float32 dot(CPUPPCState *env, ppc_avr_t *a, ppc_avr_t *b, int n)
{
    uint32_t fast;

    if (ppc_vfp_fast_dot(&fast, a, b, n)) {
        return fast;
    }

    float32 acc = float32_mul(W(*a, 0), W(*b, 0), &env->vec_status);

    for (int i = 1; i < n; i++) {
        acc = float32_muladd(W(*a, i), W(*b, i), acc, 0, &env->vec_status);
    }
    return acc;
}

static void vmx128_exec(CPUPPCState *env, uint32_t insn, int op,
                        uintptr_t ra)
{
    unsigned vd = ((insn >> 21) & 31) | ((insn >> 2) & 3) << 5;
    unsigned va = ((insn >> 16) & 31) | ((insn >> 5) & 1) << 5 |
                  ((insn >> 10) & 1) << 6;
    unsigned vb = ((insn >> 11) & 31) | (insn & 3) << 5;
    unsigned uimm = (insn >> 16) & 31;
    ppc_avr_t A = *vr(env, va), B = *vr(env, vb), D = *vr(env, vd), R = D;
    uint8_t buf[16];
    target_ulong ea;

    if (op >= X31_LVLX) {
        vd = (insn >> 21) & 31;             /* opcode 31 forms: plain VD */
        D = R = *vr(env, vd);
    }

    switch (op) {
    /* ---- memory ---- */
    case X_LVSL:
    case X_LVSR: {
        unsigned sh = vmx_ea(env, insn) & 15;
        for (int i = 0; i < 16; i++) {
            R.VsrB(i) = (op == X_LVSL ? sh : 16 - sh) + i;
        }
        break;
    }
    case X_LVX:
    case X_LVEWX:           /* Xenia loads the whole quadword for lvewx */
        ea = vmx_ea(env, insn) & ~(target_ulong)15;
        ld16(env, ea, buf, ra);
        to_vec(&R, buf);
        break;
    case X_STVX:
        ea = vmx_ea(env, insn) & ~(target_ulong)15;
        for (int i = 0; i < 4; i++) {
            cpu_stl_be_data_ra(env, ea + i * 4, W(D, i), ra);
        }
        return;
    case X_STVEWX:
        ea = vmx_ea(env, insn) & ~(target_ulong)3;
        cpu_stl_be_data_ra(env, ea, W(D, (ea >> 2) & 3), ra);
        return;
    case X_LVLX:
    case X31_LVLX: {        /* bytes ea..end of block, left-justified */
        unsigned sh;
        ea = vmx_ea(env, insn);
        sh = ea & 15;
        ld16(env, ea & ~(target_ulong)15, buf, ra);
        for (int i = 0; i < 16; i++) {
            R.VsrB(i) = i + sh < 16 ? buf[i + sh] : 0;
        }
        break;
    }
    case X_LVRX:
    case X31_LVRX: {        /* bytes before ea in its block, right-justified */
        unsigned sh;
        ea = vmx_ea(env, insn);
        sh = ea & 15;
        if (sh) {
            ld16(env, ea & ~(target_ulong)15, buf, ra);
        }
        for (int i = 0; i < 16; i++) {
            R.VsrB(i) = (sh && i >= 16 - sh) ? buf[i - (16 - sh)] : 0;
        }
        break;
    }
    case X_STVLX:
    case X31_STVLX: {
        unsigned sh;
        ea = vmx_ea(env, insn);
        sh = ea & 15;
        for (unsigned i = 0; i < 16 - sh; i++) {
            cpu_stb_data_ra(env, ea + i, D.VsrB(i), ra);
        }
        return;
    }
    case X_STVRX:
    case X31_STVRX: {
        unsigned sh;
        ea = vmx_ea(env, insn);
        sh = ea & 15;
        for (unsigned i = 0; i < sh; i++) {
            cpu_stb_data_ra(env, (ea & ~(target_ulong)15) + i,
                            D.VsrB(16 - sh + i), ra);
        }
        return;
    }

    /* ---- opcode 4/5 ---- */
    case X_VSLDOI:
        HELPER(vsldoi)(&R, &A, &B, (insn >> 6) & 0xf);
        break;
    case X_VPERM:
        HELPER(VPERM)(&R, &A, &B, vr(env, (insn >> 6) & 7));
        break;
    case X_VADDFP:
        HELPER(vaddfp)(env, &R, &A, &B);
        break;
    case X_VSUBFP:
        HELPER(vsubfp)(env, &R, &A, &B);
        break;
    case X_VMULFP:
        if (ppc_vfp_fast_mul(&R, &A, &B)) {
            break;
        }
        for (int i = 0; i < 4; i++) {
            W(R, i) = float32_mul(W(A, i), W(B, i), &env->vec_status);
        }
        break;
    case X_VMADDFP:         /* VD = VA * VB + VD */
        HELPER(vmaddfp)(env, &R, &A, &D, &B);
        break;
    case X_VMADDCFP:        /* VD = VA * VD + VB */
        HELPER(vmaddfp)(env, &R, &A, &B, &D);
        break;
    case X_VNMSUBFP:        /* VD = -(VA * VB - VD) */
        HELPER(vnmsubfp)(env, &R, &A, &D, &B);
        break;
    case X_VMSUM3FP:
    case X_VMSUM4FP: {
        float32 d = dot(env, &A, &B, op == X_VMSUM3FP ? 3 : 4);
        for (int i = 0; i < 4; i++) {
            W(R, i) = d;
        }
        break;
    }
    case X_VPKSHSS:
        HELPER(VPKSHSS)(env, &R, &A, &B);
        break;
    case X_VPKSHUS:
        HELPER(VPKSHUS)(env, &R, &A, &B);
        break;
    case X_VPKSWSS:
        HELPER(VPKSWSS)(env, &R, &A, &B);
        break;
    case X_VPKSWUS:
        HELPER(VPKSWUS)(env, &R, &A, &B);
        break;
    case X_VPKUHUM:
        HELPER(VPKUHUM)(env, &R, &A, &B);
        break;
    case X_VPKUHUS:
        HELPER(VPKUHUS)(env, &R, &A, &B);
        break;
    case X_VPKUWUM:
        HELPER(VPKUWUM)(env, &R, &A, &B);
        break;
    case X_VPKUWUS:
        HELPER(VPKUWUS)(env, &R, &A, &B);
        break;
    case X_VAND:
        R.u64[0] = A.u64[0] & B.u64[0];
        R.u64[1] = A.u64[1] & B.u64[1];
        break;
    case X_VANDC:
        R.u64[0] = A.u64[0] & ~B.u64[0];
        R.u64[1] = A.u64[1] & ~B.u64[1];
        break;
    case X_VNOR:
        R.u64[0] = ~(A.u64[0] | B.u64[0]);
        R.u64[1] = ~(A.u64[1] | B.u64[1]);
        break;
    case X_VOR:
        R.u64[0] = A.u64[0] | B.u64[0];
        R.u64[1] = A.u64[1] | B.u64[1];
        break;
    case X_VXOR:
        R.u64[0] = A.u64[0] ^ B.u64[0];
        R.u64[1] = A.u64[1] ^ B.u64[1];
        break;
    case X_VSEL:            /* mask is VD */
        for (int i = 0; i < 2; i++) {
            R.u64[i] = (A.u64[i] & ~D.u64[i]) | (B.u64[i] & D.u64[i]);
        }
        break;
    case X_VSLO:
        HELPER(vslo)(&R, &A, &B);
        break;
    case X_VSRO:
        HELPER(vsro)(&R, &A, &B);
        break;

    /* ---- opcode 6 ---- */
    case X_VPERMWI: {
        unsigned p = ((insn >> 16) & 31) | ((insn >> 6) & 7) << 5;
        for (int i = 0; i < 4; i++) {
            W(R, i) = W(B, (p >> (6 - 2 * i)) & 3);
        }
        break;
    }
    case X_VRLIMI: {
        unsigned mask = uimm, rot = (insn >> 6) & 3;
        for (int i = 0; i < 4; i++) {
            if (mask & (8 >> i)) {
                W(R, i) = W(B, (i + rot) & 3);
            }
        }
        break;
    }
    case X_VPKD3D: {
        unsigned type = uimm >> 2, pack = uimm & 3, shift = (insn >> 6) & 3;
        uint32_t s[4], p[4], old[4];
        for (int i = 0; i < 4; i++) {
            s[i] = W(B, i);
            old[i] = W(D, i);
        }
        if (!d3d_pack(type, s, p) || !pack) {
            goto unimpl;
        }
        for (int i = 0; i < 4; i++) {
            const uint8_t *c = pkd3d_ctl[pack - 1][shift][i];
            W(R, i) = c[0] ? p[c[1]] : old[c[1]];
        }
        break;
    }
    case X_VUPKD3D: {
        uint32_t s[4], o[4];
        for (int i = 0; i < 4; i++) {
            s[i] = W(B, i);
        }
        if (!d3d_unpack(uimm >> 2, s, o)) {
            goto unimpl;
        }
        for (int i = 0; i < 4; i++) {
            W(R, i) = o[i];
        }
        break;
    }
    case X_VCFPSXWS:
        HELPER(vctsxs)(env, &R, &B, uimm);
        break;
    case X_VCFPUXWS:
        HELPER(vctuxs)(env, &R, &B, uimm);
        break;
    case X_VCSXWFP:
        HELPER(vcfsx)(env, &R, &B, uimm);
        break;
    case X_VCUXWFP:
        HELPER(vcfux)(env, &R, &B, uimm);
        break;
    case X_VRFIM:
        HELPER(vrfim)(env, &R, &B);
        break;
    case X_VRFIN:
        HELPER(vrfin)(env, &R, &B);
        break;
    case X_VRFIP:
        HELPER(vrfip)(env, &R, &B);
        break;
    case X_VRFIZ:
        HELPER(vrfiz)(env, &R, &B);
        break;
    case X_VREFP:
        HELPER(vrefp)(env, &R, &B);
        break;
    case X_VRSQRTEFP:
        HELPER(vrsqrtefp)(env, &R, &B);
        break;
    case X_VEXPTEFP:
        HELPER(vexptefp)(env, &R, &B);
        break;
    case X_VLOGEFP:
        HELPER(vlogefp)(env, &R, &B);
        break;
    case X_VSPLTW: {
        uint32_t w = W(B, uimm & 3);
        for (int i = 0; i < 4; i++) {
            W(R, i) = w;
        }
        break;
    }
    case X_VSPLTISW:
        for (int i = 0; i < 4; i++) {
            W(R, i) = sext(uimm, 5);
        }
        break;
    case X_VCMPEQFP:
    case X_VCMPGEFP:
    case X_VCMPGTFP:
    case X_VCMPBFP:
    case X_VCMPEQUW:
        switch (op) {
        case X_VCMPEQFP:
            HELPER(vcmpeqfp)(env, &R, &A, &B);
            break;
        case X_VCMPGEFP:
            HELPER(vcmpgefp)(env, &R, &A, &B);
            break;
        case X_VCMPGTFP:
            HELPER(vcmpgtfp)(env, &R, &A, &B);
            break;
        case X_VCMPBFP:
            HELPER(vcmpbfp)(env, &R, &A, &B);
            break;
        default:
            for (int i = 0; i < 4; i++) {
                W(R, i) = W(A, i) == W(B, i) ? 0xffffffffu : 0;
            }
        }
        if ((insn >> 6) & 1) {      /* Rc */
            if (op == X_VCMPBFP) {
                bool in = true;
                for (int i = 0; i < 4; i++) {
                    if (W(R, i)) {
                        in = false;
                    }
                }
                env->crf[6] = in ? 2 : 0;
            } else {
                vcmp_cr6(env, &R);
            }
        }
        break;
    case X_VRLW:
        for (int i = 0; i < 4; i++) {
            W(R, i) = rol32(W(A, i), W(B, i) & 31);
        }
        break;
    case X_VSLW:
        for (int i = 0; i < 4; i++) {
            W(R, i) = W(A, i) << (W(B, i) & 31);
        }
        break;
    case X_VSRAW:
        for (int i = 0; i < 4; i++) {
            W(R, i) = (int32_t)W(A, i) >> (W(B, i) & 31);
        }
        break;
    case X_VSRW:
        for (int i = 0; i < 4; i++) {
            W(R, i) = W(A, i) >> (W(B, i) & 31);
        }
        break;
    case X_VMAXFP:
        HELPER(vmaxfp)(env, &R, &A, &B);
        break;
    case X_VMINFP:
        HELPER(vminfp)(env, &R, &A, &B);
        break;
    case X_VMRGHW:
        W(R, 0) = W(A, 0); W(R, 1) = W(B, 0);
        W(R, 2) = W(A, 1); W(R, 3) = W(B, 1);
        break;
    case X_VMRGLW:
        W(R, 0) = W(A, 2); W(R, 1) = W(B, 2);
        W(R, 2) = W(A, 3); W(R, 3) = W(B, 3);
        break;
    case X_VUPKHSB:         /* VA field 0x60 selects the halfword form */
        if (va == 0x60) {
            HELPER(vupkhsh)(&R, &B);
        } else {
            HELPER(vupkhsb)(&R, &B);
        }
        break;
    case X_VUPKLSB:
        if (va == 0x60) {
            HELPER(vupklsh)(&R, &B);
        } else {
            HELPER(vupklsb)(&R, &B);
        }
        break;
    default:
        goto unimpl;
    }
    *vr(env, vd) = R;
    return;

unimpl:
    qemu_log_mask(LOG_UNIMP, "xenon: unimplemented VMX128 insn 0x%08x\n",
                  insn);
}

void HELPER(xenon_vmx128)(CPUPPCState *env, uint32_t insn)
{
    vmx128_exec(env, insn, xenon_vmx128_op(insn), GETPC());
}

/* Same, with the op decoded at translation. */
/* X360_PERF: executions of each op through this fallback */
uint64_t xenon_vmx128_cnt[128];
const char *const xenon_vmx128_names[] = {
    "lvsl",
    "lvsr",
    "lvewx",
    "lvx",
    "stvewx",
    "stvx",
    "lvlx",
    "lvrx",
    "stvlx",
    "stvrx",
    "vsldoi",
    "vperm",
    "vaddfp",
    "vsubfp",
    "vmulfp",
    "vmaddfp",
    "vmaddcfp",
    "vnmsubfp",
    "vmsum3fp",
    "vmsum4fp",
    "vpkshss",
    "vand",
    "vpkshus",
    "vandc",
    "vpkswss",
    "vnor",
    "vpkswus",
    "vor",
    "vpkuhum",
    "vxor",
    "vpkuhus",
    "vsel",
    "vpkuwum",
    "vslo",
    "vpkuwus",
    "vsro",
    "vpermwi",
    "vpkd3d",
    "vrlimi",
    "vcfpsxws",
    "vcfpuxws",
    "vcsxwfp",
    "vcuxwfp",
    "vrfim",
    "vrfin",
    "vrfip",
    "vrfiz",
    "vrefp",
    "vrsqrtefp",
    "vexptefp",
    "vlogefp",
    "vspltw",
    "vspltisw",
    "vupkd3d",
    "vcmpeqfp",
    "vcmpgefp",
    "vcmpgtfp",
    "vcmpbfp",
    "vcmpequw",
    "vrlw",
    "vslw",
    "vsraw",
    "vsrw",
    "vmaxfp",
    "vminfp",
    "vmrghw",
    "vmrglw",
    "vupkhsb",
    "vupklsb",
    "x31_lvlx",
    "x31_lvrx",
    "x31_stvlx",
    "x31_stvrx",
};
const int xenon_vmx128_nnames = ARRAY_SIZE(xenon_vmx128_names);

void HELPER(xenon_vmx128d)(CPUPPCState *env, uint32_t insn, uint32_t op)
{
    static int perf = -1;
    if (unlikely(perf < 0)) {
        perf = getenv("X360_PERF") != NULL;
    }
    if (perf && op < 128) {
        qatomic_set(&xenon_vmx128_cnt[op], xenon_vmx128_cnt[op] + 1);
    }
    vmx128_exec(env, insn, op, GETPC());
}

/*
 * stvlx/stvrx/stvewx (mode 0/1/2): one probe of the 16-byte block, then the
 * bytes go straight to host memory.  The generic path did a full softmmu
 * lookup per byte (cpu_stb).  MMIO, watchpoints etc. fall back to that.
 */
void HELPER(xenon_stvx128)(CPUPPCState *env, ppc_avr_t *d, target_ulong ea,
                           uint32_t mode)
{
    uintptr_t ra = GETPC();
    target_ulong blk = ea & ~(target_ulong)15;
    unsigned sh = ea & 15, start, n, src;
    uint8_t *host;

    switch (mode) {
    case 0:                             /* stvlx: ea .. end of block */
        start = sh; n = 16 - sh; src = 0;
        break;
    case 1:                             /* stvrx: block start .. ea */
        start = 0; n = sh; src = 16 - sh;
        break;
    default:                            /* stvewx: aligned word */
        start = sh & ~3u; n = 4; src = start;
        break;
    }
    if (!n) {
        return;
    }
    host = probe_access(env, blk + start, n, MMU_DATA_STORE,
                        cpu_mmu_index(env_cpu(env), false), ra);
    if (host) {
        for (unsigned i = 0; i < n; i++) {
            host[i] = d->VsrB(src + i);
        }
    } else {
        for (unsigned i = 0; i < n; i++) {
            cpu_stb_data_ra(env, blk + start + i, d->VsrB(src + i), ra);
        }
    }
}

/* Pre-decoded forms used by the translator (translate/xenon-vmx128-impl). */
void HELPER(xenon_vmulfp)(CPUPPCState *env, ppc_avr_t *r, ppc_avr_t *a,
                          ppc_avr_t *b)
{
    ppc_avr_t R;

    if (ppc_vfp_fast_mul(r, a, b)) {
        return;
    }
    for (int i = 0; i < 4; i++) {
        W(R, i) = float32_mul(W(*a, i), W(*b, i), &env->vec_status);
    }
    *r = R;
}

void HELPER(xenon_vmsum)(CPUPPCState *env, ppc_avr_t *r, ppc_avr_t *a,
                         ppc_avr_t *b, uint32_t n)
{
    float32 d = dot(env, a, b, n);

    for (int i = 0; i < 4; i++) {
        W(*r, i) = d;
    }
}

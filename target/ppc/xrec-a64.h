/*
 * xrec: minimal AArch64 instruction encoder.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */
#ifndef PPC_XREC_A64_H
#define PPC_XREC_A64_H

/* registers */
enum {
    X0 = 0, X1, X2, X3, X4, X5, X6, X7, X8, X9, X10, X11, X12, X13, X14, X15,
    X16, X17, X18, X19, X20, X21, X22, X23, X24, X25, X26, X27, X28, X29,
    X30, XZR = 31,
};

/* condition codes */
enum {
    C_EQ, C_NE, C_HS, C_LO, C_MI, C_PL, C_VS, C_VC,
    C_HI, C_LS, C_GE, C_LT, C_GT, C_LE, C_AL, C_NV,
};

typedef struct A64 {
    uint32_t *p, *start, *end;          /* write pointer, buffer bounds */
    bool overflow;
} A64;

static inline void a64_put(A64 *a, uint32_t insn)
{
    if (a->p >= a->end) {
        a->overflow = true;
        return;
    }
    *a->p++ = insn;
}

static inline uint32_t a64_off(A64 *a)
{
    return (uint32_t)((uint8_t *)a->p - (uint8_t *)a->start);
}

/* sf: 1 = 64-bit, 0 = 32-bit */
#define SF(sf) ((uint32_t)(sf) << 31)

/* --- move wide --- */
static inline void a64_movz(A64 *a, int sf, int d, uint16_t imm, int hw)
{
    a64_put(a, SF(sf) | 0x52800000 | hw << 21 | (uint32_t)imm << 5 | d);
}
static inline void a64_movk(A64 *a, int sf, int d, uint16_t imm, int hw)
{
    a64_put(a, SF(sf) | 0x72800000 | hw << 21 | (uint32_t)imm << 5 | d);
}
static inline void a64_movn(A64 *a, int sf, int d, uint16_t imm, int hw)
{
    a64_put(a, SF(sf) | 0x12800000 | hw << 21 | (uint32_t)imm << 5 | d);
}

/* --- add/sub immediate (imm12, optionally << 12) --- */
static inline void a64_addsub_imm(A64 *a, uint32_t base, int sf, int d, int n,
                                  uint32_t imm12, int sh12)
{
    a64_put(a, SF(sf) | base | sh12 << 22 | (imm12 & 0xfff) << 10 | n << 5 | d);
}
#define A_ADDI  0x11000000
#define A_ADDSI 0x31000000
#define A_SUBI  0x51000000
#define A_SUBSI 0x71000000

/* --- add/sub shifted register --- */
static inline void a64_addsub_reg(A64 *a, uint32_t base, int sf, int d, int n,
                                  int m, int shift, int amt)
{
    a64_put(a, SF(sf) | base | shift << 22 | m << 16 | amt << 10 | n << 5 | d);
}
#define A_ADD   0x0B000000
#define A_ADDS  0x2B000000
#define A_SUB   0x4B000000
#define A_SUBS  0x6B000000

/* --- add/sub with carry --- */
static inline void a64_adc(A64 *a, uint32_t base, int sf, int d, int n, int m)
{
    a64_put(a, SF(sf) | base | m << 16 | n << 5 | d);
}
#define A_ADC   0x1A000000
#define A_ADCS  0x3A000000
#define A_SBC   0x5A000000
#define A_SBCS  0x7A000000

/* --- logical shifted register --- */
static inline void a64_logic(A64 *a, uint32_t base, int sf, int d, int n,
                             int m, int shift, int amt)
{
    a64_put(a, SF(sf) | base | shift << 22 | m << 16 | amt << 10 | n << 5 | d);
}
#define A_AND   0x0A000000
#define A_BIC   0x0A200000
#define A_ORR   0x2A000000
#define A_ORN   0x2A200000
#define A_EOR   0x4A000000
#define A_EON   0x4A200000
#define A_ANDS  0x6A000000
#define A_BICS  0x6A200000
#define SH_LSL 0
#define SH_LSR 1
#define SH_ASR 2
#define SH_ROR 3

static inline void a64_mov(A64 *a, int sf, int d, int m)
{
    if (d != m || !sf) {
        a64_logic(a, A_ORR, sf, d, XZR, m, 0, 0);
    }
}

/*
 * Logical immediate encoding (bitmask immediates), from the ARM ARM
 * algorithm.  Returns false if not encodable.
 */
static inline bool a64_limm(uint64_t v, int sf, uint32_t *enc)
{
    if (!sf) {
        v = (uint32_t)v;
        v |= v << 32;
    }
    if (v == 0 || v == ~0ULL) {
        return false;
    }
    /* find the element size */
    int size = 64;
    while (size > 2) {
        int h = size / 2;
        uint64_t mask = (1ULL << h) - 1;
        if ((v & mask) != ((v >> h) & mask)) {
            break;
        }
        size = h;
    }
    uint64_t emask = size == 64 ? ~0ULL : (1ULL << size) - 1;
    uint64_t e = v & emask;
    /* rotate so the run of ones starts at bit 0 */
    int ones = __builtin_popcountll(e);
    int rot;
    for (rot = 0; rot < size; rot++) {
        uint64_t r = size == 64 ? (rot ? (e >> rot) | (e << (64 - rot)) : e)
                                : (((e >> rot) | (e << (size - rot))) & emask);
        if (r == (ones == 64 ? ~0ULL : (1ULL << ones) - 1)) {
            break;
        }
    }
    if (rot == size) {
        return false;
    }
    int immr = (size - rot) % size;
    int imms = ((~(size * 2 - 1)) & 0x3f) | (ones - 1);
    int n = size == 64;
    if (!sf && n) {
        return false;
    }
    *enc = n << 22 | immr << 16 | (imms & 0x3f) << 10;
    return true;
}
#define A_ANDI  0x12000000
#define A_ORRI  0x32000000
#define A_EORI  0x52000000
#define A_ANDSI 0x72000000

/* --- shifts (variable) --- */
static inline void a64_shiftv(A64 *a, uint32_t op, int sf, int d, int n, int m)
{
    a64_put(a, SF(sf) | 0x1AC02000 | op << 10 | m << 16 | n << 5 | d);
}
#define V_LSL 0
#define V_LSR 1
#define V_ASR 2
#define V_ROR 3

/* --- bitfield --- */
static inline void a64_bfm(A64 *a, uint32_t base, int sf, int d, int n,
                           int immr, int imms)
{
    a64_put(a, SF(sf) | base | (sf ? 1u << 22 : 0) | immr << 16 | imms << 10 |
               n << 5 | d);
}
#define A_SBFM 0x13000000
#define A_BFM  0x33000000
#define A_UBFM 0x53000000

static inline void a64_lsl_i(A64 *a, int sf, int d, int n, int sh)
{
    int w = sf ? 64 : 32;
    a64_bfm(a, A_UBFM, sf, d, n, (w - sh) % w, w - 1 - sh);
}
static inline void a64_lsr_i(A64 *a, int sf, int d, int n, int sh)
{
    a64_bfm(a, A_UBFM, sf, d, n, sh, sf ? 63 : 31);
}
static inline void a64_asr_i(A64 *a, int sf, int d, int n, int sh)
{
    a64_bfm(a, A_SBFM, sf, d, n, sh, sf ? 63 : 31);
}
static inline void a64_ubfx(A64 *a, int sf, int d, int n, int lsb, int w)
{
    a64_bfm(a, A_UBFM, sf, d, n, lsb, lsb + w - 1);
}
static inline void a64_sxtb(A64 *a, int d, int n)
{
    a64_bfm(a, A_SBFM, 1, d, n, 0, 7);
}
static inline void a64_sxth(A64 *a, int d, int n)
{
    a64_bfm(a, A_SBFM, 1, d, n, 0, 15);
}
static inline void a64_sxtw(A64 *a, int d, int n)
{
    a64_bfm(a, A_SBFM, 1, d, n, 0, 31);
}
static inline void a64_uxtw(A64 *a, int d, int n) { a64_mov(a, 0, d, n); }

/* EXTR / ROR immediate */
static inline void a64_ror_i(A64 *a, int sf, int d, int n, int sh)
{
    a64_put(a, SF(sf) | 0x13800000 | (sf ? 1u << 22 : 0) | n << 16 |
               sh << 10 | n << 5 | d);
}

/* --- multiply / divide --- */
static inline void a64_madd(A64 *a, int sf, int d, int n, int m, int acc)
{
    a64_put(a, SF(sf) | 0x1B000000 | m << 16 | acc << 10 | n << 5 | d);
}
static inline void a64_mul(A64 *a, int sf, int d, int n, int m)
{
    a64_madd(a, sf, d, n, m, XZR);
}
static inline void a64_smull(A64 *a, int d, int n, int m)
{
    a64_put(a, 0x9B200000 | m << 16 | XZR << 10 | n << 5 | d);
}
static inline void a64_umull(A64 *a, int d, int n, int m)
{
    a64_put(a, 0x9BA00000 | m << 16 | XZR << 10 | n << 5 | d);
}
static inline void a64_smulh(A64 *a, int d, int n, int m)
{
    a64_put(a, 0x9B400000 | m << 16 | XZR << 10 | n << 5 | d);
}
static inline void a64_umulh(A64 *a, int d, int n, int m)
{
    a64_put(a, 0x9BC00000 | m << 16 | XZR << 10 | n << 5 | d);
}
static inline void a64_sdiv(A64 *a, int sf, int d, int n, int m)
{
    a64_put(a, SF(sf) | 0x1AC00C00 | m << 16 | n << 5 | d);
}
static inline void a64_udiv(A64 *a, int sf, int d, int n, int m)
{
    a64_put(a, SF(sf) | 0x1AC00800 | m << 16 | n << 5 | d);
}

/* --- one-source --- */
static inline void a64_clz(A64 *a, int sf, int d, int n)
{
    a64_put(a, SF(sf) | 0x5AC01000 | n << 5 | d);
}
static inline void a64_rev(A64 *a, int sf, int d, int n)
{
    a64_put(a, sf ? 0xDAC00C00 | n << 5 | d : 0x5AC00800 | n << 5 | d);
}
static inline void a64_rev16(A64 *a, int d, int n)
{
    a64_put(a, 0x5AC00400 | n << 5 | d);
}

/* --- conditional select --- */
static inline void a64_csel(A64 *a, int sf, int d, int n, int m, int cond)
{
    a64_put(a, SF(sf) | 0x1A800000 | m << 16 | cond << 12 | n << 5 | d);
}
static inline void a64_csinc(A64 *a, int sf, int d, int n, int m, int cond)
{
    a64_put(a, SF(sf) | 0x1A800400 | m << 16 | cond << 12 | n << 5 | d);
}
static inline void a64_cset(A64 *a, int sf, int d, int cond)
{
    a64_csinc(a, sf, d, XZR, XZR, cond ^ 1);
}

/* --- loads/stores --- */
/* sizes: 0 = byte, 1 = half, 2 = word, 3 = dword */
static inline bool a64_ldst_uimm(A64 *a, uint32_t opc, int size, int t, int n,
                                 int64_t off)
{
    if (off < 0 || (off & ((1 << size) - 1)) || (off >> size) > 0xfff) {
        return false;
    }
    a64_put(a, (uint32_t)size << 30 | 0x39000000 | opc << 22 |
               (uint32_t)(off >> size) << 10 | n << 5 | t);
    return true;
}
#define LS_STR  0
#define LS_LDR  1
#define LS_LDRSX 2      /* sign-extend to 64 */
static inline void a64_ldst_reg(A64 *a, uint32_t opc, int size, int t, int n,
                                int m)
{
    /* [Xn, Xm] (option LSL/UXTX, no shift) */
    a64_put(a, (uint32_t)size << 30 | 0x38206800 | opc << 22 | m << 16 |
               n << 5 | t);
}
static inline void a64_ldst_unscaled(A64 *a, uint32_t opc, int size, int t,
                                     int n, int off)
{
    a64_put(a, (uint32_t)size << 30 | 0x38000000 | opc << 22 |
               ((uint32_t)off & 0x1ff) << 12 | n << 5 | t);
}
static inline void a64_ldp(A64 *a, int t1, int t2, int n, int off)
{
    a64_put(a, 0xA9400000 | ((uint32_t)(off / 8) & 0x7f) << 15 | t2 << 10 |
               n << 5 | t1);
}
static inline void a64_stp(A64 *a, int t1, int t2, int n, int off)
{
    a64_put(a, 0xA9000000 | ((uint32_t)(off / 8) & 0x7f) << 15 | t2 << 10 |
               n << 5 | t1);
}

/* --- branches --- */
static inline void a64_b(A64 *a, int64_t off)     /* byte offset */
{
    a64_put(a, 0x14000000 | ((uint32_t)(off >> 2) & 0x3ffffff));
}
static inline void a64_bcond(A64 *a, int cond, int64_t off)
{
    a64_put(a, 0x54000000 | ((uint32_t)(off >> 2) & 0x7ffff) << 5 | cond);
}
static inline void a64_cbz(A64 *a, int sf, bool nz, int t, int64_t off)
{
    a64_put(a, SF(sf) | 0x34000000 | (nz ? 1u << 24 : 0) |
               ((uint32_t)(off >> 2) & 0x7ffff) << 5 | t);
}
static inline void a64_tbz(A64 *a, bool nz, int t, int bit, int64_t off)
{
    a64_put(a, 0x36000000 | (nz ? 1u << 24 : 0) | (uint32_t)(bit >> 5) << 31 |
               (uint32_t)(bit & 31) << 19 |
               ((uint32_t)(off >> 2) & 0x3fff) << 5 | t);
}
static inline void a64_br(A64 *a, int n)  { a64_put(a, 0xD61F0000 | n << 5); }
static inline void a64_ret(A64 *a)        { a64_put(a, 0xD65F03C0); }
static inline void a64_bl(A64 *a, int64_t off)    /* byte offset */
{
    a64_put(a, 0x94000000 | ((uint32_t)(off >> 2) & 0x3ffffff));
}
static inline void a64_blr(A64 *a, int n) { a64_put(a, 0xD63F0000 | n << 5); }
#define A64_BTI_J   0xD503249F
#define A64_DMB_ISH 0xD5033BBF
#define A64_DMB_ISHST 0xD5033ABF

/* --- scalar floating point (V registers 0..31, double unless noted) --- */
static inline void a64_fp2(A64 *a, uint32_t op, int d, int n, int m)
{
    a64_put(a, op | m << 16 | n << 5 | d);
}
#define F_FMUL 0x1E600800
#define F_FDIV 0x1E601800
#define F_FADD 0x1E602800
#define F_FSUB 0x1E603800
static inline void a64_fp3(A64 *a, uint32_t op, int d, int n, int m, int acc)
{
    a64_put(a, op | m << 16 | acc << 10 | n << 5 | d);
}
#define F_FMADD  0x1F400000     /* d = acc + n*m */
#define F_FMSUB  0x1F408000     /* d = acc - n*m */
#define F_FNMADD 0x1F600000     /* d = -acc - n*m */
#define F_FNMSUB 0x1F608000     /* d = -acc + n*m */
static inline void a64_fp1(A64 *a, uint32_t op, int d, int n)
{
    a64_put(a, op | n << 5 | d);
}
#define F_FMOV   0x1E604000
#define F_FABS   0x1E60C000
#define F_FNEG   0x1E614000
#define F_FSQRT  0x1E61C000
#define F_CVT_SD 0x1E624000     /* s <- d */
#define F_CVT_DS 0x1E22C000     /* d <- s */
#define F_FMOV_DX 0x9E670000    /* d <- x */
#define F_FMOV_XD 0x9E660000    /* x <- d */
#define F_FMOV_SW 0x1E270000    /* s <- w */
#define F_FMOV_WS 0x1E260000    /* w <- s */
#define F_FCVTZS_XD 0x9E780000
#define F_FCVTZS_WD 0x1E780000
#define F_FCVTNS_XD 0x9E600000
#define F_FCVTNS_WD 0x1E600000
#define F_SCVTF_DX  0x9E620000
static inline void a64_fcmp(A64 *a, int n, int m)
{
    a64_put(a, 0x1E602000 | m << 16 | n << 5);
}
static inline void a64_fcmp0(A64 *a, int n)
{
    a64_put(a, 0x1E602008 | n << 5);
}
static inline void a64_fcmp_s(A64 *a, int n, int m)
{
    a64_put(a, 0x1E202000 | m << 16 | n << 5);
}
static inline void a64_fcsel(A64 *a, int d, int n, int m, int cond)
{
    a64_put(a, 0x1E600C00 | m << 16 | cond << 12 | n << 5 | d);
}
/* ldr/str Dt, [Xn, #off] (off multiple of 8, < 32K) */
static inline void a64_ldst_d(A64 *a, bool load, int t, int n, int off)
{
    a64_put(a, (load ? 0xFD400000 : 0xFD000000) | (uint32_t)(off / 8) << 10 |
               n << 5 | t);
}

/* --- AdvSIMD (vector V registers) --- */
static inline void a64_v3(A64 *a, uint32_t op, int d, int n, int m)
{
    a64_put(a, op | m << 16 | n << 5 | d);
}
static inline void a64_v2(A64 *a, uint32_t op, int d, int n)
{
    a64_put(a, op | n << 5 | d);
}
#define V_FADD  0x4E20D400      /* .4s */
#define V_FSUB  0x4EA0D400
#define V_FMUL  0x6E20DC00
#define V_FMLA  0x4E20CC00      /* d += n * m (fused) */
#define V_FMAX  0x4E20F400
#define V_FMIN  0x4EA0F400
#define V_FACGT 0x6EA0EC00      /* |n| > |m| */
#define V_FCMEQ 0x4E20E400
#define V_AND   0x4E201C00      /* .16b */
#define V_BIC   0x4E601C00
#define V_ORR   0x4EA01C00
#define V_EOR   0x6E201C00
#define V_BSL   0x6E601C00      /* d = (d & n) | (~d & m) */
#define V_TBL2  0x4E002000      /* {n, n+1}[m] */
#define V_TBL1  0x4E000000
#define V_ZIP1  0x4E803800      /* .4s */
#define V_ZIP2  0x4E807800
#define V_FNEG  0x6EA0F800      /* 2-operand */
#define V_MVN   0x6E205800
#define V_REV64 0x4E200800
#define V_FCMEQZ 0x4EA0D800
#define V_UMAXV 0x6EB0A800
#define V_DUPW  0x4E040C00      /* dup .4s, wN */
static inline void a64_v_ext(A64 *a, int d, int n, int m, int imm)
{
    a64_put(a, 0x6E000000 | m << 16 | imm << 11 | n << 5 | d);
}
static inline void a64_v_dup_lane(A64 *a, int d, int n, int lane)
{
    a64_put(a, 0x4E000400 | (lane << 3 | 4) << 16 | n << 5 | d);
}
/* ldr/str Qt, [Xn, #off] (off multiple of 16, < 64K) */
static inline void a64_ldst_q(A64 *a, bool load, int t, int n, int off)
{
    a64_put(a, (load ? 0x3DC00000 : 0x3D800000) | (uint32_t)(off / 16) << 10 |
               n << 5 | t);
}
/* ldr/str Qt, [Xn, Xm] */
static inline void a64_ldst_q_reg(A64 *a, bool load, int t, int n, int m)
{
    a64_put(a, (load ? 0x3CE06800 : 0x3CA06800) | m << 16 | n << 5 | t);
}

/* patch a previously emitted branch at *at to target *to */
static inline void a64_patch_b(uint32_t *at, uint32_t *to)
{
    int64_t off = (uint8_t *)to - (uint8_t *)at;
    uint32_t i = *at;
    if ((i & 0x7C000000) == 0x14000000) {               /* b, bl */
        *at = (i & 0xFC000000) | ((uint32_t)(off >> 2) & 0x3ffffff);
    } else if ((i & 0xFF000010) == 0x54000000) {        /* b.cond */
        *at = (i & 0xFF00001F) | ((uint32_t)(off >> 2) & 0x7ffff) << 5;
    } else if ((i & 0x7E000000) == 0x34000000) {        /* cbz/cbnz */
        *at = (i & 0xFF00001F) | ((uint32_t)(off >> 2) & 0x7ffff) << 5;
    } else if ((i & 0x7E000000) == 0x36000000) {        /* tbz/tbnz */
        *at = (i & 0xFFF8001F) | ((uint32_t)(off >> 2) & 0x3fff) << 5;
    }
}

/* load a 64-bit constant */
static inline void a64_movi(A64 *a, int d, uint64_t v)
{
    if (!(v >> 32)) {
        uint32_t w = v;
        if (!(w >> 16)) {
            a64_movz(a, 0, d, w, 0);
            return;
        }
        if ((w & 0xffff) == 0xffff) {
            a64_movn(a, 0, d, ~w >> 16, 1);
            return;
        }
    }
    if ((int64_t)v < 0 && (int64_t)v >= -0x10000) {
        a64_movn(a, 1, d, ~v, 0);
        return;
    }
    uint32_t enc;
    if (a64_limm(v, 1, &enc)) {
        a64_put(a, SF(1) | A_ORRI | enc | XZR << 5 | d);
        return;
    }
    bool first = true;
    for (int hw = 0; hw < 4; hw++) {
        uint16_t part = v >> (hw * 16);
        if (part || (hw == 3 && first)) {
            if (first) {
                a64_movz(a, 1, d, part, hw);
                first = false;
            } else {
                a64_movk(a, 1, d, part, hw);
            }
        }
    }
    if (first) {
        a64_movz(a, 1, d, 0, 0);
    }
}

#endif

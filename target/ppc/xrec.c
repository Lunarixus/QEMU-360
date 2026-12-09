/*
 * xrec: Xenon PowerPC -> AArch64 recompiler.
 *
 * A guest block is compiled straight to host code inside QEMU's
 * TranslationBlock framework, in place of TCG: QEMU still owns TB lookup,
 * chaining, invalidation, interrupts, exceptions, the MMU and devices.
 * Blocks follow the conventions of the TCG aarch64 backend (env in X19,
 * entry exit-request check, goto_tb patch sites, exits through the
 * epilogue) and record per-instruction unwind data, so the rest of QEMU
 * can't tell them apart from TCG blocks.  An instruction xrec doesn't
 * handle ends the block there (or, as the first instruction, leaves the
 * block to TCG).  X360_XREC=1 turns it on.
 *
 * Guest registers (GPRs, CR fields, LR, CTR, XER.CA/SO) are cached in host
 * registers within a block and written back at exits and before calls;
 * FPRs and VRs likewise in NEON registers.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */

#include "qemu/osdep.h"
#include "qemu/memalign.h"
#include "cpu.h"
#include "exec/translation-block.h"
#include "exec/memopidx.h"
#include "exec/x360-stats.h"
#include "tcg/tcg.h"
#include "tcg/tcg-ldst.h"
#include "accel/tcg/cpu-ldst-common.h"
#include "accel/tcg/cpu-ldst.h"
#include "tcg/insn-start-words.h"
#include "hw/core/cpu.h"
#include "internal.h"
#include "xrec.h"
#include "accel/tcg/tb-jmp-cache.h"
#include "accel/tcg/tb-hash.h"
#include "xrec-a64.h"

const void *helper_lookup_tb_ptr(CPUPPCState *env);
void HELPER(ppc_maybe_interrupt)(CPUPPCState *env);

/* ------------------------------------------------------------------ */
/* guest state slots                                                   */

enum {
    S_GPR = 0,
    S_CR = 32,
    S_LR = 40,
    S_CTR,
    S_CA,
    S_SO,
    S_OV,
    S_N
};

static int slot_off(int s)
{
    if (s < S_CR) {
        return offsetof(CPUPPCState, gpr) + 8 * s;
    }
    if (s < S_LR) {
        return offsetof(CPUPPCState, crf) + 4 * (s - S_CR);
    }
    switch (s) {
    case S_LR:  return offsetof(CPUPPCState, lr);
    case S_CTR: return offsetof(CPUPPCState, ctr);
    case S_CA:  return offsetof(CPUPPCState, ca);
    case S_SO:  return offsetof(CPUPPCState, so);
    case S_OV:  return offsetof(CPUPPCState, ov);
    }
    g_assert_not_reached();
}

static bool slot_is32(int s)
{
    return s >= S_CR && s < S_LR;
}

/* host registers usable as a guest register cache */
static const int cache_regs[] = {
    X20, X21, X22, X23, X24, X25, X26,              /* callee-saved */
    X9, X10, X11, X12, X13, X14, X15,               /* caller-saved */
    X27,                        /* PTB: only in blocks without table access */
};
#define N_CACHE ARRAY_SIZE(cache_regs)

/*
 * Pinned guest GPRs (X360_XREC_PIN=1, opt-in): X20-X26 (the first
 * cache_regs) across chained native TBs.  A TB's cold entry loads them from
 * env and falls into its warm entry, where chained jumps from other native
 * TBs land with them live.  They are stored to env at every exit to C
 * (exit_ret), every indirect exit and every helper spill (always dirty);
 * plain chained exits leave them live.
 */
#define PIN_N 7
static const int pin_gpr[PIN_N] = { 3, 4, 8, 9, 10, 11, 1 };
static int xrec_pin = -1;
#define PIN_WARM_OFF 20             /* bti + 3 ldp + ldr */

static bool reg_caller_saved(int r)
{
    return r < X19;
}

/* scratch: X0-X8 (X0-X4 also call arguments), X16, X17, X30 */
#define T_EA  X8        /* effective address */
#define T_FULL X7       /* xenon update-form full sum */
/* TCG's per-frame temp buffer starts at SP + TCG_STATIC_CALL_ARGS_SIZE */
#define XSTK 128

/*
 * V-register cache slots ("fslots"): 0-31 FPRs, 32-159 VRs 0-127 (VR 128,
 * the scratch "VR128", is never cached).  Both share the host pool
 * V20-V31 (caller-saved: synced around every call).
 */
#define FS_N 160
#define FS_VR(vr) (32 + (vr))
typedef struct FMask {
    uint64_t w[3];
} FMask;

static inline bool fm_has(FMask m, int i)
{
    return (m.w[i >> 6] >> (i & 63)) & 1;
}

static inline void fm_add(FMask *m, int i)
{
    m->w[i >> 6] |= 1ULL << (i & 63);
}

static const FMask fm_none;

/* an out-of-line softmmu slow path */
typedef struct SlowPath {
    uint32_t *branch;           /* b.ne to patch */
    uint32_t *join;             /* return here */
    bool store, sext;
    int size;                   /* 0..3 */
    MemOp mop;
    int val_slot;               /* load dest / store source */
    int src_reg;                /* store: host reg holding the value */
    uint64_t dirty;             /* slots to spill */
    FMask fdirty, floaded;      /* V reg cache state at the access */
    bool table;                 /* page-table fast path: refilling helpers */
    uint64_t reload;            /* caller-saved cached slots to reload */
    int8_t vhost;               /* vector load: the dest VR's cache reg */
    uintptr_t retaddr;
} SlowPath;

#define XREC_MAX 128            /* insns per block */

/* an out-of-line NaN result fix-up (PPC NaN operand priority) */
typedef struct NanFix {
    uint32_t *branch, *join;
    int8_t vregs[3];            /* operand V regs, in priority order */
    int n;
} NanFix;

typedef struct Ctx {
    A64 a;
    NanFix nanfix[128];
    int nnanfix;
    CPUPPCState *env;
    TranslationBlock *tb;
    uint64_t pc;                /* current guest insn */
    bool sf;                    /* 64-bit mode */
    int mmu_idx;
    int8_t host[S_N];           /* cached host reg or -1 */
    uint64_t loaded, dirty;     /* slot bitmasks */
    int next_free;
    SlowPath slow[256];
    int nslow;
    bool ended;                 /* the block ended (exit emitted) */
    bool fpu;                   /* MSR[FP]: FP loads/stores/moves */
    bool fpa;                   /* native FP arithmetic (relaxed FPSCR) */
    bool fpbase;                /* FPB holds env + FPB_OFF */
    uint64_t used, written;     /* slots the block reads / writes */
    uint32_t uses[S_N];         /* pass 1: accesses per slot */
    /* pass 1 access log (insn, slot): reweights uses[] for loop bodies */
    struct { int16_t i; uint8_t s; } acc[1024];
    int nacc;
    int icd;                    /* env offset of icount_decr.u32 */
    int cur;                    /* index of the insn being translated */
    int nexit;                  /* goto_tb slots used (2 at most) */
    /*
     * Internal branches.  Pass 1 translates every direct branch as an exit
     * (lazy register loads, exact) and notes the targets.  If some target
     * is an insn of the block, pass 2 translates it again with every slot
     * the block uses loaded at entry and every slot it writes kept dirty:
     * the register state is then the same at every insn, so a branch can
     * jump to any insn's code (forward, or backward as a loop).
     */
    bool sb;                    /* superblocks: bc doesn't end the block */
    bool fixed;                 /* pass 2: constant register state */
    bool fpbase_at_entry;       /* pass 2: set FPB up at entry */
    bool fast;                  /* page-table loads/stores */
    bool ptbase;                /* PTB loaded */
    bool ptbase_at_entry;
    bool vmx;                   /* MSR[VR]: AltiVec/VMX128 */
    /* FPR cache: V20..V31 (caller-saved: synced around every call) */
    int8_t fhost[FS_N];
    FMask floaded, fdirty, fused, fwritten;
    int fnext;
    struct { uint32_t *branch, *join; uint32_t insn; uint64_t dirty, reload;
             FMask fdirty, floaded; int vd; } vslow[128];
    int nvslow;
    int n1;                     /* pass 1 insn count */
    int16_t tgt[XREC_MAX];      /* pass 1: direct branch target index */
    uint32_t *lab[XREC_MAX];    /* pass 2: code of each insn */
    struct { uint32_t *site; int t; } fwd[XREC_MAX];
    int nfwd;
    /*
     * VRs (0-128) known to hold no denormal lanes since the block's start
     * or the last branch target: results of checked float ops (the exact
     * path flushes them too), compare masks, int->float conversions and
     * word moves of such VRs.  Their denormal input check is skipped.
     */
    uint64_t vclean[3];
    bool vslow_pending;         /* vcheck added a vslow, join not set yet */
    uint32_t *icnt_add;         /* X360_XREC_COUNT: add to patch with n */
    int xkind;                  /* xstat kind of the next lookup exit */
} Ctx;

/* FPRs are past the reach of [env, #imm]: a base register for them */
#define FPB X28
/*
 * FPB = env + FPB_OFF: env->vsr, 16-aligned, so that both FPRs ([FPB, #8k])
 * and every VR incl. VMX128 ([FPB, #16k]) are one scaled load/store away
 * (fpr_offset(0) itself is 8 past that on a little-endian host).
 */
#define FPB_OFF ((int)offsetof(CPUPPCState, vsr))
/* the page table of the block's mmu_idx (xrec_pt) */
#define PTB X27

#define SBIT(s) (1ULL << (s))

/* guest pages (XPAGE_BITS is 12 on PPC) */
#define XPAGE_BITS 12
#define XPAGE_SIZE (1 << XPAGE_BITS)
#define XPAGE_MASK (~(uint64_t)(XPAGE_SIZE - 1))

static int xrec_count;
static void xstat(Ctx *c, int k);

/* ------------------------------------------------------------------ */
/* emit helpers                                                        */

/* load/store a slot to/from env */
static void slot_ld(Ctx *c, int s, int r)
{
    a64_ldst_uimm(&c->a, LS_LDR, slot_is32(s) ? 2 : 3, r, X19, slot_off(s));
}

static void slot_st(Ctx *c, int s, int r)
{
    a64_ldst_uimm(&c->a, LS_STR, slot_is32(s) ? 2 : 3, r, X19, slot_off(s));
}

static int slot_host(Ctx *c, int s)
{
    if (c->host[s] < 0 && c->next_free < (int)N_CACHE - (c->fast ? 1 : 0)) {
        c->host[s] = cache_regs[c->next_free++];
    }
    return c->host[s];
}

static void note_use(Ctx *c, int s)
{
    c->uses[s]++;
    if (!c->fixed && c->nacc < (int)ARRAY_SIZE(c->acc)) {
        c->acc[c->nacc].i = c->cur;
        c->acc[c->nacc].s = s;
        c->nacc++;
    }
}

/* X360_XREC_CSTAT=1: static slot accesses, cached vs left in env */
static uint64_t xrec_cstat[2];
static int xrec_cstat_on = -1;

/* value of slot s in a host register (scratch if not cacheable) */
static int rd(Ctx *c, int s, int scratch)
{
    c->used |= SBIT(s);
    note_use(c, s);
    int h = slot_host(c, s);
    if (unlikely(xrec_cstat_on < 0)) {
        xrec_cstat_on = getenv("X360_XREC_CSTAT") != NULL;
    }
    if (xrec_cstat_on && c->fixed == false) {
        xrec_cstat[h < 0]++;
        if (((xrec_cstat[0] + xrec_cstat[1]) & 0xffff) == 0) {
            fprintf(stderr,
                    "xrec cstat: reads cached %" PRIu64 " env %" PRIu64
                    " (%.1f%% env)\n",
                    xrec_cstat[0], xrec_cstat[1],
                    100.0 * xrec_cstat[1] / (xrec_cstat[0] + xrec_cstat[1]));
        }
    }
    if (h < 0) {
        slot_ld(c, s, scratch);
        return scratch;
    }
    if (!(c->loaded & SBIT(s))) {
        slot_ld(c, s, h);
        c->loaded |= SBIT(s);
    }
    return h;
}

/* register to compute slot s into; finish with wr_end */
static int wr_reg(Ctx *c, int s, int scratch)
{
    c->used |= SBIT(s);
    c->written |= SBIT(s);
    note_use(c, s);
    int h = slot_host(c, s);
    return h < 0 ? scratch : h;
}

static void wr_end(Ctx *c, int s, int r)
{
    c->used |= SBIT(s);
    c->written |= SBIT(s);
    int h = c->host[s];
    if (h < 0) {
        slot_st(c, s, r);
        return;
    }
    if (r != h) {
        a64_mov(&c->a, !slot_is32(s), h, r);
    }
    c->loaded |= SBIT(s);
    c->dirty |= SBIT(s);
}

/* store all dirty cached slots (mask) */
static void spill(Ctx *c, uint64_t mask)
{
    for (int s = 0; s < S_N; s++) {
        if ((mask & SBIT(s)) && c->host[s] >= 0) {
            slot_st(c, s, c->host[s]);
        }
    }
}

static uint64_t caller_saved_loaded(Ctx *c)
{
    uint64_t m = 0;
    for (int s = 0; s < S_N; s++) {
        if ((c->loaded & SBIT(s)) && reg_caller_saved(c->host[s])) {
            m |= SBIT(s);
        }
    }
    return m;
}

static void reload(Ctx *c, uint64_t mask)
{
    for (int s = 0; s < S_N; s++) {
        if (mask & SBIT(s)) {
            slot_ld(c, s, c->host[s]);
        }
    }
}

static void call_abs(Ctx *c, const void *fn)
{
    memset(c->vclean, 0, sizeof(c->vclean));    /* a helper may write VRs */
    a64_movi(&c->a, X16, (uintptr_t)fn);
    a64_blr(&c->a, X16);
}

/* d = n + imm (64-bit), any imm */
static void add_imm(Ctx *c, int sf, int d, int n, int64_t imm)
{
    if (imm >= 0 && imm < 4096) {
        if (imm || d != n) {
            a64_addsub_imm(&c->a, A_ADDI, sf, d, n, imm, 0);
        }
    } else if (imm < 0 && imm > -4096) {
        a64_addsub_imm(&c->a, A_SUBI, sf, d, n, -imm, 0);
    } else if (imm >= 0 && !(imm & 0xfff) && imm < (1 << 24)) {
        a64_addsub_imm(&c->a, A_ADDI, sf, d, n, imm >> 12, 1);
    } else if (imm < 0 && !(-imm & 0xfff) && -imm < (1 << 24)) {
        a64_addsub_imm(&c->a, A_SUBI, sf, d, n, (-imm) >> 12, 1);
    } else {
        a64_movi(&c->a, X17, imm);
        a64_addsub_reg(&c->a, A_ADD, sf, d, n, X17, 0, 0);
    }
}

/* logical op with immediate: d = n OP imm */
static void logic_imm(Ctx *c, uint32_t opi, uint32_t opr, int sf, int d,
                      int n, uint64_t imm)
{
    uint32_t enc;
    if (a64_limm(imm, sf, &enc)) {
        a64_put(&c->a, SF(sf) | opi | enc | n << 5 | d);
    } else {
        a64_movi(&c->a, X17, imm);
        a64_logic(&c->a, opr, sf, d, n, X17, 0, 0);
    }
}

/* cmp n, imm (signed imm) */
static void cmp_imm(Ctx *c, int sf, int n, int64_t imm)
{
    if (imm >= 0 && imm < 4096) {
        a64_addsub_imm(&c->a, A_SUBSI, sf, XZR, n, imm, 0);
    } else if (imm < 0 && imm > -4096) {
        a64_addsub_imm(&c->a, A_ADDSI, sf, XZR, n, -imm, 0);
    } else {
        a64_movi(&c->a, X17, imm);
        a64_addsub_reg(&c->a, A_SUBS, sf, XZR, n, X17, 0, 0);
    }
}

/*
 * CR field from the flags of a compare: LT/GT/EQ (signed or unsigned)
 * | XER.SO.
 */
static void crf_from_flags(Ctx *c, int crf, bool sign)
{
    int so = rd(c, S_SO, X17);
    if (so == X17) {
        a64_mov(&c->a, 0, X6, X17);
        so = X6;
    }
    a64_movz(&c->a, 0, X16, 4, 0);
    a64_movz(&c->a, 0, X17, 8, 0);
    a64_csel(&c->a, 0, X16, X17, X16, sign ? C_LT : C_LO);
    a64_movz(&c->a, 0, X17, 2, 0);
    a64_csel(&c->a, 0, X16, X17, X16, C_EQ);
    int d = wr_reg(c, S_CR + crf, X16);
    a64_logic(&c->a, A_ORR, 0, d, X16, so, 0, 0);
    wr_end(c, S_CR + crf, d);
}

/* CR0 from a result (signed compare with 0, 32-bit in narrow mode) */
static void rc0(Ctx *c, int r)
{
    a64_addsub_imm(&c->a, A_SUBSI, c->sf, XZR, r, 0, 0);
    crf_from_flags(c, 0, true);
}

/* ------------------------------------------------------------------ */
/* exits                                                               */

static void fspill(Ctx *c, FMask mask);
static void freload(Ctx *c, FMask mask);

static uint64_t pin_mask(void)
{
    uint64_t m = 0;
    if (xrec_pin) {
        for (int i = 0; i < PIN_N; i++) {
            m |= SBIT(S_GPR + pin_gpr[i]);
        }
    }
    return m;
}

/* pinned slots live in X20-X26 from the block's start (after ctx resets) */
static void pin_setup(Ctx *c)
{
    if (!xrec_pin) {
        return;
    }
    for (int i = 0; i < PIN_N; i++) {
        int s = S_GPR + pin_gpr[i];
        c->host[s] = cache_regs[i];
        c->loaded |= SBIT(s);
        c->dirty |= SBIT(s);
    }
    if (c->next_free < PIN_N) {
        c->next_free = PIN_N;
    }
}

/* env <- the pinned registers (before leaving native code) */
static void pin_store(Ctx *c)
{
    if (!xrec_pin) {
        return;
    }
    A64 *a = &c->a;
    int o3 = slot_off(S_GPR + 3), o8 = slot_off(S_GPR + 8),
        o10 = slot_off(S_GPR + 10);
    a64_stp(a, X20, X21, X19, o3);
    a64_stp(a, X22, X23, X19, o8);
    a64_stp(a, X24, X25, X19, o10);
    a64_ldst_uimm(a, LS_STR, 3, X26, X19, slot_off(S_GPR + 1));
}

/* the pinned registers <- env (cold entry): PIN_WARM_OFF - 4 bytes */
static void pin_load(Ctx *c)
{
    A64 *a = &c->a;
    a64_ldp(a, X20, X21, X19, slot_off(S_GPR + 3));
    a64_ldp(a, X22, X23, X19, slot_off(S_GPR + 8));
    a64_ldp(a, X24, X25, X19, slot_off(S_GPR + 10));
    a64_ldst_uimm(a, LS_LDR, 3, X26, X19, slot_off(S_GPR + 1));
}

/* before a chained exit: pinned registers stay live */
static void writeback(Ctx *c)
{
    spill(c, c->dirty & ~pin_mask());
    fspill(c, c->fdirty);
}

static void exit_ret(Ctx *c, uintptr_t val)
{
    pin_store(c);
    a64_movi(&c->a, X0, val);
    int64_t off = (uint8_t *)tcg_tb_ret_addr_export - (uint8_t *)c->a.p;
    if (off >= -(1 << 27) && off < (1 << 27)) {
        a64_b(&c->a, off);
    } else {
        a64_movi(&c->a, X16, (uintptr_t)tcg_tb_ret_addr_export);
        a64_br(&c->a, X16);
    }
}

static void set_nip_reg(Ctx *c, int r)
{
    a64_ldst_uimm(&c->a, LS_STR, 3, r, X19, offsetof(CPUPPCState, nip));
}

static int xrec_inline_lookup = -1;

/* env-relative offset of a CPUState field */
#define CPU_OFF(field) ((int)(offsetof(ArchCPU, parent_obj.field) - \
                              offsetof(ArchCPU, env)))

/*
 * tb_lookup()'s jump cache probe, inline (helper_lookup_tb_ptr is what
 * runs on a miss): hit if the entry's pc is r and the TB's flags and
 * cflags are those of this block (nothing in a block changes them).
 * Scratch X16, X17, X30, X2; r is kept.
 */
static void jmp_cache_probe(Ctx *c, int r)
{
    A64 *a = &c->a;
    QEMU_BUILD_BUG_ON(TARGET_PAGE_BITS - TB_JMP_PAGE_BITS != 4);
    a64_movi(a, X17, CPU_OFF(tb_jmp_cache));
    a64_ldst_reg(a, LS_LDR, 3, X16, X19, X17);
    /*
     * hash = ((t >> 4) & TB_JMP_PAGE_MASK) | (t & TB_JMP_ADDR_MASK),
     * t = pc ^ pc >> 4
     */
    a64_logic(a, A_EOR, 1, X17, r, r, SH_LSR, 4);
    a64_lsr_i(a, 1, X30, X17, 4);
    logic_imm(c, A_ANDI, A_AND, 1, X30, X30, TB_JMP_PAGE_MASK);
    logic_imm(c, A_ANDI, A_AND, 1, X17, X17, TB_JMP_ADDR_MASK);
    a64_logic(a, A_ORR, 1, X17, X17, X30, 0, 0);
    a64_addsub_reg(a, A_ADD, 1, X16, X16, X17, SH_LSL, 4);
    a64_ldp(a, X16, X17, X16, offsetof(CPUJumpCache, array));  /* tb, pc */
    a64_addsub_reg(a, A_SUBS, 1, XZR, X17, r, 0, 0);
    uint32_t *m1 = a->p;
    a64_bcond(a, C_NE, 0);
    uint32_t *m2 = a->p;
    a64_cbz(a, 1, false, X16, 0);
    a64_ldst_uimm(a, LS_LDR, 2, X17, X16, offsetof(TranslationBlock, flags));
    a64_movi(a, X30, c->tb->flags);
    a64_addsub_reg(a, A_SUBS, 0, XZR, X17, X30, 0, 0);
    uint32_t *m3 = a->p;
    a64_bcond(a, C_NE, 0);
    a64_ldst_uimm(a, LS_LDR, 2, X17, X16, offsetof(TranslationBlock, cflags));
    a64_movi(a, X30, tb_cflags(c->tb));
    a64_addsub_reg(a, A_SUBS, 0, XZR, X17, X30, 0, 0);
    uint32_t *m4 = a->p;
    a64_bcond(a, C_NE, 0);
    /* as the helper: by definition a TB just finished, so I/O is OK */
    a64_movz(a, 0, X17, 1, 0);
    a64_ldst_unscaled(a, LS_STR, 0, X17, X19, CPU_OFF(neg.can_do_io));
    if (xrec_pin) {
        /* a native TB: its warm entry (pinned registers are still live) */
        a64_ldst_uimm(a, LS_LDR, 0, X17, X16,
                      offsetof(TranslationBlock, native));
        a64_ldst_uimm(a, LS_LDR, 3, X16, X16,
                      offsetof(TranslationBlock, tc.ptr));
        uint32_t *cold = a->p;
        a64_cbz(a, 0, false, X17, 0);
        a64_addsub_imm(a, A_ADDI, 1, X16, X16, PIN_WARM_OFF, 0);
        a64_patch_b(cold, a->p);
        a64_br(a, X16);
    } else {
        a64_ldst_uimm(a, LS_LDR, 3, X16, X16,
                      offsetof(TranslationBlock, tc.ptr));
        a64_br(a, X16);
    }
    a64_patch_b(m1, a->p);
    a64_patch_b(m2, a->p);
    a64_patch_b(m3, a->p);
    a64_patch_b(m4, a->p);
}

/* indirect exit to the guest address in register r (X1..X7) */
static void exit_lookup_reg(Ctx *c, int r)
{
    xstat(c, c->xkind);
    c->xkind = 2;
    pin_store(c);
    set_nip_reg(c, r);
    if (tb_cflags(c->tb) & CF_NO_GOTO_PTR) {
        int64_t off = (uint8_t *)tcg_code_gen_epilogue - (uint8_t *)c->a.p;
        if (off >= -(1 << 27) && off < (1 << 27)) {
            a64_b(&c->a, off);
        } else {
            a64_movi(&c->a, X16, (uintptr_t)tcg_code_gen_epilogue);
            a64_br(&c->a, X16);
        }
        return;
    }
    if (xrec_inline_lookup) {
        jmp_cache_probe(c, r);
    }
    xstat(c, 3);
    a64_mov(&c->a, 1, X0, X19);
    call_abs(c, (const void *)helper_lookup_tb_ptr);
    a64_br(&c->a, X0);
}

/* direct exit n to guest address dest (state already written back) */
static void exit_goto(Ctx *c, uint64_t dest);

/* ------------------------------------------------------------------ */
/* return-address ring (CPUState.xrec_ras)                             */

#define RAS_N 32
#define RAS_SP ((int)offsetof(CPUPPCState, xrec_ras_sp))
int xrec_ras_on = -1; /* also X360_CTL ras=0|1 (flushes TBs) */

/* narrow mode only: an entry packs the 32-bit return pc with the flags hash */
static bool ras_ok(Ctx *c)
{
    return xrec_ras_on && !c->sf &&
           !(tb_cflags(c->tb) & (CF_NO_GOTO_TB | CF_NO_GOTO_PTR));
}

static uint64_t ras_key(Ctx *c)
{
    uint32_t k = c->tb->flags * 0x9E3779B1u ^ tb_cflags(c->tb) * 0x85EBCA6Bu;
    return (uint64_t)(k & 0x7fffffff) << 32;    /* never all-ones */
}

/* every vCPU's ring (TBs are shared), set up before the first RAS block */
static void ras_setup(void)
{
    static GMutex lock;
    static bool done;
    CPUState *cpu;
    if (qatomic_read(&done)) {
        return;
    }
    g_mutex_lock(&lock);
    CPU_FOREACH(cpu) {
        if (!cpu->xrec_ras) {
            uint64_t *r = qemu_memalign(512, RAS_N * 16);
            memset(r, 0xff, RAS_N * 16);
            CPUPPCState *env = cpu_env(cpu);
            env->xrec_ras_sp = (uintptr_t)r;
            cpu->xrec_ras_spp = &env->xrec_ras_sp;
            qatomic_set(&cpu->xrec_ras, r);
        }
    }
    qatomic_set(&done, true);
    g_mutex_unlock(&lock);
}

/* bfxil xd, xn, #0, #9: the ring index bits (512-byte ring) */
static void ras_wrap(A64 *a, int d, int n)
{
    a64_put(a, 0xB3400000 | 0 << 16 | 8 << 10 | n << 5 | d);
}

/*
 * A guest call whose state is written back: host bl to the call path, so
 * the host continuation (a direct exit to the return address) is in X30
 * and the host's return stack has it.  emit_exit emits the jump to the
 * callee (X5 or a constant target are kept).
 */
static void ras_call(Ctx *c, uint64_t gret, void (*emit_exit)(Ctx *, uint64_t),
                     uint64_t arg)
{
    A64 *a = &c->a;
    ras_setup();
    uint32_t *call = a->p;
    a64_bl(a, 0);
    exit_goto(c, gret);                     /* continuation: return here */
    a64_patch_b(call, a->p);
    a64_ldst_uimm(a, LS_LDR, 3, X17, X19, RAS_SP);
    a64_addsub_imm(a, A_ADDI, 1, X1, X17, 16, 0);
    ras_wrap(a, X17, X1);
    a64_ldst_uimm(a, LS_STR, 3, X17, X19, RAS_SP);
    a64_movi(a, X1, (uint32_t)gret | ras_key(c));
    a64_stp(a, X1, X30, X17, 0);
    emit_exit(c, arg);
}

/*
 * A guest return to the address in r (state written back): if the ring's
 * top entry is that address with these TB flags, pop it and host-ret to
 * the caller's continuation.  Otherwise falls through.  Scratch X1, X2,
 * X16, X17, X30.
 */
static void ras_return(Ctx *c, int r)
{
    A64 *a = &c->a;
    ras_setup();
    a64_ldst_uimm(a, LS_LDR, 3, X17, X19, RAS_SP);
    a64_ldp(a, X1, X30, X17, 0);
    a64_movi(a, X2, ras_key(c));
    a64_logic(a, A_ORR, 1, X2, X2, r, 0, 0);
    a64_addsub_reg(a, A_SUBS, 1, XZR, X1, X2, 0, 0);
    uint32_t *m1 = a->p;
    a64_bcond(a, C_NE, 0);
    a64_addsub_imm(a, A_SUBI, 1, X1, X17, 16, 0);
    ras_wrap(a, X17, X1);
    a64_ldst_uimm(a, LS_STR, 3, X17, X19, RAS_SP);
    /* as the jump cache probe: a TB just finished, so I/O is OK */
    a64_movz(a, 0, X16, 1, 0);
    a64_ldst_unscaled(a, LS_STR, 0, X16, X19, CPU_OFF(neg.can_do_io));
    xstat(c, 4);
    a64_ret(a);
    a64_patch_b(m1, a->p);
}

static void exit_lookup_x5(Ctx *c, uint64_t unused)
{
    exit_lookup_reg(c, X5);
}

static void exit_goto_arg(Ctx *c, uint64_t dest)
{
    exit_goto(c, dest);
}

static void exit_goto(Ctx *c, uint64_t dest)
{
    if (!c->sf) {
        dest = (uint32_t)dest;
    }
    bool same_page = ((dest ^ c->tb->pc) & XPAGE_MASK) == 0;
    int n = c->nexit;
    if (!same_page || (tb_cflags(c->tb) & CF_NO_GOTO_TB) || n >= 2) {
        a64_movi(&c->a, X1, dest);
        c->xkind = 1;
        exit_lookup_reg(c, X1);
        return;
    }
    xstat(c, 0);
    c->nexit++;
    c->tb->jmp_insn_offset[n] = a64_off(&c->a);
    a64_put(&c->a, 0x14000000);                 /* patched */
    a64_br(&c->a, X16);
    c->tb->jmp_reset_offset[n] = a64_off(&c->a);
    a64_put(&c->a, A64_BTI_J);
    a64_movi(&c->a, X1, dest);
    set_nip_reg(c, X1);
    exit_ret(c, (uintptr_t)tcg_splitwx_to_rx(c->tb) | n);
}

/* ------------------------------------------------------------------ */
/* loads and stores                                                    */

/*
 * Access [T_EA] (EA already formed, 32-bit masked in narrow mode).
 * size: log2 bytes.  For loads the result goes to slot val_slot.
 */
static void mem_access_r(Ctx *c, bool store, int size, bool sext, bool brev,
                         int val_slot, int vreg, bool align);

#define XPT_N (1u << 20)
#define XPT_W XPT_N
static uint64_t xrec_ldub(CPUPPCState *, uint64_t, MemOpIdx, uintptr_t);
static uint64_t xrec_lduw(CPUPPCState *, uint64_t, MemOpIdx, uintptr_t);
static uint64_t xrec_ldul(CPUPPCState *, uint64_t, MemOpIdx, uintptr_t);
static uint64_t xrec_ldq(CPUPPCState *, uint64_t, MemOpIdx, uintptr_t);
static uint64_t xrec_ldsb(CPUPPCState *, uint64_t, MemOpIdx, uintptr_t);
static uint64_t xrec_ldsw(CPUPPCState *, uint64_t, MemOpIdx, uintptr_t);
static uint64_t xrec_ldsl(CPUPPCState *, uint64_t, MemOpIdx, uintptr_t);
static void xrec_stb(CPUPPCState *, uint64_t, uint32_t, MemOpIdx, uintptr_t);
static void xrec_stw(CPUPPCState *, uint64_t, uint32_t, MemOpIdx, uintptr_t);
static void xrec_stl(CPUPPCState *, uint64_t, uint32_t, MemOpIdx, uintptr_t);
static void xrec_stq(CPUPPCState *, uint64_t, uint64_t, MemOpIdx, uintptr_t);
static uint64_t *xpt_ensure(CPUState *cpu, int midx);
static void vr_ldst(Ctx *c, bool load, int q, int vr);
static void fs_ldst(Ctx *c, bool load, int v, int fr);
static void xrec_vld16(CPUPPCState *env, uint64_t ea, uint32_t vr,
                       uintptr_t ra);
static void xrec_vst16(CPUPPCState *env, uint64_t ea, uint32_t vr,
                       uintptr_t ra);
static int xrec_fastmem = -1;

/* PTB = cpu->xrec_pt[mmu_idx], on the block's first table access */
static void ptb_setup(Ctx *c)
{
    if (!c->ptbase) {
        a64_movi(&c->a, X16, CPU_OFF(xrec_pt[c->mmu_idx]));
        a64_ldst_reg(&c->a, LS_LDR, 3, PTB, X19, X16);
        c->ptbase = true;
    }
}

static void mem_access(Ctx *c, bool store, int size, bool sext, bool brev,
                       int val_slot)
{
    mem_access_r(c, store, size, sext, brev, val_slot, -1, false);
}

/*
 * val_slot < 0: the value is a host register instead of a guest slot: the
 * store source vreg (not X0, X16, X17, X30 or T_EA), or for loads X0.
 */
static void mem_access_r(Ctx *c, bool store, int size, bool sext, bool brev,
                         int val_slot, int vreg, bool align)
{
    /* size 4: a 16-byte vector access, EA 16-aligned, vreg = VR number */
    MemOp mop = (size == 4 ? MO_UQ : size) | (brev ? MO_LE : MO_BE) |
                (sext ? MO_SIGN : 0) | (align ? MO_ALIGN : 0);
    CPUTLBEntry *e = NULL;
    int fi = mmuidx_to_fast_index(c->mmu_idx);
    int ofs = (int)(offsetof(CPUNegativeOffsetState, tlb.f[fi]) -
                    sizeof(CPUNegativeOffsetState));
    int store_src = -1;

    (void)e;
    if (store && size == 4) {
        vr_ldst(c, true, 0, vreg);              /* V0 = VR, guest byte order */
        a64_v2(&c->a, V_REV64, 0, 0);
        a64_v_ext(&c->a, 0, 0, 0, 8);
    } else if (store) {
        /* the guest value, byte-swapped for the host store */
        store_src = val_slot >= 0 ? rd(c, val_slot, X2) : vreg;
    }
    uint64_t dirty_now = c->dirty;
    bool table = c->fast && !align;
    uint32_t *br;

    if (table) {
        /* X17 = table[EA >> 12] (write half for stores), 0: slow path */
        ptb_setup(c);
        a64_lsr_i(&c->a, 1, X16, T_EA, XPAGE_BITS);
        if (store) {
            a64_addsub_imm(&c->a, A_ADDI, 1, X16, X16, XPT_W >> 12, 1);
        }
        a64_put(&c->a, 0xF8607800 | X16 << 16 | PTB << 5 | X17);
        if (size && size < 4) {
            /* a page-crossing access also takes the slow path */
            logic_imm(c, A_ANDI, A_AND, 0, X16, T_EA, XPAGE_SIZE - 1);
            a64_addsub_imm(&c->a, A_SUBSI, 0, XZR, X16,
                           XPAGE_SIZE - (1 << size), 0);
            a64_put(&c->a, 0xFA400800 | C_LS << 12 | X17 << 5 | 4);
            br = c->a.p;
            a64_bcond(&c->a, C_EQ, 0);
        } else {
            br = c->a.p;
            a64_cbz(&c->a, 1, false, X17, 0);
        }
        goto fast_access;
    }
    a64_ldp(&c->a, X16, X17, X19, ofs);
    a64_logic(&c->a, A_AND, 1, X16, X16, T_EA, SH_LSR,
              XPAGE_BITS - CPU_TLB_ENTRY_BITS);
    a64_addsub_reg(&c->a, A_ADD, 1, X17, X17, X16, 0, 0);
    a64_ldst_uimm(&c->a, LS_LDR, 3, X16, X17,
                  store ? offsetof(CPUTLBEntry, addr_write)
                        : offsetof(CPUTLBEntry, addr_read));
    a64_ldst_uimm(&c->a, LS_LDR, 3, X17, X17, offsetof(CPUTLBEntry, addend));
    if (align) {
        /* misaligned: tag mismatch -> slow path raises the alignment trap */
        logic_imm(c, A_ANDI, A_AND, 1, X30, T_EA,
                  (uint64_t)XPAGE_MASK | ((1 << size) - 1));
    } else {
        int adj = T_EA;
        if (size && size < 4) {
            a64_addsub_imm(&c->a, A_ADDI, 1, X30, T_EA, (1 << size) - 1, 0);
            adj = X30;
        }
        logic_imm(c, A_ANDI, A_AND, 1, X30, adj, (uint64_t)XPAGE_MASK);
    }
    a64_addsub_reg(&c->a, A_SUBS, 1, XZR, X16, X30, 0, 0);
    br = c->a.p;
    a64_bcond(&c->a, C_NE, 0);
fast_access:;
    SlowPath *sp = c->nslow < (int)ARRAY_SIZE(c->slow) ? &c->slow[c->nslow++]
                                                       : NULL;
    if (!sp) {
        c->a.overflow = true;
        return;
    }
    sp->branch = br;
    sp->table = table;
    sp->fdirty = c->fdirty;
    sp->floaded = c->floaded;
    sp->retaddr = (uintptr_t)c->a.p;    /* inside this insn's code */

    if (size == 4) {
        if (store) {
            a64_ldst_q_reg(&c->a, false, 0, X17, T_EA);
        } else {
            a64_ldst_q_reg(&c->a, true, 0, X17, T_EA);
            a64_v2(&c->a, V_REV64, 0, 0);
            a64_v_ext(&c->a, 0, 0, 0, 8);
            vr_ldst(c, false, 0, vreg);
        }
        sp->vhost = !store && vreg < 128 ? c->fhost[FS_VR(vreg)] : -1;
        sp->join = c->a.p;
        sp->store = store;
        sp->sext = false;
        sp->size = 4;
        sp->mop = mop;
        sp->val_slot = -1;
        sp->src_reg = vreg;
        sp->dirty = dirty_now;
        sp->reload = caller_saved_loaded(c);
        return;
    }

    if (store) {
        int v = store_src;
        if (!brev && size) {
            if (size == 1) {
                a64_rev16(&c->a, X0, v);
            } else {
                a64_rev(&c->a, size == 3, X0, v);
            }
            v = X0;
        }
        a64_ldst_reg(&c->a, LS_STR, size, v, X17, T_EA);
    } else {
        int d = val_slot >= 0 ? wr_reg(c, val_slot, X0) : X0;
        if (d == T_EA) {
            d = X0;
        }
        a64_ldst_reg(&c->a, LS_LDR, size, d, X17, T_EA);
        if (!brev && size) {
            if (size == 1) {
                a64_rev16(&c->a, d, d);
            } else {
                a64_rev(&c->a, size == 3, d, d);
            }
        }
        if (sext) {
            if (size == 1) {
                a64_sxth(&c->a, d, d);
            } else if (size == 2) {
                a64_sxtw(&c->a, d, d);
            } else if (size == 0) {
                a64_sxtb(&c->a, d, d);
            }
        }
        if (val_slot >= 0) {
            wr_end(c, val_slot, d);
        }
    }
    sp->join = c->a.p;
    sp->store = store;
    sp->sext = sext;
    sp->size = size;
    sp->mop = mop;
    sp->val_slot = val_slot;
    sp->src_reg = store_src;
    sp->dirty = dirty_now;
    sp->reload = caller_saved_loaded(c) &
                 ~(store || val_slot < 0 ? 0 : SBIT(val_slot));
}

static void emit_slow_paths(Ctx *c)
{
    static const void *const ld[2][4] = {
        { helper_ldub_mmu, helper_lduw_mmu, helper_ldul_mmu, helper_ldq_mmu },
        { helper_ldsb_mmu, helper_ldsw_mmu, helper_ldsl_mmu, helper_ldq_mmu },
    };
    static const void *const st[4] = {
        helper_stb_mmu, helper_stw_mmu, helper_stl_mmu, helper_stq_mmu,
    };

    static const void *const tld[2][4] = {
        { xrec_ldub, xrec_lduw, xrec_ldul, xrec_ldq },
        { xrec_ldsb, xrec_ldsw, xrec_ldsl, xrec_ldq },
    };
    static const void *const tst[4] = {
        xrec_stb, xrec_stw, xrec_stl, xrec_stq,
    };

    for (int i = 0; i < c->nslow; i++) {
        SlowPath *sp = &c->slow[i];
        a64_patch_b(sp->branch, c->a.p);
        spill(c, sp->dirty);
        fspill(c, sp->fdirty);
        MemOpIdx oi = make_memop_idx(sp->mop, c->mmu_idx);
        /* EA (and the update-form sum) survive the call in TCG's stack temps */
        a64_ldst_uimm(&c->a, LS_STR, 3, T_EA, 31, XSTK);
        a64_ldst_uimm(&c->a, LS_STR, 3, T_FULL, 31, XSTK + 8);
        a64_mov(&c->a, 1, X1, T_EA);
        if (sp->size == 4) {
            a64_movi(&c->a, X2, sp->src_reg);
            a64_movi(&c->a, X3, sp->retaddr);
            a64_mov(&c->a, 1, X0, X19);
            call_abs(c, sp->store ? (const void *)xrec_vst16
                                  : (const void *)xrec_vld16);
        } else if (sp->store) {
            /* the source register is still live on entry to the thunk */
            a64_mov(&c->a, 1, X2, sp->src_reg);
            a64_movi(&c->a, X3, oi);
            a64_movi(&c->a, X4, sp->retaddr);
            a64_mov(&c->a, 1, X0, X19);
            call_abs(c, sp->table ? tst[sp->size] : st[sp->size]);
        } else {
            a64_movi(&c->a, X2, oi);
            a64_movi(&c->a, X3, sp->retaddr);
            a64_mov(&c->a, 1, X0, X19);
            call_abs(c, sp->table ? tld[sp->sext][sp->size]
                                  : ld[sp->sext][sp->size]);
        }
        reload(c, sp->reload);
        freload(c, sp->floaded);
        if (sp->size == 4 && sp->vhost >= 0) {
            /* the helper wrote the VR to env: into its cache reg */
            fs_ldst(c, true, sp->vhost, FS_VR(sp->src_reg));
        }
        a64_ldst_uimm(&c->a, LS_LDR, 3, T_EA, 31, XSTK);
        a64_ldst_uimm(&c->a, LS_LDR, 3, T_FULL, 31, XSTK + 8);
        if (!sp->store && sp->val_slot >= 0) {
            int h = c->host[sp->val_slot];
            if (h >= 0) {
                a64_mov(&c->a, 1, h, X0);
            } else {
                slot_st(c, sp->val_slot, X0);
            }
        }
        int64_t off = (uint8_t *)sp->join - (uint8_t *)c->a.p;
        a64_b(&c->a, off);
    }
}

/* EA = (ra ? GPR[ra] : 0) + disp into T_EA (and the full sum into T_FULL) */
static void ea_disp(Ctx *c, int ra, int64_t disp, bool full)
{
    if (!c->sf && !full) {
        /* narrow mode: a 32-bit add is the masked EA (no separate uxtw) */
        if (ra) {
            int r = rd(c, S_GPR + ra, X5);
            add_imm(c, 0, T_EA, r, disp);
        } else {
            a64_movi(&c->a, T_EA, (uint32_t)disp);
        }
        return;
    }
    if (ra) {
        int r = rd(c, S_GPR + ra, X5);
        add_imm(c, 1, T_EA, r, disp);
    } else {
        a64_movi(&c->a, T_EA, disp);
    }
    if (full) {
        a64_mov(&c->a, 1, T_FULL, T_EA);
    }
    if (!c->sf) {
        a64_uxtw(&c->a, T_EA, T_EA);
    }
}

static void ea_index(Ctx *c, int ra, int rb, bool full)
{
    int b = rd(c, S_GPR + rb, X6);
    if (!c->sf && !full) {
        if (ra) {
            int r = rd(c, S_GPR + ra, X5);
            a64_addsub_reg(&c->a, A_ADD, 0, T_EA, r, b, 0, 0);
        } else {
            a64_mov(&c->a, 0, T_EA, b);
        }
        return;
    }
    if (ra) {
        int r = rd(c, S_GPR + ra, X5);
        a64_addsub_reg(&c->a, A_ADD, 1, T_EA, r, b, 0, 0);
    } else {
        a64_mov(&c->a, 1, T_EA, b);
    }
    if (full) {
        a64_mov(&c->a, 1, T_FULL, T_EA);
    }
    if (!c->sf) {
        a64_uxtw(&c->a, T_EA, T_EA);
    }
}

/* RA = EA after an update-form access */
static void ea_update(Ctx *c, int ra)
{
    int src = c->sf ? T_EA : T_FULL;      /* xenon: full sum in narrow mode */
    int d = wr_reg(c, S_GPR + ra, X5);
    a64_mov(&c->a, 1, d, src);
    wr_end(c, S_GPR + ra, d);
}

/* ------------------------------------------------------------------ */
/* integer helpers                                                     */

static uint64_t mask64(int mb, int me)
{
    uint64_t a = ~0ULL >> mb, b = ~0ULL << (63 - me);
    return mb <= me ? a & b : a | b;
}

/* d = n & m64 (any mask; 0 / all-ones handled) */
static void and_mask(Ctx *c, int d, int n, uint64_t m)
{
    if (m == ~0ULL) {
        a64_mov(&c->a, 1, d, n);
    } else if (m == 0) {
        a64_movz(&c->a, 1, d, 0, 0);
    } else {
        logic_imm(c, A_ANDI, A_AND, 1, d, n, m);
    }
}

/*
 * Add with carry, the PPC way: res = x + y + cin (cin: 0, 1, or 2 = CA),
 * CA <- carry (out of bit 63, or into bit 32 in narrow mode).  x, y host
 * registers (y may be XZR).  Result into slot d.
 */
static void add_carry(Ctx *c, int d, int x, int y, int cin, bool rc)
{
    /* set the host carry flag to cin */
    if (cin == 1) {
        a64_addsub_imm(&c->a, A_SUBSI, 1, XZR, XZR, 0, 0);     /* C = 1 */
    } else if (cin == 2) {
        int ca = rd(c, S_CA, X17);
        a64_addsub_imm(&c->a, A_SUBSI, 1, XZR, ca, 1, 0);      /* C = ca */
    }
    if (c->sf) {
        if (cin) {
            a64_adc(&c->a, A_ADCS, 1, X16, x, y);
        } else {
            a64_addsub_reg(&c->a, A_ADDS, 1, X16, x, y, 0, 0);
        }
        int ca = wr_reg(c, S_CA, X17);
        a64_cset(&c->a, 1, ca, C_HS);
        wr_end(c, S_CA, ca);
    } else {
        if (cin) {
            a64_adc(&c->a, A_ADC, 1, X16, x, y);
        } else {
            a64_addsub_reg(&c->a, A_ADD, 1, X16, x, y, 0, 0);
        }
        a64_logic(&c->a, A_EOR, 1, X17, X16, x, 0, 0);
        a64_logic(&c->a, A_EOR, 1, X17, X17, y, 0, 0);
        int ca = wr_reg(c, S_CA, X17);
        a64_ubfx(&c->a, 1, ca, X17, 32, 1);
        wr_end(c, S_CA, ca);
    }
    int r = wr_reg(c, S_GPR + d, X16);
    a64_mov(&c->a, 1, r, X16);
    wr_end(c, S_GPR + d, r);
    if (rc) {
        rc0(c, r);
    }
}

/* result in register r -> slot GPR d (+ Rc) */
static void set_gpr(Ctx *c, int d, int r, bool rcf)
{
    int h = wr_reg(c, S_GPR + d, r);
    if (h != r) {
        a64_mov(&c->a, 1, h, r);
    }
    wr_end(c, S_GPR + d, h);
    if (rcf) {
        rc0(c, h);
    }
}

/* CR bit b (0..31) into w-reg dst (0/1) */
static void cr_bit(Ctx *c, int dst, int b, int scratch)
{
    int f = rd(c, S_CR + (b >> 2), scratch);
    a64_ubfx(&c->a, 0, dst, f, 3 - (b & 3), 1);
}

/* ------------------------------------------------------------------ */
/* branches                                                            */

/* index in this block of direct branch target dest, or -1 */
static int branch_index(Ctx *c, uint64_t dest)
{
    if (!c->sf) {
        dest = (uint32_t)dest;
    }
    uint64_t d = dest - c->tb->pc;
    return d < 4 * XREC_MAX ? (int)(d / 4) : -1;
}

/*
 * Taken path of a direct branch to dest (W0 = condition if cond).
 * Pass 2, target inside the block: jump to its code (backward: after the
 * exit request check, as at block entry).  Otherwise a side exit.
 */
/* X360_XREC_FWD=1 / X360_CTL fwd=0|1: pass 2 also for forward-only blocks */
int xrec_fwd_on = -1;

/* X360_XREC_COUNT=1: env->xrec_icnt += n (guest insns, approximate) */
static int xrec_count = -1;
static void icnt(Ctx *c, int n)
{
    int off = offsetof(CPUPPCState, xrec_icnt);
    a64_ldst_uimm(&c->a, LS_LDR, 3, X16, X19, off);
    a64_addsub_imm(&c->a, A_ADDI, 1, X16, X16, n, 0);
    a64_ldst_uimm(&c->a, LS_STR, 3, X16, X19, off);
}

/*
 * X360_XREC_COUNT=1: env->xrec_xstat[k]++ (exit kinds: 0 chained direct,
 * 1 cross-page direct lookup, 2 indirect lookup, 3 jump cache miss,
 * 4 return ring hit, 5 internal loop branch).  Scratch X16.
 */
static void xstat(Ctx *c, int k)
{
    if (!xrec_count) {
        return;
    }
    int off = offsetof(CPUPPCState, xrec_xstat) + 8 * k;
    a64_ldst_uimm(&c->a, LS_LDR, 3, X16, X19, off);
    a64_addsub_imm(&c->a, A_ADDI, 1, X16, X16, 1, 0);
    a64_ldst_uimm(&c->a, LS_STR, 3, X16, X19, off);
}

static void direct_branch(Ctx *c, bool cond, uint64_t dest)
{
    A64 *a = &c->a;
    int t = branch_index(c, dest);

    if (!c->fixed) {
        c->tgt[c->cur] = t;
    }
    uint32_t *skip = NULL;
    if (cond) {
        skip = a->p;
        a64_cbz(a, 0, false, X0, 0);            /* not taken */
    }
    if (c->fixed && t >= 0 && t < c->n1 && t > c->cur) {
        if (c->nfwd < XREC_MAX) {
            c->fwd[c->nfwd].site = a->p;
            c->fwd[c->nfwd].t = t;
            c->nfwd++;
        } else {
            c->a.overflow = true;
        }
        a64_b(a, 0);                            /* patched to lab[t] */
    } else if (c->fixed && t >= 0 && t <= c->cur) {
        if (xrec_count) {
            icnt(c, c->cur - t + 1);
            xstat(c, 5);
        }
        a64_ldst_unscaled(a, LS_LDR, 2, X16, X19, c->icd);
        a64_tbz(a, true, X16, 31, 8);           /* exit request: skip b */
        a64_b(a, (uint8_t *)c->lab[t] - (uint8_t *)a->p);
        /* leave with nip = the target (cpu_exec takes the request) */
        writeback(c);
        a64_movi(a, X1, c->sf ? dest : (uint32_t)dest);
        set_nip_reg(c, X1);
        exit_ret(c, 0);
    } else {
        writeback(c);
        exit_goto(c, dest);
    }
    if (skip) {
        a64_patch_b(skip, a->p);
    }
}

/*
 * Compute the bc condition into W0 (1 = taken).  Decrements CTR if
 * needed.  Returns false if always taken (no condition).
 */
static bool bc_cond(Ctx *c, int bo, int bi)
{
    bool have = false;
    if (!(bo & 4)) {
        int ctr = rd(c, S_CTR, X3);
        int d = wr_reg(c, S_CTR, X3);
        a64_addsub_imm(&c->a, A_SUBI, 1, d, ctr, 1, 0);
        wr_end(c, S_CTR, d);
        /* narrow mode tests the low 32 bits */
        a64_addsub_imm(&c->a, A_SUBSI, c->sf, XZR, d, 0, 0);
        a64_cset(&c->a, 0, X0, (bo & 2) ? C_EQ : C_NE);
        have = true;
    }
    if (!(bo & 16)) {
        cr_bit(c, X1, bi, X2);
        if (!(bo & 8)) {
            logic_imm(c, A_EORI, A_EOR, 0, X1, X1, 1);
        }
        if (have) {
            a64_logic(&c->a, A_AND, 0, X0, X0, X1, 0, 0);
        } else {
            a64_mov(&c->a, 0, X0, X1);
            have = true;
        }
    }
    return have;
}


/* ------------------------------------------------------------------ */
/* floating point                                                      */

/*
 * FPRs live in env (no host register cache yet): operands are loaded into
 * V1..V3, results computed in V0 and stored back.  Arithmetic is native
 * only in "relaxed" mode: FPSCR has RN = nearest, NI = 0 and no enables
 * (HFLAGS_XFPX clear), and X360_XREC_FP != 0.  Then FPSCR's FPRF, FR, FI
 * and sticky exception bits are not updated by native ops (mffs reads
 * them as the last TCG-executed op left them), and NaN operand priority
 * follows the host (only differs when several operands are NaN).
 * Loads, stores and moves are always exact.
 */

/* X360_XREC_MISC: bit 0 inline mftb, bit 1 inline dcbz (default 3) */
static int xrec_misc_on(void)
{
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("X360_XREC_MISC");
        v = e ? atoi(e) : 3;
    }
    return v;
}

static int xrec_fp_enabled = -1;
static int xrec_vmx_enabled = -1;

/* offset of FPR fr from FPB (set up on first use in the block) */
static int fpoff(Ctx *c, int fr)
{
    if (!c->fpbase) {
        add_imm(c, 1, FPB, X19, FPB_OFF);
        c->fpbase = true;
    }
    return fpr_offset(fr) - FPB_OFF;
}

#define FCACHE_BASE 20
#define FCACHE_N 12
static int xrec_fcache = -1;

static int xrec_vcache = -1;            /* X360_XREC_VCACHE=0: VRs in env */

/* V reg caching fslot fr (-1: not cacheable) */
static int fhost_of(Ctx *c, int fr)
{
    if (c->fhost[fr] < 0 && c->fnext < FCACHE_N &&
        (fr < 32 ? xrec_fcache : xrec_vcache)) {
        c->fhost[fr] = FCACHE_BASE + c->fnext++;
    }
    return c->fhost[fr];
}

static void vr_ldst(Ctx *c, bool load, int q, int vr);
static int vr_env_off(int vr);

/* load / store fslot fr's env copy to / from V reg v */
static void fs_ldst(Ctx *c, bool load, int v, int fr)
{
    if (fr < 32) {
        a64_ldst_d(&c->a, load, v, FPB, fpoff(c, fr));
        return;
    }
    int off = vr_env_off(fr - 32), rel = off - FPB_OFF;
    if (c->fpbase && rel >= 0 && rel < 65536 && !(rel & 15)) {
        a64_ldst_q(&c->a, load, v, FPB, rel);
    } else {
        a64_movi(&c->a, X16, off);
        a64_ldst_q_reg(&c->a, load, v, X19, X16);
    }
}

/* FPR fr's value in a V reg (the cache reg, or scratch v) */
static int frd(Ctx *c, int fr, int v)
{
    fm_add(&c->fused, fr);
    int h = fhost_of(c, fr);
    if (fr < 32) {
        fpoff(c, fr);
    }
    if (h < 0) {
        fs_ldst(c, true, v, fr);
        return v;
    }
    if (!fm_has(c->floaded, fr)) {
        fs_ldst(c, true, h, fr);
        fm_add(&c->floaded, fr);
    }
    return h;
}

/* FPR fr = V reg v */
static void fend(Ctx *c, int fr, int v)
{
    fm_add(&c->fused, fr);
    fm_add(&c->fwritten, fr);
    int h = fhost_of(c, fr);
    /*
     * FPB on the main path now: a dirty cached FPR is spilled at every
     * exit, and the first exit may be a side exit whose code the other
     * paths jump over.
     */
    if (fr < 32) {
        fpoff(c, fr);
    }
    if (h < 0) {
        fs_ldst(c, false, v, fr);
        return;
    }
    if (h != v) {
        if (fr < 32) {
            a64_fp1(&c->a, F_FMOV, h, v);
        } else {
            a64_v3(&c->a, V_ORR, h, v, v);
        }
    }
    fm_add(&c->floaded, fr);
    fm_add(&c->fdirty, fr);
}

static void fspill(Ctx *c, FMask mask)
{
    for (int fr = 0; fr < FS_N; fr++) {
        if (fm_has(mask, fr) && c->fhost[fr] >= 0) {
            fs_ldst(c, false, c->fhost[fr], fr);
        }
    }
}

static void freload(Ctx *c, FMask mask)
{
    for (int fr = 0; fr < FS_N; fr++) {
        if (fm_has(mask, fr) && c->fhost[fr] >= 0) {
            fs_ldst(c, true, c->fhost[fr], fr);
        }
    }
}

static void fld(Ctx *c, int v, int fr)
{
    int r = frd(c, fr, v);
    if (r != v) {
        a64_fp1(&c->a, F_FMOV, v, r);
    }
}

static void fst(Ctx *c, int v, int fr)
{
    fend(c, fr, v);
}

static void fld_x(Ctx *c, int r, int fr)
{
    int v = frd(c, fr, 19);
    a64_fp1(&c->a, F_FMOV_XD, r, v);
}

static void fst_x(Ctx *c, int r, int fr)
{
    a64_fp1(&c->a, F_FMOV_DX, 19, r);
    fend(c, fr, 19);
}

/*
 * After a native op left its result in V0: if it is a NaN, make it the
 * PPC one: the first NaN operand (A, B, C order), quieted, else the
 * default NaN 0x7ff8...  (the host prefers SNaNs and FNMSUB negates its
 * addend first).  Operands still in the V regs given, in priority order.
 */
static void nan_fix(Ctx *c, int v1, int v2, int v3)
{
    if (c->nnanfix >= (int)ARRAY_SIZE(c->nanfix)) {
        c->a.overflow = true;
        return;
    }
    NanFix *f = &c->nanfix[c->nnanfix++];
    f->vregs[0] = v1;
    f->vregs[1] = v2;
    f->vregs[2] = v3;
    f->n = v3 >= 0 ? 3 : v2 >= 0 ? 2 : 1;
    a64_fcmp(&c->a, 0, 0);
    f->branch = c->a.p;
    a64_bcond(&c->a, C_VS, 0);
    f->join = c->a.p;
}

static void emit_nan_fixes(Ctx *c)
{
    A64 *a = &c->a;
    for (int i = 0; i < c->nnanfix; i++) {
        NanFix *f = &c->nanfix[i];
        a64_patch_b(f->branch, a->p);
        a64_movz(a, 1, X16, 0x7ff8, 3);         /* default NaN */
        for (int k = f->n - 1; k >= 0; k--) {   /* first NaN operand wins */
            int v = f->vregs[k];
            a64_fcmp(a, v, v);
            uint32_t *skip = a->p;
            a64_bcond(a, C_VC, 0);
            a64_fp1(a, F_FMOV_XD, X16, v);
            logic_imm(c, A_ORRI, A_ORR, 1, X16, X16, 1ULL << 51);  /* quiet */
            a64_patch_b(skip, a->p);
        }
        a64_fp1(a, F_FMOV_DX, 0, X16);
        a64_b(a, (uint8_t *)f->join - (uint8_t *)a->p);
    }
}

/* V0 = (double)(float)V0 */
static void round_single(Ctx *c)
{
    a64_fp1(&c->a, F_CVT_SD, 0, 0);
    a64_fp1(&c->a, F_CVT_DS, 0, 0);
}

/* V0 = -V0 unless V0 is a NaN (fnmadd/fnmsub keep a NaN's sign) */
static void neg_unless_nan(Ctx *c)
{
    a64_fp1(&c->a, F_FNEG, 4, 0);
    a64_fcmp(&c->a, 0, 0);
    a64_fcsel(&c->a, 0, 4, 0, C_VC);
}

/* lfs: single bits in W0 -> double bits in FPR fr (SNaNs kept as is) */
static void lfs_convert(Ctx *c, int fr)
{
    A64 *a = &c->a;
    a64_fp1(a, F_FMOV_SW, 0, X0);
    a64_fp1(a, F_CVT_DS, 1, 0);
    a64_fcmp_s(a, 0, 0);
    uint32_t *br = a->p;
    a64_bcond(a, C_VC, 0);
    /* NaN: sign | 0x7ff << 52 | frac << 29 */
    a64_bfm(a, A_UBFM, 1, X1, X0, 35, 22);               /* ubfiz #29, #23 */
    logic_imm(c, A_ORRI, A_ORR, 1, X1, X1, 0x7ff0000000000000ULL);
    a64_lsr_i(a, 0, X2, X0, 31);
    a64_logic(a, A_ORR, 1, X1, X1, X2, SH_LSL, 63);
    a64_fp1(a, F_FMOV_DX, 1, X1);
    a64_patch_b(br, a->p);
    fst(c, 1, fr);
}

/*
 * stfs: FPR fr -> single bits in W3, the architected way (no rounding):
 * exponent > 896 (or zero): bits 0:1 || 5:34; else denormalized by shift.
 * Scratch: X0-X2, X16, X17.
 */
static void stfs_convert(Ctx *c, int fr)
{
    A64 *a = &c->a;
    /*
     * Fast path: a value that converts to single and back exactly (what
     * single-precision code stores) has the same bits either way.
     * NaNs and inexact values (unordered / not equal) take the integer path.
     */
    fld(c, 0, fr);
    a64_fp1(a, F_CVT_SD, 1, 0);
    a64_fp1(a, F_CVT_DS, 2, 1);
    a64_fcmp(a, 0, 2);
    uint32_t *slow = a->p;
    a64_bcond(a, C_NE, 0);
    a64_fp1(a, F_FMOV_WS, X3, 1);
    uint32_t *done = a->p;
    a64_b(a, 0);
    a64_patch_b(slow, a->p);
    fld_x(c, X0, fr);
    a64_ubfx(a, 1, X1, X0, 52, 11);                     /* exponent */
    a64_lsr_i(a, 1, X3, X0, 29);
    logic_imm(c, A_ANDI, A_AND, 0, X3, X3, 0x3fffffff);
    a64_lsr_i(a, 1, X2, X0, 32);
    logic_imm(c, A_ANDI, A_AND, 0, X2, X2, 0xc0000000);
    a64_logic(a, A_ORR, 0, X3, X3, X2, 0, 0);
    a64_addsub_imm(a, A_SUBSI, 0, XZR, X1, 896, 0);
    uint32_t *br = a->p;
    a64_bcond(a, C_GT, 0);
    /* denormal: (frac | 1 << 52) >> min(926 - exp, 63), with the sign */
    a64_ubfx(a, 1, X3, X0, 0, 52);
    logic_imm(c, A_ORRI, A_ORR, 1, X3, X3, 1ULL << 52);
    a64_movz(a, 0, X16, 926, 0);
    a64_addsub_reg(a, A_SUB, 0, X16, X16, X1, 0, 0);
    a64_movz(a, 0, X17, 63, 0);
    a64_addsub_imm(a, A_SUBSI, 0, XZR, X16, 63, 0);
    a64_csel(a, 0, X16, X17, X16, C_HI);
    a64_shiftv(a, V_LSR, 1, X3, X3, X16);
    logic_imm(c, A_ANDI, A_AND, 0, X2, X2, 0x80000000);
    a64_logic(a, A_ORR, 0, X3, X3, X2, 0, 0);
    a64_patch_b(br, a->p);
    a64_patch_b(done, a->p);
}

/* lfs[u][x] lfd[u][x] stfs[u][x] stfd[u][x] stfiwx */
static bool fp_ldst(Ctx *c, int frt, int ra, int rb, int64_t disp,
                    bool indexed, bool store, bool dbl, bool update,
                    bool iw)
{
    if (!c->fpu || (update && ra == 0)) {
        return false;
    }
    if (store) {
        if (iw) {
            fld_x(c, X3, frt);
        } else if (dbl) {
            fld_x(c, X3, frt);
        } else {
            stfs_convert(c, frt);
        }
    }
    if (indexed) {
        ea_index(c, ra, rb, update && !c->sf);
    } else {
        ea_disp(c, ra, disp, update && !c->sf);
    }
    mem_access_r(c, store, dbl ? 3 : 2, false, false, -1, X3, false);
    if (!store) {
        if (dbl) {
            fst_x(c, X0, frt);
        } else {
            lfs_convert(c, frt);
        }
    }
    if (update) {
        ea_update(c, ra);
    }
    return true;
}

/* CR field bf from FP compare flags: FL FG FE FU */
static void crf_from_fcmp(Ctx *c, int bf)
{
    A64 *a = &c->a;
    a64_movz(a, 0, X16, 1, 0);
    a64_movz(a, 0, X17, 8, 0);
    a64_csel(a, 0, X16, X17, X16, C_MI);
    a64_movz(a, 0, X17, 4, 0);
    a64_csel(a, 0, X16, X17, X16, C_GT);
    a64_movz(a, 0, X17, 2, 0);
    a64_csel(a, 0, X16, X17, X16, C_EQ);
    int d = wr_reg(c, S_CR + bf, X16);
    a64_mov(a, 0, d, X16);
    wr_end(c, S_CR + bf, d);
}

/* opcode 59 / 63 arithmetic and moves */
static bool fp_arith(Ctx *c, uint32_t insn)
{
    A64 *a = &c->a;
    int op = insn >> 26;
    int frt = (insn >> 21) & 31, fa = (insn >> 16) & 31;
    int fb = (insn >> 11) & 31, fc = (insn >> 6) & 31;
    bool single = op == 59;

    if (!c->fpu || (insn & 1)) {
        return false;           /* Rc=1: CR1 from FPSCR */
    }
    int xo5 = (insn >> 1) & 31;
    if (xo5 >= 18) {
        /* A-form (X-form xos all have their low 5 bits < 18) */
        if (xo5 == 23) {                        /* fsel (exact) */
            if (single) {
                return false;
            }
            fld(c, 1, fa);
            fld(c, 2, fb);
            fld(c, 3, fc);
            a64_fcmp0(a, 1);
            a64_fcsel(a, 0, 3, 2, C_GE);
            fst(c, 0, frt);
            return true;
        }
        if (!c->fpa) {
            return false;
        }
        switch (xo5) {
        case 18: case 20: case 21: {            /* fdiv fsub fadd */
            fld(c, 1, fa);
            fld(c, 2, fb);
            a64_fp2(a, xo5 == 18 ? F_FDIV : xo5 == 20 ? F_FSUB : F_FADD,
                    0, 1, 2);
            nan_fix(c, 1, 2, -1);
            break;
        }
        case 22:                                /* fsqrt */
            fld(c, 2, fb);
            a64_fp1(a, F_FSQRT, 0, 2);
            nan_fix(c, 2, -1, -1);
            break;
        case 25:                                /* fmul: A * C */
            fld(c, 1, fa);
            fld(c, 3, fc);
            a64_fp2(a, F_FMUL, 0, 1, 3);
            nan_fix(c, 1, 3, -1);
            break;
        case 28: case 29: case 30: case 31:     /* fmsub fmadd fnmsub fnmadd */
            fld(c, 1, fa);
            fld(c, 2, fb);
            fld(c, 3, fc);
            if (xo5 == 29 || xo5 == 31) {
                a64_fp3(a, F_FMADD, 0, 1, 3, 2);        /* B + A*C */
            } else {
                a64_fp3(a, F_FNMSUB, 0, 1, 3, 2);       /* A*C - B */
            }
            nan_fix(c, 1, 2, 3);
            if (xo5 >= 30) {
                neg_unless_nan(c);
            }
            break;
        default:
            return false;                       /* fres frsqrte */
        }
        if (single) {
            round_single(c);
        }
        fst(c, 0, frt);
        return true;
    }
    if (single) {
        return false;
    }
    int xo = (insn >> 1) & 0x3ff;
    switch (xo) {
    case 72: case 40: case 264: case 136: {     /* fmr fneg fabs fnabs */
        fld_x(c, X0, fb);
        if (xo == 40) {
            logic_imm(c, A_EORI, A_EOR, 1, X0, X0, 1ULL << 63);
        } else if (xo == 264) {
            logic_imm(c, A_ANDI, A_AND, 1, X0, X0, ~(1ULL << 63));
        } else if (xo == 136) {
            logic_imm(c, A_ORRI, A_ORR, 1, X0, X0, 1ULL << 63);
        }
        fst_x(c, X0, frt);
        return true;
    }
    case 0: case 32:                            /* fcmpu fcmpo */
        if (!c->fpa) {
            return false;
        }
        fld(c, 1, fa);
        fld(c, 2, fb);
        a64_fcmp(a, 1, 2);
        crf_from_fcmp(c, frt >> 2);
        return true;
    case 12:                                    /* frsp */
        if (!c->fpa) {
            return false;
        }
        fld(c, 0, fb);
        round_single(c);
        fst(c, 0, frt);
        return true;
    case 14: case 15: case 814: case 815: {     /* fctiw[z] fctid[z] */
        if (!c->fpa) {
            return false;
        }
        bool w = xo < 100, z = xo & 1;
        fld(c, 2, fb);
        a64_fp1(a, w ? (z ? F_FCVTZS_WD : F_FCVTNS_WD)
                     : (z ? F_FCVTZS_XD : F_FCVTNS_XD), X0, 2);
        if (w) {
            a64_sxtw(a, X0, X0);
            a64_movz(a, 0, X16, 0x8000, 1);     /* NaN: 0x80000000 */
        } else {
            a64_movz(a, 1, X16, 0x8000, 3);
        }
        a64_fcmp(a, 2, 2);
        a64_csel(a, 1, X0, X16, X0, C_VS);
        fst_x(c, X0, frt);
        return true;
    }
    case 846:                                   /* fcfid */
        if (!c->fpa) {
            return false;
        }
        fld_x(c, X0, fb);
        a64_fp1(a, F_SCVTF_DX, 0, X0);
        fst(c, 0, frt);
        return true;
    default:
        return false;
    }
}

/* ------------------------------------------------------------------ */
/* AltiVec / VMX128                                                    */

/*
 * VRs live in env (VR0-31 in the VSR array, VR32-127 in env->vmx128),
 * host-ordered: a 16-byte host load gives the guest bytes reversed, so
 * guest word i is host lane 3 - i.  Element-wise ops don't care; the
 * permutes below are remapped.  Float ops run on NEON and fall back to the
 * exact helpers (out of line) when any input or result lane is denormal
 * (VSCR[NJ] flushing) or NaN (propagation rules), as the TCG fast paths
 * in int_helper.c do; then results are bit-identical.
 */
#include "xenon_vmx128.h"
#include "exec/helper-proto.h"

static int vr_env_off(int vr)
{
    if (vr == 128) {
        return offsetof(CPUPPCState, xrec_vtmp);
    }
    return vr < 32 ? avr_full_offset(vr)
                   : (int)offsetof(CPUPPCState, vmx128) + 16 * (vr - 32);
}

static int xrec_vclean = -1;            /* X360_XREC_VCLEAN=0: off */
/*
 * X360_XREC_VEXACT=1: float ops check their lanes and take the exact helper
 * out of line on any denormal or NaN (bit-exact NaN propagation).  Default:
 * denormal inputs and results are flushed to signed zero inline (VSCR[NJ],
 * as softfloat's flush_inputs_to_zero / flush_to_zero), and NaN results are
 * the host's: only which NaN wins with several NaN operands can differ.
 */
static int xrec_vexact = -1;

/* inline NJ flushing: V16 = FLT_MIN, V17 = sign bits, V18 scratch */
static void vflush_consts(Ctx *c, bool *have)
{
    if (!*have) {
        a64_put(&c->a, 0x4F044400 | 16); /* movi v16.4s, #0x80, lsl #16 */
        a64_put(&c->a, 0x4F046400 | 17); /* movi v17.4s, #0x80, lsl #24 */
        *have = true;
    }
}

/* d = r with its denormal lanes made signed zeros (needs the consts) */
static void vflush(Ctx *c, int d, int r)
{
    A64 *a = &c->a;
    a64_v3(a, V_FACGT, 18, 16, r);                  /* |r| < FLT_MIN */
    a64_v3(a, 0x4EE01C00, 18, 17, 18);              /* orn: sign | ~m */
    a64_v3(a, V_AND, d, r, 18);
}
static inline bool vc_get(Ctx *c, int vr)
{
    return xrec_vclean && (c->vclean[vr >> 6] >> (vr & 63)) & 1;
}

static inline void vc_set(Ctx *c, int vr, bool clean)
{
    if (clean) {
        c->vclean[vr >> 6] |= 1ULL << (vr & 63);
    } else {
        c->vclean[vr >> 6] &= ~(1ULL << (vr & 63));
    }
}

/* VR vr in a V reg: its cache reg, or scratch q (loaded) */
static int vin(Ctx *c, int q, int vr)
{
    if (vr < 128 && fhost_of(c, FS_VR(vr)) >= 0) {
        return frd(c, FS_VR(vr), q);
    }
    vr_ldst(c, true, q, vr);
    return q;
}

static void vr_ldst(Ctx *c, bool load, int q, int vr)
{
    int off = vr_env_off(vr), rel = off - FPB_OFF;
    if (!load) {
        vc_set(c, vr, false);
    }
    if (vr < 128 && fhost_of(c, FS_VR(vr)) >= 0) {
        /* through the V reg cache */
        if (load) {
            int h = frd(c, FS_VR(vr), q);
            if (h != q) {
                a64_v3(&c->a, V_ORR, q, h, h);
            }
        } else {
            fend(c, FS_VR(vr), q);
        }
        return;
    }
    /*
     * Never set FPB up from here: this may be out-of-line code (a lane
     * check's exact path) that the main path doesn't run.  xlate() sets it
     * up on the main path before any VMX insn.
     */
    if (c->fpbase && rel >= 0 && rel < 65536 && !(rel & 15)) {
        a64_ldst_q(&c->a, load, q, FPB, rel);
    } else {
        a64_movi(&c->a, X16, off);
        a64_ldst_q_reg(&c->a, load, q, X19, X16);
    }
}

static ppc_avr_t *xvr(CPUPPCState *env, uint32_t vr)
{
    if (vr == 128) {
        return &env->xrec_vtmp;
    }
    return vr < 32 ? cpu_avr_ptr(env, vr) : &env->vmx128[vr - 32];
}

static void xrec_vld16(CPUPPCState *env, uint64_t ea, uint32_t vr,
                       uintptr_t ra)
{
    ppc_avr_t t;
    t.VsrD(0) = cpu_ldq_be_data_ra(env, ea, ra);
    t.VsrD(1) = cpu_ldq_be_data_ra(env, ea + 8, ra);
    *xvr(env, vr) = t;                      /* only after both loads */
}

static void xrec_vst16(CPUPPCState *env, uint64_t ea, uint32_t vr,
                       uintptr_t ra)
{
    ppc_avr_t t = *xvr(env, vr);
    cpu_stq_be_data_ra(env, ea, t.VsrD(0), ra);
    cpu_stq_be_data_ra(env, ea + 8, t.VsrD(1), ra);
}

/* the exact semantics of a native float op (odd lanes) */
static void xrec_vmx_exact(CPUPPCState *env, uint32_t insn)
{
    int op = xenon_vmx128_op(insn);
    if (op >= 0) {
        HELPER(xenon_vmx128d)(env, insn, op);
        return;
    }
    ppc_avr_t *d = xvr(env, (insn >> 21) & 31),
              *a = xvr(env, (insn >> 16) & 31);
    ppc_avr_t *b = xvr(env, (insn >> 11) & 31),
              *cc = xvr(env, (insn >> 6) & 31);
    switch (insn & 0x3f) {
    case 46:
        HELPER(vmaddfp)(env, d, a, b, cc);
        return;
    case 47:
        HELPER(vnmsubfp)(env, d, a, b, cc);
        return;
    }
    switch (insn & 0x7ff) {
    case 10:
        HELPER(vaddfp)(env, d, a, b);
        return;
    case 74:
        HELPER(vsubfp)(env, d, a, b);
        return;
    case 1034:
        HELPER(vmaxfp)(env, d, a, b);
        return;
    case 1098:
        HELPER(vminfp)(env, d, a, b);
        return;
    case 266:
        HELPER(vrefp)(env, d, b);
        return;
    case 330:
        HELPER(vrsqrtefp)(env, d, b);
        return;
    }
    switch (insn & 0x3ff) {
    case 198:
        HELPER(vcmpeqfp)(env, d, a, b);
        return;
    case 454:
        HELPER(vcmpgefp)(env, d, a, b);
        return;
    case 710:
        HELPER(vcmpgtfp)(env, d, a, b);
        return;
    }
    g_assert_not_reached();
}

/* V16 |= lanes of V(x) that are denormal; V7 = FLT_MIN */
static void vden(Ctx *c, int x, bool first)
{
    A64 *a = &c->a;
    a64_v3(a, V_FACGT, first ? 16 : 17, 7, x);      /* |x| < FLT_MIN */
    a64_v2(a, V_FCMEQZ, 18, x);
    a64_v3(a, V_BIC, first ? 16 : 17, first ? 16 : 17, 18);
    if (!first) {
        a64_v3(a, V_ORR, 16, 16, 17);
    }
}

/* branch out of line (exact helper) if inputs/result V0 have odd lanes */
static void vcheck(Ctx *c, const int *in, int nin, uint32_t insn, bool out)
{
    A64 *a = &c->a;
    a64_movz(a, 0, X16, 0x80, 1);
    a64_v2(a, V_DUPW, 7, X16);
    for (int i = 0; i < nin; i++) {
        vden(c, in[i], i == 0);
    }
    if (out) {
        vden(c, 0, nin == 0);
        a64_v3(a, V_FCMEQ, 17, 0, 0);               /* NaN result lanes */
        a64_v2(a, V_MVN, 17, 17);
        a64_v3(a, V_ORR, 16, 16, 17);
    }
    a64_v2(a, V_UMAXV, 16, 16);
    a64_fp1(a, F_FMOV_WS, X16, 16);
    if (c->nvslow >= (int)ARRAY_SIZE(c->vslow)) {
        c->a.overflow = true;
        return;
    }
    int k = c->nvslow++;
    c->vslow[k].branch = a->p;
    a64_cbz(a, 0, true, X16, 0);
    c->vslow[k].insn = insn;
    c->vslow[k].dirty = c->dirty;
    c->vslow[k].reload = caller_saved_loaded(c);
    c->vslow[k].fdirty = c->fdirty;
    c->vslow[k].floaded = c->floaded;
    c->vslow[k].join = NULL;                        /* set by the caller */
    c->vslow[k].vd = -1;
    c->vslow_pending = true;
}

/* branch out of line (exact helper) if result V0 has NaN lanes */
static void vnancheck(Ctx *c, uint32_t insn)
{
    A64 *a = &c->a;
    a64_v3(a, V_FCMEQ, 18, 0, 0);
    a64_v2(a, 0x6EB1A800, 18, 18);                  /* uminv: 0 if any NaN */
    a64_fp1(a, F_FMOV_WS, X16, 18);
    if (c->nvslow >= (int)ARRAY_SIZE(c->vslow)) {
        c->a.overflow = true;
        return;
    }
    int k = c->nvslow++;
    c->vslow[k].branch = a->p;
    a64_cbz(a, 0, false, X16, 0);
    c->vslow[k].insn = insn;
    c->vslow[k].dirty = c->dirty;
    c->vslow[k].reload = caller_saved_loaded(c);
    c->vslow[k].fdirty = c->fdirty;
    c->vslow[k].floaded = c->floaded;
    c->vslow[k].join = NULL;                        /* set by the caller */
    c->vslow[k].vd = -1;
    c->vslow_pending = true;
}

static void emit_vmx_slows(Ctx *c)
{
    A64 *a = &c->a;
    for (int i = 0; i < c->nvslow; i++) {
        a64_patch_b(c->vslow[i].branch, a->p);
        spill(c, c->vslow[i].dirty);
        fspill(c, c->vslow[i].fdirty);
        a64_mov(a, 1, X0, X19);
        a64_movi(a, X1, c->vslow[i].insn);
        call_abs(c, (const void *)xrec_vmx_exact);
        reload(c, c->vslow[i].reload);
        freload(c, c->vslow[i].floaded);
        int vd = c->vslow[i].vd;
        if (vd >= 0 && vd < 128 && c->fhost[FS_VR(vd)] >= 0) {
            /* the exact helper wrote VD to env: into its cache reg */
            fs_ldst(c, true, c->fhost[FS_VR(vd)], FS_VR(vd));
        }
        a64_b(a, (uint8_t *)c->vslow[i].join - (uint8_t *)a->p);
    }
}

/* a 16-byte constant into V reg v (bytes in host order) */
static void vconst(Ctx *c, int v, const uint8_t *b)
{
    uint64_t lo, hi;
    memcpy(&lo, b, 8);
    memcpy(&hi, b + 8, 8);
    a64_movi(&c->a, X16, lo);
    a64_movi(&c->a, X17, hi);
    a64_fp1(&c->a, F_FMOV_DX, v, X16);
    a64_put(&c->a, 0x4E181C00 | X17 << 5 | v);      /* mov vV.d[1], x17 */
}

enum {
    /* float ops checked for odd lanes (K_CMP*: inputs only) */
    K_ADD, K_SUB, K_MUL, K_FMA, K_NMSUB, K_MAX, K_MIN, K_DOT3, K_DOT4,
    K_REFP, K_RSQRTE, K_CMPEQ, K_CMPGE, K_CMPGT,
    K_LAST_CHECKED = K_CMPGT,
    K_CVSX, K_CVUX, K_CVFSX, K_CVFUX, K_SLW, K_SRW, K_SRAW, K_RLW, K_CMPEQUW,
    K_RLIMI,
    K_AND, K_ANDC, K_OR, K_NOR, K_XOR, K_SEL, K_PERM, K_SLDOI, K_SPLTW,
    K_SPLTIS, K_MRGH, K_MRGL, K_PERMWI,
};

/*
 * VD = op(x, y, z):  FMA: x * y + z, NMSUB: -(x * y - z), SEL: z ? y : x,
 * PERM: bytes of x:y picked by z.
 */
static void vmx_op(Ctx *c, int k, int vd, int x, int y, int z, int imm,
                   uint32_t insn)
{
    A64 *a = &c->a;
    /*
     * Operands: their V reg cache registers where cached (else loaded
     * into V1-V3).  TBL2 needs {V2, V3}: RLIMI takes plain copies.
     */
    int rx = 1, ry = 2, rz = 3;
    if (k == K_RLIMI) {
        vr_ldst(c, true, 2, y);
        vr_ldst(c, true, 3, z);
    } else {
        if (x >= 0) {
            rx = vin(c, 1, x);
        }
        if (y >= 0) {
            ry = vin(c, 2, y);
        }
        if (z >= 0) {
            rz = vin(c, 3, z);
        }
    }
    bool vfl = k <= K_LAST_CHECKED && !xrec_vexact &&
               !qatomic_read(&xrec_vnj_off) && ((c->env->vscr >> VSCR_NJ) & 1);
    bool have = false;
    if (vfl) {
        /* denormal inputs -> signed zeros, into the scratch copies */
        if (x >= 0 && !vc_get(c, x)) {
            vflush_consts(c, &have);
            vflush(c, 1, rx);
            rx = 1;
        }
        if (y >= 0 && !vc_get(c, y)) {
            vflush_consts(c, &have);
            vflush(c, 2, ry);
            ry = 2;
        }
        if (z >= 0 && !vc_get(c, z)) {
            vflush_consts(c, &have);
            vflush(c, 3, rz);
            rz = 3;
        }
    }
    switch (k) {
    case K_ADD:
        a64_v3(a, V_FADD, 0, rx, ry);
        break;
    case K_SUB:
        a64_v3(a, V_FSUB, 0, rx, ry);
        break;
    case K_MUL:
        a64_v3(a, V_FMUL, 0, rx, ry);
        break;
    case K_MAX:
        a64_v3(a, V_FMAX, 0, rx, ry);
        break;
    case K_MIN:
        a64_v3(a, V_FMIN, 0, rx, ry);
        break;
    case K_DOT3:
    case K_DOT4:
        /* as ppc_vfp_fast_dot: word 0 product, then fused adds; splat */
        a64_put(a, 0x5E000400 | (3 << 3 | 4) << 16 | rx << 5 |
                       4); /* s4 = vx.s[3] */
        a64_put(a, 0x5E000400 | (3 << 3 | 4) << 16 | ry << 5 | 5);
        a64_put(a, 0x1E200800 | 5 << 16 | 4 << 5 | 6); /* s6 = s4 * s5 */
        for (int l = 2; l >= (k == K_DOT4 ? 0 : 1); l--) {
            a64_put(a, 0x5E000400 | (l << 3 | 4) << 16 | rx << 5 | 4);
            a64_put(a, 0x5E000400 | (l << 3 | 4) << 16 | ry << 5 | 5);
            a64_put(a, 0x1F000000 | 5 << 16 | 6 << 10 | 4 << 5 |
                           6); /* s6 += s4*s5 */
        }
        a64_v_dup_lane(a, 0, 6, 0);
        break;
    case K_REFP:
        a64_put(a, 0x4F03F607);                     /* fmov v7.4s, #1.0 */
        a64_v3(a, 0x6E20FC00, 0, 7, ry);            /* fdiv */
        break;
    case K_RSQRTE:
        a64_v2(a, 0x6EA1F800, 6, ry);               /* fsqrt */
        a64_put(a, 0x4F03F607);
        a64_v3(a, 0x6E20FC00, 0, 7, 6);
        break;
    case K_CMPEQ:
        a64_v3(a, V_FCMEQ, 0, rx, ry);
        break;
    case K_CMPGE:
        a64_v3(a, 0x6E20E400, 0, rx, ry);
        break;
    case K_CMPGT:
        a64_v3(a, 0x6EA0E400, 0, rx, ry);
        break;
    case K_CMPEQUW:
        a64_v3(a, 0x6EA08C00, 0, rx, ry);
        break;
    case K_CVSX:            /* int -> float, scaled by 2^-imm (exact) */
    case K_CVUX: {
        bool u = k == K_CVUX;
        if (imm) {
            a64_v2(a, (u ? 0x6F20E400 : 0x4F20E400) | (64 - imm) << 16, 0, ry);
        } else {
            a64_v2(a, u ? 0x6E21D800 : 0x4E21D800, 0, ry);
        }
        break;
    }
    case K_CVFSX:           /* float * 2^imm -> int, truncating, saturating */
    case K_CVFUX: {
        bool u = k == K_CVFUX;
        if (imm) {
            a64_v2(a, (u ? 0x6F20FC00 : 0x4F20FC00) | (64 - imm) << 16, 0, ry);
        } else {
            a64_v2(a, u ? 0x6EA1B800 : 0x4EA1B800, 0, ry);
        }
        break;
    }
    case K_SLW: case K_SRW: case K_SRAW: case K_RLW:
        a64_put(a, 0x4F00E400 | 0x1f << 5 | 7);    /* movi v7.16b, #31 */
        a64_v3(a, V_AND, 6, ry, 7);                 /* low byte: count */
        if (k == K_SLW) {
            a64_v3(a, 0x6EA04400, 0, rx, 6);        /* ushl */
        } else if (k == K_RLW) {
            a64_v3(a, 0x6EA04400, 0, rx, 6);
            a64_put(a, 0x4F010400 | 7);             /* movi v7.4s, #32 */
            a64_v3(a, 0x6EA08400, 6, 6, 7);         /* count - 32 */
            a64_v3(a, 0x6EA04400, 6, rx, 6);        /* ushl right */
            a64_v3(a, V_ORR, 0, 0, 6);
        } else {
            a64_v2(a, 0x6EA0B800, 6, 6);            /* neg: shift right */
            a64_v3(a, k == K_SRW ? 0x6EA04400 : 0x4EA04400, 0, rx, 6);
        }
        break;
    case K_RLIMI: {
        /* host lane j: B lane 3 - ((3 - j + rot) & 3) if mask bit, else D */
        int mask = imm & 15, rot = imm >> 4;
        uint8_t idx[16];
        for (int j = 0; j < 4; j++) {
            int i = 3 - j;
            int src = (mask & (8 >> i)) ? 4 * (3 - ((i + rot) & 3))
                                        : 16 + 4 * j;
            for (int b = 0; b < 4; b++) {
                idx[4 * j + b] = src + b;
            }
        }
        vconst(c, 7, idx);
        a64_v3(a, V_TBL2, 0, 2, 7);                 /* {v2 = B, v3 = D} */
        break;
    }
    case K_FMA:
        a64_v3(a, V_ORR, 0, rz, rz);
        a64_v3(a, V_FMLA, 0, rx, ry);
        break;
    case K_NMSUB:                   /* exactly -(x*y - z), signed zeros too */
        a64_v2(a, V_FNEG, 0, rz);
        a64_v3(a, V_FMLA, 0, rx, ry);
        a64_v2(a, V_FNEG, 0, 0);
        break;
    case K_AND:
        a64_v3(a, V_AND, 0, rx, ry);
        break;
    case K_ANDC:
        a64_v3(a, V_BIC, 0, rx, ry);
        break;
    case K_OR:
        a64_v3(a, V_ORR, 0, rx, ry);
        break;
    case K_XOR:
        a64_v3(a, V_EOR, 0, rx, ry);
        break;
    case K_NOR:
        a64_v3(a, V_ORR, 0, rx, ry);
        a64_v2(a, V_MVN, 0, 0);
        break;
    case K_SEL:
        a64_v3(a, V_ORR, 0, rz, rz);
        a64_v3(a, V_BSL, 0, ry, rx);
        break;
    case K_PERM:
        /* host index = 31 - guest index over {B, A} (both reversed) */
        a64_v3(a, V_ORR, 4, ry, ry);
        a64_v3(a, V_ORR, 5, rx, rx);
        a64_v2(a, V_MVN, 6, rz);
        a64_put(a, 0x4F00E400 | 0x1f << 5 | 7);    /* movi v7.16b, #31 */
        a64_v3(a, V_AND, 6, 6, 7);
        a64_v3(a, V_TBL2, 0, 4, 6);
        break;
    case K_SLDOI:
        if (imm) {
            a64_v_ext(a, 0, ry, rx, 16 - imm);
        } else {
            a64_v3(a, V_ORR, 0, rx, rx);
        }
        break;
    case K_SPLTW:
        a64_v_dup_lane(a, 0, ry, 3 - (imm & 3));
        break;
    case K_SPLTIS:
        a64_movi(a, X16, (uint32_t)(int32_t)imm);
        a64_v2(a, V_DUPW, 0, X16);
        break;
    case K_MRGH:
        a64_v3(a, V_ZIP2, 0, ry, rx);
        break;
    case K_MRGL:
        a64_v3(a, V_ZIP1, 0, ry, rx);
        break;
    case K_PERMWI: {
        /* host lane j <- B host lane 3 - p[3 - j] (2-bit fields of imm) */
        uint8_t idx[16];
        for (int j = 0; j < 4; j++) {
            int i = 3 - j, s = 3 - ((imm >> (6 - 2 * i)) & 3);
            for (int b = 0; b < 4; b++) {
                idx[4 * j + b] = 4 * s + b;
            }
        }
        uint64_t lo, hi;
        memcpy(&lo, idx, 8);
        memcpy(&hi, idx + 8, 8);
        a64_movi(a, X16, lo);
        a64_movi(a, X17, hi);
        a64_fp1(a, F_FMOV_DX, 7, X16);
        a64_put(a, 0x4E181C00 | X17 << 5 | 7);      /* mov v7.d[1], x17 */
        a64_v3(a, V_TBL1, 0, ry, 7);
        break;
    }
    }
    bool clean = false;
    if (vfl) {
        if (k < K_CMPEQ) {
            vflush_consts(c, &have);
            vflush(c, 0, 0);                        /* denormal results */
        }
        if (k == K_NMSUB) {
            /* the final negation flips NaN signs: NaNs go exact */
            vnancheck(c, insn);
        }
        clean = true;
    } else if (k <= K_LAST_CHECKED) {
        int in[3], n = 0;
        if (x >= 0 && !vc_get(c, x)) {
            in[n++] = rx;
        }
        if (y >= 0 && !vc_get(c, y)) {
            in[n++] = ry;
        }
        if (z >= 0 && !vc_get(c, z)) {
            in[n++] = rz;
        }
        if (n || k < K_CMPEQ) {
            vcheck(c, in, n, insn, k < K_CMPEQ);
        }
        clean = true;       /* checked result (or the exact path's) / mask */
    } else {
        switch (k) {
        case K_CVSX: case K_CVUX:               /* ints * 2^-uim: normal */
            clean = true;
            break;
        case K_SPLTIS:
            clean = imm == 0;
            break;
        case K_SPLTW:
            clean = vc_get(c, y);
            break;
        case K_MRGH: case K_MRGL:
            clean = vc_get(c, x) && vc_get(c, y);
            break;
        case K_PERMWI:
            clean = vc_get(c, y);
            break;
        case K_SLDOI:
            clean = !(imm & 3) && vc_get(c, x) && vc_get(c, y);
            break;
        }
    }
    vr_ldst(c, false, 0, vd);
    if (k <= K_LAST_CHECKED && c->vslow_pending) {
        c->vslow[c->nvslow - 1].join = a->p;
        c->vslow[c->nvslow - 1].vd = vd;
        c->vslow_pending = false;
    }
    vc_set(c, vd, clean);
}

/* CR6 from the compare result in VR vd: all true 8, none 2, else 0 */
static void vcmp_cr6(Ctx *c, int vd)
{
    A64 *a = &c->a;
    vr_ldst(c, true, 0, vd);
    a64_v2(a, 0x6EB1A800, 16, 0);                   /* uminv */
    a64_v2(a, V_UMAXV, 17, 0);
    a64_fp1(a, F_FMOV_WS, X16, 16);
    a64_fp1(a, F_FMOV_WS, X17, 17);
    a64_movz(a, 0, X4, 0, 0);
    a64_movz(a, 0, X5, 2, 0);
    a64_addsub_imm(a, A_SUBSI, 0, XZR, X17, 0, 0);
    a64_csel(a, 0, X4, X5, X4, C_EQ);
    a64_movz(a, 0, X5, 8, 0);
    a64_addsub_imm(a, A_ADDSI, 0, XZR, X16, 1, 0);  /* cmn w16, #1 */
    a64_csel(a, 0, X4, X5, X4, C_EQ);
    int d = wr_reg(c, S_CR + 6, X4);
    a64_mov(a, 0, d, X4);
    wr_end(c, S_CR + 6, d);
}

/* lvsl / lvsr: shift-control vectors from EA & 15 */
static bool vmx_lvs(Ctx *c, bool right, int vd, int ra, int rb)
{
    A64 *a = &c->a;
    uint8_t k[16];
    ea_index(c, ra, rb, false);
    logic_imm(c, A_ANDI, A_AND, 0, X16, T_EA, 15);
    a64_put(a, 0x4E010C00 | X16 << 5 | 6);          /* dup v6.16b, w16 */
    for (int i = 0; i < 16; i++) {
        k[i] = right ? 31 - i : 15 - i;
    }
    vconst(c, 7, k);
    a64_v3(a, right ? 0x6E208400 : 0x4E208400, 0, 7, 6);    /* sub / add */
    vr_ldst(c, false, 0, vd);
    return true;
}

/* lvlx / lvrx: the aligned block, shifted (lvrx with EA & 15 == 0: zero) */
static bool vmx_lvlr(Ctx *c, bool right, int vd, int ra, int rb)
{
    A64 *a = &c->a;
    uint8_t k[16];
    ea_index(c, ra, rb, true);                      /* T_FULL: unmasked EA */
    fpoff(c, 0);                                    /* set up before any skip */
    if (c->fast) {
        ptb_setup(c);
    }
    uint32_t *skip = NULL;
    if (right) {
        a64_movz(a, 0, X16, 0, 0);                  /* (no-op filler) */
        logic_imm(c, A_ANDSI, A_ANDS, 1, XZR, T_EA, 15);
        skip = a->p;
        a64_bcond(a, C_EQ, 0);
    }
    logic_imm(c, A_ANDI, A_AND, 1, T_EA, T_EA, ~15ULL);
    mem_access_r(c, false, 4, false, false, -1, 128, false);
    vr_ldst(c, true, 0, 128);
    logic_imm(c, A_ANDI, A_AND, 0, X16, T_FULL, 15);
    a64_put(a, 0x4E010C00 | X16 << 5 | 6);          /* dup v6.16b, sh */
    for (int i = 0; i < 16; i++) {
        k[i] = right ? 16 + i : i;
    }
    vconst(c, 7, k);
    a64_v3(a, 0x6E208400, 6, 7, 6);                 /* idx = k - sh */
    a64_v3(a, V_TBL1, 0, 0, 6);                     /* out of range: 0 */
    uint32_t *done = NULL;
    if (right) {
        done = a->p;
        a64_b(a, 0);
        a64_patch_b(skip, a->p);
        a64_put(a, 0x4F00E400);                     /* movi v0.16b, #0 */
        a64_patch_b(done, a->p);
    }
    vr_ldst(c, false, 0, vd);
    return true;
}

/* stvlx / stvrx / stvewx: TCG's single-probe helper (may fault) */
static bool vmx_stpart(Ctx *c, int mode, int vd, int ra, int rb)
{
    A64 *a = &c->a;
    ea_index(c, ra, rb, false);
    spill(c, c->dirty);
    fspill(c, c->fdirty);
    a64_mov(a, 1, X2, T_EA);
    add_imm(c, 1, X1, X19, vr_env_off(vd));
    a64_movi(a, X3, mode);
    a64_mov(a, 1, X0, X19);
    call_abs(c, (const void *)HELPER(xenon_stvx128));
    reload(c, caller_saved_loaded(c));
    freload(c, c->floaded);
    return true;
}

/* lvx / stvx (+ VMX128 forms): EA & ~15, 16 bytes */
static bool vmx_ldst(Ctx *c, bool store, int vd, int ra, int rb)
{
    ea_index(c, ra, rb, false);
    logic_imm(c, A_ANDI, A_AND, 1, T_EA, T_EA, ~15ULL);
    mem_access_r(c, store, 4, false, false, -1, vd, false);
    return true;
}

static bool xlate_vmx128(Ctx *c, uint32_t insn, int op)
{
    int vd = ((insn >> 21) & 31) | ((insn >> 2) & 3) << 5;
    int va =
        ((insn >> 16) & 31) | ((insn >> 5) & 1) << 5 | ((insn >> 10) & 1) << 6;
    int vb = ((insn >> 11) & 31) | (insn & 3) << 5;
    int uimm = (insn >> 16) & 31;
    int ra = (insn >> 16) & 31, rb = (insn >> 11) & 31;

    switch (op) {
    case X_LVX: case X_LVEWX: return vmx_ldst(c, false, vd, ra, rb);
    case X_STVX:   return vmx_ldst(c, true, vd, ra, rb);
    case X_VADDFP:
        vmx_op(c, K_ADD, vd, va, vb, -1, 0, insn);
        return true;
    case X_VSUBFP:
        vmx_op(c, K_SUB, vd, va, vb, -1, 0, insn);
        return true;
    case X_VMULFP:
        vmx_op(c, K_MUL, vd, va, vb, -1, 0, insn);
        return true;
    case X_VMADDFP:
        vmx_op(c, K_FMA, vd, va, vb, vd, 0, insn);
        return true;
    case X_VMADDCFP:
        vmx_op(c, K_FMA, vd, va, vd, vb, 0, insn);
        return true;
    case X_VNMSUBFP:
        vmx_op(c, K_NMSUB, vd, va, vb, vd, 0, insn);
        return true;
    case X_VMAXFP:
        vmx_op(c, K_MAX, vd, va, vb, -1, 0, insn);
        return true;
    case X_VMINFP:
        vmx_op(c, K_MIN, vd, va, vb, -1, 0, insn);
        return true;
    case X_VAND:
        vmx_op(c, K_AND, vd, va, vb, -1, 0, insn);
        return true;
    case X_VANDC:
        vmx_op(c, K_ANDC, vd, va, vb, -1, 0, insn);
        return true;
    case X_VOR:
        vmx_op(c, K_OR, vd, va, vb, -1, 0, insn);
        return true;
    case X_VNOR:
        vmx_op(c, K_NOR, vd, va, vb, -1, 0, insn);
        return true;
    case X_VXOR:
        vmx_op(c, K_XOR, vd, va, vb, -1, 0, insn);
        return true;
    case X_VSEL:
        vmx_op(c, K_SEL, vd, va, vb, vd, 0, insn);
        return true;
    case X_VPERM:
        vmx_op(c, K_PERM, vd, va, vb, (insn >> 6) & 7, 0, insn);
        return true;
    case X_VSLDOI:
        vmx_op(c, K_SLDOI, vd, va, vb, -1, (insn >> 6) & 15, insn);
        return true;
    case X_VSPLTW:
        vmx_op(c, K_SPLTW, vd, -1, vb, -1, uimm, insn);
        return true;
    case X_VSPLTISW:
        vmx_op(c, K_SPLTIS, vd, -1, -1, -1, (int32_t)(uimm << 27) >> 27, insn);
        return true;
    case X_VMRGHW:
        vmx_op(c, K_MRGH, vd, va, vb, -1, 0, insn);
        return true;
    case X_VMRGLW:
        vmx_op(c, K_MRGL, vd, va, vb, -1, 0, insn);
        return true;
    case X_VPERMWI:
        vmx_op(c, K_PERMWI, vd, -1, vb, -1,
               ((insn >> 16) & 31) | ((insn >> 6) & 7) << 5, insn);
        return true;
    case X_VMSUM3FP:
        vmx_op(c, K_DOT3, vd, va, vb, -1, 0, insn);
        return true;
    case X_VMSUM4FP:
        vmx_op(c, K_DOT4, vd, va, vb, -1, 0, insn);
        return true;
    case X_VRLIMI:
        vmx_op(c, K_RLIMI, vd, -1, vb, vd, uimm | ((insn >> 6) & 3) << 4, insn);
        return true;
    case X_VREFP:
        vmx_op(c, K_REFP, vd, -1, vb, -1, 0, insn);
        return true;
    case X_VRSQRTEFP:
        vmx_op(c, K_RSQRTE, vd, -1, vb, -1, 0, insn);
        return true;
    case X_VCSXWFP:
        vmx_op(c, K_CVSX, vd, -1, vb, -1, uimm, insn);
        return true;
    case X_VCUXWFP:
        vmx_op(c, K_CVUX, vd, -1, vb, -1, uimm, insn);
        return true;
    case X_VCFPSXWS:
        vmx_op(c, K_CVFSX, vd, -1, vb, -1, uimm, insn);
        return true;
    case X_VCFPUXWS:
        vmx_op(c, K_CVFUX, vd, -1, vb, -1, uimm, insn);
        return true;
    case X_VSLW:
        vmx_op(c, K_SLW, vd, va, vb, -1, 0, insn);
        return true;
    case X_VSRW:
        vmx_op(c, K_SRW, vd, va, vb, -1, 0, insn);
        return true;
    case X_VSRAW:
        vmx_op(c, K_SRAW, vd, va, vb, -1, 0, insn);
        return true;
    case X_VRLW:
        vmx_op(c, K_RLW, vd, va, vb, -1, 0, insn);
        return true;
    case X_VCMPEQFP: case X_VCMPGEFP: case X_VCMPGTFP: case X_VCMPEQUW:
        vmx_op(c,
               op == X_VCMPEQFP   ? K_CMPEQ
               : op == X_VCMPGEFP ? K_CMPGE
               : op == X_VCMPGTFP ? K_CMPGT
                                  : K_CMPEQUW,
               vd, va, vb, -1, 0, insn);
        if ((insn >> 6) & 1) {
            vcmp_cr6(c, vd);
        }
        return true;
    case X_LVSL: return vmx_lvs(c, false, vd, ra, rb);
    case X_LVSR: return vmx_lvs(c, true, vd, ra, rb);
    case X_LVLX:  return vmx_lvlr(c, false, vd, ra, rb);
    case X_LVRX:  return vmx_lvlr(c, true, vd, ra, rb);
    case X31_LVLX: return vmx_lvlr(c, false, (insn >> 21) & 31, ra, rb);
    case X31_LVRX: return vmx_lvlr(c, true, (insn >> 21) & 31, ra, rb);
    case X_STVLX:  return vmx_stpart(c, 0, vd, ra, rb);
    case X_STVRX:  return vmx_stpart(c, 1, vd, ra, rb);
    case X_STVEWX: return vmx_stpart(c, 2, vd, ra, rb);
    case X31_STVLX: return vmx_stpart(c, 0, (insn >> 21) & 31, ra, rb);
    case X31_STVRX: return vmx_stpart(c, 1, (insn >> 21) & 31, ra, rb);
    }
    /* anything else: the exact runtime helper, inline (block goes on) */
    spill(c, c->dirty);
    fspill(c, c->fdirty);
    a64_mov(&c->a, 1, X0, X19);
    a64_movi(&c->a, X1, insn);
    a64_movi(&c->a, X2, op);
    call_abs(c, (const void *)HELPER(xenon_vmx128d));
    reload(c, caller_saved_loaded(c));
    freload(c, c->floaded);
    if (c->loaded & SBIT(S_CR + 6)) {
        slot_ld(c, S_CR + 6, c->host[S_CR + 6]);   /* vcmp*. writes CR6 */
    }
    return true;
}

/* plain AltiVec (opcode 4) */
static bool xlate_altivec(Ctx *c, uint32_t insn)
{
    int vd = (insn >> 21) & 31, va = (insn >> 16) & 31;
    int vb = (insn >> 11) & 31, vc = (insn >> 6) & 31;

    switch (insn & 0x3f) {
    case 46:
        vmx_op(c, K_FMA, vd, va, vc, vb, 0, insn);
        return true;
    case 47:
        vmx_op(c, K_NMSUB, vd, va, vc, vb, 0, insn);
        return true;
    case 42:
        vmx_op(c, K_SEL, vd, va, vb, vc, 0, insn);
        return true;
    case 43:
        vmx_op(c, K_PERM, vd, va, vb, vc, 0, insn);
        return true;
    case 44:
        if (insn & (1 << 10)) {
            return false;
        }
        vmx_op(c, K_SLDOI, vd, va, vb, -1, (insn >> 6) & 15, insn);
        return true;
    }
    switch (insn & 0x7ff) {
    case 10:
        vmx_op(c, K_ADD, vd, va, vb, -1, 0, insn);
        return true;
    case 74:
        vmx_op(c, K_SUB, vd, va, vb, -1, 0, insn);
        return true;
    case 1034:
        vmx_op(c, K_MAX, vd, va, vb, -1, 0, insn);
        return true;
    case 1098:
        vmx_op(c, K_MIN, vd, va, vb, -1, 0, insn);
        return true;
    case 1028:
        vmx_op(c, K_AND, vd, va, vb, -1, 0, insn);
        return true;
    case 1092:
        vmx_op(c, K_ANDC, vd, va, vb, -1, 0, insn);
        return true;
    case 1156:
        vmx_op(c, K_OR, vd, va, vb, -1, 0, insn);
        return true;
    case 1284:
        vmx_op(c, K_NOR, vd, va, vb, -1, 0, insn);
        return true;
    case 1220:
        vmx_op(c, K_XOR, vd, va, vb, -1, 0, insn);
        return true;
    case 652:
        vmx_op(c, K_SPLTW, vd, -1, vb, -1, va & 3, insn);
        return true;
    case 908:
        vmx_op(c, K_SPLTIS, vd, -1, -1, -1, (int32_t)(va << 27) >> 27, insn);
        return true;
    case 140:
        vmx_op(c, K_MRGH, vd, va, vb, -1, 0, insn);
        return true;
    case 396:
        vmx_op(c, K_MRGL, vd, va, vb, -1, 0, insn);
        return true;
    case 266:
        vmx_op(c, K_REFP, vd, -1, vb, -1, 0, insn);
        return true;
    case 330:
        vmx_op(c, K_RSQRTE, vd, -1, vb, -1, 0, insn);
        return true;
    case 842:
        vmx_op(c, K_CVSX, vd, -1, vb, -1, va, insn);
        return true;
    case 778:
        vmx_op(c, K_CVUX, vd, -1, vb, -1, va, insn);
        return true;
    case 970:
        vmx_op(c, K_CVFSX, vd, -1, vb, -1, va, insn);
        return true;
    case 906:
        vmx_op(c, K_CVFUX, vd, -1, vb, -1, va, insn);
        return true;
    case 388:
        vmx_op(c, K_SLW, vd, va, vb, -1, 0, insn);
        return true;
    case 644:
        vmx_op(c, K_SRW, vd, va, vb, -1, 0, insn);
        return true;
    case 900:
        vmx_op(c, K_SRAW, vd, va, vb, -1, 0, insn);
        return true;
    case 132:
        vmx_op(c, K_RLW, vd, va, vb, -1, 0, insn);
        return true;
    }
    switch (insn & 0x3ff) {
    case 198: case 454: case 710: case 134:   /* vcmpeqfp gefp gtfp equw */
        vmx_op(c,
               (insn & 0x3ff) == 198   ? K_CMPEQ
               : (insn & 0x3ff) == 454 ? K_CMPGE
               : (insn & 0x3ff) == 710 ? K_CMPGT
                                       : K_CMPEQUW,
               vd, va, vb, -1, 0, insn);
        if (insn & 0x400) {
            vcmp_cr6(c, vd);
        }
        return true;
    }
    return false;
}

/* ------------------------------------------------------------------ */
/* the instruction translator                                          */

/* returns false if not handled (nothing emitted that matters) */
static bool xlate(Ctx *c, uint32_t insn)
{
    A64 *a = &c->a;
    int op = insn >> 26;
    int rt = (insn >> 21) & 31, ra = (insn >> 16) & 31, rb = (insn >> 11) & 31;
    int64_t simm = (int16_t)insn;
    uint64_t uimm = insn & 0xffff;
    bool rcf = insn & 1;
    uint64_t next = c->pc + 4;

    if (c->vmx && (op == 4 || op == 5 || op == 6 || op == 31)) {
        int xop = xenon_vmx128_op(insn);
        if (xop >= 0 || op == 4) {
            fpoff(c, 0);            /* FPB for VR accesses (main path) */
        }
        if (xop >= 0) {
            return xlate_vmx128(c, insn, xop);
        }
        if (op == 4) {
            return xlate_altivec(c, insn);
        }
        if (op == 31) {
            int x = (insn >> 1) & 0x3ff;
            if (x == 103 || x == 359 || x == 231 || x == 487 || x == 6 ||
                x == 38) {
                fpoff(c, 0);        /* FPB before the VR cache is used */
            }
            if (x == 103 || x == 359) {             /* lvx lvxl */
                return vmx_ldst(c, false, rt, ra, rb);
            }
            if (x == 231 || x == 487) {             /* stvx stvxl */
                return vmx_ldst(c, true, rt, ra, rb);
            }
            if (x == 6 || x == 38) {                /* lvsl lvsr */
                return vmx_lvs(c, x == 38, rt, ra, rb);
            }
        }
    }

    switch (op) {
    case 14: /* addi */
    case 15: { /* addis */
        int64_t v = op == 15 ? simm << 16 : simm;
        int d = wr_reg(c, S_GPR + rt, X16);
        if (ra) {
            int r = rd(c, S_GPR + ra, X2);
            add_imm(c, 1, d, r, v);
        } else {
            a64_movi(a, d, v);
        }
        wr_end(c, S_GPR + rt, d);
        return true;
    }
    case 12: /* addic */
    case 13: { /* addic. */
        int r = rd(c, S_GPR + ra, X2);
        a64_movi(a, X3, simm);
        add_carry(c, rt, r, X3, 0, op == 13);
        return true;
    }
    case 8: { /* subfic */
        int r = rd(c, S_GPR + ra, X2);
        a64_logic(a, A_ORN, 1, X4, XZR, r, 0, 0);
        a64_movi(a, X3, simm);
        add_carry(c, rt, X4, X3, 1, false);
        return true;
    }
    case 7: { /* mulli */
        int r = rd(c, S_GPR + ra, X2);
        a64_movi(a, X3, simm);
        a64_mul(a, 1, X16, r, X3);
        set_gpr(c, rt, X16, false);
        return true;
    }
    case 10: /* cmpli */
    case 11: { /* cmpi */
        int bf = rt >> 2;
        bool l = rt & 1;
        int r = rd(c, S_GPR + ra, X2);
        int64_t imm = op == 11 ? simm : (int64_t)uimm;
        cmp_imm(c, l, r, imm);
        crf_from_flags(c, bf, op == 11);
        return true;
    }
    case 24: case 25: case 26: case 27: case 28: case 29: {
        /* ori oris xori xoris andi. andis. */
        uint64_t v = (op & 1) ? uimm << 16 : uimm;
        int s = rd(c, S_GPR + rt, X2);
        int d = wr_reg(c, S_GPR + ra, X16);
        if (op <= 25) {
            if (v) {
                logic_imm(c, A_ORRI, A_ORR, 1, d, s, v);
            } else {
                a64_mov(a, 1, d, s);
            }
        } else if (op <= 27) {
            if (v) {
                logic_imm(c, A_EORI, A_EOR, 1, d, s, v);
            } else {
                a64_mov(a, 1, d, s);
            }
        } else {
            and_mask(c, d, s, v);
        }
        wr_end(c, S_GPR + ra, d);
        if (op >= 28) {
            rc0(c, d);
        }
        return true;
    }
    case 20: /* rlwimi */
    case 21: /* rlwinm */
    case 23: { /* rlwnm */
        int sh = rb, mb = (insn >> 6) & 31, me = (insn >> 1) & 31;
        uint64_t m = mask64(mb + 32, me + 32);
        int s = rd(c, S_GPR + rt, X2);
        if (op == 23) {
            int b = rd(c, S_GPR + rb, X3);
            /* rotate left by b&31 = rotate right by (-b)&31 */
            a64_addsub_reg(a, A_SUB, 0, X4, XZR, b, 0, 0);
            a64_shiftv(a, V_ROR, 0, X16, s, X4);
        } else if (sh) {
            a64_ror_i(a, 0, X16, s, 32 - sh);
        } else {
            a64_mov(a, 0, X16, s);
        }
        if (mb > me) {
            /* the mask reaches the high word: duplicate the rotated word */
            a64_logic(a, A_ORR, 1, X16, X16, X16, SH_LSL, 32);
        }
        if (op == 20) {
            int old = rd(c, S_GPR + ra, X3);
            and_mask(c, X16, X16, m);
            and_mask(c, X17, old, ~m);
            a64_logic(a, A_ORR, 1, X16, X16, X17, 0, 0);
        } else {
            and_mask(c, X16, X16, m);
        }
        set_gpr(c, ra, X16, rcf);
        return true;
    }
    case 30: { /* rld* */
        int sh = rb | ((insn >> 1) & 1) << 5;
        int mbe = ((insn >> 6) & 31) | ((insn >> 5) & 1) << 5;
        int xo = (insn >> 2) & 7;
        int s = rd(c, S_GPR + rt, X2);
        uint64_t m;
        if (xo == 4) {      /* MDS: rldcl / rldcr */
            int mds = (insn >> 1) & 15;
            int b = rd(c, S_GPR + rb, X3);
            a64_addsub_reg(a, A_SUB, 1, X4, XZR, b, 0, 0);
            a64_shiftv(a, V_ROR, 1, X16, s, X4);
            if (mds == 8) {
                m = mask64(mbe, 63);
            } else if (mds == 9) {
                m = mask64(0, mbe);
            } else {
                return false;
            }
            and_mask(c, X16, X16, m);
            set_gpr(c, ra, X16, rcf);
            return true;
        }
        if (sh) {
            a64_ror_i(a, 1, X16, s, 64 - sh);
        } else {
            a64_mov(a, 1, X16, s);
        }
        switch (xo) {
        case 0:
            m = mask64(mbe, 63);
            break; /* rldicl */
        case 1:
            m = mask64(0, mbe);
            break; /* rldicr */
        case 2:
            m = mask64(mbe, 63 - sh);
            break; /* rldic */
        case 3:
            m = mask64(mbe, 63 - sh);
            break; /* rldimi */
        default: return false;
        }
        if (xo == 3) {
            int old = rd(c, S_GPR + ra, X3);
            and_mask(c, X16, X16, m);
            and_mask(c, X17, old, ~m);
            a64_logic(a, A_ORR, 1, X16, X16, X17, 0, 0);
        } else {
            and_mask(c, X16, X16, m);
        }
        set_gpr(c, ra, X16, rcf);
        return true;
    }
    case 18: { /* b, ba, bl, bla */
        int64_t li = ((int32_t)(insn << 6)) >> 6 & ~3;
        uint64_t dest = (insn & 2) ? (uint64_t)li : c->pc + li;
        if (insn & 1) {
            int d = wr_reg(c, S_LR, X3);
            a64_movi(a, d, c->sf ? next : (uint32_t)next);
            wr_end(c, S_LR, d);
            if (ras_ok(c)) {
                writeback(c);
                ras_call(c, next, exit_goto_arg, dest);
                c->ended = true;
                return true;
            }
        }
        direct_branch(c, false, dest);
        /*
         * A short forward jump (an if/else) may land in this block: keep
         * translating.  Calls and other jumps end it.
         */
        int t = branch_index(c, dest);
        if (!(c->sb && !(insn & 1) && t > c->cur && t <= c->cur + 32)) {
            c->ended = true;
        }
        return true;
    }
    case 16: { /* bc */
        int bo = rt, bi = ra;
        int64_t bd = (int16_t)(insn & 0xfffc);
        uint64_t dest = (insn & 2) ? (uint64_t)bd : c->pc + bd;
        bool cond = bc_cond(c, bo, bi);
        if (insn & 1) {
            int d = wr_reg(c, S_LR, X3);
            a64_movi(a, d, c->sf ? next : (uint32_t)next);
            wr_end(c, S_LR, d);
        }
        if (!c->sb) {
            /* the old way: both paths leave the block */
            writeback(c);
            if (!cond) {
                exit_goto(c, dest);
            } else {
                uint32_t *br = a->p;
                a64_cbz(a, 0, false, X0, 0);    /* not taken -> fallthrough */
                exit_goto(c, dest);
                a64_patch_b(br, a->p);
                exit_goto(c, next);
            }
            c->ended = true;
            return true;
        }
        direct_branch(c, cond, dest);
        if (!cond) {
            c->ended = true;                    /* bc always */
        }
        return true;
    }
    case 19: {
        int xo = (insn >> 1) & 0x3ff;
        switch (xo) {
        case 16:    /* bclr */
        case 528: { /* bcctr */
            int bo = rt, bi = ra;
            if (xo == 528 && !(bo & 4)) {
                return false;   /* invalid form */
            }
            /* target from LR/CTR before LK and the CTR decrement */
            int src = rd(c, xo == 16 ? S_LR : S_CTR, X4);
            logic_imm(c, A_ANDI, A_AND, 1, X5, src, ~3ULL);
            if (!c->sf) {
                a64_uxtw(a, X5, X5);
            }
            bool cond = bc_cond(c, bo, bi);
            if (insn & 1) {
                int d = wr_reg(c, S_LR, X3);
                a64_movi(a, d, c->sf ? next : (uint32_t)next);
                wr_end(c, S_LR, d);
            }
            writeback(c);
            if (!cond && ras_ok(c) && (insn & 1) && xo == 528) {
                ras_call(c, next, exit_lookup_x5, 0);       /* bctrl */
            } else if (!cond) {
                if (ras_ok(c) && !(insn & 1) && xo == 16) {
                    ras_return(c, X5);                      /* blr */
                }
                exit_lookup_reg(c, X5);
            } else {
                uint32_t *br = a->p;
                a64_cbz(a, 0, false, X0, 0);
                exit_lookup_reg(c, X5);
                a64_patch_b(br, a->p);
                exit_goto(c, next);
            }
            c->ended = true;
            return true;
        }
        case 0: { /* mcrf */
            int bf = rt >> 2, bfa = ra >> 2;
            int s = rd(c, S_CR + bfa, X2);
            int d = wr_reg(c, S_CR + bf, X16);
            a64_mov(a, 0, d, s);
            wr_end(c, S_CR + bf, d);
            return true;
        }
        case 257: case 129: case 289: case 225: case 33: case 449:
        case 417:
        case 193: { /* crand crandc creqv crnand crnor cror crorc crxor */
            cr_bit(c, X3, ra, X2);
            cr_bit(c, X4, rb, X2);
            switch (xo) {
            case 257:
                a64_logic(a, A_AND, 0, X3, X3, X4, 0, 0);
                break;
            case 129:
                a64_logic(a, A_BIC, 0, X3, X3, X4, 0, 0);
                break;
            case 289:
                a64_logic(a, A_EON, 0, X3, X3, X4, 0, 0);
                break;
            case 225:
                a64_logic(a, A_AND, 0, X3, X3, X4, 0, 0);
                a64_logic(a, A_ORN, 0, X3, XZR, X3, 0, 0);
                break;
            case 33:
                a64_logic(a, A_ORR, 0, X3, X3, X4, 0, 0);
                a64_logic(a, A_ORN, 0, X3, XZR, X3, 0, 0);
                break;
            case 449:
                a64_logic(a, A_ORR, 0, X3, X3, X4, 0, 0);
                break;
            case 417:
                a64_logic(a, A_ORN, 0, X3, X3, X4, 0, 0);
                break;
            case 193:
                a64_logic(a, A_EOR, 0, X3, X3, X4, 0, 0);
                break;
            }
            int f = rt >> 2, pos = 3 - (rt & 3);
            int old = rd(c, S_CR + f, X2);
            int d = wr_reg(c, S_CR + f, X16);
            if (d != old) {
                a64_mov(a, 0, d, old);
            }
            /* bfi d, x3, #pos, #1 */
            a64_bfm(a, A_BFM, 0, d, X3, (32 - pos) & 31, 0);
            wr_end(c, S_CR + f, d);
            return true;
        }
        default:
            return false;
        }
    }
    case 32: case 33: case 34: case 35: case 40: case 41: case 42: case 43:
    case 36: case 37: case 38: case 39: case 44: case 45: {
        /* lwz lwzu lbz lbzu lhz lhzu lha lhau stw stwu stb stbu sth sthu */
        static const int8_t size[] = {
            [32] = 2, [33] = 2, [34] = 0, [35] = 0, [40] = 1, [41] = 1,
            [42] = 1, [43] = 1, [36] = 2, [37] = 2, [38] = 0, [39] = 0,
            [44] = 1, [45] = 1,
        };
        bool update = op & 1, store = (op >= 36 && op <= 39) || op >= 44;
        bool sext = op == 42 || op == 43;
        if (update && (ra == 0 || (!store && ra == rt))) {
            return false;
        }
        ea_disp(c, ra, simm, update && !c->sf);
        mem_access(c, store, size[op], sext, false, S_GPR + rt);
        if (update) {
            ea_update(c, ra);
        }
        return true;
    }
    case 58: { /* ld ldu lwa */
        int xo = insn & 3;
        int64_t ds = (int16_t)(insn & 0xfffc);
        if (xo == 3 || (xo == 1 && (ra == 0 || ra == rt))) {
            return false;
        }
        ea_disp(c, ra, ds, xo == 1 && !c->sf);
        mem_access(c, false, xo == 2 ? 2 : 3, xo == 2, false, S_GPR + rt);
        if (xo == 1) {
            ea_update(c, ra);
        }
        return true;
    }
    case 62: { /* std stdu */
        int xo = insn & 3;
        int64_t ds = (int16_t)(insn & 0xfffc);
        if (xo > 1 || (xo == 1 && ra == 0)) {
            return false;
        }
        ea_disp(c, ra, ds, xo == 1 && !c->sf);
        mem_access(c, true, 3, false, false, S_GPR + rt);
        if (xo == 1) {
            ea_update(c, ra);
        }
        return true;
    }
    case 48: case 49: case 50: case 51: case 52: case 53: case 54: case 55:
        /* lfs lfsu lfd lfdu stfs stfsu stfd stfdu */
        return fp_ldst(c, rt, ra, rb, simm, false, op >= 52, op & 2, op & 1,
                       false);
    case 59: case 63:
        return fp_arith(c, insn);
    case 31:
        break;
    default:
        return false;
    }

    /* ---- opcode 31 ---- */
    if (((insn >> 2) & 0x1ff) == 413) { /* sradi */
        int sh = rb | ((insn >> 1) & 1) << 5;
        int s = rd(c, S_GPR + rt, X2);
        a64_asr_i(a, 1, X16, s, sh);
        if (sh) {
            logic_imm(c, A_ANDSI, A_ANDS, 1, XZR, s, (1ULL << sh) - 1);
            a64_cset(a, 0, X17, C_NE);
            a64_logic(a, A_AND, 1, X17, X17, s, SH_LSR, 63);
        } else {
            a64_movz(a, 0, X17, 0, 0);
        }
        int ca = wr_reg(c, S_CA, X6);
        a64_mov(a, 1, ca, X17);
        wr_end(c, S_CA, ca);
        set_gpr(c, ra, X16, rcf);
        return true;
    }
    int xo = (insn >> 1) & 0x3ff;
    switch (xo) {
    /* XO-form arithmetic (OE=0 only: OE=1 forms have xo | 0x200) */
    case 266: { /* add */
        int x = rd(c, S_GPR + ra, X2), y = rd(c, S_GPR + rb, X3);
        a64_addsub_reg(a, A_ADD, 1, X16, x, y, 0, 0);
        set_gpr(c, rt, X16, rcf);
        return true;
    }
    case 40: { /* subf */
        int x = rd(c, S_GPR + ra, X2), y = rd(c, S_GPR + rb, X3);
        a64_addsub_reg(a, A_SUB, 1, X16, y, x, 0, 0);
        set_gpr(c, rt, X16, rcf);
        return true;
    }
    case 104: { /* neg */
        int x = rd(c, S_GPR + ra, X2);
        a64_addsub_reg(a, A_SUB, 1, X16, XZR, x, 0, 0);
        set_gpr(c, rt, X16, rcf);
        return true;
    }
    case 10:  /* addc */
    case 138: /* adde */
    case 202: /* addze */
    case 234: { /* addme */
        int x = rd(c, S_GPR + ra, X2);
        int y = XZR;
        if (xo == 10 || xo == 138) {
            y = rd(c, S_GPR + rb, X3);
        } else if (xo == 234) {
            a64_movn(a, 1, X3, 0, 0);
            y = X3;
        }
        add_carry(c, rt, x, y, xo == 10 ? 0 : 2, rcf);
        return true;
    }
    case 8:   /* subfc */
    case 136: /* subfe */
    case 200: /* subfze */
    case 232: { /* subfme */
        int x = rd(c, S_GPR + ra, X2);
        a64_logic(a, A_ORN, 1, X4, XZR, x, 0, 0);
        int y = XZR;
        if (xo == 8 || xo == 136) {
            y = rd(c, S_GPR + rb, X3);
        } else if (xo == 232) {
            a64_movn(a, 1, X3, 0, 0);
            y = X3;
        }
        add_carry(c, rt, X4, y, xo == 8 ? 1 : 2, rcf);
        return true;
    }
    case 235: { /* mullw: product of the sign-extended words */
        int x = rd(c, S_GPR + ra, X2), y = rd(c, S_GPR + rb, X3);
        a64_smull(a, X16, x, y);
        set_gpr(c, rt, X16, rcf);
        return true;
    }
    case 75:    /* mulhw */
    case 11: {  /* mulhwu */
        int x = rd(c, S_GPR + ra, X2), y = rd(c, S_GPR + rb, X3);
        if (xo == 75) {
            a64_smull(a, X16, x, y);
        } else {
            a64_umull(a, X16, x, y);
        }
        a64_lsr_i(a, 1, X16, X16, 32);
        set_gpr(c, rt, X16, rcf);
        return true;
    }
    case 233: case 73: case 9: { /* mulld mulhd mulhdu */
        int x = rd(c, S_GPR + ra, X2), y = rd(c, S_GPR + rb, X3);
        if (xo == 233) {
            a64_mul(a, 1, X16, x, y);
        } else if (xo == 73) {
            a64_smulh(a, X16, x, y);
        } else {
            a64_umulh(a, X16, x, y);
        }
        set_gpr(c, rt, X16, rcf);
        return true;
    }
    case 491: case 459: { /* divw divwu: by 0 (or INT_MIN/-1) divide by 1 */
        int x = rd(c, S_GPR + ra, X2), y = rd(c, S_GPR + rb, X3);
        a64_movz(a, 0, X4, 1, 0);
        /* bad = y == 0 || (signed && x == INT_MIN && y == -1) */
        if (xo == 491) {
            a64_movz(a, 0, X17, 0x8000, 1);
            a64_addsub_reg(a, A_SUBS, 0, XZR, x, X17, 0, 0);
            a64_cset(a, 0, X5, C_EQ);
            a64_addsub_imm(a, A_ADDSI, 0, XZR, y, 1, 0);
            a64_cset(a, 0, X6, C_EQ);
            a64_logic(a, A_AND, 0, X5, X5, X6, 0, 0);
        } else {
            a64_movz(a, 0, X5, 0, 0);
        }
        a64_addsub_imm(a, A_SUBSI, 0, XZR, y, 0, 0);
        a64_cset(a, 0, X6, C_EQ);
        a64_logic(a, A_ORR, 0, X5, X5, X6, 0, 0);
        a64_addsub_imm(a, A_SUBSI, 0, XZR, X5, 0, 0);
        a64_csel(a, 0, X6, X4, y, C_NE);
        if (xo == 491) {
            a64_sdiv(a, 0, X16, x, X6);
        } else {
            a64_udiv(a, 0, X16, x, X6);
        }
        a64_uxtw(a, X16, X16);                  /* zero-extended */
        set_gpr(c, rt, X16, rcf);
        return true;
    }
    case 489: case 457: { /* divd divdu */
        int x = rd(c, S_GPR + ra, X2), y = rd(c, S_GPR + rb, X3);
        a64_movz(a, 1, X4, 1, 0);
        if (xo == 489) {
            a64_movi(a, X17, 0x8000000000000000ULL);
            a64_addsub_reg(a, A_SUBS, 1, XZR, x, X17, 0, 0);
            a64_cset(a, 0, X5, C_EQ);
            a64_addsub_imm(a, A_ADDSI, 1, XZR, y, 1, 0);
            a64_cset(a, 0, X6, C_EQ);
            a64_logic(a, A_AND, 0, X5, X5, X6, 0, 0);
        } else {
            a64_movz(a, 0, X5, 0, 0);
        }
        a64_addsub_imm(a, A_SUBSI, 1, XZR, y, 0, 0);
        a64_cset(a, 0, X6, C_EQ);
        a64_logic(a, A_ORR, 0, X5, X5, X6, 0, 0);
        a64_addsub_imm(a, A_SUBSI, 0, XZR, X5, 0, 0);
        a64_csel(a, 1, X6, X4, y, C_NE);
        if (xo == 489) {
            a64_sdiv(a, 1, X16, x, X6);
        } else {
            a64_udiv(a, 1, X16, x, X6);
        }
        set_gpr(c, rt, X16, rcf);
        return true;
    }
    /* X-form logical: rS in rt field, rA dest */
    case 28: case 60: case 444: case 412: case 316: case 476: case 124:
    case 284: {
        if (xo == 444 && rt == ra && rt == rb) {
            /* or rx,rx,rx: priority hints (PPR, xenon_pause idle sleep) */
            return false;
        }
        int s = rd(c, S_GPR + rt, X2), b = rd(c, S_GPR + rb, X3);
        switch (xo) {
        case 28:
            a64_logic(a, A_AND, 1, X16, s, b, 0, 0);
            break;
        case 60:
            a64_logic(a, A_BIC, 1, X16, s, b, 0, 0);
            break;
        case 444:
            a64_logic(a, A_ORR, 1, X16, s, b, 0, 0);
            break;
        case 412:
            a64_logic(a, A_ORN, 1, X16, s, b, 0, 0);
            break;
        case 316:
            a64_logic(a, A_EOR, 1, X16, s, b, 0, 0);
            break;
        case 476:
            a64_logic(a, A_AND, 1, X16, s, b, 0, 0);
            a64_logic(a, A_ORN, 1, X16, XZR, X16, 0, 0);
            break;
        case 124:
            a64_logic(a, A_ORR, 1, X16, s, b, 0, 0);
            a64_logic(a, A_ORN, 1, X16, XZR, X16, 0, 0);
            break;
        case 284:
            a64_logic(a, A_EON, 1, X16, s, b, 0, 0);
            break;
        }
        set_gpr(c, ra, X16, rcf);
        return true;
    }
    case 954: case 922: case 986: case 26: case 58: { /* exts* cntlz* */
        int s = rd(c, S_GPR + rt, X2);
        switch (xo) {
        case 954:
            a64_sxtb(a, X16, s);
            break;
        case 922:
            a64_sxth(a, X16, s);
            break;
        case 986:
            a64_sxtw(a, X16, s);
            break;
        case 26:
            a64_clz(a, 0, X16, s);
            break;
        case 58:
            a64_clz(a, 1, X16, s);
            break;
        }
        set_gpr(c, ra, X16, rcf);
        return true;
    }
    case 24: case 536: { /* slw srw: amount rB & 0x3f, >= 32 gives 0 */
        int s = rd(c, S_GPR + rt, X2), b = rd(c, S_GPR + rb, X3);
        a64_shiftv(a, xo == 24 ? V_LSL : V_LSR, 0, X16, s, b);
        logic_imm(c, A_ANDSI, A_ANDS, 0, XZR, b, 0x20);
        a64_csel(a, 0, X16, XZR, X16, C_NE);
        set_gpr(c, ra, X16, rcf);
        return true;
    }
    case 27: case 539: { /* sld srd: amount rB & 0x7f, >= 64 gives 0 */
        int s = rd(c, S_GPR + rt, X2), b = rd(c, S_GPR + rb, X3);
        a64_shiftv(a, xo == 27 ? V_LSL : V_LSR, 1, X16, s, b);
        logic_imm(c, A_ANDSI, A_ANDS, 0, XZR, b, 0x40);
        a64_csel(a, 1, X16, XZR, X16, C_NE);
        set_gpr(c, ra, X16, rcf);
        return true;
    }
    case 792: case 824: { /* sraw srawi */
        int s = rd(c, S_GPR + rt, X2);
        if (xo == 824) {
            int n = rb;
            a64_asr_i(a, 0, X16, s, n);             /* 32-bit result */
            a64_sxtw(a, X16, X16);
            /* CA = s < 0 && (s & ((1 << n) - 1)) */
            if (n) {
                logic_imm(c, A_ANDSI, A_ANDS, 0, XZR, s, (1u << n) - 1);
                a64_cset(a, 0, X17, C_NE);
                a64_logic(a, A_AND, 0, X17, X17, s, SH_LSR, 31);
            } else {
                a64_movz(a, 0, X17, 0, 0);
            }
        } else {
            int b = rd(c, S_GPR + rb, X3);
            /* n = b & 0x3f; >= 32 acts as 31 for the value */
            logic_imm(c, A_ANDI, A_AND, 0, X4, b, 0x3f);
            a64_addsub_imm(a, A_SUBSI, 0, XZR, X4, 31, 0);
            a64_movz(a, 0, X5, 31, 0);
            a64_csel(a, 0, X5, X5, X4, C_HI);
            a64_shiftv(a, V_ASR, 0, X16, s, X5);
            a64_sxtw(a, X16, X16);
            /* lost bits: s & ~(~0 << n) (64-bit shift so n >= 32 keeps all) */
            a64_movn(a, 1, X17, 0, 0);
            a64_shiftv(a, V_LSL, 1, X17, X17, X4);
            a64_logic(a, A_BICS, 0, XZR, s, X17, 0, 0);
            a64_cset(a, 0, X17, C_NE);
            a64_logic(a, A_AND, 0, X17, X17, s, SH_LSR, 31);
        }
        int ca = wr_reg(c, S_CA, X6);
        a64_mov(a, 1, ca, X17);
        wr_end(c, S_CA, ca);
        set_gpr(c, ra, X16, rcf);
        return true;
    }
    case 794: { /* srad: amount rB & 0x7f, >= 64 sign fill */
        int s = rd(c, S_GPR + rt, X2), b = rd(c, S_GPR + rb, X3);
        logic_imm(c, A_ANDI, A_AND, 1, X4, b, 0x7f);
        a64_addsub_imm(a, A_SUBSI, 1, XZR, X4, 63, 0);
        a64_movz(a, 1, X5, 63, 0);
        a64_csel(a, 1, X5, X5, X4, C_HI);
        a64_shiftv(a, V_ASR, 1, X16, s, X5);
        /* lost bits: n >= 64 -> all; else s & ((1 << n) - 1) */
        a64_movn(a, 1, X17, 0, 0);
        a64_shiftv(a, V_LSL, 1, X17, X17, X5);
        a64_addsub_imm(a, A_SUBSI, 1, XZR, X4, 63, 0);
        a64_csel(a, 1, X17, XZR, X17, C_HI);
        a64_logic(a, A_BICS, 1, XZR, s, X17, 0, 0);
        a64_cset(a, 0, X17, C_NE);
        a64_logic(a, A_AND, 1, X17, X17, s, SH_LSR, 63);
        int ca = wr_reg(c, S_CA, X6);
        a64_mov(a, 1, ca, X17);
        wr_end(c, S_CA, ca);
        set_gpr(c, ra, X16, rcf);
        return true;
    }
    case 0: case 32: { /* cmp cmpl */
        int bf = rt >> 2;
        bool l = rt & 1;
        int x = rd(c, S_GPR + ra, X2), y = rd(c, S_GPR + rb, X3);
        a64_addsub_reg(a, A_SUBS, l, XZR, x, y, 0, 0);
        crf_from_flags(c, bf, xo == 0);
        return true;
    }
    case 339: case 467: { /* mfspr mtspr: LR CTR XER(read) */
        int spr = ra | rb << 5;
        int s = spr == 8 ? S_LR : spr == 9 ? S_CTR : -1;
        if (xo == 339) {
            if (s >= 0) {
                int v = rd(c, s, X2);
                set_gpr(c, rt, v, false);
                return true;
            }
            if (spr == 1) {         /* XER = xer | so<<31 | ov<<30 | ca<<29 */
                a64_ldst_uimm(a, LS_LDR, 3, X16, X19,
                              offsetof(CPUPPCState, xer));
                int so = rd(c, S_SO, X2);
                a64_logic(a, A_ORR, 1, X16, X16, so, SH_LSL, XER_SO);
                int ov = rd(c, S_OV, X3);
                a64_logic(a, A_ORR, 1, X16, X16, ov, SH_LSL, XER_OV);
                int ca = rd(c, S_CA, X4);
                a64_logic(a, A_ORR, 1, X16, X16, ca, SH_LSL, XER_CA);
                set_gpr(c, rt, X16, false);
                return true;
            }
            return false;
        }
        if (spr == 1) {             /* mtxer, as gen_set_xer */
            int v = rd(c, S_GPR + rt, X2);
            and_mask(c, X16, v, ~((1ULL << XER_SO) | (1ULL << XER_OV) |
                                  (1ULL << XER_OV32) | (1ULL << XER_CA) |
                                  (1ULL << XER_CA32)));
            a64_ldst_uimm(a, LS_STR, 3, X16, X19, offsetof(CPUPPCState, xer));
            a64_ubfx(a, 1, X16, v, XER_OV32, 1);
            a64_ldst_uimm(a, LS_STR, 3, X16, X19, offsetof(CPUPPCState, ov32));
            a64_ubfx(a, 1, X16, v, XER_CA32, 1);
            a64_ldst_uimm(a, LS_STR, 3, X16, X19, offsetof(CPUPPCState, ca32));
            static const int8_t sl[3] = { S_SO, S_OV, S_CA };
            static const int8_t bit[3] = { XER_SO, XER_OV, XER_CA };
            for (int i = 0; i < 3; i++) {
                int d = wr_reg(c, sl[i], X16);
                a64_ubfx(a, 1, d, v, bit[i], 1);
                wr_end(c, sl[i], d);
            }
            return true;
        }
        if (s < 0) {
            return false;
        }
        int v = rd(c, S_GPR + rt, X2);
        int d = wr_reg(c, s, X16);
        a64_mov(a, 1, d, v);
        wr_end(c, s, d);
        return true;
    }
    case 19: { /* mfcr (mfocrf not handled) */
        if (insn & (1 << 20)) {
            return false;
        }
        a64_movz(a, 0, X16, 0, 0);
        for (int i = 0; i < 8; i++) {
            int f = rd(c, S_CR + i, X2);
            a64_logic(a, A_ORR, 0, X16, X16, f, SH_LSL, 28 - 4 * i);
        }
        a64_uxtw(a, X16, X16);
        set_gpr(c, rt, X16, false);
        return true;
    }
    case 144: { /* mtcrf / mtocrf (one field) */
        int crm = (insn >> 12) & 0xff;
        if ((insn & (1 << 20)) && __builtin_popcount(crm) != 1) {
            return false;
        }
        int s = rd(c, S_GPR + rt, X2);
        for (int i = 0; i < 8; i++) {
            if (crm & (0x80 >> i)) {
                int d = wr_reg(c, S_CR + i, X16);
                a64_ubfx(a, 0, d, s, 28 - 4 * i, 4);
                wr_end(c, S_CR + i, d);
            }
        }
        return true;
    }
    /* indexed loads/stores */
    case 23: case 55: case 87: case 119: case 279: case 311: case 343:
    case 375: case 341: case 373: case 21: case 53:
    case 151: case 183: case 215: case 247: case 407: case 439: case 149:
    case 181: case 534: case 790: case 662: case 918: {
        int size;
        bool store = false, update = false, sext = false, brev = false;
        switch (xo) {
        case 23:
            size = 2;
            break; /* lwzx */
        case 55:
            size = 2;
            update = true;
            break; /* lwzux */
        case 87:
            size = 0;
            break; /* lbzx */
        case 119:
            size = 0;
            update = true;
            break;
        case 279:
            size = 1;
            break; /* lhzx */
        case 311:
            size = 1;
            update = true;
            break;
        case 343:
            size = 1;
            sext = true;
            break; /* lhax */
        case 375:
            size = 1;
            sext = true;
            update = true;
            break;
        case 341:
            size = 2;
            sext = true;
            break; /* lwax */
        case 373:
            size = 2;
            sext = true;
            update = true;
            break;
        case 21:
            size = 3;
            break; /* ldx */
        case 53:
            size = 3;
            update = true;
            break;
        case 151:
            size = 2;
            store = true;
            break; /* stwx */
        case 183:
            size = 2;
            store = true;
            update = true;
            break;
        case 215:
            size = 0;
            store = true;
            break; /* stbx */
        case 247:
            size = 0;
            store = true;
            update = true;
            break;
        case 407:
            size = 1;
            store = true;
            break; /* sthx */
        case 439:
            size = 1;
            store = true;
            update = true;
            break;
        case 149:
            size = 3;
            store = true;
            break; /* stdx */
        case 181:
            size = 3;
            store = true;
            update = true;
            break;
        case 534:
            size = 2;
            brev = true;
            break; /* lwbrx */
        case 790:
            size = 1;
            brev = true;
            break; /* lhbrx */
        case 662:
            size = 2;
            brev = true;
            store = true;
            break; /* stwbrx */
        case 918:
            size = 1;
            brev = true;
            store = true;
            break; /* sthbrx */
        default: return false;
        }
        if (update && (ra == 0 || (!store && ra == rt))) {
            return false;
        }
        ea_index(c, ra, rb, update && !c->sf);
        mem_access(c, store, size, sext, brev, S_GPR + rt);
        if (update) {
            ea_update(c, ra);
        }
        return true;
    }
    case 535: case 567: case 599: case 631:     /* lfsx lfsux lfdx lfdux */
    case 663: case 695: case 727: case 759:     /* stfsx stfsux stfdx stfdux */
        return fp_ldst(c, rt, ra, rb, 0, true, xo >= 663, xo & 64, xo & 32,
                       false);
    case 983:                                   /* stfiwx */
        return fp_ldst(c, rt, ra, rb, 0, true, true, false, false, true);
    case 20: case 84: {                         /* lwarx ldarx */
        int size = xo == 20 ? 2 : 3;
        ea_index(c, ra, rb, false);
        mem_access_r(c, false, size, false, false, S_GPR + rt, -1, true);
        int v = rd(c, S_GPR + rt, X0);
        a64_ldst_uimm(a, LS_STR, 3, T_EA, X19,
                      offsetof(CPUPPCState, reserve_addr));
        a64_movz(a, 1, X16, 1 << size, 0);
        a64_ldst_uimm(a, LS_STR, 3, X16, X19,
                      offsetof(CPUPPCState, reserve_length));
        a64_ldst_uimm(a, LS_STR, 3, v, X19,
                      offsetof(CPUPPCState, reserve_val));
        return true;
    }
    case 150: case 214: {                       /* stwcx. stdcx. */
        if (!rcf) {
            return false;
        }
        int size = xo == 150 ? 2 : 3;
        ea_index(c, ra, rb, false);
        /* everything the paths share is loaded before the first branch */
        int src = rd(c, S_GPR + rt, X6);
        if (src == X6) {
            a64_mov(a, 1, X5, X6);
            src = X5;
        }
        int so = rd(c, S_SO, X4);
        a64_movz(a, 0, X17, 0, 0);
        a64_ldst_uimm(a, LS_LDR, 3, X16, X19,
                      offsetof(CPUPPCState, reserve_addr));
        a64_addsub_reg(a, A_SUBS, 1, XZR, X16, T_EA, 0, 0);
        uint32_t *f1 = a->p;
        a64_bcond(a, C_NE, 0);
        a64_ldst_uimm(a, LS_LDR, 3, X16, X19,
                      offsetof(CPUPPCState, reserve_length));
        a64_addsub_imm(a, A_SUBSI, 1, XZR, X16, 1 << size, 0);
        uint32_t *f2 = a->p;
        a64_bcond(a, C_NE, 0);
        /* the cmpxchg helper (may fault: state synced, precise retaddr) */
        spill(c, c->dirty);
        fspill(c, c->fdirty);
        if (so == X4) {
            a64_ldst_uimm(a, LS_STR, 3, X4, 31, XSTK + 16);
        }
        a64_ldst_uimm(a, LS_STR, 3, T_EA, 31, XSTK);
        a64_mov(a, 1, X3, src);
        a64_mov(a, 1, X1, T_EA);
        a64_ldst_uimm(a, LS_LDR, 3, X2, X19,
                      offsetof(CPUPPCState, reserve_val));
        a64_movi(a, X4, make_memop_idx(size | MO_BE | MO_ALIGN, c->mmu_idx));
        a64_mov(a, 1, X0, X19);
        a64_movi(a, X16, (uintptr_t)(size == 2
                                     ? (void *)cpu_atomic_cmpxchgl_be_mmu
                                     : (void *)cpu_atomic_cmpxchgq_be_mmu));
        a64_put(a, 0x10000040 | X5);            /* adr x5, .+8 (retaddr) */
        a64_blr(a, X16);
        reload(c, caller_saved_loaded(c));
        freload(c, c->floaded);
        a64_ldst_uimm(a, LS_LDR, 3, X16, X19,
                      offsetof(CPUPPCState, reserve_val));
        a64_addsub_reg(a, A_SUBS, size == 3, XZR, X0, X16, 0, 0);
        a64_cset(a, 0, X17, C_EQ);
        a64_ldst_uimm(a, LS_LDR, 3, T_EA, 31, XSTK);
        if (so == X4) {
            a64_ldst_uimm(a, LS_LDR, 3, X4, 31, XSTK + 16);
        }
        a64_patch_b(f1, a->p);
        a64_patch_b(f2, a->p);
        int d = wr_reg(c, S_CR, X16);
        a64_logic(a, A_ORR, 0, d, so, X17, SH_LSL, CRF_EQ_BIT);
        wr_end(c, S_CR, d);
        a64_movn(a, 1, X16, 0, 0);
        a64_ldst_uimm(a, LS_STR, 3, X16, X19,
                      offsetof(CPUPPCState, reserve_addr));
        return true;
    }
    case 83: {                                  /* mfmsr */
        if ((c->tb->flags >> HFLAGS_PR) & 1) {
            return false;                       /* privileged */
        }
        a64_ldst_uimm(a, LS_LDR, 3, X16, X19, offsetof(CPUPPCState, msr));
        set_gpr(c, rt, X16, false);
        return true;
    }
    case 178: {                                 /* mtmsrd rS,1 (EE, RI) */
        if (!((insn >> 16) & 1) || ((c->tb->flags >> HFLAGS_PR) & 1)) {
            return false;                       /* full form: TCG, ends TB */
        }
        /*
         * As the TCG translation: EE and RI feed no hflags; setting EE
         * re-evaluates interrupt delivery and leaves (a side exit), so a
         * pending interrupt is taken right after this insn.
         */
        uint64_t m = (1ULL << MSR_RI) | (1ULL << MSR_EE);
        int v = rd(c, S_GPR + rt, X2);
        and_mask(c, X5, v, m);              /* (and_mask may use X17) */
        a64_ldst_uimm(a, LS_LDR, 3, X16, X19, offsetof(CPUPPCState, msr));
        and_mask(c, X16, X16, ~m);
        a64_logic(a, A_ORR, 1, X16, X16, X5, 0, 0);
        a64_ldst_uimm(a, LS_STR, 3, X16, X19, offsetof(CPUPPCState, msr));
        uint32_t *masked = a->p;
        a64_tbz(a, false, X5, MSR_EE, 0);
        writeback(c);
        a64_movi(a, X1, c->sf ? next : (uint32_t)next);
        set_nip_reg(c, X1);
        a64_mov(a, 1, X0, X19);
        call_abs(c, (const void *)HELPER(ppc_maybe_interrupt));
        a64_movi(a, X1, c->sf ? next : (uint32_t)next);
        exit_lookup_reg(c, X1);
        a64_patch_b(masked, a->p);
        if (!c->sb) {
            writeback(c);
            exit_goto(c, next);
            c->ended = true;
        }
        return true;
    }
    case 371: {                                 /* mftb */
        int spr = ra | rb << 5;
        if ((spr != 268 && spr != 269) || !(xrec_misc_on() & 1)) {
            return false;
        }
        /* the timebase helper reads no guest state but may not unwind */
        spill(c, c->dirty);
        fspill(c, c->fdirty);
        a64_mov(a, 1, X0, X19);
        call_abs(c, spr == 268 ? (const void *)HELPER(load_tbl)
                               : (const void *)HELPER(load_tbu));
        reload(c, caller_saved_loaded(c) & ~SBIT(S_GPR + rt));
        freload(c, c->floaded);
        set_gpr(c, rt, X0, false);
        return true;
    }
    case 1014: {                                /* dcbz / dcbz128 */
        if (!(xrec_misc_on() & 2)) {
            return false;
        }
        ea_index(c, ra, rb, false);
        spill(c, c->dirty);                     /* may fault: precise */
        fspill(c, c->fdirty);
        a64_mov(a, 1, X1, T_EA);
        a64_mov(a, 1, X0, X19);
        if (c->env->excp_model == POWERPC_EXCP_970 && !(insn & 0x00200000)) {
            /* as gen_dcbz: plain dcbz is HID5-sized (32 bytes on Xenon) */
            call_abs(c, (const void *)HELPER(dcbzl));
        } else {
            a64_movi(a, X2, c->mmu_idx);
            call_abs(c, (const void *)HELPER(dcbz));
        }
        reload(c, caller_saved_loaded(c));
        freload(c, c->floaded);
        return true;
    }
    case 598: /* sync / lwsync */
        if (((insn >> 21) & 3) == 2) {
            /*
             * ptesync: TCG's version runs the pending global TLB flush
             * (tlbie's other-thread ranges) there; a bare barrier left them
             * pending and other threads kept stale translations.
             */
            return false;
        }
        a64_put(a, A64_DMB_ISH);
        return true;
    case 854: /* eieio */
        a64_put(a, A64_DMB_ISH);
        return true;
    case 278: case 246: /* dcbt dcbtst: hints */
        return true;
    default:
        return false;
    }
}

/* ------------------------------------------------------------------ */
/* block                                                               */

static int xrec_enabled = -1;
static uint64_t xrec_unsup[64][1024];      /* stats: first unhandled insn */

static void stats_unsup(uint32_t insn)
{
    static int on = -1;
    static uint64_t n;
    if (on < 0) {
        on = getenv("X360_XREC_STATS") != NULL;
    }
    if (!on) {
        return;
    }
    int op = insn >> 26, xo = (op == 31 || op == 19 || op == 63 || op == 59 ||
                               op == 4) ? (insn >> 1) & 0x3ff : 0;
    xrec_unsup[op][xo]++;
    if (++n % 50000 == 0) {
        fprintf(stderr, "xrec: unhandled (op/xo: count):");
        for (int k = 0; k < 15; k++) {
            int bo = -1, bx = 0;
            uint64_t bv = 0;
            for (int o = 0; o < 64; o++) {
                for (int x = 0; x < 1024; x++) {
                    if (xrec_unsup[o][x] > bv) {
                        bv = xrec_unsup[o][x];
                        bo = o;
                        bx = x;
                    }
                }
            }
            if (bo < 0) {
                break;
            }
            fprintf(stderr, " %d/%d:%" PRIu64, bo, bx, bv);
            xrec_unsup[bo][bx] = 0;
        }
        fprintf(stderr, "\n");
        memset(xrec_unsup, 0, sizeof(xrec_unsup));
    }
}

uint64_t xrec_blocks, xrec_insns, xrec_fallbacks;

/* branches xlate always handles (they end the block, so aren't dry-run) */
static bool is_branch(uint32_t insn)
{
    int op = insn >> 26, xo = (insn >> 1) & 0x3ff;
    return op == 16 || op == 18 ||
           (op == 19 && (xo == 16 || (xo == 528 && ((insn >> 23) & 1))));
}

static int xrec_loops = -1;

static void ctx_reset(Ctx *c, void *buf)
{
    memset(c->host, -1, sizeof(c->host));
    c->loaded = c->dirty = 0;
    c->used = c->written = 0;
    c->next_free = 0;
    c->nslow = 0;
    c->nnanfix = 0;
    c->nvslow = 0;
    c->nexit = 0;
    c->nfwd = 0;
    c->xkind = 2;
    c->ended = false;
    c->fpbase = false;
    c->ptbase = false;
    memset(c->fhost, -1, sizeof(c->fhost));
    c->floaded = c->fdirty = fm_none;
    c->fused = c->fwritten = fm_none;
    c->fnext = 0;
    c->a.p = buf;
    c->a.overflow = false;
    c->tb->jmp_reset_offset[0] = c->tb->jmp_reset_offset[1] =
        TB_JMP_OFFSET_INVALID;
    c->tb->jmp_insn_offset[0] = c->tb->jmp_insn_offset[1] =
        TB_JMP_OFFSET_INVALID;
    pin_setup(c);
}

/* entry code and the block body; returns the insn count */
static int xlate_block(Ctx *c, uint64_t pc, void *host_pc, int max,
                       uint32_t **exitreq)
{
    /* entry: BTI, exit request check */
    a64_put(&c->a, A64_BTI_J);
    if (xrec_pin) {
        /* cold entry: pinned registers from env; warm entry (chained) */
        pin_load(c);
        /* (short only when the code buffer ran out: overflow, retried) */
        assert(c->a.overflow || a64_off(&c->a) == PIN_WARM_OFF);
        a64_put(&c->a, A64_BTI_J);
    }
    a64_ldst_unscaled(&c->a, LS_LDR, 2, X16, X19, c->icd);
    *exitreq = c->a.p;
    a64_tbz(&c->a, true, X16, 31, 0);
    c->icnt_add = NULL;
    if (xrec_count) {
        icnt(c, 0);
        c->icnt_add = c->a.p - 2;
        int bo = offsetof(CPUPPCState, xrec_bcnt);
        a64_ldst_uimm(&c->a, LS_LDR, 3, X16, X19, bo);
        a64_addsub_imm(&c->a, A_ADDI, 1, X16, X16, 1, 0);
        a64_ldst_uimm(&c->a, LS_STR, 3, X16, X19, bo);
    }
    if (c->fixed) {
        /*
         * Everything the block touches is loaded now, most used first
         * (slots that don't fit in the cache stay in env), and whatever it
         * writes is dirty from here on.
         */
        uint64_t used = c->used, written = c->written;
        uint32_t uses[S_N];
        memcpy(uses, c->uses, sizeof(uses));
        c->used = c->written = 0;
        for (;;) {
            int best = -1;
            for (int sl = 0; sl < S_N; sl++) {
                if ((used & SBIT(sl)) && (best < 0 || uses[sl] > uses[best])) {
                    best = sl;
                }
            }
            if (best < 0 || c->next_free >= (int)N_CACHE - (c->fast ? 1 : 0)) {
                break;
            }
            used &= ~SBIT(best);
            rd(c, best, X16);
        }
        for (int sl = 0; sl < S_N; sl++) {
            if ((written & SBIT(sl)) && c->host[sl] >= 0) {
                c->dirty |= SBIT(sl);
            }
        }
        c->next_free = N_CACHE;     /* the rest stays uncached */
        if (c->fpbase_at_entry) {
            fpoff(c, 0);            /* FPB: an FP insn may be jumped over */
        }
        if (c->ptbase_at_entry) {
            ptb_setup(c);
        }
        FMask fu = c->fused, fw = c->fwritten;
        c->fused = c->fwritten = fm_none;
        for (int fr = 0; fr < FS_N; fr++) {
            if (fm_has(fu, fr)) {
                frd(c, fr, 19);
            }
        }
        for (int fr = 0; fr < FS_N; fr++) {
            if (fm_has(fw, fr) && c->fhost[fr] >= 0) {
                fm_add(&c->fdirty, fr);
            }
        }
    } else {
        memset(c->uses, 0, sizeof(c->uses));
        c->nacc = 0;
        memset(c->tgt, -1, sizeof(c->tgt));
    }

    int n = 0;
    uint64_t *data = tcg_ctx->gen_insn_data;
    uint16_t *end_off = tcg_ctx->gen_insn_end_off;
    for (n = 0; n < max && !c->ended; n++) {
        /*
         * End the block before an insn that might not fit the slow-path
         * tables: running out sets a.overflow, which tb_gen_code would
         * take for a full code buffer and retranslate the same block
         * forever.
         */
        if (n > 0 && (c->nslow > (int)ARRAY_SIZE(c->slow) - 8 ||
                      c->nvslow > (int)ARRAY_SIZE(c->vslow) - 8 ||
                      c->nnanfix > (int)ARRAY_SIZE(c->nanfix) - 8)) {
            break;
        }
        uint32_t insn = ldl_be_p((uint8_t *)host_pc + 4 * n);
        c->pc = pc + 4 * n;
        c->cur = n;
        c->lab[n] = c->a.p;
        if (c->fixed) {
            /* a branch target: the VR state of every way in is unknown */
            for (int m = 0; m < c->n1; m++) {
                if (c->tgt[m] == n) {
                    memset(c->vclean, 0, sizeof(c->vclean));
                    break;
                }
            }
        }
        uint32_t *mark = c->a.p;
        uint64_t vclean[3];
        memcpy(vclean, c->vclean, sizeof(vclean));
        int nslow = c->nslow, nnanfix = c->nnanfix, nexit = c->nexit;
        int nvslow = c->nvslow;
        int nfwd = c->nfwd;
        uint64_t loaded = c->loaded, dirty = c->dirty;
        uint64_t used = c->used, written = c->written;
        int next_free = c->next_free;
        bool fpbase = c->fpbase, ptbase = c->ptbase;
        int16_t tgt = c->tgt[n];
        int8_t fhost[FS_N];
        memcpy(fhost, c->fhost, sizeof(fhost));
        FMask floaded = c->floaded, fdirty = c->fdirty;
        FMask fused = c->fused, fwritten = c->fwritten;
        int fnext = c->fnext;
        int8_t host[S_N];
        memcpy(host, c->host, sizeof(host));
        if (!xlate(c, insn)) {
            /* roll back anything this insn emitted */
            c->a.p = mark;
            c->nslow = nslow;
            c->nnanfix = nnanfix;
            c->nvslow = nvslow;
            c->nexit = nexit;
            c->nfwd = nfwd;
            c->loaded = loaded;
            c->dirty = dirty;
            c->used = used;
            c->written = written;
            c->next_free = next_free;
            c->fpbase = fpbase;
            c->ptbase = ptbase;
            c->tgt[n] = tgt;
            memcpy(c->vclean, vclean, sizeof(vclean));
            c->vslow_pending = false;
            memcpy(c->fhost, fhost, sizeof(fhost));
            c->floaded = floaded;
            c->fdirty = fdirty;
            c->fused = fused;
            c->fwritten = fwritten;
            c->fnext = fnext;
            for (int k = nexit; k < 2; k++) {
                c->tb->jmp_insn_offset[k] = TB_JMP_OFFSET_INVALID;
                c->tb->jmp_reset_offset[k] = TB_JMP_OFFSET_INVALID;
            }
            memcpy(c->host, host, sizeof(host));
            stats_unsup(insn);
            break;
        }
        data[n * INSN_START_WORDS + 0] = c->pc;
        data[n * INSN_START_WORDS + 1] = 0;
        data[n * INSN_START_WORDS + 2] = 0;
        end_off[n] = a64_off(&c->a);
        if (c->a.overflow || a64_off(&c->a) > 60000) {
            break;
        }
    }
    return n;
}

uint64_t xrec_fixed_blocks;

int xrec_translate(CPUState *cs, TranslationBlock *tb, void *buf, void *end,
                   uint64_t pc, void *host_pc, int *tcg_insns)
{
    CPUPPCState *env = cpu_env(cs);
    static __thread Ctx ctx_storage;        /* TB generation is per thread */
    static __thread uint64_t insn_data[TCG_MAX_INSNS * INSN_START_WORDS];
    Ctx *c;
    uint32_t hflags = tb->flags;
    int max = XPAGE_SIZE / 4 - (int)((pc & ~XPAGE_MASK) / 4);
    uint32_t *exitreq;

    if (!env->xenon || (hflags & (1 << HFLAGS_LE))) {
        return -2;
    }
    c = &ctx_storage;
    tcg_ctx->gen_insn_data = insn_data;
    c->env = env;
    c->tb = tb;
    c->sf = (hflags >> HFLAGS_64) & 1;
    c->mmu_idx = (hflags >> HFLAGS_DMMU_IDX) & 7;
    c->fpu = (hflags >> HFLAGS_FP) & 1;
    c->vmx = (hflags >> HFLAGS_VR) & 1 && xrec_vmx_enabled;
    c->fpa = c->fpu && xrec_fp_enabled && !((hflags >> HFLAGS_XFPX) & 1);
    c->icd = (int)(offsetof(ArchCPU, parent_obj.neg.icount_decr.u32) -
                   offsetof(ArchCPU, env));
    c->a.start = buf;
    c->a.end = (uint32_t *)end;
    c->sb = xrec_loops;
    c->fixed = false;
    memset(c->vclean, 0, sizeof(c->vclean));
    c->vslow_pending = false;
    c->ptbase_at_entry = false;
    c->fast = xrec_fastmem && !c->sf && xpt_ensure(cs, c->mmu_idx);
    if (max > XREC_MAX) {
        max = XREC_MAX;
    }

    uint16_t *end_off = tcg_ctx->gen_insn_end_off;
    ctx_reset(c, buf);
    int n = xlate_block(c, pc, host_pc, max, &exitreq);
    /*
     * Pass 2 pays a load of every used slot at entry and a store of every
     * written one at each exit: worth it for loops (a backward internal
     * branch), not for if/else blocks that often leave early
     * (X360_XREC_FWD=1 does those too).
     */
    int fwd = qatomic_read(&xrec_fwd_on);
    if (fwd < 0) {
        fwd = getenv("X360_XREC_FWD") && atoi(getenv("X360_XREC_FWD"));
        qatomic_set(&xrec_fwd_on, fwd);
    }
    if (fwd) {
        /* X360_XREC_FWD_RANGE=lo-hi (hex guest pcs): debugging bisection */
        static uint64_t flo = 1, fhi;
        if (flo == 1) {
            const char *r = getenv("X360_XREC_FWD_RANGE");
            flo = 0;
            fhi = UINT64_MAX;
            if (r) {
                sscanf(r, "%" SCNx64 "-%" SCNx64, &flo, &fhi);
            }
        }
        fwd = pc >= flo && pc <= fhi;
    }
    bool internal = false;
    for (int i = 0; i < n; i++) {
        internal |= c->tgt[i] >= 0 && c->tgt[i] < n &&
                    (c->tgt[i] <= i || fwd);
    }
    static int dbg = -1;
    if (dbg < 0) {
        dbg = getenv("X360_XREC_DEBUG") != NULL;
    }
    if (dbg && !getenv("X360_XREC_DUMP_PC")) {
        fprintf(stderr,
                "xrec: pc %" PRIx64 " n %d internal %d used %d ovf %d\n", pc, n,
                internal, __builtin_popcountll(c->used), c->a.overflow);
    }
    if (internal && !c->a.overflow) {
        /* pass 2: same insns, constant register state, internal jumps */
        c->n1 = n;
        uint64_t used = c->used, written = c->written;
        bool fp = c->fpbase, pt = c->ptbase;
        FMask fu = c->fused, fw = c->fwritten;
        ctx_reset(c, buf);
        c->ptbase_at_entry = pt;
        c->fused = fu;
        c->fwritten = fw;
        c->used = used;             /* (uses[] is kept as well) */
        /*
         * Rank slots by accesses inside loop bodies first (a backward
         * internal branch from j to t <= j covers insns t..j): a long
         * straight-line prefix must not push the loop's registers out of
         * the cache.
         */
        if (c->nacc < (int)ARRAY_SIZE(c->acc)) {
            uint8_t inloop[XREC_MAX] = { 0 };
            for (int j = 0; j < n; j++) {
                int t = c->tgt[j];
                if (t >= 0 && t <= j) {
                    for (int k = t; k <= j; k++) {
                        inloop[k] = 1;
                    }
                }
            }
            memset(c->uses, 0, sizeof(c->uses));
            for (int k = 0; k < c->nacc; k++) {
                int i = c->acc[k].i;
                c->uses[c->acc[k].s] += (i >= 0 && i < n && inloop[i]) ? 64 : 1;
            }
        }
        c->written = written;
        c->fpbase_at_entry = fp;
        c->fixed = true;
        int n2 = xlate_block(c, pc, host_pc, n, &exitreq);
        if (n2 == n) {
            for (int i = 0; i < c->nfwd; i++) {
                a64_patch_b(c->fwd[i].site, c->lab[c->fwd[i].t]);
            }
            qatomic_inc(&xrec_fixed_blocks);
        } else {
            /* (code size limit) back to the exact pass 1 translation */
            c->fixed = false;
            ctx_reset(c, buf);
            n = xlate_block(c, pc, host_pc, n2, &exitreq);
        }
    }
    if (n == 0) {
        /*
         * First insn unhandled: TCG translates just the run of unhandled
         * insns, so the code after it comes back to xrec.  Dry-run the
         * following insns (all emitted code is thrown away).
         */
        int k = 1;
        while (k < max) {
            uint32_t insn = ldl_be_p((uint8_t *)host_pc + 4 * k);
            if (is_branch(insn)) {
                break;
            }
            uint32_t *mark = c->a.p;
            int nslow = c->nslow, nnanfix = c->nnanfix, nvslow = c->nvslow;
            c->pc = pc + 4 * k;
            bool ok = xlate(c, insn);
            c->a.p = mark;
            c->nslow = nslow;
            c->nnanfix = nnanfix;
            c->nvslow = nvslow;
            c->a.overflow = false;
            memset(c->host, -1, sizeof(c->host));
            c->loaded = c->dirty = 0;
            c->next_free = 0;
            pin_setup(c);
            c->fpbase = false;
            c->ptbase = false;
            memset(c->fhost, -1, sizeof(c->fhost));
            c->floaded = c->fdirty = c->fused = c->fwritten = fm_none;
            c->fnext = 0;
            memset(c->vclean, 0, sizeof(c->vclean));
            c->vslow_pending = false;
            if (ok) {
                break;
            }
            k++;
        }
        *tcg_insns = k;
        qatomic_inc(&xrec_fallbacks);
        return -2;
    }
    if (!c->ended) {
        /* fall through to the next insn (unhandled or block limit) */
        uint64_t next = pc + 4 * n;
        writeback(c);
        exit_goto(c, next);
        end_off[n - 1] = a64_off(&c->a);
    }
    /* exit request (before any side effect) */
    a64_patch_b(exitreq, c->a.p);
    exit_ret(c, (uintptr_t)tcg_splitwx_to_rx(tb) | TB_EXIT_REQUESTED);
    emit_slow_paths(c);
    emit_nan_fixes(c);
    emit_vmx_slows(c);

    if (c->a.overflow) {
        /*
         * -1 makes tb_gen_code flush all TBs and retry: only for a code
         * buffer that is really full.  Anything else (a full table) goes
         * to TCG for this block.
         */
        if ((uint8_t *)c->a.end - (uint8_t *)c->a.p > 4096) {
            return -2;
        }
        return -1;
    }
    if (a64_off(&c->a) > 65000) {
        return -2;
    }
    static uint64_t dump_lo = 1, dump_hi;
    if (dump_lo == 1) {
        /* X360_XREC_DUMP=dir [X360_XREC_DUMP_PC=lo-hi]: host code per block */
        const char *r = getenv("X360_XREC_DUMP_PC");
        dump_lo = 0;
        dump_hi = UINT64_MAX;
        if (r) {
            sscanf(r, "%" SCNx64 "-%" SCNx64, &dump_lo, &dump_hi);
        }
    }
    if (getenv("X360_XREC_DUMP") && pc >= dump_lo && pc <= dump_hi) {
        char fn[256];
        snprintf(fn, sizeof(fn), "%s/xrec_%" PRIx64 ".bin",
                 getenv("X360_XREC_DUMP"), pc);
        FILE *f = fopen(fn, "wb");
        if (f) {
            fwrite(buf, 1, a64_off(&c->a), f);
            fclose(f);
        }
        /* the guest insns too (big-endian words) */
        snprintf(fn, sizeof(fn), "%s/xrec_%" PRIx64 ".ppc",
                 getenv("X360_XREC_DUMP"), pc);
        f = fopen(fn, "wb");
        if (f) {
            fwrite(host_pc, 4, n, f);
            fclose(f);
        }
    }
    tb->size = 4 * n;
    tb->icount = n;
    if (c->icnt_add) {
        *c->icnt_add = (*c->icnt_add & ~(0xfffu << 10)) | (uint32_t)n << 10;
    }
    qatomic_inc(&xrec_blocks);
    qatomic_add(&xrec_insns, n);
    {
        /* X360_XREC_PAD=bytes (experiment): dead space after each block */
        static int pad = -1;
        if (pad < 0) {
            pad = getenv("X360_XREC_PAD") ? atoi(getenv("X360_XREC_PAD")) : 0;
        }
        for (int i = 0; i < pad / 4 && c->a.p + 1 < c->a.end; i++) {
            a64_put(&c->a, 0);
        }
    }
    return a64_off(&c->a);
}

static bool xrec_on(void)
{
    if (xrec_enabled < 0) {
        const char *e = getenv("X360_XREC");
        xrec_enabled = e && atoi(e) != 0;
    }
    return xrec_enabled;
}


/* ------------------------------------------------------------------ */
/* page tables ("soft fastmem")                                        */

/*
 * Per vCPU and data mmu_idx, a direct-mapped table over the 32-bit address
 * space: entry (EA >> 12) is host - vaddr for a plain RAM page (0: not
 * known), the read half first, then the write half (XPT_W entries on).
 * Narrow-mode blocks index it instead of probing the softmmu TLB; a 0
 * entry (or a page-crossing access) takes the softmmu helper, which
 * refills the entry from the TLB.  Read entries stay until a flush; write
 * entries only while the page is in the TLB, since tlb_reset_dirty (code
 * protection, i.e. SMC detection) only revokes TLB entries.
 */
#define XPT_LIST 32768

typedef struct XrecPT {
    uint64_t *t;
    uint32_t n;                 /* indices set since the last flush */
    bool overflow;
    uint32_t list[XPT_LIST];
} XrecPT;

static XrecPT *xpt_desc[64][NB_MMU_MODES];
uint64_t xrec_pt_fills, xrec_pt_flushes, xrec_pt_refresh;

static XrecPT *xpt_get(CPUState *cpu, int midx)
{
    if (cpu->cpu_index >= 64) {
        return NULL;
    }
    return xpt_desc[cpu->cpu_index][midx];
}

static uint64_t *xpt_ensure1(CPUState *cpu, int midx);

/*
 * Tables of midx for every vCPU (TBs are shared: any vCPU may run a block
 * translated here), made when a block first uses midx.
 */
static uint64_t *xpt_ensure(CPUState *cs, int midx)
{
    static GMutex lock;             /* one table per (cpu, midx), ever */
    CPUState *cpu;
    if (qatomic_read(&cs->xrec_pt[midx])) {
        return cs->xrec_pt[midx];
    }
    g_mutex_lock(&lock);
    CPU_FOREACH(cpu) {
        if (!xpt_ensure1(cpu, midx)) {
            break;
        }
    }
    g_mutex_unlock(&lock);
    return cs->xrec_pt[midx];
}

static uint64_t *xpt_ensure1(CPUState *cpu, int midx)
{
    XrecPT *d;
    if (cpu->xrec_pt[midx]) {
        return cpu->xrec_pt[midx];
    }
    if (cpu->cpu_index >= 64) {
        return NULL;
    }
    d = g_new0(XrecPT, 1);
    d->t = mmap(NULL, 2 * XPT_N * sizeof(uint64_t), PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANON, -1, 0);
    if (d->t == MAP_FAILED) {
        g_free(d);
        return NULL;
    }
    qemu_spin_lock(&cpu->neg.tlb.c.lock);
    xpt_desc[cpu->cpu_index][midx] = d;
    qatomic_set(&cpu->xrec_pt[midx], d->t);
    qemu_spin_unlock(&cpu->neg.tlb.c.lock);
    return d->t;
}

static void xpt_set(XrecPT *d, uint32_t i, uint64_t v)
{
    if (v && !d->t[i]) {
        if (d->n < XPT_LIST) {
            d->list[d->n++] = i;
        } else {
            d->overflow = true;
        }
    }
    qatomic_set(&d->t[i], v);
}

static void xh_fill(CPUState *cpu, int midx, uint64_t page, uintptr_t addend,
                    bool rd, bool wr)
{
    XrecPT *d = xpt_get(cpu, midx);
    if (!d || (page >> 32)) {
        return;
    }
    uint32_t i = page >> 12;
    xpt_set(d, i, rd ? addend : 0);
    xpt_set(d, XPT_W + i, wr ? addend : 0);
    qatomic_inc(&xrec_pt_fills);
}

#include <execinfo.h>
#include <dlfcn.h>
/* X360_XREC_FLUSHLOG=1: who does full table flushes (top call chains / 5 s) */
static void flushlog(CPUState *cpu, int midx)
{
    static int on = -1;
    static GMutex lock;
    static struct { uint64_t h; void *f[6]; int midx; uint64_t n; } tab[64];
    static int64_t last;
    if (on < 0) {
        on = getenv("X360_XREC_FLUSHLOG") != NULL;
    }
    if (!on) {
        return;
    }
    void *bt[8];
    int n = backtrace(bt, 8);
    /* key: guest nip/lr of the flushing vCPU (host frames end at the JIT) */
    CPUPPCState *fenv = cpu_env(cpu);
    uint64_t h = midx;
    bt[2] = (void *)(uintptr_t)fenv->nip;
    bt[3] = (void *)(uintptr_t)fenv->lr;
    h = (h * 31 + fenv->nip) * 31 + fenv->lr;
    (void)n;
    n = 8;
    g_mutex_lock(&lock);
    for (int i = 0; i < 64; i++) {
        if (!tab[i].n || tab[i].h == h) {
            if (!tab[i].n) {
                tab[i].h = h;
                tab[i].midx = midx;
                for (int k = 0; k < 6; k++) {
                    tab[i].f[k] = k + 2 < n ? bt[k + 2] : NULL;
                }
            }
            tab[i].n++;
            break;
        }
    }
    int64_t now = g_get_monotonic_time();
    if (now - last > 5000000) {
        last = now;
        for (int r = 0; r < 6; r++) {
            int best = -1;
            for (int i = 0; i < 64; i++) {
                if (tab[i].n && (best < 0 || tab[i].n > tab[best].n)) {
                    best = i;
                }
            }
            if (best < 0) {
                break;
            }
            fprintf(stderr, "flushlog %" PRIu64 " midx %d:", tab[best].n,
                    tab[best].midx);
            fprintf(stderr, " nip %lx lr %lx", (unsigned long)tab[best].f[0],
                    (unsigned long)tab[best].f[1]);
            fprintf(stderr, "\n");
            tab[best].n = 0;
        }
        memset(tab, 0, sizeof(tab));
    }
    g_mutex_unlock(&lock);
}

static void xh_flush(CPUState *cpu, int midx)
{
    flushlog(cpu, midx);
    XrecPT *d = xpt_get(cpu, midx);
    if (!d) {
        return;
    }
    if (d->overflow) {
        /* fresh zero pages */
        void *p = mmap(d->t, 2 * XPT_N * sizeof(uint64_t),
                       PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANON | MAP_FIXED, -1, 0);
        assert(p == d->t);
    } else {
        for (uint32_t k = 0; k < d->n; k++) {
            qatomic_set(&d->t[d->list[k]], 0);
        }
    }
    d->n = 0;
    d->overflow = false;
    qatomic_inc(&xrec_pt_flushes);
}

static void xh_flush_page(CPUState *cpu, int midx, uint64_t page)
{
    XrecPT *d = xpt_get(cpu, midx);
    if (!d) {
        return;
    }
    /* by the low 32 bits: masked range flushes may alias */
    uint32_t i = (uint32_t)page >> 12;
    qatomic_set(&d->t[i], 0);
    qatomic_set(&d->t[XPT_W + i], 0);
}

static void xh_set_write(CPUState *cpu, int midx, uint64_t page,
                         uintptr_t addend)
{
    XrecPT *d = xpt_get(cpu, midx);
    if (!d) {
        return;
    }
    if (!addend) {
        qatomic_set(&d->t[XPT_W + ((uint32_t)page >> 12)], 0);
    } else if (!(page >> 32)) {
        xpt_set(d, XPT_W + (page >> 12), addend);
    }
}

static const XrecTlbHooks xrec_hooks = {
    .fill = xh_fill,
    .flush = xh_flush,
    .flush_page = xh_flush_page,
    .set_write = xh_set_write,
};

/* after a softmmu slow path: copy the (now filled) TLB entry */
static void xpt_refresh(CPUPPCState *env, uint64_t addr, MemOpIdx oi,
                        bool write)
{
    CPUState *cpu = env_cpu(env);
    int midx = get_mmuidx(oi);
    uintptr_t addend;
    if (addr >> 32) {
        return;
    }
    qemu_spin_lock(&cpu->neg.tlb.c.lock);
    XrecPT *d = xpt_get(cpu, midx);
    if (d && tlb_peek_addend(cpu, midx, addr, write, &addend)) {
        xpt_set(d, (write ? XPT_W : 0) + (addr >> 12), addend);
        qatomic_inc(&xrec_pt_refresh);
    }
    qemu_spin_unlock(&cpu->neg.tlb.c.lock);
}

#define XLD(name, ty)                                                       \
static uint64_t xrec_##name(CPUPPCState *env, uint64_t addr, MemOpIdx oi,  \
                            uintptr_t ra)                                  \
{                                                                          \
    uint64_t v = helper_##name##_mmu(env, addr, oi, ra);                   \
    xpt_refresh(env, addr, oi, false);                                     \
    return v;                                                              \
}
XLD(ldub, uint8_t)
XLD(lduw, uint16_t)
XLD(ldul, uint32_t)
XLD(ldq, uint64_t)
XLD(ldsb, int8_t)
XLD(ldsw, int16_t)
XLD(ldsl, int32_t)

#define XST(name, ty)                                                       \
static void xrec_##name(CPUPPCState *env, uint64_t addr, ty val,           \
                        MemOpIdx oi, uintptr_t ra)                         \
{                                                                          \
    helper_##name##_mmu(env, addr, val, oi, ra);                           \
    xpt_refresh(env, addr, oi, true);                                      \
}
XST(stb, uint32_t)
XST(stw, uint32_t)
XST(stl, uint32_t)
XST(stq, uint64_t)

void xrec_init(void)
{
    if (xrec_on()) {
        assert(CPU_OFF(neg.can_do_io) >= -256);
        xrec_count = getenv("X360_XREC_COUNT") != NULL;
        const char *pin = getenv("X360_XREC_PIN");
        /* opt-in: fewer cache registers per block */
        xrec_pin = pin && atoi(pin) != 0;
        tb_native_warm_off = xrec_pin ? PIN_WARM_OFF : 0;
        const char *vcl = getenv("X360_XREC_VCLEAN");
        xrec_vclean = !vcl || atoi(vcl) != 0;
        const char *ras = getenv("X360_XREC_RAS");
        xrec_ras_on = !ras || atoi(ras) != 0;
        const char *l = getenv("X360_XREC_JC");
        xrec_inline_lookup = !l || atoi(l) != 0;
        const char *fm = getenv("X360_XREC_FM");
        xrec_fastmem = !fm || atoi(fm) != 0;
        if (xrec_fastmem) {
            xrec_tlb_hooks = &xrec_hooks;
        }
        const char *lp = getenv("X360_XREC_LOOPS");
        xrec_loops = !lp || atoi(lp) != 0;
        const char *fc = getenv("X360_XREC_FCACHE");
        xrec_fcache = !fc || atoi(fc) != 0;
        const char *vxa = getenv("X360_XREC_VEXACT");
        xrec_vexact = vxa && atoi(vxa) != 0;
        const char *vcc = getenv("X360_XREC_VCACHE");
        xrec_vcache = !vcc || atoi(vcc) != 0;
        const char *vx = getenv("X360_XREC_VMX");
        xrec_vmx_enabled = !vx || atoi(vx) != 0;
        const char *f = getenv("X360_XREC_FP");
        xrec_fp_enabled = !f || atoi(f) != 0;
        /* FPRs addressed as [FPB, #off] (scaled 12-bit) */
        QEMU_BUILD_BUG_ON(offsetof(CPUPPCState, vsr) & 15);
        for (int i = 0; i < 32; i++) {
            int o = fpr_offset(i) - FPB_OFF;
            assert(o >= 0 && o < 32760 && !(o & 7));
        }
        for (int v = 0; v <= 128; v++) {   /* VRs, VMX128, xrec_vtmp */
            int o = vr_env_off(v) - FPB_OFF;
            assert(o >= 0 && o < 65520 && !(o & 15));
        }
        tcg_native_translate = xrec_translate;
        fprintf(stderr, "xrec: native PowerPC->AArch64 translation on\n");
    }
}

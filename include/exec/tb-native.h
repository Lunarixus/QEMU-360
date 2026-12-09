/*
 * Native (non-TCG) translation of a TB, tried before TCG (see tb_gen_code).
 * Returns the host code size, -1 on code buffer overflow, or -2 to let TCG
 * translate the block (at most *tcg_insns insns, if set > 0).  It must set
 * tb->size, tb->icount, the jump offsets and tcg_ctx->gen_insn_data /
 * gen_insn_end_off.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */
#ifndef EXEC_TB_NATIVE_H
#define EXEC_TB_NATIVE_H

/* bytes of entry code a chained native->native jump skips (0: none) */
extern uintptr_t tb_native_warm_off;
extern int (*tcg_native_translate)(CPUState *cs, TranslationBlock *tb,
                                   void *buf, void *end, uint64_t pc,
                                   void *host_pc, int *tcg_insns);

/*
 * xrec page tables: cputlb reports, with the TLB lock held, which data
 * pages are plain RAM (fill), and when that stops being true (flushes,
 * write revocation).  write_addend 0 revokes write access.
 */
typedef struct XrecTlbHooks {
    void (*fill)(CPUState *cpu, int mmu_idx, uint64_t page, uintptr_t addend,
                 bool rd, bool wr);
    void (*flush)(CPUState *cpu, int mmu_idx);
    void (*flush_page)(CPUState *cpu, int mmu_idx, uint64_t page);
    void (*set_write)(CPUState *cpu, int mmu_idx, uint64_t page,
                      uintptr_t addend);
} XrecTlbHooks;
extern const XrecTlbHooks *xrec_tlb_hooks;

/* TB epilogue (return path to cpu_tb_exec), for native code */
extern const void *tcg_tb_ret_addr_export;

/* addend of the TLB entry if it maps addr as plain RAM for the access */
bool tlb_peek_addend(CPUState *cpu, int mmu_idx, uint64_t addr, bool write,
                     uintptr_t *addend);

#endif

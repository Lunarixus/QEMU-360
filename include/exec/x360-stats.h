/*
 * Per-vCPU event counters for performance attribution
 * (printed by the machine with X360_PERF).  Each vCPU thread increments
 * only its own row; readers tolerate races.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */
#ifndef EXEC_X360_STATS_H
#define EXEC_X360_STATS_H

enum {
    XS_EXEC_TB,         /* main loop entered a TB (cpu_tb_exec) */
    XS_EXIT_REQ,        /* TB exited on an exit request (kick/interrupt) */
    XS_EXIT_NOCHAIN,    /* exit_tb(NULL): no chaining (DISAS_EXIT etc.) */
    XS_INTR,            /* interrupt delivered */
    XS_EXCP,            /* exception handled in the main loop */
    XS_TB_GEN,          /* TB translated */
    XS_LOOKUP_PTR,      /* helper_lookup_tb_ptr calls (indirect branches) */
    XS_LOOKUP_MISS,     /* ... that went back to the main loop */
    XS_TLB_FILL,        /* softmmu TLB refills (guest MMU walks) */
    XS_TLB_VICTIM,      /* victim TLB hits */
    XS_FLUSH_ALL,       /* full TLB flushes */
    XS_FLUSH_PAGE,      /* page flushes */
    XS_FLUSH_RANGE,     /* range flushes */
    XS_N
};

extern uint64_t x360_stats[8][16];
extern const char *const x360_stat_names[XS_N];
/* X360_PERF: jump cache misses ([1]) and page clears */
extern uint64_t x360_jc_stat[2], x360_jc_clears;
/* X360_PERF: guest PCs whose TBs exit without chaining, per vCPU */
extern uint64_t x360_nochain_pc[8][64], x360_nochain_cnt[8][64];

#define X360_STAT(cpu, k) (x360_stats[(cpu)->cpu_index & 7][(k)]++)

#endif

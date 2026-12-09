/*
 * xrec: Xenon PowerPC -> AArch64 recompiler
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */
#ifndef PPC_XREC_H
#define PPC_XREC_H

#include "exec/tb-native.h"

int xrec_translate(CPUState *cs, TranslationBlock *tb, void *buf, void *end,
                   uint64_t pc, void *host_pc, int *tcg_insns);
void xrec_init(void);
/* a guest cleared VSCR[NJ]: xrec stops flushing VMX denormals inline */
extern int xrec_vnj_off;
/* return ring and forward-branch regions (X360_CTL ras= / fwd=) */
extern int xrec_ras_on;
extern int xrec_fwd_on;

#endif

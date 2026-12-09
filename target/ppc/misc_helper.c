/*
 * Miscellaneous PowerPC emulation helpers for QEMU.
 *
 *  Copyright (c) 2003-2007 Jocelyn Mayer
 *
 * This library is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * This library is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with this library; if not, see <http://www.gnu.org/licenses/>.
 */

#include "qemu/osdep.h"
#include "qemu/idle-wait.h"
#include "qemu/log.h"
#include "cpu.h"
#include "exec/cputlb.h"
#include "exec/helper-proto.h"
#include "qemu/error-report.h"
#include "qemu/main-loop.h"
#include "qemu/timer.h"
#include "mmu-book3s-v3.h"
#include "hw/ppc/ppc.h"

#include "helper_regs.h"

/*****************************************************************************/
/* SPR accesses */
void HELPER(load_dump_spr)(CPUPPCState *env, uint32_t sprn)
{
    qemu_log("Read SPR %d %03x => " TARGET_FMT_lx "\n", sprn, sprn,
             env->spr[sprn]);
}

void HELPER(store_dump_spr)(CPUPPCState *env, uint32_t sprn)
{
    qemu_log("Write SPR %d %03x <= " TARGET_FMT_lx "\n", sprn, sprn,
             env->spr[sprn]);
}

void HELPER(spr_core_write_generic)(CPUPPCState *env, uint32_t sprn,
                                   target_ulong val)
{
    CPUState *cs = env_cpu(env);
    CPUState *ccs;

    if (ppc_cpu_core_single_threaded(cs)) {
        env->spr[sprn] = val;
        return;
    }

    THREAD_SIBLING_FOREACH(cs, ccs) {
        CPUPPCState *cenv = &POWERPC_CPU(ccs)->env;
        cenv->spr[sprn] = val;
    }
}

#if defined(TARGET_PPC64)
int xenon_cpu_ab = -1;                  /* see cpu.h */

/*
 * Xenon low-priority hint (or r1,r1,r1 / or r31,r31,r31 / or r6,r6,r6).
 * The kernel idle loop and spin-waits run these every iteration.  On the
 * real chip the thread just gives its issue slots to its sibling; here a
 * vCPU that keeps issuing them back to back (a tight spin, not occasional
 * use) sleeps in short slices until an interrupt or kick arrives or the
 * slice budget runs out, so idle vCPUs stop burning host cores the busy
 * ones and the GPU threads need.  X360_IDLE_US sets the budget per hint
 * (default 50; 0 = never sleep).
 */
int64_t xenon_idle_budget_ns = -1;   /* also set by X360_CTL idle_us= */

/*
 * Spin before sleeping: a streak of hints shorter than this never sleeps.
 * Kernel spinlocks spin with a hint per iteration and are usually released
 * within a few microseconds; sleeping there would turn each hand-over into
 * tens of microseconds and the lock into a convoy across the vCPUs.  Idle
 * loops spin for this long once, then sleep.  X360_SPIN_US (default 30;
 * also X360_CTL spin_us=).
 */
int64_t xenon_spin_ns = -1;

/*
 * Cheap timestamp for the hint bookkeeping, which runs on every priority
 * hint: on arm64 hosts read the virtual counter directly instead of
 * get_clock().
 */
static inline int64_t xenon_ticks(void)
{
#ifdef __aarch64__
    uint64_t v;
    asm volatile("mrs %0, cntvct_el0" : "=r"(v));
    return (int64_t)v;
#else
    return get_clock();
#endif
}

static int64_t xenon_ticks_per_us(void)
{
#ifdef __aarch64__
    static int64_t f;
    if (!f) {
        uint64_t hz;
        asm volatile("mrs %0, cntfrq_el0" : "=r"(hz));
        f = MAX((int64_t)(hz / 1000000), 1);
    }
    return f;
#else
    return 1000;
#endif
}

/*
 * X360_PAUSELOG=1: per vCPU, where (guest PC and LR) it sleeps on priority
 * hints, weighted by time slept; each vCPU prints its top entries about
 * every 5 s.  Only the owning thread touches its table.
 */
int xenon_pauselog_on = -1;            /* also X360_CTL pauselog=1|0 */
static int xenon_pauselog(void)
{
    if (unlikely(xenon_pauselog_on < 0)) {
        xenon_pauselog_on = getenv("X360_PAUSELOG") != NULL;
    }
    return xenon_pauselog_on;
}

typedef struct PauseEnt {
    uint64_t pc, lr;
    int64_t ticks;
} PauseEnt;

static void pause_log(CPUPPCState *env, int64_t ticks, int64_t tpu)
{
    enum { N = 256 };
    static __thread PauseEnt tab[N];
    static __thread int64_t last, total;
    uint64_t pc = env->nip, lr = env->lr;
    unsigned h = (unsigned)((pc >> 2) * 0x9e3779b1u) % N;

    for (unsigned i = 0; i < N; i++, h = (h + 1) % N) {
        if (!tab[h].ticks || (tab[h].pc == pc && tab[h].lr == lr)) {
            tab[h].pc = pc;
            tab[h].lr = lr;
            tab[h].ticks += ticks;
            break;
        }
    }
    total += ticks;
    int64_t now = xenon_ticks();
    if (!last) {
        last = now;
    }
    if (now - last < 5000000 * tpu) {
        return;
    }
    fprintf(stderr, "pause cpu%d: slept %.0f%% of %.1f s:",
            env_cpu(env)->cpu_index, 100.0 * total / (now - last),
            (now - last) / 1e6 / tpu);
    for (int k = 0; k < 5; k++) {
        int best = -1;
        for (int i = 0; i < N; i++) {
            if (tab[i].ticks > 0 &&
                (best < 0 || tab[i].ticks > tab[best].ticks)) {
                best = i;
            }
        }
        if (best < 0) {
            break;
        }
        fprintf(stderr, " %08" PRIx64 "/lr %08" PRIx64 " %.0f%%",
                tab[best].pc, tab[best].lr, 100.0 * tab[best].ticks / total);
        tab[best].ticks = -1;
    }
    fprintf(stderr, "\n");
    memset(tab, 0, sizeof(tab));
    total = 0;
    last = now;
}

int xenon_idle_nanosleep = -1;          /* also X360_CTL nanosleep=0|1 */

void HELPER(xenon_pause)(CPUPPCState *env)
{
    CPUState *cs = env_cpu(env);

    if (unlikely(xenon_idle_budget_ns < 0)) {
        const char *s = getenv("X360_IDLE_US");
        xenon_idle_budget_ns = (s ? atoi(s) : 50) * 1000LL;
    }
    if (xenon_idle_budget_ns == 0) {
        return;
    }
    int64_t tpu = xenon_ticks_per_us(), now = xenon_ticks();
    if (unlikely(xenon_spin_ns < 0)) {
        const char *s = getenv("X360_SPIN_US");
        xenon_spin_ns = (s ? atoi(s) : 30) * 1000LL;
    }
    if (now - env->xenon_pause_last < 20 * tpu) {
        env->xenon_pause_streak++;
    } else {
        env->xenon_pause_streak = 0;
        env->xenon_pause_start = now;
    }
    env->xenon_pause_last = now;
    if (env->xenon_pause_streak < 64 ||
        now - env->xenon_pause_start < xenon_spin_ns / 1000 * tpu) {
        return;
    }
    int64_t end = now + xenon_idle_budget_ns / 1000 * tpu;
    int64_t slept_from = now;
    /*
     * Wait on idle_wake_seq: qemu_cpu_kick (any interrupt or exit request
     * from another thread) wakes us at once; the 10 us timeout re-checks
     * the guest's spin condition (a lock released by a plain store).
     * X360_IDLE_NANOSLEEP=1: the old nanosleep slices.
     */
    /*
     * Futex wait opt-in (X360_IDLE_FUTEX=1): it has been seen to lose a
     * cross-CPU wakeup, so it stays off by default.
     */
    int nslp = qatomic_read(&xenon_idle_nanosleep);
    if (unlikely(nslp < 0)) {
        nslp = getenv("X360_IDLE_FUTEX") == NULL;
        qatomic_set(&xenon_idle_nanosleep, nslp);
    }
    qatomic_set(&cs->idle_sleeping, 1);
    /* publish idle_sleeping before reading idle_wake_seq (qemu_cpu_kick) */
    smp_mb();
    for (;;) {
        uint32_t seq = qatomic_load_acquire(&cs->idle_wake_seq);
        if (qatomic_read(&cs->exit_request) ||
            qatomic_read(&cs->interrupt_request) ||
            (int32_t)qatomic_read(&cs->neg.icount_decr.u32) < 0) {
            break;
        }
        if (nslp) {
            struct timespec ts = { 0, 10000 };
            nanosleep(&ts, NULL);
        } else {
            qemu_idle_wait(&cs->idle_wake_seq, seq, 10000);
        }
        now = xenon_ticks();
        if (now >= end) {
            break;
        }
    }
    qatomic_set(&cs->idle_sleeping, 0);
    env->xenon_pause_last = xenon_ticks();
    {
        /*
         * X360_TIMELINE=1: idle spans (back-to-back sleeps less than 100 us
         * apart) of 300 us or more, in the TL stream
         */
        static int tl = -1;
        static __thread int64_t span_start, span_end;
        static __thread uint32_t span_pc, span_lr;
        if (unlikely(tl < 0)) {
            tl = getenv("X360_TIMELINE") != NULL;
        }
        if (tl) {
            int64_t t0 = get_clock() / 1000;
            int64_t us = (env->xenon_pause_last - slept_from) / tpu;
            if (t0 - us - span_end > 100) {
                if (span_end - span_start >= 300) {
                    fprintf(stderr, "TL %" PRId64 " idle cpu%d %" PRId64
                            " us pc %08x lr %08x\n", span_end, cs->cpu_index,
                            span_end - span_start, span_pc, span_lr);
                }
                span_start = t0 - us;
                span_pc = env->nip;
                span_lr = env->lr;
            }
            span_end = t0;
        }
    }
    if (unlikely(xenon_pauselog())) {
        pause_log(env, env->xenon_pause_last - slept_from, tpu);
    }
}
#endif

void (*ppc_xenon_ctrl_hook)(PowerPCCPU *cpu, target_ulong val);
void (*ppc_xenon_hrmor_hook)(PowerPCCPU *cpu, target_ulong val);

void HELPER(xenon_hrmor_write)(CPUPPCState *env, target_ulong val)
{
    env->spr[SPR_HRMOR] = val;
    if (ppc_xenon_hrmor_hook) {
        BQL_LOCK_GUARD();
        ppc_xenon_hrmor_hook(env_archcpu(env), val);
    }
}

/* Xbox 360 Xenon: CTRL.TE0/TE1 start and stop the two threads of a core. */
void HELPER(xenon_ctrl_write)(CPUPPCState *env, target_ulong val)
{
    env->spr[SPR_CTRL] = val;
    if (ppc_xenon_ctrl_hook) {
        BQL_LOCK_GUARD();
        ppc_xenon_ctrl_hook(env_archcpu(env), val);
    }
}

void HELPER(spr_write_CTRL)(CPUPPCState *env, uint32_t sprn,
                           target_ulong val)
{
    CPUState *cs = env_cpu(env);
    CPUState *ccs;
    uint32_t run = val & 1;
    uint32_t ts, ts_mask;

    assert(sprn == SPR_CTRL);

    env->spr[sprn] &= ~1U;
    env->spr[sprn] |= run;

    ts_mask = ~(1U << (8 + env->spr[SPR_TIR]));
    ts = run << (8 + env->spr[SPR_TIR]);

    THREAD_SIBLING_FOREACH(cs, ccs) {
        CPUPPCState *cenv = &POWERPC_CPU(ccs)->env;

        cenv->spr[sprn] &= ts_mask;
        cenv->spr[sprn] |= ts;
    }
}


#ifdef TARGET_PPC64
static void raise_hv_fu_exception(CPUPPCState *env, uint32_t bit,
                                  const char *caller, uint32_t cause,
                                  uintptr_t raddr)
{
    qemu_log_mask(CPU_LOG_INT, "HV Facility %d is unavailable (%s)\n",
                  bit, caller);

    env->spr[SPR_HFSCR] &= ~((target_ulong)FSCR_IC_MASK << FSCR_IC_POS);

    raise_exception_err_ra(env, POWERPC_EXCP_HV_FU, cause, raddr);
}

static void raise_fu_exception(CPUPPCState *env, uint32_t bit,
                               uint32_t sprn, uint32_t cause,
                               uintptr_t raddr)
{
    qemu_log("Facility SPR %d is unavailable (SPR FSCR:%d)\n", sprn, bit);

    env->spr[SPR_FSCR] &= ~((target_ulong)FSCR_IC_MASK << FSCR_IC_POS);
    cause &= FSCR_IC_MASK;
    env->spr[SPR_FSCR] |= (target_ulong)cause << FSCR_IC_POS;

    raise_exception_err_ra(env, POWERPC_EXCP_FU, 0, raddr);
}
#endif

void helper_hfscr_facility_check(CPUPPCState *env, uint32_t bit,
                                 const char *caller, uint32_t cause)
{
#ifdef TARGET_PPC64
    if ((env->msr_mask & MSR_HVB) && !FIELD_EX64(env->msr, MSR, HV) &&
                                     !(env->spr[SPR_HFSCR] & (1UL << bit))) {
        raise_hv_fu_exception(env, bit, caller, cause, GETPC());
    }
#endif
}

void HELPER(fscr_facility_check)(CPUPPCState *env, uint32_t bit,
                                uint32_t sprn, uint32_t cause)
{
#ifdef TARGET_PPC64
    if (env->spr[SPR_FSCR] & (1ULL << bit)) {
        /* Facility is enabled, continue */
        return;
    }
    raise_fu_exception(env, bit, sprn, cause, GETPC());
#endif
}

void HELPER(msr_facility_check)(CPUPPCState *env, uint32_t bit,
                               uint32_t sprn, uint32_t cause)
{
#ifdef TARGET_PPC64
    if (env->msr & (1ULL << bit)) {
        /* Facility is enabled, continue */
        return;
    }
    raise_fu_exception(env, bit, sprn, cause, GETPC());
#endif
}

#if !defined(CONFIG_USER_ONLY)

#ifdef TARGET_PPC64
static void helper_mmcr0_facility_check(CPUPPCState *env, uint32_t bit,
                                 uint32_t sprn, uint32_t cause)
{
    if (FIELD_EX64(env->msr, MSR, PR) &&
        !(env->spr[SPR_POWER_MMCR0] & (1ULL << bit))) {
        raise_fu_exception(env, bit, sprn, cause, GETPC());
    }
}
#endif

void HELPER(store_sdr1)(CPUPPCState *env, target_ulong val)
{
    if (env->spr[SPR_SDR1] != val) {
        ppc_store_sdr1(env, val);
        tlb_flush(env_cpu(env));
    }
}

#if defined(TARGET_PPC64)
void HELPER(store_ptcr)(CPUPPCState *env, target_ulong val)
{
    if (env->spr[SPR_PTCR] != val) {
        CPUState *cs = env_cpu(env);
        PowerPCCPU *cpu = env_archcpu(env);
        target_ulong ptcr_mask = PTCR_PATB | PTCR_PATS;
        target_ulong patbsize = val & PTCR_PATS;

        qemu_log_mask(CPU_LOG_MMU, "%s: " TARGET_FMT_lx "\n", __func__, val);

        assert(!cpu->vhyp);
        assert(env->mmu_model & POWERPC_MMU_3_00);

        if (val & ~ptcr_mask) {
            error_report("Invalid bits 0x"TARGET_FMT_lx" set in PTCR",
                         val & ~ptcr_mask);
            val &= ptcr_mask;
        }

        if (patbsize > 24) {
            error_report("Invalid Partition Table size 0x" TARGET_FMT_lx
                         " stored in PTCR", patbsize);
            return;
        }

        if (ppc_cpu_lpar_single_threaded(cs)) {
            env->spr[SPR_PTCR] = val;
            tlb_flush(cs);
        } else {
            CPUState *ccs;

            THREAD_SIBLING_FOREACH(cs, ccs) {
                PowerPCCPU *ccpu = POWERPC_CPU(ccs);
                CPUPPCState *cenv = &ccpu->env;
                cenv->spr[SPR_PTCR] = val;
                tlb_flush(ccs);
            }
        }
    }
}

void HELPER(store_pcr)(CPUPPCState *env, target_ulong value)
{
    PowerPCCPU *cpu = env_archcpu(env);
    PowerPCCPUClass *pcc = POWERPC_CPU_GET_CLASS(cpu);

    env->spr[SPR_PCR] = value & pcc->pcr_mask;
}

void HELPER(store_ciabr)(CPUPPCState *env, target_ulong value)
{
    ppc_store_ciabr(env, value);
}

void HELPER(store_dawr0)(CPUPPCState *env, target_ulong value)
{
    ppc_store_dawr0(env, value);
}

void HELPER(store_dawrx0)(CPUPPCState *env, target_ulong value)
{
    ppc_store_dawrx0(env, value);
}

void HELPER(store_dawr1)(CPUPPCState *env, target_ulong value)
{
    ppc_store_dawr1(env, value);
}

void HELPER(store_dawrx1)(CPUPPCState *env, target_ulong value)
{
    ppc_store_dawrx1(env, value);
}

/*
 * DPDES register is shared. Each bit reflects the state of the
 * doorbell interrupt of a thread of the same core.
 */
target_ulong HELPER(load_dpdes)(CPUPPCState *env)
{
    CPUState *cs = env_cpu(env);
    CPUState *ccs;
    target_ulong dpdes = 0;

    helper_hfscr_facility_check(env, HFSCR_MSGP, "load DPDES", HFSCR_IC_MSGP);

    /* DPDES behaves as 1-thread in LPAR-per-thread mode */
    if (ppc_cpu_lpar_single_threaded(cs)) {
        if (env->pending_interrupts & PPC_INTERRUPT_DOORBELL) {
            dpdes = 1;
        }
        return dpdes;
    }

    bql_lock();
    THREAD_SIBLING_FOREACH(cs, ccs) {
        PowerPCCPU *ccpu = POWERPC_CPU(ccs);
        CPUPPCState *cenv = &ccpu->env;
        uint32_t thread_id = ppc_cpu_tir(ccpu);

        if (cenv->pending_interrupts & PPC_INTERRUPT_DOORBELL) {
            dpdes |= (0x1 << thread_id);
        }
    }
    bql_unlock();

    return dpdes;
}

void HELPER(store_dpdes)(CPUPPCState *env, target_ulong val)
{
    PowerPCCPU *cpu = env_archcpu(env);
    CPUState *cs = env_cpu(env);
    CPUState *ccs;

    helper_hfscr_facility_check(env, HFSCR_MSGP, "store DPDES", HFSCR_IC_MSGP);

    /* DPDES behaves as 1-thread in LPAR-per-thread mode */
    if (ppc_cpu_lpar_single_threaded(cs)) {
        ppc_set_irq(cpu, PPC_INTERRUPT_DOORBELL, val & 0x1);
        return;
    }

    /* Does iothread need to be locked for walking CPU list? */
    bql_lock();
    THREAD_SIBLING_FOREACH(cs, ccs) {
        PowerPCCPU *ccpu = POWERPC_CPU(ccs);
        uint32_t thread_id = ppc_cpu_tir(ccpu);

        ppc_set_irq(ccpu, PPC_INTERRUPT_DOORBELL, val & (0x1 << thread_id));
    }
    bql_unlock();
}

/*
 * qemu-user breaks with pnv headers, so they go under ifdefs for now.
 * A clean up may be to move powernv specific registers and helpers into
 * target/ppc/pnv_helper.c
 */
#include "hw/ppc/pnv_core.h"

/* Indirect SCOM (SPRC/SPRD) access to SCRATCH0-7 are implemented. */
void HELPER(store_sprc)(CPUPPCState *env, target_ulong val)
{
    if (val & ~0x3f8ULL) {
        qemu_log_mask(LOG_GUEST_ERROR, "Invalid SPRC register value "
                      TARGET_FMT_lx"\n", val);
        return;
    }
    env->spr[SPR_POWER_SPRC] = val;
}

target_ulong HELPER(load_sprd)(CPUPPCState *env)
{
    /*
     * SPRD is a HV-only register for Power CPUs, so this will only be
     * accessed by powernv machines.
     */
    PowerPCCPU *cpu = env_archcpu(env);
    PowerPCCPUClass *pcc = POWERPC_CPU_GET_CLASS(cpu);

    if (pcc->load_sprd) {
        return pcc->load_sprd(env);
    }

    return 0;
}

void HELPER(store_sprd)(CPUPPCState *env, target_ulong val)
{
    PowerPCCPU *cpu = env_archcpu(env);
    PowerPCCPUClass *pcc = POWERPC_CPU_GET_CLASS(cpu);

    if (pcc->store_sprd) {
        return pcc->store_sprd(env, val);
    }
}

target_ulong HELPER(load_pmsr)(CPUPPCState *env)
{
    target_ulong lowerps = extract64(env->spr[SPR_PMCR], PPC_BIT_NR(15), 8);
    target_ulong val = 0;

    val |= PPC_BIT(63); /* verion 0x1 (POWER9/10) */
    /* Pmin = 0 */
    /* XXX: POWER9 should be 3 */
    val |= 4ULL << PPC_BIT_NR(31); /* Pmax */
    val |= lowerps << PPC_BIT_NR(15); /* Local actual Pstate */
    val |= lowerps << PPC_BIT_NR(7); /* Global actual Pstate */

    return val;
}

static void ppc_set_pmcr(PowerPCCPU *cpu, target_ulong val)
{
    cpu->env.spr[SPR_PMCR] = val;
}

void HELPER(store_pmcr)(CPUPPCState *env, target_ulong val)
{
    PowerPCCPU *cpu = env_archcpu(env);
    CPUState *cs = env_cpu(env);
    CPUState *ccs;

    /* Leave version field unchanged (0x1) */
    val &= ~PPC_BITMASK(60, 63);
    val |= PPC_BIT(63);

    val &= ~PPC_BITMASK(0, 7); /* UpperPS ignored */
    if (val & PPC_BITMASK(16, 59)) {
        qemu_log_mask(LOG_GUEST_ERROR, "Non-zero PMCR reserved bits "
                      TARGET_FMT_lx"\n", val);
        val &= ~PPC_BITMASK(16, 59);
    }

    /* DPDES behaves as 1-thread in LPAR-per-thread mode */
    if (ppc_cpu_lpar_single_threaded(cs)) {
        ppc_set_pmcr(cpu, val);
        return;
    }

    /* Does iothread need to be locked for walking CPU list? */
    bql_lock();
    THREAD_SIBLING_FOREACH(cs, ccs) {
        PowerPCCPU *ccpu = POWERPC_CPU(ccs);
        ppc_set_pmcr(ccpu, val);
    }
    bql_unlock();
}

#endif /* defined(TARGET_PPC64) */

void HELPER(store_pidr)(CPUPPCState *env, target_ulong val)
{
    env->spr[SPR_BOOKS_PID] = (uint32_t)val;
    tlb_flush(env_cpu(env));
}

void HELPER(store_lpidr)(CPUPPCState *env, target_ulong val)
{
    env->spr[SPR_LPIDR] = (uint32_t)val;

    /*
     * We need to flush the TLB on LPID changes as we only tag HV vs
     * guest in TCG TLB. Also the quadrants means the HV will
     * potentially access and cache entries for the current LPID as
     * well.
     */
    tlb_flush(env_cpu(env));
}

void HELPER(store_40x_dbcr0)(CPUPPCState *env, target_ulong val)
{
    /* Bits 26 & 27 affect single-stepping. */
    hreg_compute_hflags(env);
    /* Bits 28 & 29 affect reset or shutdown. */
    store_40x_dbcr0(env, val);
}

void HELPER(store_40x_sler)(CPUPPCState *env, target_ulong val)
{
    store_40x_sler(env, val);
}
#endif

/*****************************************************************************/
/* Special registers manipulation */

/*
 * This code is lifted from MacOnLinux. It is called whenever THRM1,2
 * or 3 is read an fixes up the values in such a way that will make
 * MacOS not hang. These registers exist on some 75x and 74xx
 * processors.
 */
void HELPER(fixup_thrm)(CPUPPCState *env)
{
    target_ulong v, t;
    int i;

#define THRM1_TIN       (1 << 31)
#define THRM1_TIV       (1 << 30)
#define THRM1_THRES(x)  (((x) & 0x7f) << 23)
#define THRM1_TID       (1 << 2)
#define THRM1_TIE       (1 << 1)
#define THRM1_V         (1 << 0)
#define THRM3_E         (1 << 0)

    if (!(env->spr[SPR_THRM3] & THRM3_E)) {
        return;
    }

    /* Note: Thermal interrupts are unimplemented */
    for (i = SPR_THRM1; i <= SPR_THRM2; i++) {
        v = env->spr[i];
        if (!(v & THRM1_V)) {
            continue;
        }
        v |= THRM1_TIV;
        v &= ~THRM1_TIN;
        t = v & THRM1_THRES(127);
        if ((v & THRM1_TID) && t < THRM1_THRES(24)) {
            v |= THRM1_TIN;
        }
        if (!(v & THRM1_TID) && t > THRM1_THRES(24)) {
            v |= THRM1_TIN;
        }
        env->spr[i] = v;
    }
}

#if !defined(CONFIG_USER_ONLY)
#if defined(TARGET_PPC64)
void HELPER(clrbhrb)(CPUPPCState *env)
{
    helper_hfscr_facility_check(env, HFSCR_BHRB, "clrbhrb", FSCR_IC_BHRB);

    helper_mmcr0_facility_check(env, MMCR0_BHRBA_NR, 0, FSCR_IC_BHRB);

    if (env->flags & POWERPC_FLAG_BHRB) {
        memset(env->bhrb, 0, sizeof(env->bhrb));
    }
}

uint64_t HELPER(mfbhrbe)(CPUPPCState *env, uint32_t bhrbe)
{
    unsigned int index;

    helper_hfscr_facility_check(env, HFSCR_BHRB, "mfbhrbe", FSCR_IC_BHRB);

    helper_mmcr0_facility_check(env, MMCR0_BHRBA_NR, 0, FSCR_IC_BHRB);

    if (!(env->flags & POWERPC_FLAG_BHRB) ||
         (bhrbe >= env->bhrb_num_entries) ||
         (env->spr[SPR_POWER_MMCR0] & MMCR0_PMAE)) {
        return 0;
    }

    /*
     * Note: bhrb_offset is the byte offset for writing the
     * next entry (over the oldest entry), which is why we
     * must offset bhrbe by 1 to get to the 0th entry.
     */
    index = ((env->bhrb_offset / sizeof(uint64_t)) - (bhrbe + 1)) %
            env->bhrb_num_entries;
    return env->bhrb[index];
}
#endif
#endif

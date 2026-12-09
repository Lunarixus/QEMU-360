/*
 * Xbox 360 VMX128 op numbers (shared by the decoder and the translator).
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */
#ifndef PPC_XENON_VMX128_H
#define PPC_XENON_VMX128_H

enum {
    /* opcode 4: VX128_1 memory forms */
    X_LVSL, X_LVSR, X_LVEWX, X_LVX, X_STVEWX, X_STVX, X_LVLX, X_LVRX,
    X_STVLX, X_STVRX,
    /* opcode 4 */
    X_VSLDOI,
    /* opcode 5 */
    X_VPERM, X_VADDFP, X_VSUBFP, X_VMULFP, X_VMADDFP, X_VMADDCFP, X_VNMSUBFP,
    X_VMSUM3FP, X_VMSUM4FP, X_VPKSHSS, X_VAND, X_VPKSHUS, X_VANDC, X_VPKSWSS,
    X_VNOR, X_VPKSWUS, X_VOR, X_VPKUHUM, X_VXOR, X_VPKUHUS, X_VSEL, X_VPKUWUM,
    X_VSLO, X_VPKUWUS, X_VSRO,
    /* opcode 6 */
    X_VPERMWI, X_VPKD3D, X_VRLIMI, X_VCFPSXWS, X_VCFPUXWS, X_VCSXWFP,
    X_VCUXWFP, X_VRFIM, X_VRFIN, X_VRFIP, X_VRFIZ, X_VREFP, X_VRSQRTEFP,
    X_VEXPTEFP, X_VLOGEFP, X_VSPLTW, X_VSPLTISW, X_VUPKD3D, X_VCMPEQFP,
    X_VCMPGEFP, X_VCMPGTFP, X_VCMPBFP, X_VCMPEQUW, X_VRLW, X_VSLW, X_VSRAW,
    X_VSRW, X_VMAXFP, X_VMINFP, X_VMRGHW, X_VMRGLW, X_VUPKHSB, X_VUPKLSB,
    /* opcode 31: lvlx/lvrx/stvlx/stvrx (5-bit VD) */
    X31_LVLX, X31_LVRX, X31_STVLX, X31_STVRX,
};

/* X360_PERF: VMX128 instructions run through the generic helper, by op */
extern uint64_t xenon_vmx128_cnt[128];
extern const char *const xenon_vmx128_names[];
extern const int xenon_vmx128_nnames;

#endif

/*
 * Xenos frame capture (see xenos_capture.c for the file format)
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */
#ifndef HW_PPC_XENOS_CAPTURE_H
#define HW_PPC_XENOS_CAPTURE_H

#include "xenos_gpu.h"

enum {
    XCAP_EDRAM = 1,
    XCAP_REGS = 2,
    XCAP_SHADER = 3,
    XCAP_MEM = 4,
    XCAP_DRAW = 5,
    XCAP_FRAME = 6,
};

void xenos_capture_set_ram(void *ptr, uint32_t size);
/* start a capture of <frames> flips into <path> at the next flip */
void xenos_capture_arm(const char *path, int frames);
/* a new front buffer was shown (any thread); taken at the next draw */
void xenos_capture_flip(void);
/* a resolve rectangle (after the copy), for the written-range bookkeeping */
void xenos_capture_resolve(XenosGPU *g, int x0, int y0, int x1, int y1);
/* before a draw or resolve is executed */
void xenos_capture_draw(XenosGPU *g, uint32_t initiator, const uint32_t *imm,
                        unsigned nimm, uint32_t index_base,
                        uint32_t index_info);

#endif

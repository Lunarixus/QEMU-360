/*
 * Xenos (Xbox 360 GPU) software renderer
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */
#ifndef HW_PPC_XENOS_GPU_H
#define HW_PPC_XENOS_GPU_H

#define XENOS_EDRAM_SIZE    (10 * 1024 * 1024)

typedef struct XenosGPU {
    uint32_t *regs;                 /* register file, dword indexed */
    uint32_t *edram;                /* 32-bit samples */
    uint32_t vs[0x1000], ps[0x1000];
    unsigned vs_size, ps_size;
    uint64_t draws, resolves, pixels, colored, killed, sw_draws;
    int64_t draw_ns;
} XenosGPU;

void xenos_init(XenosGPU *g, uint32_t *regs);
void xenos_set_ram(void *ptr, uint32_t size);
void xenos_draw(XenosGPU *g, uint32_t initiator, const uint32_t *imm,
                unsigned nimm, uint32_t index_base, uint32_t index_info);
uint32_t xenos_tiled_offset(uint32_t x, uint32_t y, uint32_t pitch,
                            uint32_t log_bpb);

#endif

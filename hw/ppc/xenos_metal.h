/*
 * Xenos (Xbox 360 GPU) on Metal
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */
#ifndef HW_PPC_XENOS_METAL_H
#define HW_PPC_XENOS_METAL_H

#include "xenos_gpu.h"

#ifdef CONFIG_DARWIN
/* Take over rendering if a suitable GPU exists (X360_GPU=soft disables). */
bool xenos_metal_init(XenosGPU *g, void *ram, size_t ram_size);
/*
 * Guest RAM write tracking for the texture cache (xbox360.c): epochs of
 * the last write to each page, from QEMU's dirty log (CPU and device
 * writes) and from x360_ram_gpu_wrote (GPU writes that bypass QEMU).
 */
uint32_t x360_ram_epoch_now(void);
uint32_t x360_ram_written_epoch(uint32_t addr, uint32_t len);
void x360_ram_gpu_wrote(uint32_t addr, uint32_t len);
bool x360_ram_tracks_cpu(void);
bool xenos_metal_enabled(void);
/* Record a draw; false = not supported here (use the software renderer). */
bool xenos_metal_draw(XenosGPU *g, uint32_t initiator, const uint32_t *imm,
                      unsigned nimm, uint32_t index_base, uint32_t index_info);
void xenos_metal_resolve(XenosGPU *g, int x0, int y0, int x1, int y1);
/* Wait until all recorded GPU work has reached memory/EDRAM. */
void xenos_metal_sync(void);
void xenos_metal_mig_pre_save(void);
void xenos_metal_mig_post_load(void);
void xenos_metal_new_frame(void);
/*
 * Call fn(opaque) once all recorded work has completed (maybe now, maybe
 * from another thread).
 */
void xenos_metal_after(void (*fn)(void *), void *opaque);
/* Submit recorded work without waiting. */
void xenos_metal_flush(void);
/* A CP memory write (little-endian dword) after all recorded work. */
bool xenos_metal_mem_write(uint32_t addr, uint32_t le_value);
void xenos_metal_stats(char *buf, size_t len);
void xenos_metal_counters(uint64_t c[5]);
extern int xenos_metal_decode_all;
extern int xenos_metal_hostrt_live;
extern uint32_t xenos_metal_skip_ps;
/* runtime shader defines (X360_CTL defs=), bumped gen = new pipelines */
extern char xenos_metal_defs[128];
extern int xenos_metal_prof;     /* X360_CTL prof=1: per-draw GPU times */
/* set on the command processor thread (deferred completion callbacks) */
extern __thread bool xenos_metal_on_cp_thread;
extern unsigned xenos_metal_defs_gen;
extern unsigned xenos_metal_framelog;
extern unsigned xenos_metal_swlog;
extern int xenos_metal_vsconc;       /* X360_CTL vsconc=0|1 */
#else
static inline bool xenos_metal_init(XenosGPU *g, void *ram, size_t ram_size)
{
    return false;
}
static inline bool xenos_metal_enabled(void) { return false; }
static inline bool xenos_metal_draw(XenosGPU *g, uint32_t initiator,
                                    const uint32_t *imm, unsigned nimm,
                                    uint32_t index_base, uint32_t index_info)
{
    return false;
}
static inline void xenos_metal_resolve(XenosGPU *g, int x0, int y0, int x1,
                                       int y1) {}
static inline void xenos_metal_sync(void) {}
static inline void xenos_metal_mig_pre_save(void) {}
static inline void xenos_metal_mig_post_load(void) {}
static inline void xenos_metal_new_frame(void) {}
static inline void xenos_metal_flush(void) {}
static inline void xenos_metal_after(void (*fn)(void *), void *opaque)
{
    fn(opaque);
}
static inline bool xenos_metal_mem_write(uint32_t addr, uint32_t le_value)
{
    return false;
}
static inline void xenos_metal_stats(char *buf, size_t len)
{
    buf[0] = 0;
}
static inline void xenos_metal_counters(uint64_t c[5])
{
    memset(c, 0, 5 * sizeof(*c));
}
#endif

#endif

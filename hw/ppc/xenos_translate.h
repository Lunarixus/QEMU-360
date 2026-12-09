/*
 * Xenos shader microcode -> Metal Shading Language
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */
#ifndef HW_PPC_XENOS_TRANSLATE_H
#define HW_PPC_XENOS_TRANSLATE_H

/*
 * Translate a vertex or pixel shader (ndwords of microcode) into the
 * definition of guest_main() for xenos_common.metal.  Returns a string to
 * free with g_free().
 */
typedef struct XenosShaderInfo {
    /*
     * Pixel shaders: texture fetches go through host textures/samplers.
     * Binding k is fetch constant tex_slot[k] sampled with tex_filter[k]
     * (0 point, 1 linear, 3 = the fetch constant's filter).  hw_tex is
     * false when there are too many combinations (memory fetch instead).
     */
    bool hw_tex;
    unsigned ntex;
    uint8_t tex_slot[16], tex_filter[16];
    /* pixel shaders: colour exports written (bit n = oCn), oDepth written */
    uint8_t written;
    bool zexport;
    bool kills;             /* pixel shader has kill instructions */
} XenosShaderInfo;

char *xenos_msl_translate(const uint32_t *code, unsigned ndwords, bool pixel,
                          XenosShaderInfo *info);

/* changes whenever the translation of some shader changes (shader caches) */
#define XENOS_TRANSLATE_VERSION 2

/*
 * Memory export (eA/eM# writes): em has bit n set when the shader writes
 * eM<n>; stream[] are the float constants (relative to the shader's
 * constant base) that hold the export streams, from which the memory a
 * draw can write is known before it runs.
 */
#define XENOS_MAX_MX_STREAMS 8

typedef struct XenosMemExport {
    uint8_t em;
    uint8_t nstreams;
    uint16_t stream[XENOS_MAX_MX_STREAMS];
} XenosMemExport;

void xenos_memexport_scan(const uint32_t *code, unsigned ndwords,
                          XenosMemExport *mx);

#endif

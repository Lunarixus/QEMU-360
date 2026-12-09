/* SPDX-License-Identifier: GPL-2.0-or-later */
#ifndef XR_BSWAP_H
#define XR_BSWAP_H
static inline uint32_t bswap32(uint32_t v) { return __builtin_bswap32(v); }
static inline uint32_t ldl_le_p(const void *p)
{
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}
static inline void stl_le_p(void *p, uint32_t v) { memcpy(p, &v, 4); }
#endif

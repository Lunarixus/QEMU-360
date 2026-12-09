/*
 * Xenos (Xbox 360 GPU) on Metal: shared shader library.
 *
 * Compiled at run time.  On its own (XE_BASE) it provides the primitive
 * assembly vertex function, the resolve (EDRAM -> memory) and clear kernels.
 * Prepended to a translated guest shader (XE_VS / XE_PS) it provides the
 * entry points that run the guest microcode: a compute kernel for vertex
 * shaders and a fragment function that does the render backend's work
 * (depth/stencil, blending, format packing, MSAA) on the emulated EDRAM
 * through a raster order group, so every EDRAM format and blend mode is
 * exact and EDRAM contents can be reinterpreted freely, like Xenia's ROV
 * path.
 *
 * Guest memory and the EDRAM are plain buffers (guest RAM is mapped
 * without a copy), so vertex/texture fetch read the guest's own data and
 * there are no caches to invalidate.
 *
 * Semantics follow Xenia (shader_interpreter.cc, the ROV output merger,
 * xenos.cc conversions) and the software renderer in xenos_gpu.c.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */

#include <metal_stdlib>
using namespace metal;


#define XE_EDRAM_WORDS  2621440u            /* 10 MiB */
#define XE_RAM_MASK     0x1fffffffu

/* guest RAM as guest shaders see it: writable when they export to memory */
#ifdef XE_MEMEXPORT
#define XE_RAM device uint *
#else
#define XE_RAM device const uint *
#endif

/* ------------------------------------------------------------------ */
/* per-draw parameters (layout shared with xenos_metal.m)              */

struct XeDraw {
    uint count;         /* guest vertices = VS invocations */
    uint prim;          /* VGT primitive type */
    uint index_mode;    /* 0 = DMA, 1 = immediate, 2 = auto */
    uint index_base;    /* DMA: byte address, immediate: word offset */
    uint index_endian;
    uint index32;
    uint ninterp;       /* interpolators exported by the VS */
    uint vtx_base;      /* first float4 of the draw in the post-VS buffer */
    uint stride;        /* float4s per post-VS vertex */
    uint rt_w, rt_h;    /* render pass size (pixels) */
    uint corner_base;   /* prim 0x40: word offset of the corner table */
    uint dbg;           /* debugging (X360_HOSTRT_DBG bit 16: alpha view) */
};

struct XeResolveArgs {
    int x0, y0, x1, y1;         /* EDRAM pixel rectangle */
    uint copy;                  /* do the copy */
    uint clear_color, clear_depth;
    uint pad;
};

/*
 * Register snapshot: words 0..1023 = registers 0x2000..0x23ff, words
 * 1024.. = registers 0x4000..0x49ff (ALU, fetch, bool and loop constants).
 */
static inline uint reg(device const uint *st, uint r)
{
    return r >= 0x4000u ? st[1024u + (r - 0x4000u)] : st[r - 0x2000u];
}

static inline float regf(device const uint *st, uint r)
{
    return as_type<float>(reg(st, r));
}

/* ------------------------------------------------------------------ */
/* memory                                                              */

static inline uint gswap(uint v, uint e)
{
    switch (e & 3u) {
    case 1u: return ((v & 0x00ff00ffu) << 8) | ((v >> 8) & 0x00ff00ffu);
    case 2u: return (v << 24) | ((v & 0xff00u) << 8) | ((v >> 8) & 0xff00u) |
                    (v >> 24);
    case 3u: return (v << 16) | (v >> 16);
    }
    return v;
}

static inline uint rd32(device const uint *ram, uint addr, uint e)
{
    return gswap(ram[(addr & XE_RAM_MASK) >> 2], e);
}

/* 2D tiled layout (Xenia / UModel): element index of (x, y) */
static inline uint tiled_offset(uint x, uint y, uint pitch, uint log_bpb)
{
    uint aw = (pitch + 31u) & ~31u;
    uint macro = ((x >> 5) + (y >> 5) * (aw >> 5)) << (log_bpb + 7u);
    uint micro = ((x & 7u) + ((y & 0xeu) << 2)) << log_bpb;
    uint off = macro + ((micro & ~0xfu) << 1) + (micro & 0xfu) + ((y & 1u) << 4);
    return (((off & ~0x1ffu) << 3) + ((y & 16u) << 7) + ((off & 0x1c0u) << 2) +
            (((((y & 8u) >> 2) + (x >> 3)) & 3u) << 6) + (off & 0x3fu)) >> log_bpb;
}

/* 3D tiled layout (Xenia texture_address.h Tiled3D): byte offset of block
 * (x, y, z); pitch and height in blocks, aligned to 32 */
static inline uint tiled_offset_3d(uint x, uint y, uint z, uint pitch,
                                   uint height, uint log_bpb)
{
    uint outer = ((((z >> 2) * (height >> 4) + (y >> 4)) * (pitch >> 5)) +
                  (x >> 5)) << 7;
    uint inner = ((z & 3u) << 5) | (((y >> 1) & 3u) << 3) | (x & 7u);
    uint oib = (outer | inner) << log_bpb;
    uint bank = ((y >> 3) ^ (z >> 2)) & 1u;
    uint pipe = ((x >> 3) & 3u) ^ (bank << 1);
    return ((y & 1u) << 4) | (pipe << 6) | (bank << 11) | (oib & 0xfu) |
           (((oib >> 4) & 1u) << 5) | (((oib >> 5) & 7u) << 8) |
           ((oib >> 8) << 12);
}

/* ------------------------------------------------------------------ */
/* number formats                                                      */

/* Xenos 16-bit float: no infinity/NaN, exponent 31 is a normal number */
static inline float xhalf2f(uint h)
{
    uint s = (h >> 15) & 1u, e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
    float v = e == 0u ? float(m) * 5.9604644775390625e-8f
                      : ldexp(float(m | 0x400u), int(e) - 25);
    return s ? -v : v;
}

static inline uint f2xhalf(float f)
{
    if (isnan(f)) {
        return 0u;
    }
    uint s = f < 0.0f ? 0x8000u : 0u;
    float a = min(fabs(f), 131008.0f);
    uint u = as_type<uint>(a);
    int e = int((u >> 23) & 0xffu) - 127 + 15;
    uint m = u & 0x7fffffu;
    if (e <= 0) {
        if (e < -10) {
            return s;
        }
        m |= 0x800000u;
        uint sh = uint(14 - e);
        uint r = m >> sh;
        uint rem = m & ((1u << sh) - 1u), half_ = 1u << (sh - 1u);
        r += (rem > half_ || (rem == half_ && (r & 1u))) ? 1u : 0u;
        return s | r;
    }
    uint r = (uint(e) << 10) | (m >> 13);
    uint rem = m & 0x1fffu;
    r += (rem > 0x1000u || (rem == 0x1000u && (r & 1u))) ? 1u : 0u;
    return s | min(r, 0x7fffu);
}

static inline float f7e3_to_f32(uint f10)
{
    f10 &= 0x3ffu;
    if (!f10) {
        return 0.0f;
    }
    uint mant = f10 & 0x7fu, ex = f10 >> 7;
    if (!ex) {
        uint lz = clz(mant) - 24u;
        ex = uint(1 - int(lz));
        mant = (mant << lz) & 0x7fu;
    }
    return as_type<float>(((ex + 124u) << 23) | (mant << 16));
}

static inline uint f32_to_7e3(float f)
{
    f = isnan(f) ? 0.0f : clamp(f, 0.0f, 31.875f);
    uint u = as_type<uint>(f);
    uint b;
    if (u < 0x3e800000u) {
        uint sh = min(125u - (u >> 23), 24u);
        b = ((u & 0x7fffffu) | 0x800000u) >> sh;
    } else {
        b = u - (124u << 23);
    }
    return ((b + 0x7fffu + ((b >> 16) & 1u)) >> 16) & 0x3ffu;
}

static inline uint f32_to_20e4(float f)
{
    if (!(f > 0.0f)) {
        return 0u;
    }
    uint u = as_type<uint>(f);
    if (u >= 0x3ffffff8u) {
        return 0xffffffu;
    }
    if (u < 0x38800000u) {
        uint sh = min(113u - (u >> 23), 24u);
        u = (0x800000u | (u & 0x7fffffu)) >> sh;
    } else {
        u += 0xc8000000u;
    }
    u += 3u + ((u >> 3) & 1u);
    return (u >> 3) & 0xffffffu;
}

static inline float f20e4_to_f32(uint f24)
{
    f24 &= 0xffffffu;
    if (!f24) {
        return 0.0f;
    }
    uint mant = f24 & 0xfffffu, ex = f24 >> 20;
    if (!ex) {
        uint lz = clz(mant) - 11u;
        ex = uint(1 - int(lz));
        mant = (mant << lz) & 0xfffffu;
    }
    return as_type<float>(((ex + 112u) << 23) | (mant << 3));
}

/* piecewise-linear gamma (Xenia xenos.cc) */
static inline float pwl_to_linear(float g)
{
    g = clamp(isnan(g) ? 0.0f : g, 0.0f, 1.0f);
    float scale, offset;
    if (g >= 96.0f / 255.0f) {
        if (g >= 192.0f / 255.0f) {
            scale = 8.0f / 1024.0f; offset = -1024.0f;
        } else {
            scale = 4.0f / 1024.0f; offset = -256.0f;
        }
    } else if (g >= 64.0f / 255.0f) {
        scale = 2.0f / 1024.0f; offset = -64.0f;
    } else {
        scale = 1.0f / 1024.0f; offset = 0.0f;
    }
    float l = g * ((255.0f * 1024.0f) * scale) + offset;
    l += trunc(l * scale);
    return l * (1.0f / 1023.0f);
}

static inline float linear_to_pwl(float l)
{
    l = clamp(isnan(l) ? 0.0f : l, 0.0f, 1.0f);
    float scale, offset;
    if (l >= 128.0f / 1023.0f) {
        if (l >= 512.0f / 1023.0f) {
            scale = 1023.0f / 8.0f; offset = 128.0f / 255.0f;
        } else {
            scale = 1023.0f / 4.0f; offset = 64.0f / 255.0f;
        }
    } else if (l >= 64.0f / 1023.0f) {
        scale = 1023.0f / 2.0f; offset = 32.0f / 255.0f;
    } else {
        scale = 1023.0f; offset = 0.0f;
    }
    return trunc(l * scale) * (1.0f / 255.0f) + offset;
}

static inline float sat(float v)
{
    return isnan(v) ? 0.0f : clamp(v, 0.0f, 1.0f);
}

static inline uint unorm(float v, float maxv)
{
    return uint(floor(sat(v) * maxv + 0.5f));
}

/* 16-bit fixed point render target components: [-32, 32) */
static inline uint fixed16(float v)
{
    v = isnan(v) ? 0.0f : clamp(v, -32.0f, 32767.0f / 1024.0f);
    return uint(int(floor(v * 1024.0f + 0.5f))) & 0xffffu;
}

static inline float unfixed16(uint v)
{
    return max(float(int(v << 16) >> 16) * (1.0f / 1024.0f), -32.0f);
}

/* ------------------------------------------------------------------ */
/* EDRAM: 2048 tiles of 80x16 32-bit samples (40x16 for 64bpp)         */

static inline uint edram_addr(uint base_tile, uint pitch_samples, uint xs,
                              uint ys, bool wide)
{
    uint tiles_x = ((pitch_samples + 79u) / 80u) * (wide ? 2u : 1u);
    uint tw = wide ? 40u : 80u;
    uint tile = base_tile + (ys >> 4) * tiles_x + xs / tw;
    uint in = (ys & 15u) * tw + xs % tw;
    return (tile * 1280u + in * (wide ? 2u : 1u)) % XE_EDRAM_WORDS;
}

/*
 * Depth surfaces keep the two 40-sample halves of every 80x16 tile swapped
 * relative to colour (as Xenia).  It shows when a guest aliases one onto
 * the other, e.g. restores a depth buffer by drawing the resolved depth as
 * an 8888 colour target over the depth tiles.
 */
static inline uint edram_daddr(uint base_tile, uint pitch_samples, uint xs, uint ys)
{
    uint c = xs % 80u;
    return edram_addr(base_tile, pitch_samples, xs - c + (c < 40u ? c + 40u : c - 40u),
                      ys, false);
}

static inline bool rt_wide(uint fmt)
{
    return fmt == 5u || fmt == 7u || fmt == 15u;
}

/* RB_COLOR_INFO format -> float4 */
static inline float4 rt_unpack(uint fmt, uint w0, uint w1)
{
    switch (fmt) {
    case 0u:
        return float4(float(w0 & 0xffu), float((w0 >> 8) & 0xffu),
                      float((w0 >> 16) & 0xffu), float(w0 >> 24)) / 255.0f;
    case 1u:
        return float4(pwl_to_linear(float(w0 & 0xffu) / 255.0f),
                      pwl_to_linear(float((w0 >> 8) & 0xffu) / 255.0f),
                      pwl_to_linear(float((w0 >> 16) & 0xffu) / 255.0f),
                      float(w0 >> 24) / 255.0f);
    case 2u: case 10u:
        return float4(float(w0 & 0x3ffu) / 1023.0f,
                      float((w0 >> 10) & 0x3ffu) / 1023.0f,
                      float((w0 >> 20) & 0x3ffu) / 1023.0f,
                      float(w0 >> 30) / 3.0f);
    case 3u: case 12u:
        return float4(f7e3_to_f32(w0), f7e3_to_f32(w0 >> 10),
                      f7e3_to_f32(w0 >> 20), float(w0 >> 30) / 3.0f);
    case 4u:
        return float4(unfixed16(w0), unfixed16(w0 >> 16), 0.0f, 1.0f);
    case 5u:
        return float4(unfixed16(w0), unfixed16(w0 >> 16), unfixed16(w1),
                      unfixed16(w1 >> 16));
    case 6u:
        return float4(xhalf2f(w0 & 0xffffu), xhalf2f(w0 >> 16), 0.0f, 1.0f);
    case 7u:
        return float4(xhalf2f(w0 & 0xffffu), xhalf2f(w0 >> 16),
                      xhalf2f(w1 & 0xffffu), xhalf2f(w1 >> 16));
    case 14u:
        return float4(as_type<float>(w0), 0.0f, 0.0f, 1.0f);
    case 15u:
        return float4(as_type<float>(w0), as_type<float>(w1), 0.0f, 1.0f);
    }
    return float4(0.0f);
}

static inline uint2 rt_pack(uint fmt, float4 c)
{
    switch (fmt) {
    case 0u:
        return uint2(unorm(c.x, 255.0f) | unorm(c.y, 255.0f) << 8 |
                     unorm(c.z, 255.0f) << 16 | unorm(c.w, 255.0f) << 24, 0u);
    case 1u:
        return uint2(unorm(linear_to_pwl(c.x), 255.0f) |
                     unorm(linear_to_pwl(c.y), 255.0f) << 8 |
                     unorm(linear_to_pwl(c.z), 255.0f) << 16 |
                     unorm(c.w, 255.0f) << 24, 0u);
    case 2u: case 10u:
        return uint2(unorm(c.x, 1023.0f) | unorm(c.y, 1023.0f) << 10 |
                     unorm(c.z, 1023.0f) << 20 | unorm(c.w, 3.0f) << 30, 0u);
    case 3u: case 12u:
        return uint2(f32_to_7e3(c.x) | f32_to_7e3(c.y) << 10 |
                     f32_to_7e3(c.z) << 20 | unorm(c.w, 3.0f) << 30, 0u);
    case 4u:
        return uint2(fixed16(c.x) | fixed16(c.y) << 16, 0u);
    case 5u:
        return uint2(fixed16(c.x) | fixed16(c.y) << 16,
                     fixed16(c.z) | fixed16(c.w) << 16);
    case 6u:
        return uint2(f2xhalf(c.x) | f2xhalf(c.y) << 16, 0u);
    case 7u:
        return uint2(f2xhalf(c.x) | f2xhalf(c.y) << 16,
                     f2xhalf(c.z) | f2xhalf(c.w) << 16);
    case 14u:
        return uint2(as_type<uint>(c.x), 0u);
    case 15u:
        return uint2(as_type<uint>(c.x), as_type<uint>(c.y));
    }
    return uint2(0u);
}

/* source colour clamped the way the format stores it (before blending) */
static inline float4 rt_clamp_src(uint fmt, float4 c)
{
    switch (fmt) {
    case 0u: case 1u: case 2u: case 10u:
        return clamp(select(c, float4(0.0f), isnan(c)), 0.0f, 1.0f);
    case 3u: case 12u:
        return float4(clamp(select(c.xyz, float3(0.0f), isnan(c.xyz)), 0.0f,
                            31.875f), sat(c.w));
    case 4u: case 5u:
        return clamp(select(c, float4(0.0f), isnan(c)), -32.0f, 32.0f);
    }
    return c;
}

/* ------------------------------------------------------------------ */
/* vertex fetch                                                        */

static inline float vf_norm(int v, uint bits, bool sgn, bool norm, bool nozero)
{
    if (!norm) {
        return float(v);
    }
    if (sgn) {
        if (nozero) {
            return (float(v) + 0.5f) * 2.0f / float((1u << bits) - 1u);
        }
        return max(-1.0f, float(v) / float((1u << (bits - 1u)) - 1u));
    }
    return float(uint(v)) / float(bits >= 32u ? 4294967295.0f :
                                  float((1u << bits) - 1u));
}

static inline float vf_comp(uint word, uint off, uint bits, bool sgn,
                            bool norm, bool nozero)
{
    int v = sgn ? (int(word << (32u - off - bits)) >> (32u - bits))
                : int((word >> off) & ((1u << bits) - 1u));
    return vf_norm(v, bits, sgn, norm, nozero);
}

/*
 * One vertex fetch: addr_dw = dword address of the element (fetch constant
 * address + stride * index + offset), range-checked against the buffer.
 */
static float4 vfetch(device const uint *ram, device const uint *st,
                     uint slot, int addr_dw, uint fmt, bool sgn, bool norm,
                     bool nozero, int exp_adj)
{
    uint f0 = reg(st, 0x4800u + slot * 2u);
    uint f1 = reg(st, 0x4800u + slot * 2u + 1u);
    uint endian = f1 & 3u;
    int base = int(f0 >> 2), size = int((f1 >> 2) & 0xffffffu);
    uint d[4];
    for (int i = 0; i < 4; i++) {
        int a = addr_dw + i;
#ifdef XE_NO_VFRANGE
        (void)base; (void)size;
        d[i] = gswap(ram[uint(a) & 0x07ffffffu], endian);
#else
        d[i] = (a >= base && a < base + size)
                   ? gswap(ram[uint(a) & 0x07ffffffu], endian) : 0u;
#endif
    }
    float4 o = float4(0.0f, 0.0f, 0.0f, 1.0f);
    switch (fmt) {
    case 6u:                                        /* 8_8_8_8 */
        o = float4(vf_comp(d[0], 0u, 8u, sgn, norm, nozero),
                   vf_comp(d[0], 8u, 8u, sgn, norm, nozero),
                   vf_comp(d[0], 16u, 8u, sgn, norm, nozero),
                   vf_comp(d[0], 24u, 8u, sgn, norm, nozero));
        break;
    case 7u:                                        /* 2_10_10_10 */
        o = float4(vf_comp(d[0], 0u, 10u, sgn, norm, nozero),
                   vf_comp(d[0], 10u, 10u, sgn, norm, nozero),
                   vf_comp(d[0], 20u, 10u, sgn, norm, nozero),
                   vf_comp(d[0], 30u, 2u, sgn, norm, nozero));
        break;
    case 16u:                                       /* 10_11_11 */
        o.xyz = float3(vf_comp(d[0], 0u, 11u, sgn, norm, nozero),
                       vf_comp(d[0], 11u, 11u, sgn, norm, nozero),
                       vf_comp(d[0], 22u, 10u, sgn, norm, nozero));
        break;
    case 17u:                                       /* 11_11_10 */
        o.xyz = float3(vf_comp(d[0], 0u, 10u, sgn, norm, nozero),
                       vf_comp(d[0], 10u, 11u, sgn, norm, nozero),
                       vf_comp(d[0], 21u, 11u, sgn, norm, nozero));
        break;
    case 25u:                                       /* 16_16 */
        o.xy = float2(vf_comp(d[0], 0u, 16u, sgn, norm, nozero),
                      vf_comp(d[0], 16u, 16u, sgn, norm, nozero));
        break;
    case 26u:                                       /* 16_16_16_16 */
        o = float4(vf_comp(d[0], 0u, 16u, sgn, norm, nozero),
                   vf_comp(d[0], 16u, 16u, sgn, norm, nozero),
                   vf_comp(d[1], 0u, 16u, sgn, norm, nozero),
                   vf_comp(d[1], 16u, 16u, sgn, norm, nozero));
        break;
    case 31u:                                       /* 16_16_FLOAT */
        o.xy = float2(xhalf2f(d[0] & 0xffffu), xhalf2f(d[0] >> 16));
        break;
    case 32u:                                       /* 16_16_16_16_FLOAT */
        o = float4(xhalf2f(d[0] & 0xffffu), xhalf2f(d[0] >> 16),
                   xhalf2f(d[1] & 0xffffu), xhalf2f(d[1] >> 16));
        break;
    case 33u: case 34u: case 35u: {                 /* 32, 32_32, 32 x4 */
        int n = fmt == 33u ? 1 : fmt == 34u ? 2 : 4;
        for (int i = 0; i < n; i++) {
            float v;
            if (sgn) {
                v = float(int(d[i]));
                if (norm) {
                    v = nozero ? (v + 0.5f) / 2147483647.5f : v / 2147483647.0f;
                }
            } else {
                v = float(d[i]);
                if (norm) {
                    v /= 4294967295.0f;
                }
            }
            o[i] = v;
        }
        break;
    }
    case 36u:                                       /* 32_FLOAT */
        o.x = as_type<float>(d[0]);
        break;
    case 37u:                                       /* 32_32_FLOAT */
        o.xy = float2(as_type<float>(d[0]), as_type<float>(d[1]));
        break;
    case 57u:                                       /* 32_32_32_FLOAT */
        o.xyz = float3(as_type<float>(d[0]), as_type<float>(d[1]),
                       as_type<float>(d[2]));
        break;
    case 38u:                                       /* 32_32_32_32_FLOAT */
        o = float4(as_type<float>(d[0]), as_type<float>(d[1]),
                   as_type<float>(d[2]), as_type<float>(d[3]));
        break;
    }
    if (exp_adj) {
        o *= ldexp(1.0f, exp_adj);
    }
    return o;
}

/* ------------------------------------------------------------------ */
/* texture fetch                                                       */

struct XeTex {
    uint base, pitch, width, height, fmt, endian, swz, signs;
    uint clamp_x, clamp_y, mag, min_, integer;
    uint dim, depth;            /* 1 = 2D, 2 = 3D, 3 = cube; slices/faces */
    bool tiled;
    int exp_adj;
};

static inline XeTex tex_const(device const uint *st, uint slot)
{
    XeTex t;
    uint f0 = reg(st, 0x4800u + slot * 6u), f1 = reg(st, 0x4801u + slot * 6u);
    uint f2 = reg(st, 0x4802u + slot * 6u), f3 = reg(st, 0x4803u + slot * 6u);
    t.tiled = (f0 >> 31) != 0u;
    t.pitch = ((f0 >> 22) & 0x1ffu) * 32u;
    t.signs = (f0 >> 2) & 0xffu;
    t.clamp_x = (f0 >> 10) & 7u;
    t.clamp_y = (f0 >> 13) & 7u;
    t.fmt = f1 & 0x3fu;
    t.endian = (f1 >> 6) & 3u;
    t.base = f1 & 0xfffff000u;
    uint f5 = reg(st, 0x4805u + slot * 6u);
    t.dim = (f5 >> 9) & 3u;
#ifdef XE_NO_TEX3D
    t.dim = 1u;
#endif
    if (t.dim == 2u) {                              /* 3D: 11/11/10 bits */
        t.width = (f2 & 0x7ffu) + 1u;
        t.height = ((f2 >> 11) & 0x7ffu) + 1u;
        t.depth = ((f2 >> 22) & 0x3ffu) + 1u;
    } else {
        t.width = (f2 & 0x1fffu) + 1u;
        t.height = ((f2 >> 13) & 0x1fffu) + 1u;
        t.depth = t.dim == 3u ? 6u : 1u;
    }
    t.integer = f3 & 1u;
    t.swz = (f3 >> 1) & 0xfffu;
    t.exp_adj = int(f3 << 13) >> 26;
    t.mag = (f3 >> 19) & 3u;
    t.min_ = (f3 >> 21) & 3u;
    if (!t.pitch) {
        t.pitch = (t.width + 31u) & ~31u;
    }
    return t;
}

/* k_*_AS_16_16_16_16 formats: same bits as the base format (they only ask
 * for more filtering precision) */
static inline uint tex_canon_fmt(uint fmt)
{
    switch (fmt) {
    case 50u: return 6u;                    /* 8_8_8_8 */
    case 51u: return 18u;                   /* DXT1 */
    case 52u: return 19u;                   /* DXT2_3 */
    case 53u: return 20u;                   /* DXT4_5 */
    case 54u: return 7u;                    /* 2_10_10_10 */
    case 55u: return 16u;                   /* 10_11_11 */
    case 56u: return 17u;                   /* 11_11_10 */
    /*
     * 16_EXPAND, 16_16_EXPAND, 16_16_16_16_EXPAND: half floats, like the
     * _FLOAT formats (guests sample _FLOAT resolves through them).
     */
    case 27u: return 30u;
    case 28u: return 31u;
    case 29u: return 32u;
    }
    return fmt;
}

static inline uint tex_log_bpb(uint fmt, thread bool &block)
{
    fmt = tex_canon_fmt(fmt);
    block = false;
    switch (fmt) {
    case 2u: case 8u: case 9u: case 0u: case 1u: return 0u;
    case 3u: case 4u: case 5u: case 10u: case 11u: case 13u: case 15u:
    case 24u: case 27u: case 30u: return 1u;
    case 18u: case 58u: case 59u: case 60u: block = true; return 3u;
    case 19u: case 20u: case 49u: block = true; return 4u;
    case 26u: case 29u: case 32u: case 34u: case 37u: return 3u;
    case 35u: case 38u: return 4u;
    }
    return 2u;
}

static inline float3 unpack565(uint c)
{
    return float3(float((c >> 11) & 31u) / 31.0f, float((c >> 5) & 63u) / 63.0f,
                  float(c & 31u) / 31.0f);
}

static inline float bc4(uint q0, uint q1, uint k)
{
    float e0 = float(q0 & 0xffu) / 255.0f, e1 = float((q0 >> 8) & 0xffu) / 255.0f;
    float fk = float(k);
    if (e0 > e1) {
        return k == 0u ? e0 : k == 1u ? e1 : ((8.0f - fk) * e0 + (fk - 1.0f) * e1) / 7.0f;
    }
    return k == 0u ? e0 : k == 1u ? e1 : k == 6u ? 0.0f : k == 7u ? 1.0f :
           ((6.0f - fk) * e0 + (fk - 1.0f) * e1) / 5.0f;
}

static inline uint bc4_index(uint q0, uint q1, uint x, uint y)
{
    uint sh = ((y & 3u) * 4u + (x & 3u)) * 3u + 16u;   /* bits after e0/e1 */
    uint lo = sh < 32u ? (q0 >> sh) : 0u;
    uint hi = sh == 0u ? 0u : (sh < 32u ? (q1 << (32u - sh)) : (q1 >> (sh - 32u)));
    return (lo | hi) & 7u;
}

/* raw texel (x, y) of the base level, components in format order */
static float4 texel(device const uint *ram, thread const XeTex &t, int x, int y,
                    int z = 0)
{
    bool block;
    uint cf = tex_canon_fmt(t.fmt);
    uint lb = tex_log_bpb(cf, block);
    uint bx = block ? uint(x) >> 2 : uint(x), by = block ? uint(y) >> 2 : uint(y);
    uint bpitch = block ? (t.pitch + 3u) >> 2 : t.pitch;
    uint a;
    if (t.dim == 2u) {                  /* 3D: slices interleaved in tiles */
        uint bh = block ? (t.height + 3u) >> 2 : t.height;
        uint ap = (bpitch + 31u) & ~31u, ah = (bh + 31u) & ~31u;
        a = t.base + (t.tiled ? tiled_offset_3d(bx, by, uint(z), ap, ah, lb)
                              : ((uint(z) * ah + by) * bpitch + bx) << lb);
    } else {
        uint idx = t.tiled ? tiled_offset(bx, by, bpitch, lb) : by * bpitch + bx;
        a = t.base + (idx << lb);
        if (t.dim == 3u && z > 0) {     /* cube: faces 4 KiB aligned */
            uint bh = block ? (t.height + 3u) >> 2 : t.height;
            uint face = ((((bpitch + 31u) & ~31u) * ((bh + 31u) & ~31u) << lb) +
                         4095u) & ~4095u;
            a += uint(z) * face;
        }
    }
    float4 o = float4(0.0f, 0.0f, 0.0f, 1.0f);
    uint e = t.endian;

    switch (cf) {
    case 22u: {                                     /* 24_8: resolved depth */
        o.x = float(rd32(ram, a, e) >> 8) / 16777215.0f;
        break;
    }
    case 23u: {                                     /* 24_8_FLOAT (20e4) */
        o.x = f20e4_to_f32(rd32(ram, a, e) >> 8);
        break;
    }
    case 16u: {                                     /* 10_11_11 */
        uint v = rd32(ram, a, e);
        o.xyz = float3(float(v & 0x7ffu) / 2047.0f,
                       float((v >> 11) & 0x7ffu) / 2047.0f,
                       float(v >> 22) / 1023.0f);
        break;
    }
    case 17u: {                                     /* 11_11_10 */
        uint v = rd32(ram, a, e);
        o.xyz = float3(float(v & 0x3ffu) / 1023.0f,
                       float((v >> 10) & 0x7ffu) / 2047.0f,
                       float(v >> 21) / 2047.0f);
        break;
    }
    case 58u: {                                     /* DXT3A: 4-bit values */
        uint aw = rd32(ram, a + ((uint(y) & 3u) >= 2u ? 4u : 0u), e);
        o.x = float((aw >> (((uint(y) & 1u) * 4u + (uint(x) & 3u)) * 4u)) & 15u) / 15.0f;
        break;
    }
    case 59u: {                                     /* DXT5A: one BC4 block */
        uint q0 = rd32(ram, a, e), q1 = rd32(ram, a + 4u, e);
        o.x = bc4(q0, q1, bc4_index(q0, q1, uint(x), uint(y)));
        break;
    }
    case 60u: {                                     /* CTX1: 2-channel, 8:8 ends */
        uint w0 = rd32(ram, a, e), w1 = rd32(ram, a + 4u, e);
        float2 p0 = float2(float(w0 & 0xffu), float((w0 >> 8) & 0xffu)) / 255.0f;
        float2 p1 = float2(float((w0 >> 16) & 0xffu), float(w0 >> 24)) / 255.0f;
        uint sel = (w1 >> (((uint(y) & 3u) * 4u + (uint(x) & 3u)) * 2u)) & 3u;
        o.xy = sel == 0u ? p0 : sel == 1u ? p1 :
               sel == 2u ? (2.0f * p0 + p1) / 3.0f : (p0 + 2.0f * p1) / 3.0f;
        break;
    }
    case 6u: case 14u: {                            /* 8_8_8_8 */
        uint v = rd32(ram, a, e);
        o = float4(float(v & 0xffu), float((v >> 8) & 0xffu),
                   float((v >> 16) & 0xffu), float(v >> 24)) / 255.0f;
        break;
    }
    case 2u: case 8u: case 9u: {                    /* 8 */
        uint v = rd32(ram, a & ~3u, e);
        o.x = float((v >> ((a & 3u) * 8u)) & 0xffu) / 255.0f;
        break;
    }
    case 3u: case 4u: case 5u: case 10u: case 15u: case 13u: case 24u:
    case 30u: case 11u: {
        uint v = rd32(ram, a & ~3u, e);
        uint h = (v >> ((a & 2u) * 8u)) & 0xffffu;
        switch (cf) {
        case 10u:
            o.xy = float2(float(h & 0xffu), float(h >> 8)) / 255.0f;
            break;
        case 4u:                                    /* 5_6_5 */
            o.xyz = float3(float(h & 31u) / 31.0f, float((h >> 5) & 63u) / 63.0f,
                           float(h >> 11) / 31.0f);
            break;
        case 3u:                                    /* 1_5_5_5 */
            o = float4(float(h & 31u) / 31.0f, float((h >> 5) & 31u) / 31.0f,
                       float((h >> 10) & 31u) / 31.0f, float(h >> 15));
            break;
        case 15u:                                   /* 4_4_4_4 */
            o = float4(float(h & 15u), float((h >> 4) & 15u),
                       float((h >> 8) & 15u), float(h >> 12)) / 15.0f;
            break;
        case 24u:
            o.x = float(h) / 65535.0f;
            break;
        case 30u:
            o.x = xhalf2f(h);
            break;
        default:                                    /* 6_5_5 */
            o.xyz = float3(float(h & 31u) / 31.0f, float((h >> 5) & 31u) / 31.0f,
                           float((h >> 10) & 63u) / 63.0f);
        }
        break;
    }
    case 7u: {                                      /* 2_10_10_10 */
        uint v = rd32(ram, a, e);
        o = float4(float(v & 0x3ffu) / 1023.0f, float((v >> 10) & 0x3ffu) / 1023.0f,
                   float((v >> 20) & 0x3ffu) / 1023.0f, float(v >> 30) / 3.0f);
        break;
    }
    case 25u: {                                     /* 16_16 */
        uint v = rd32(ram, a, e);
        o.xy = float2(float(v & 0xffffu), float(v >> 16)) / 65535.0f;
        break;
    }
    case 26u: {                                     /* 16_16_16_16 */
        uint v0 = rd32(ram, a, e), v1 = rd32(ram, a + 4u, e);
        o = float4(float(v0 & 0xffffu), float(v0 >> 16), float(v1 & 0xffffu),
                   float(v1 >> 16)) / 65535.0f;
        break;
    }
    case 31u: {
        uint v = rd32(ram, a, e);
        o.xy = float2(xhalf2f(v & 0xffffu), xhalf2f(v >> 16));
        break;
    }
    case 32u: {
        uint v0 = rd32(ram, a, e), v1 = rd32(ram, a + 4u, e);
        o = float4(xhalf2f(v0 & 0xffffu), xhalf2f(v0 >> 16), xhalf2f(v1 & 0xffffu),
                   xhalf2f(v1 >> 16));
        break;
    }
    case 33u: {
        o.x = float(rd32(ram, a, e)) / 4294967295.0f;
        break;
    }
    case 36u:
        o.x = as_type<float>(rd32(ram, a, e));
        break;
    case 37u:
        o.xy = float2(as_type<float>(rd32(ram, a, e)),
                      as_type<float>(rd32(ram, a + 4u, e)));
        break;
    case 38u:
        o = float4(as_type<float>(rd32(ram, a, e)), as_type<float>(rd32(ram, a + 4u, e)),
                   as_type<float>(rd32(ram, a + 8u, e)),
                   as_type<float>(rd32(ram, a + 12u, e)));
        break;
    case 18u: case 19u: case 20u: {                 /* DXT1, DXT2/3, DXT4/5 */
        uint cb = a + (cf == 18u ? 0u : 8u);
        uint w0 = rd32(ram, cb, e), w1 = rd32(ram, cb + 4u, e);
        uint c0 = w0 & 0xffffu, c1 = w0 >> 16;
        uint sel = (w1 >> (((uint(y) & 3u) * 4u + (uint(x) & 3u)) * 2u)) & 3u;
        float3 p0 = unpack565(c0), p1 = unpack565(c1);
        if (c0 > c1 || cf != 18u) {
            o.xyz = sel == 0u ? p0 : sel == 1u ? p1 :
                    sel == 2u ? (2.0f * p0 + p1) / 3.0f : (p0 + 2.0f * p1) / 3.0f;
        } else {
            o.xyz = sel == 0u ? p0 : sel == 1u ? p1 :
                    sel == 2u ? (p0 + p1) / 2.0f : float3(0.0f);
        }
        o.w = (cf == 18u && c0 <= c1 && sel == 3u) ? 0.0f : 1.0f;
        if (cf == 19u) {
            uint aw = rd32(ram, a + ((uint(y) & 3u) >= 2u ? 4u : 0u), e);
            o.w = float((aw >> (((uint(y) & 1u) * 4u + (uint(x) & 3u)) * 4u)) & 15u) / 15.0f;
        } else if (cf == 20u) {
            uint q0 = rd32(ram, a, e), q1 = rd32(ram, a + 4u, e);
            o.w = bc4(q0, q1, bc4_index(q0, q1, uint(x), uint(y)));
        }
        break;
    }
    case 49u: {                                     /* DXN (2x BC4) */
        for (uint ch = 0u; ch < 2u; ch++) {
            uint q0 = rd32(ram, a + ch * 8u, e), q1 = rd32(ram, a + ch * 8u + 4u, e);
            o[ch] = bc4(q0, q1, bc4_index(q0, q1, uint(x), uint(y)));
        }
        o.zw = float2(0.0f, 1.0f);
        break;
    }
    default:
        o = float4(1.0f, 0.0f, 1.0f, 1.0f);
    }
    return o;
}

static inline int wrap_coord(int v, int size, uint mode)
{
    switch (mode) {
    case 0u: {                                      /* wrap */
        int m = v % size;
        return m < 0 ? m + size : m;
    }
    case 1u: {                                      /* mirror */
        int p = size * 2, m = v % p;
        if (m < 0) {
            m += p;
        }
        return m >= size ? p - 1 - m : m;
    }
    case 4u: {                                      /* mirror once */
        int m = v < 0 ? -1 - v : v;
        return min(m, size - 1);
    }
    }
    return clamp(v, 0, size - 1);                   /* clamp variants */
}

/* bits per component of a texture format (for signed reinterpretation) */
static inline uint4 tex_bits(uint fmt)
{
    switch (fmt) {
    case 2u: case 8u: case 9u: case 6u: case 14u: case 10u: return uint4(8u);
    case 7u: return uint4(10u, 10u, 10u, 2u);
    case 24u: case 25u: case 26u: return uint4(16u);
    case 4u: return uint4(5u, 6u, 5u, 0u);
    case 3u: return uint4(5u, 5u, 5u, 1u);
    case 15u: return uint4(4u);
    }
    return uint4(0u);                               /* float/compressed */
}

/* per-component sign and swizzle (fetch constant), then exp adjust */
static inline float4 tex_finish(thread const XeTex &t, float4 c)
{
    uint4 bits = tex_bits(t.fmt);
    for (uint i = 0u; i < 4u; i++) {
        uint sg = (t.signs >> (i * 2u)) & 3u;
        uint b = bits[i];
        if (sg == 1u && b > 1u) {                   /* signed */
            float full = float((1u << b) - 1u);
            int raw = int(floor(c[i] * full + 0.5f));
            if (raw >= int(1u << (b - 1u))) {
                raw -= int(1u << b);
            }
            c[i] = max(float(raw) / float((1u << (b - 1u)) - 1u), -1.0f);
        } else if (sg == 2u) {                      /* unsigned biased */
            c[i] = c[i] * 2.0f - 1.0f;
        } else if (sg == 3u) {                      /* gamma */
            c[i] = pwl_to_linear(c[i]);
        }
    }
    float4 r;
    for (uint i = 0u; i < 4u; i++) {
        uint sw = (t.swz >> (i * 3u)) & 7u;
        r[i] = sw < 4u ? c[sw] : sw == 4u ? 0.0f : 1.0f;
    }
    if (t.exp_adj) {
        r *= ldexp(1.0f, t.exp_adj);
    }
    return r;
}

static float4 tfetch(device const uint *ram, device const uint *st, uint slot,
                     float2 uv, bool denorm, uint filter, int offx, int offy)
{
    XeTex t = tex_const(st, slot);
    if (filter == 3u) {
        filter = t.mag;
    }
    float fx = denorm ? uv.x : uv.x * float(t.width);
    float fy = denorm ? uv.y : uv.y * float(t.height);
    fx += float(offx) * 0.5f;
    fy += float(offy) * 0.5f;
    int w = int(t.width), h = int(t.height);
    float4 c;
    if (filter == 1u) {                             /* bilinear */
        float x0 = fx - 0.5f, y0 = fy - 0.5f;
        float flx = floor(x0), fly = floor(y0);
        int ix = int(flx), iy = int(fly);
        float ax = x0 - flx, ay = y0 - fly;
        int xa = wrap_coord(ix, w, t.clamp_x), xb = wrap_coord(ix + 1, w, t.clamp_x);
        int ya = wrap_coord(iy, h, t.clamp_y), yb = wrap_coord(iy + 1, h, t.clamp_y);
        float4 t00 = texel(ram, t, xa, ya), t10 = texel(ram, t, xb, ya);
        float4 t01 = texel(ram, t, xa, yb), t11 = texel(ram, t, xb, yb);
        c = mix(mix(t00, t10, ax), mix(t01, t11, ax), ay);
    } else {
        c = texel(ram, t, wrap_coord(int(floor(fx)), w, t.clamp_x),
                  wrap_coord(int(floor(fy)), h, t.clamp_y));
    }
    return tex_finish(t, c);
}

/*
 * Texture fetch through a host texture holding the decoded base level
 * (xe_untile) and a sampler built from the fetch constant: hardware
 * filtering and addressing, then the fetch constant's sign/swizzle.
 */
static float4 tfetch_hw(texture2d<float> t, sampler s, device const uint *st,
                        uint slot, float3 uvw, bool denorm, int offx, int offy)
{
#ifdef XE_ABL_NOTEX
    return float4(0.5f);
#endif
    /* debugging (X360_MTLDEFS=XE_ABL_S<n>[,XE_ABL_ONE]): constant for one slot */
#ifdef XE_ABL_ONE
#define XE_ABL_VAL 1.0f
#else
#define XE_ABL_VAL 0.5f
#endif
#ifdef XE_ABL_S0
    if (slot == 0u) { return float4(XE_ABL_VAL); }
#endif
#ifdef XE_ABL_S1
    if (slot == 1u) { return float4(XE_ABL_VAL); }
#endif
#ifdef XE_ABL_S2
    if (slot == 2u) { return float4(XE_ABL_VAL); }
#endif
#ifdef XE_ABL_S3
    if (slot == 3u) { return float4(XE_ABL_VAL); }
#endif
#ifdef XE_ABL_S4
    if (slot == 4u) { return float4(XE_ABL_VAL); }
#endif
#ifdef XE_ABL_S5
    if (slot == 5u) { return float4(XE_ABL_VAL); }
#endif
#ifdef XE_ABL_S6
    if (slot == 6u) { return float4(XE_ABL_VAL); }
#endif
#ifdef XE_ABL_S7
    if (slot == 7u) { return float4(XE_ABL_VAL); }
#endif
#ifdef XE_ABL_S8
    if (slot == 8u) { return float4(XE_ABL_VAL); }
#endif
#ifdef XE_ABL_S9
    if (slot == 9u) { return float4(XE_ABL_VAL); }
#endif
#ifdef XE_ABL_S10
    if (slot == 10u) { return float4(XE_ABL_VAL); }
#endif
#ifdef XE_ABL_S11
    if (slot == 11u) { return float4(XE_ABL_VAL); }
#endif
#ifdef XE_ABL_S12
    if (slot == 12u) { return float4(XE_ABL_VAL); }
#endif
#ifdef XE_ABL_S13
    if (slot == 13u) { return float4(XE_ABL_VAL); }
#endif
#ifdef XE_ABL_S14
    if (slot == 14u) { return float4(XE_ABL_VAL); }
#endif
#ifdef XE_ABL_S15
    if (slot == 15u) { return float4(XE_ABL_VAL); }
#endif
#ifdef XE_ABL_S16
    if (slot == 16u) { return float4(XE_ABL_VAL); }
#endif
#ifdef XE_ABL_S17
    if (slot == 17u) { return float4(XE_ABL_VAL); }
#endif
#ifdef XE_ABL_S18
    if (slot == 18u) { return float4(XE_ABL_VAL); }
#endif
#ifdef XE_ABL_S19
    if (slot == 19u) { return float4(XE_ABL_VAL); }
#endif
#ifdef XE_ABL_S20
    if (slot == 20u) { return float4(XE_ABL_VAL); }
#endif
#ifdef XE_ABL_S21
    if (slot == 21u) { return float4(XE_ABL_VAL); }
#endif
#ifdef XE_ABL_S22
    if (slot == 22u) { return float4(XE_ABL_VAL); }
#endif
#ifdef XE_ABL_S23
    if (slot == 23u) { return float4(XE_ABL_VAL); }
#endif
#ifdef XE_ABL_S24
    if (slot == 24u) { return float4(XE_ABL_VAL); }
#endif
#ifdef XE_ABL_S25
    if (slot == 25u) { return float4(XE_ABL_VAL); }
#endif
#ifdef XE_ABL_S26
    if (slot == 26u) { return float4(XE_ABL_VAL); }
#endif
#ifdef XE_ABL_S27
    if (slot == 27u) { return float4(XE_ABL_VAL); }
#endif
#ifdef XE_ABL_S28
    if (slot == 28u) { return float4(XE_ABL_VAL); }
#endif
#ifdef XE_ABL_S29
    if (slot == 29u) { return float4(XE_ABL_VAL); }
#endif
#ifdef XE_ABL_S30
    if (slot == 30u) { return float4(XE_ABL_VAL); }
#endif
#ifdef XE_ABL_S31
    if (slot == 31u) { return float4(XE_ABL_VAL); }
#endif
    XeTex c = tex_const(st, slot);
    float2 sz = float2(float(c.width), float(c.height));
    float2 uv = uvw.xy;
    if (c.dim == 3u) {
        uv -= 1.0f;                 /* cube: face coordinates are in [1, 2] */
    }
    float2 p = denorm ? uv : uv * sz;
    p += float2(float(offx), float(offy)) * 0.5f;
    if (c.dim != 2u && c.dim != 3u) {
#if defined(XE_PS) && !defined(XE_NO_MIPS)
        /* implicit LOD: uses the host mip chain when there is one */
        return tex_finish(c, t.sample(s, p / sz));
#else
        return tex_finish(c, t.sample(s, p / sz, level(0.0f)));
#endif
    }
    /*
     * 3D textures and cube maps are decoded with their slices/faces stacked
     * vertically: keep v inside one slice (half a texel from its edges, so
     * filtering does not bleed into the next) and pick the slice.
     */
    float d = float(c.depth);
    float2 q = p / sz;
    q.y = clamp(q.y, 0.5f / sz.y, 1.0f - 0.5f / sz.y);
    if (c.dim == 3u) {
        float face = clamp(rint(uvw.z), 0.0f, 5.0f);
        return tex_finish(c, t.sample(s, float2(q.x, (q.y + face) / d), level(0.0f)));
    }
    float z = (denorm ? uvw.z : uvw.z * d) - 0.5f;
    float z0 = clamp(floor(z), 0.0f, d - 1.0f), z1 = min(z0 + 1.0f, d - 1.0f);
    float fz = clamp(z - floor(z), 0.0f, 1.0f);
    if (z < 0.0f) {
        fz = 0.0f;
    }
    float4 a = t.sample(s, float2(q.x, (q.y + z0) / d), level(0.0f));
    float4 b = t.sample(s, float2(q.x, (q.y + z1) / d), level(0.0f));
    return tex_finish(c, mix(a, b, fz));
}

/* ------------------------------------------------------------------ */
/* shader ALU helpers (Direct3D 9 / Xenos semantics, see Xenia)        */

static inline float xmul(float a, float b)
{
    return (a != 0.0f && b != 0.0f) ? a * b : 0.0f;
}

static inline float4 xmul4(float4 a, float4 b)
{
    return float4(xmul(a.x, b.x), xmul(a.y, b.y), xmul(a.z, b.z), xmul(a.w, b.w));
}

static inline float4 xmax4(float4 a, float4 b) { return select(b, a, a >= b); }
static inline float4 xmin4(float4 a, float4 b) { return select(b, a, a < b); }
static inline float xmax(float a, float b) { return a >= b ? a : b; }
static inline float xmin(float a, float b) { return a < b ? a : b; }

static inline float clampmax(float v, float pos, float neg)
{
    return v == INFINITY ? pos : v == -INFINITY ? neg : v;
}

static inline float4 xcube(float4 a)
{
    float x = a.z, y = a.w, z = a.x;
    float ax = fabs(x), ay = fabs(y), az = fabs(z);
    float4 r;
    if (az >= ax && az >= ay) {
        r = float4(-y, z < 0.0f ? -x : x, z, z < 0.0f ? 5.0f : 4.0f);
    } else if (ay >= ax) {
        r = float4(y < 0.0f ? -z : z, x, y, y < 0.0f ? 3.0f : 2.0f);
    } else {
        r = float4(-y, x < 0.0f ? z : -z, x, x < 0.0f ? 1.0f : 0.0f);
    }
    r.z *= 2.0f;
    return r;
}

static inline float xmax4c(float4 a)
{
    if (a.x >= a.y && a.x >= a.z && a.x >= a.w) {
        return a.x;
    }
    if (a.y >= a.z && a.y >= a.w) {
        return a.y;
    }
    return a.z >= a.w ? a.z : a.w;
}

static inline int xmova(float v, bool round_)
{
    v = isnan(v) ? -256.0f : clamp(v, -256.0f, 255.0f);
    return int(floor(v + (round_ ? 0.5f : 0.0f)));
}

/* guest shader interface */
struct XeIO {
    float4 in[16];      /* PS: interpolators */
    float4 o[16];       /* VS: interpolators, PS: colours 0-3 */
    float4 pos;         /* VS export 62 */
    float4 misc;        /* VS export 63 (point size, edge flag, kill) */
    float depth;        /* PS export 61 */
    uint written;       /* exports written (bit n = export n, 16 = depth) */
    bool killed;
    uint vindex;
    float2 ppos;        /* PS: pixel position for param gen */
    bool front;
};

static inline float4 xconst(device const uint *st, bool pixel, int idx)
{
    uint cr = reg(st, pixel ? 0x2308u : 0x2307u);  /* SQ_PS/VS_CONST */
    uint base = cr & 0x1ffu, size = (cr >> 12) & 0x1ffu;
    if (idx < 0 || uint(idx) > size || base + uint(idx) >= 512u) {
        return float4(0.0f);
    }
    uint r = 0x4000u + (base + uint(idx)) * 4u;
    return float4(regf(st, r), regf(st, r + 1u), regf(st, r + 2u), regf(st, r + 3u));
}

static inline bool xbool(device const uint *st, uint i)
{
    return ((reg(st, 0x4900u + (i >> 5)) >> (i & 31u)) & 1u) != 0u;
}

#ifdef XE_MEMEXPORT
/*
 * Memory export: eA holds an export stream -- X: base address in dwords
 * (bits 0-29, tagged 0b01 in bits 30-31), Y: element index + 2^23, Z: format
 * and endianness, W: element count + 2^23 -- and eM0..eM4 the values of
 * elements index..index+4.  The open export is written at alloc
 * instructions and at the end of the shader; elements past the count, and
 * all of them when eA is not a valid stream, are dropped.  Format
 * conversion follows Xenia (spirv_shader_translator_memexport.cc).
 */
struct XeMx {
    float4 ea;
    float4 em[5];
    uint w;                         /* eM# written since the last export */
};

static inline uint mx_fixed(float v, uint bits, bool sgn, bool norm)
{
    uint mask = (1u << bits) - 1u;
    v = isnan(v) ? 0.0f : v;
    if (sgn) {
        if (norm) {
            v = clamp(v, -1.0f, 1.0f) * float((1u << (bits - 1u)) - 1u);
        }
        return uint(int(v + (v < 0.0f ? -0.5f : 0.5f))) & mask;
    }
    if (norm) {
        v = clamp(v, 0.0f, 1.0f) * float(mask);
    }
    return uint(max(v + 0.5f, 0.0f)) & mask;
}

/* one element in its memory format (words in order), lg = log2 of its size */
static bool mx_pack(float4 v, uint z, thread uint4 &o, thread uint &lg)
{
    bool sgn = (z >> 16) & 1u, norm = !((z >> 17) & 1u);
    uint4 b;

    if ((z >> 19) & 1u) {
        v = v.zyxw;                 /* red/blue swap */
    }
    o = uint4(0u);
    switch ((z >> 8) & 0x3fu) {
    case 2u: case 8u: case 9u:      /* 8, 8_A, 8_B */
        b = uint4(8u, 0u, 0u, 0u); lg = 0u; break;
    case 3u:                        /* 1_5_5_5 */
        b = uint4(5u, 5u, 5u, 1u); lg = 1u; break;
    case 4u:                        /* 5_6_5 */
        b = uint4(5u, 6u, 5u, 0u); lg = 1u; break;
    case 5u:                        /* 6_5_5 */
        b = uint4(5u, 5u, 6u, 0u); lg = 1u; break;
    case 6u: case 14u: case 50u:    /* 8_8_8_8 */
        b = uint4(8u); lg = 2u; break;
    case 7u: case 54u:              /* 2_10_10_10 */
        b = uint4(10u, 10u, 10u, 2u); lg = 2u; break;
    case 10u:                       /* 8_8 */
        b = uint4(8u, 8u, 0u, 0u); lg = 1u; break;
    case 15u:                       /* 4_4_4_4 */
        b = uint4(4u); lg = 1u; break;
    case 16u: case 55u:             /* 10_11_11 */
        b = uint4(11u, 11u, 10u, 0u); lg = 2u; break;
    case 17u: case 56u:             /* 11_11_10 */
        b = uint4(10u, 11u, 11u, 0u); lg = 2u; break;
    case 24u:                       /* 16 */
        b = uint4(16u, 0u, 0u, 0u); lg = 1u; break;
    case 25u:                       /* 16_16 */
        b = uint4(16u, 16u, 0u, 0u); lg = 2u; break;
    case 26u:                       /* 16_16_16_16 */
        o.x = mx_fixed(v.x, 16u, sgn, norm) | (mx_fixed(v.y, 16u, sgn, norm) << 16);
        o.y = mx_fixed(v.z, 16u, sgn, norm) | (mx_fixed(v.w, 16u, sgn, norm) << 16);
        lg = 3u;
        return true;
    case 30u:                       /* 16_FLOAT */
        o.x = f2xhalf(v.x);
        lg = 1u;
        return true;
    case 31u:                       /* 16_16_FLOAT */
        o.x = f2xhalf(v.x) | (f2xhalf(v.y) << 16);
        lg = 2u;
        return true;
    case 32u:                       /* 16_16_16_16_FLOAT */
        o.x = f2xhalf(v.x) | (f2xhalf(v.y) << 16);
        o.y = f2xhalf(v.z) | (f2xhalf(v.w) << 16);
        lg = 3u;
        return true;
    case 36u:                       /* 32_FLOAT */
        o.x = as_type<uint>(v.x);
        lg = 2u;
        return true;
    case 37u:                       /* 32_32_FLOAT */
        o.xy = as_type<uint2>(v.xy);
        lg = 3u;
        return true;
    case 38u:                       /* 32_32_32_32_FLOAT */
        o = as_type<uint4>(v);
        lg = 4u;
        return true;
    default:
        return false;
    }
    uint sh = 0u;
    for (uint i = 0u; i < 4u && b[i]; i++) {
        o.x |= mx_fixed(v[i], b[i], sgn, norm) << sh;
        sh += b[i];
    }
    return true;
}

static inline uint4 mx_endian(uint4 o, uint e)
{
    if (e == 4u) {                  /* 8in64 */
        o = o.yxwz;
        e = 2u;
    } else if (e == 5u) {           /* 8in128 */
        o = o.wzyx;
        e = 2u;
    }
    return uint4(gswap(o.x, e), gswap(o.y, e), gswap(o.z, e), gswap(o.w, e));
}

static void mx_write(device uint *ram, thread const XeMx &mx, bool killed)
{
    uint4 a = as_type<uint4>(mx.ea);
    uint w = mx.w;

    if (!w || killed ||
        any((a >> uint4(30u, 23u, 20u, 23u)) != uint4(1u, 0x96u, 0x4b0u, 0x96u))) {
        return;
    }
    uint idx = a.y & 0x7fffffu, cnt = a.w & 0x7fffffu;
    uint n = cnt > idx ? min(cnt - idx, 5u) : 0u;
    w &= (1u << n) - 1u;
    for (uint k = 0u; k < 5u; k++) {
        if (!((w >> k) & 1u)) {
            continue;
        }
        uint4 o;
        uint lg;
        if (!mx_pack(mx.em[k], a.z, o, lg)) {
            return;
        }
        o = mx_endian(o, a.z & 7u);
        uint addr = ((a.x << 2) + ((idx + k) << lg)) & XE_RAM_MASK;
        if (lg < 2u) {
            /* bytes and halves: other invocations may own the rest */
            uint sh = (addr & (lg ? 2u : 3u)) * 8u;
            uint m = (lg ? 0xffffu : 0xffu) << sh;
            device atomic_uint *p = (device atomic_uint *)&ram[addr >> 2];
            atomic_fetch_and_explicit(p, ~m, memory_order_relaxed);
            atomic_fetch_or_explicit(p, (o.x << sh) & m, memory_order_relaxed);
        } else {
            for (uint i = 0u; i < (1u << (lg - 2u)); i++) {
                ram[((addr >> 2) + i) & (XE_RAM_MASK >> 2)] = o[i];
            }
        }
    }
}

static void xe_memexport(device uint *ram, thread XeMx &mx, bool killed)
{
    mx_write(ram, mx, killed);
    mx.w = 0u;
    for (int i = 0; i < 5; i++) {
        mx.em[i] = float4(0.0f);
    }
}
#endif

/* ------------------------------------------------------------------ */
/* vertex shader stage (compute)                                       */

#ifdef XE_VS
static void guest_main(thread XeIO &io, XE_RAM ram,
                       device const uint *st);

kernel void xe_vs(uint tid [[thread_position_in_grid]],
                  XE_RAM ram [[buffer(0)]],
                  device const uint *st [[buffer(1)]],
                  constant XeDraw &d [[buffer(2)]],
                  device float4 *pv [[buffer(3)]],
                  device const uint *imm [[buffer(4)]])
{
    if (tid >= d.count) {
        return;
    }
    uint idx;
    if (d.index_mode == 2u) {
        idx = tid;
    } else if (d.index_mode == 1u) {
        uint w = imm[d.index_base + (d.index32 ? tid : tid >> 1)];
        idx = d.index32 ? w : ((w >> ((tid & 1u) * 16u)) & 0xffffu);
    } else if (d.index32) {
        idx = rd32(ram, d.index_base + tid * 4u, d.index_endian);
    } else {
        /*
         * The half-word is picked from the byte address, not from tid:
         * index buffers often start 2 bytes into a word (a sub-mesh at an
         * odd first index).
         */
        uint e = d.index_endian;
        uint a = d.index_base + tid * 2u;
        uint hi = (a >> 1) & 1u;
        uint raw = ram[(a & XE_RAM_MASK) >> 2];
        if (e == 1u || e == 2u) {
            /* 16-bit swap: halves come out in memory (big-endian) order */
            uint be = gswap(raw, 2u);
            idx = hi ? (be & 0xffffu) : (be >> 16);
        } else {
            uint v = gswap(raw, e);
            idx = (v >> (hi * 16u)) & 0xffffu;
        }
    }
    idx = (idx + reg(st, 0x2102u)) & 0xffffffu;    /* VGT_INDX_OFFSET */
#ifdef XE_VTX_CLAMP
    idx = clamp(idx, reg(st, 0x2101u) & 0xffffffu, reg(st, 0x2100u) & 0xffffffu);
#endif

    XeIO io;
    for (int i = 0; i < 16; i++) {
        io.o[i] = float4(0.0f);
    }
    io.pos = float4(0.0f, 0.0f, 0.0f, 1.0f);
    io.misc = float4(0.0f);
    io.written = 0u;
    io.killed = false;
    io.vindex = idx;
    guest_main(io, ram, st);

    /* PA_CL_VTE_CNTL viewport transform (as xenos_gpu.c run_vs) */
    float4 p = io.pos;
    uint vte = reg(st, 0x2206u);
    bool xy_div = !((vte >> 8) & 1u), z_div = !((vte >> 9) & 1u);
    /* vtx_w0_fmt: 1 = the shader exported W, 0 = it exported 1/W (Xenia) */
    bool w_not_recip = ((vte >> 10) & 1u) != 0u;
    float W = w_not_recip ? p.w : (p.w != 0.0f ? 1.0f / p.w : 1.0f);
    float rw = W != 0.0f ? 1.0f / W : 1.0f;
    float x = p.x, y = p.y, z = p.z;
    if (xy_div) { x *= rw; y *= rw; }
    if (z_div) { z *= rw; }
    if (vte & 1u) x *= regf(st, 0x210fu);
    if (vte & 2u) x += regf(st, 0x2110u);
    if (vte & 4u) y *= regf(st, 0x2111u);
    if (vte & 8u) y += regf(st, 0x2112u);
    if (vte & 16u) z *= regf(st, 0x2113u);
    if (vte & 32u) z += regf(st, 0x2114u);
    /*
     * The clipper gets clip-space z without a divide/multiply round trip
     * (z/W*W can come out just above W and clip geometry that lies on
     * the far plane): z_clip = z_raw * zscale + zoffset * W.
     */
    float zclip;
    if (z_div) {
        zclip = p.z * ((vte & 16u) ? regf(st, 0x2113u) : 1.0f) +
                ((vte & 32u) ? regf(st, 0x2114u) * W : 0.0f);
    } else {
        zclip = z * W;
    }
    uint o = d.vtx_base + tid * d.stride;
    pv[o] = float4(x, y, zclip, W);
    for (uint i = 0u; i < d.ninterp; i++) {
        pv[o + 1u + i] = io.o[i];
    }
}
#endif

/* ------------------------------------------------------------------ */
/* primitive assembly + rasterisation setup (vertex function)          */

struct XeV2F {
    float4 pos [[position]];
    float4 v0 [[user(v0)]];  float4 v1 [[user(v1)]];
    float4 v2 [[user(v2)]];  float4 v3 [[user(v3)]];
    float4 v4 [[user(v4)]];  float4 v5 [[user(v5)]];
    float4 v6 [[user(v6)]];  float4 v7 [[user(v7)]];
    float4 v8 [[user(v8)]];  float4 v9 [[user(v9)]];
    float4 v10 [[user(v10)]]; float4 v11 [[user(v11)]];
    float4 v12 [[user(v12)]]; float4 v13 [[user(v13)]];
    float4 v14 [[user(v14)]]; float4 v15 [[user(v15)]];
    float face [[user(face), flat]];    /* 1 = front facing */
};

#ifdef XE_BASE
vertex XeV2F xe_asm_vs(uint vid [[vertex_id]],
                       device const float4 *pv [[buffer(0)]],
                       constant XeDraw &d [[buffer(1)]],
                       device const uint *st [[buffer(2)]],
                       device const uint *corners [[buffer(3)]])
{
    uint t = vid / 3u, k = vid % 3u;
    uint i[3];
    bool rect_d = false;                /* corner 2 is the computed corner */
    switch (d.prim) {
    case 0x40u:                         /* explicit corners (primitive restart) */
        i[0] = corners[d.corner_base + t * 3u];
        i[1] = corners[d.corner_base + t * 3u + 1u];
        i[2] = corners[d.corner_base + t * 3u + 2u];
        break;
    case 5u:                            /* fan */
        i[0] = 0u; i[1] = t + 1u; i[2] = t + 2u;
        break;
    case 6u:                            /* strip */
        if (t & 1u) {
            i[0] = t + 1u; i[1] = t; i[2] = t + 2u;
        } else {
            i[0] = t; i[1] = t + 1u; i[2] = t + 2u;
        }
        break;
    case 8u: {                          /* rectangle list */
        /*
         * The fourth corner mirrors the right-angle vertex c across the
         * diagonal ab (the longest edge), whatever order the three corners
         * come in (Xenia's rectangle geometry shader).
         */
        uint r = t >> 1, b0 = r * 3u;
        float2 q0 = pv[d.vtx_base + b0 * d.stride].xy;
        float2 q1 = pv[d.vtx_base + (b0 + 1u) * d.stride].xy;
        float2 q2 = pv[d.vtx_base + (b0 + 2u) * d.stride].xy;
        float l12 = distance_squared(q1, q2), l20 = distance_squared(q2, q0);
        float l01 = distance_squared(q0, q1);
        uint c, a, b;
        if (l12 >= l20 && l12 >= l01) {
            c = 0u; a = 1u; b = 2u;
        } else if (l20 >= l01) {
            c = 1u; a = 2u; b = 0u;
        } else {
            c = 2u; a = 0u; b = 1u;
        }
        if (t & 1u) {                   /* (b, a, D = a + b - c) */
            i[0] = b0 + b; i[1] = b0 + a; i[2] = b0 + c;
            rect_d = true;
        } else {
            i[0] = b0 + c; i[1] = b0 + a; i[2] = b0 + b;
        }
        break;
    }
    case 13u: {                         /* quad list */
        uint q = t >> 1;
        if (t & 1u) {
            i[0] = q * 4u; i[1] = q * 4u + 2u; i[2] = q * 4u + 3u;
        } else {
            i[0] = q * 4u; i[1] = q * 4u + 1u; i[2] = q * 4u + 2u;
        }
        break;
    }
    default:                            /* triangle list */
        i[0] = t * 3u; i[1] = t * 3u + 1u; i[2] = t * 3u + 2u;
    }
    uint s = d.stride;
    float4 p[3];
    p[0] = pv[d.vtx_base + i[0] * s];
    p[1] = pv[d.vtx_base + i[1] * s];
    p[2] = pv[d.vtx_base + i[2] * s];
    if (rect_d) {                       /* D = v1 + v2 - v0 */
        p[2] = p[0] + p[1] - p[2];
    }

    /* culling in screen space (y down), like the software rasteriser */
    float area = (p[1].x - p[0].x) * (p[2].y - p[0].y) -
                 (p[1].y - p[0].y) * (p[2].x - p[0].x);
    uint mode = reg(st, 0x2205u);       /* PA_SU_SC_MODE_CNTL */
    bool ccw_front = !((mode >> 2) & 1u);
    bool front = ccw_front ? area < 0.0f : area > 0.0f;
    bool all_w_pos = p[0].w > 0.0f && p[1].w > 0.0f && p[2].w > 0.0f;
    bool cull = (all_w_pos && (area == 0.0f || !isfinite(area))) ||
                (all_w_pos && ((front && (mode & 1u)) || (!front && (mode & 2u))));

    float4 me = p[k];
    /* window offset (EDRAM space) and pixel centre */
    float ox = 0.0f, oy = 0.0f;
    if ((mode >> 16) & 1u) {
        uint woff = reg(st, 0x2080u);
        ox = float(int(woff << 17) >> 17);
        oy = float(int(woff << 1) >> 17);
    }
    float pc = (reg(st, 0x2302u) & 1u) ? 0.5f : 0.0f;
    float sx = me.x + ox + 0.5f - pc, sy = me.y + oy + 0.5f - pc;
    float W = me.w;
    XeV2F out;
    out.face = front ? 1.0f : 0.0f;
    if (cull || !isfinite(W) || W == 0.0f) {
        out.pos = float4(0.0f, 0.0f, 0.0f, 1.0f);
    } else {
        out.pos = float4((sx * (2.0f / float(d.rt_w)) - 1.0f) * W,
                         (1.0f - sy * (2.0f / float(d.rt_h))) * W, me.z, W);
    }
    bool rd = rect_d && k == 2u;
    uint v = i[k];
    if (rd) {
        float4 r[16];
        for (uint a = 0u; a < 16u; a++) {
            r[a] = a < d.ninterp
                ? pv[d.vtx_base + i[0] * s + 1u + a] + pv[d.vtx_base + i[1] * s + 1u + a] -
                  pv[d.vtx_base + i[2] * s + 1u + a]
                : float4(0.0f);
        }
        out.v0 = r[0]; out.v1 = r[1]; out.v2 = r[2]; out.v3 = r[3];
        out.v4 = r[4]; out.v5 = r[5]; out.v6 = r[6]; out.v7 = r[7];
        out.v8 = r[8]; out.v9 = r[9]; out.v10 = r[10]; out.v11 = r[11];
        out.v12 = r[12]; out.v13 = r[13]; out.v14 = r[14]; out.v15 = r[15];
    } else {
        float4 r[16];
        for (uint a = 0u; a < 16u; a++) {
            r[a] = a < d.ninterp ? pv[d.vtx_base + v * s + 1u + a] : float4(0.0f);
        }
        out.v0 = r[0]; out.v1 = r[1]; out.v2 = r[2]; out.v3 = r[3];
        out.v4 = r[4]; out.v5 = r[5]; out.v6 = r[6]; out.v7 = r[7];
        out.v8 = r[8]; out.v9 = r[9]; out.v10 = r[10]; out.v11 = r[11];
        out.v12 = r[12]; out.v13 = r[13]; out.v14 = r[14]; out.v15 = r[15];
    }
    return out;
}
#endif

/* ------------------------------------------------------------------ */
/* pixel shader stage + render backend (fragment function, ROV)        */

static inline bool xcmp(uint fn, uint a, uint b)
{
    switch (fn & 7u) {
    case 0u: return false;
    case 1u: return a < b;
    case 2u: return a == b;
    case 3u: return a <= b;
    case 4u: return a > b;
    case 5u: return a != b;
    case 6u: return a >= b;
    }
    return true;
}

static inline bool xcmpf(uint fn, float a, float b)
{
    switch (fn & 7u) {
    case 0u: return false;
    case 1u: return a < b;
    case 2u: return a == b;
    case 3u: return a <= b;
    case 4u: return a > b;
    case 5u: return a != b;
    case 6u: return a >= b;
    }
    return true;
}

static inline uint stencil_op(uint op, uint v, uint ref)
{
    switch (op & 7u) {
    case 1u: return 0u;
    case 2u: return ref;
    case 3u: return min(v + 1u, 255u);
    case 4u: return v ? v - 1u : 0u;
    case 5u: return ~v & 0xffu;
    case 6u: return (v + 1u) & 0xffu;
    case 7u: return (v - 1u) & 0xffu;
    }
    return v;
}

static inline float blend_factor(uint f, float4 s, float4 dst, float4 k, uint i)
{
    switch (f) {
    case 0u: return 0.0f;
    case 1u: return 1.0f;
    case 4u: return s[i];
    case 5u: return 1.0f - s[i];
    case 6u: return s.w;
    case 7u: return 1.0f - s.w;
    case 8u: return dst[i];
    case 9u: return 1.0f - dst[i];
    case 10u: return dst.w;
    case 11u: return 1.0f - dst.w;
    case 12u: return k[i];
    case 13u: return 1.0f - k[i];
    case 14u: return k.w;
    case 15u: return 1.0f - k.w;
    case 16u: return i == 3u ? 1.0f : min(s.w, 1.0f - dst.w);
    }
    return 1.0f;
}

static inline float4 do_blend(uint bc, float4 s, float4 dst, float4 k)
{
    float4 out;
    for (uint i = 0u; i < 4u; i++) {
        uint fs = i < 3u ? (bc & 0x1fu) : ((bc >> 16) & 0x1fu);
        uint op = i < 3u ? ((bc >> 5) & 7u) : ((bc >> 21) & 7u);
        uint fd = i < 3u ? ((bc >> 8) & 0x1fu) : ((bc >> 24) & 0x1fu);
        float a = xmul(s[i], blend_factor(fs, s, dst, k, i));
        float b = xmul(dst[i], blend_factor(fd, s, dst, k, i));
        switch (op) {
        case 1u: out[i] = a - b; break;
        case 2u: out[i] = min(s[i], dst[i]); break;
        case 3u: out[i] = max(s[i], dst[i]); break;
        case 4u: out[i] = b - a; break;
        default: out[i] = a + b;
        }
    }
    return out;
}

/*
 * True when blending leaves every written channel equal to the destination
 * whatever it holds (e.g. srcalpha/invsrcalpha with source alpha 0): the
 * source term is zero and the destination factor is one, with an add or
 * reverse-subtract.  Only factors that do not depend on dst are judged.
 */
static inline bool blend_factor_known(uint f)
{
    return f <= 7u || (f >= 12u && f <= 15u);
}

static inline bool blend_is_noop(uint bc, float4 s, float4 k, uint mask)
{
    for (uint i = 0u; i < 4u; i++) {
        if (!((mask >> i) & 1u)) {
            continue;
        }
        uint fs = i < 3u ? (bc & 0x1fu) : ((bc >> 16) & 0x1fu);
        uint op = i < 3u ? ((bc >> 5) & 7u) : ((bc >> 21) & 7u);
        uint fd = i < 3u ? ((bc >> 8) & 0x1fu) : ((bc >> 24) & 0x1fu);
        if (!blend_factor_known(fs) || !blend_factor_known(fd) ||
            (op != 0u && op != 4u)) {
            return false;
        }
        float4 z = float4(0.0f);
        if (xmul(s[i], blend_factor(fs, s, z, k, i)) != 0.0f ||
            blend_factor(fd, s, z, k, i) != 1.0f) {
            return false;
        }
    }
    return true;
}

/*
 * True when the blend result does not depend on the destination at all
 * (destination factor zero, source factor independent of dst, add or
 * subtract): the colour can be written without reading EDRAM first.
 */
static inline bool blend_is_replace(uint bc, float4 s, float4 k)
{
    for (uint i = 0u; i < 4u; i++) {
        uint fs = i < 3u ? (bc & 0x1fu) : ((bc >> 16) & 0x1fu);
        uint op = i < 3u ? ((bc >> 5) & 7u) : ((bc >> 21) & 7u);
        uint fd = i < 3u ? ((bc >> 8) & 0x1fu) : ((bc >> 24) & 0x1fu);
        if (!blend_factor_known(fs) || !blend_factor_known(fd) ||
            (op != 0u && op != 1u)) {
            return false;
        }
        if (blend_factor(fd, s, float4(0.0f), k, i) != 0.0f) {
            return false;
        }
    }
    return true;
}

/* guest sample s of a pixel -> sample coordinates and position (1/16 px) */
constant float2 xe_pos2[2] = { float2(-4.0f, 4.0f), float2(4.0f, -4.0f) };
constant float2 xe_pos4[4] = { float2(-2.0f, -2.0f), float2(2.0f, 2.0f),
                               float2(-6.0f, 6.0f), float2(6.0f, -6.0f) };

#ifdef XE_PS
/*
 * Render-backend state baked into the pipeline (function constants), so the
 * per-pixel ROP below compiles to straight-line code for the draw's state
 * instead of branching on registers read from the snapshot.  The host keys
 * pipelines on the full values of these registers.  xe_fc_on = false keeps
 * the generic path.
 */
constant bool xe_fc_on [[function_constant(0)]];
constant uint xe_fc_r2000 [[function_constant(1)]];    /* RB_SURFACE_INFO */
constant uint xe_fc_r2001 [[function_constant(2)]];    /* RB_COLOR_INFO */
constant uint xe_fc_r2003 [[function_constant(3)]];    /* RB_COLOR1..3_INFO */
constant uint xe_fc_r2004 [[function_constant(4)]];
constant uint xe_fc_r2005 [[function_constant(5)]];
constant uint xe_fc_r2104 [[function_constant(6)]];    /* RB_COLOR_MASK */
constant uint xe_fc_r2201 [[function_constant(7)]];    /* RB_BLENDCONTROL0 */
constant uint xe_fc_r2209 [[function_constant(8)]];    /* RB_BLENDCONTROL1..3 */
constant uint xe_fc_r220a [[function_constant(9)]];
constant uint xe_fc_r220b [[function_constant(10)]];
constant uint xe_fc_r2202 [[function_constant(11)]];   /* RB_COLORCONTROL */
constant uint xe_fc_r2200 [[function_constant(12)]];   /* RB_DEPTHCONTROL */
constant uint xe_fc_r2002 [[function_constant(13)]];   /* RB_DEPTH_INFO */
constant uint xe_fc_r2208 [[function_constant(14)]];   /* RB_MODECONTROL */

static inline uint rbreg(device const uint *st, uint r)
{
    if (xe_fc_on) {
        switch (r) {
        case 0x2000u: return xe_fc_r2000;
        case 0x2001u: return xe_fc_r2001;
        case 0x2003u: return xe_fc_r2003;
        case 0x2004u: return xe_fc_r2004;
        case 0x2005u: return xe_fc_r2005;
        case 0x2104u: return xe_fc_r2104;
        case 0x2201u: return xe_fc_r2201;
        case 0x2209u: return xe_fc_r2209;
        case 0x220au: return xe_fc_r220a;
        case 0x220bu: return xe_fc_r220b;
        case 0x2202u: return xe_fc_r2202;
        case 0x2200u: return xe_fc_r2200;
        case 0x2002u: return xe_fc_r2002;
        case 0x2208u: return xe_fc_r2208;
        }
    }
    return reg(st, r);
}

static void guest_main(thread XeIO &io, XE_RAM ram,
                       device const uint *st, array<texture2d<float>, 16> tex,
                       array<sampler, 16> smp);

#ifdef XE_EDRAM_TEX
#define ED_LD(a) (edt.read(uint2((a) & 2047u, (a) >> 11)).x)
#define ED_ST(a, v) edt.write(uint4(v), uint2((a) & 2047u, (a) >> 11))
#else
#define ED_LD(a) (edram[(a)])
#define ED_ST(a, v) (edram[(a)] = (v))
#endif

fragment void xe_ps(XeV2F in [[stage_in]],
                    uint cov_in [[sample_mask]],
#if defined(XE_ABL_NOROV) || defined(XE_EDRAM_TEX)
                    device uint *edram [[buffer(0)]],
#else
                    device uint *edram [[buffer(0), raster_order_group(0)]],
#endif
#ifdef XE_EDRAM_TEX
                    /* the same EDRAM words, as a 2048x1280 R32Uint view */
                    texture2d<uint, access::read_write> edt
                        [[texture(16), raster_order_group(0)]],
#endif
                    XE_RAM ram [[buffer(1)]],
                    device const uint *st [[buffer(2)]],
                    constant XeDraw &d [[buffer(3)]],
                    array<texture2d<float>, 16> tex [[texture(0)]],
                    array<sampler, 16> smp [[sampler(0)]])
{
#ifdef XE_ABL_EARLY
    return;
#endif
    float zc = in.pos.z;
    float dzdx = dfdx(zc), dzdy = dfdy(zc);
    bool front = in.face > 0.5f;

    XeIO io;
    io.in[0] = in.v0; io.in[1] = in.v1; io.in[2] = in.v2; io.in[3] = in.v3;
    io.in[4] = in.v4; io.in[5] = in.v5; io.in[6] = in.v6; io.in[7] = in.v7;
    io.in[8] = in.v8; io.in[9] = in.v9; io.in[10] = in.v10; io.in[11] = in.v11;
    io.in[12] = in.v12; io.in[13] = in.v13; io.in[14] = in.v14; io.in[15] = in.v15;
    for (int i = 0; i < 16; i++) {
        io.o[i] = float4(0.0f);
    }
    io.pos = float4(0.0f);
    io.misc = float4(0.0f);
    io.depth = zc;
    io.written = 0u;
    io.killed = false;
    io.vindex = 0u;
    io.front = front;
    {
        /* param gen position: pixel position in the guest's convention */
        float pc = (reg(st, 0x2302u) & 1u) ? 0.5f : 0.0f;
        io.ppos = floor(in.pos.xy) + pc;
    }
    bool early_rejected = false;
#if !defined(XE_NO_EARLYZ) && !defined(XE_PS_ZEXPORT)
    /*
     * Early depth reject: with depth testing on, stencil off and no depth
     * export, a fragment whose covered samples all fail the depth test
     * changes nothing, so skip the guest shader for it.  Same depth
     * values and comparison as the late test below.
     */
    {
        uint dc = rbreg(st, 0x2200u), di = rbreg(st, 0x2002u);
        if ((dc & 2u) && !(dc & 1u)) {
            uint si = rbreg(st, 0x2000u);
            uint pitch = si & 0x3fffu, ms = (si >> 16) & 3u;
            uint nsamp = ms == 0u ? 1u : ms == 1u ? 2u : 4u;
            uint sxn = ms >= 2u ? 2u : 1u, syn = ms >= 1u ? 2u : 1u;
            uint px = uint(in.pos.x), py = uint(in.pos.y);
            uint cov = nsamp == 1u ? 1u : (cov_in & ((1u << nsamp) - 1u));
            bool dfloat = ((di >> 16) & 1u) != 0u;
            uint mode = reg(st, 0x2205u);
            float poff = 0.0f;
            if (front ? ((mode >> 11) & 1u) : ((mode >> 12) & 1u)) {
                float scale = regf(st, front ? 0x2380u : 0x2382u);
                float offset = regf(st, front ? 0x2381u : 0x2383u);
                poff = max(fabs(dzdx), fabs(dzdy)) * scale * (1.0f / 16.0f) + offset;
            }
            bool any = false;
            for (uint s = 0u; s < nsamp && !any; s++) {
                if (!((cov >> s) & 1u)) {
                    continue;
                }
                float2 so = nsamp == 1u ? float2(0.0f) :
                            (nsamp == 2u ? xe_pos2[s] : xe_pos4[s]) / 16.0f;
                float z = zc + dzdx * so.x + dzdy * so.y + poff;
                z = clamp(isnan(z) ? 0.0f : z, 0.0f, 1.0f);
                uint nz = dfloat ? f32_to_20e4(z) : min(uint(rint(z * 16777215.0f)), 0xffffffu);
                uint xs = px * sxn + (sxn == 2u ? (s & 1u) : 0u);
                uint ys = py * syn + (syn == 2u ? (sxn == 2u ? (s >> 1) : s) : 0u);
                uint a = edram_daddr(di & 0xfffu, pitch * sxn, xs, ys);
                any = xcmp((dc >> 4) & 7u, nz, ED_LD(a) >> 8);
            }
            /*
             * Texture LOD uses derivatives across the 2x2 quad, which are
             * undefined once a neighbour has returned: leave early only if
             * the whole quad is rejected, else shade and drop it after.
             */
#if defined(XE_NO_MIPS)
            if (!any) {
                return;
            }
#else
            if (quad_all(!any)) {
                return;
            }
            early_rejected = !any;
#endif
        }
    }
#endif
#ifndef XE_ABL_NOGUEST
    guest_main(io, ram, st, tex, smp);
#endif
    /*
     * Depth-only mode (RB_MODECONTROL 5) doesn't run the pixel shader unless
     * it exports depth (as Xenia): no kill, no alpha test, no alpha to
     * coverage.
     */
    bool zonly = (rbreg(st, 0x2208u) & 7u) == 5u && !((io.written >> 16) & 1u);
    if ((io.killed && !zonly) || early_rejected) {
        return;
    }
#ifdef XE_ABL_NOOM
    edram[uint(in.pos.y) * 1280u + uint(in.pos.x)] = as_type<uint>(io.o[0].x);
    return;
#endif

    uint si = rbreg(st, 0x2000u);                     /* RB_SURFACE_INFO */
    uint pitch = si & 0x3fffu, ms = (si >> 16) & 3u;
    uint nsamp = ms == 0u ? 1u : ms == 1u ? 2u : 4u;
    uint sxn = ms >= 2u ? 2u : 1u, syn = ms >= 1u ? 2u : 1u;
    uint px = uint(in.pos.x), py = uint(in.pos.y);
    uint cov = nsamp == 1u ? 1u : (cov_in & ((1u << nsamp) - 1u));
    float4 c0 = io.o[0];

    /* alpha test (RB_COLORCONTROL / RB_ALPHA_REF) */
    uint cc = rbreg(st, 0x2202u);
    if ((cc & 8u) && !zonly && !xcmpf(cc & 7u, c0.w, regf(st, 0x210eu))) {
        return;
    }
    /* alpha to coverage, dithered like Xenia */
    if (((cc >> 4) & 1u) && !zonly) {
        uint oi = ((px & 1u) << 1) | (py & 1u);
        float off = float((cc >> (24u + oi * 2u)) & 3u);
        uint m = 0u;
        if (nsamp == 4u) {
            m |= (c0.w >= 0.75f - off / 16.0f) ? 1u : 0u;
            m |= (c0.w >= 0.25f - off / 16.0f) ? 2u : 0u;
            m |= (c0.w >= 0.5f - off / 16.0f) ? 4u : 0u;
            m |= (c0.w >= 1.0f - off / 16.0f) ? 8u : 0u;
        } else if (nsamp == 2u) {
            m |= (c0.w >= 0.5f - off / 8.0f) ? 1u : 0u;
            m |= (c0.w >= 1.0f - off / 8.0f) ? 2u : 0u;
        } else {
            m = (c0.w >= 1.0f - off / 4.0f) ? 1u : 0u;
        }
        cov &= m;
    }
    if (!cov) {
        return;
    }

    /* depth / stencil, per sample */
    uint dc = rbreg(st, 0x2200u), di = rbreg(st, 0x2002u);
    bool zen = (dc & 2u) != 0u, zwr = (dc & 4u) != 0u, sten = (dc & 1u) != 0u;
    if (zen || sten) {
        bool dfloat = ((di >> 16) & 1u) != 0u;
        bool back = !front && ((dc >> 7) & 1u);
        uint srm = reg(st, back ? 0x210cu : 0x210du);
        uint sref = srm & 0xffu, smask = (srm >> 8) & 0xffu, swmask = (srm >> 16) & 0xffu;
        uint sfunc = back ? (dc >> 20) : (dc >> 8);
        uint sfail = back ? (dc >> 23) : (dc >> 11);
        uint szpass = back ? (dc >> 26) : (dc >> 14);
        uint szfail = back ? (dc >> 29) : (dc >> 17);
        uint mode = reg(st, 0x2205u);
        float poff = 0.0f;
        bool pofs_en = front ? ((mode >> 11) & 1u) : ((mode >> 12) & 1u);
        if (pofs_en) {
            float scale = regf(st, front ? 0x2380u : 0x2382u);
            float offset = regf(st, front ? 0x2381u : 0x2383u);
            poff = max(fabs(dzdx), fabs(dzdy)) * scale * (1.0f / 16.0f) + offset;
        }
        bool zexport = (io.written >> 16) & 1u;
        for (uint s = 0u; s < nsamp; s++) {
            if (!((cov >> s) & 1u)) {
                continue;
            }
            float2 so = nsamp == 1u ? float2(0.0f) :
                        (nsamp == 2u ? xe_pos2[s] : xe_pos4[s]) / 16.0f;
            float z = zexport ? io.depth : zc + dzdx * so.x + dzdy * so.y + poff;
            z = clamp(isnan(z) ? 0.0f : z, 0.0f, 1.0f);
            /* rint, not floor(x + 0.5): 16777215.5 rounds to 2^24 in float */
            uint nz = dfloat ? f32_to_20e4(z) : min(uint(rint(z * 16777215.0f)), 0xffffffu);
            uint xs = px * sxn + (sxn == 2u ? (s & 1u) : 0u);
            uint ys = py * syn + (syn == 2u ? (sxn == 2u ? (s >> 1) : s) : 0u);
            uint a = edram_daddr(di & 0xfffu, pitch * sxn, xs, ys);
            uint cur = ED_LD(a);
            bool zpass = !zen || xcmp((dc >> 4) & 7u, nz, cur >> 8);
            uint sv = cur & 0xffu;
            bool spass = !sten || xcmp(sfunc, sref & smask, sv & smask);
            uint nv = cur;
            if (sten) {
                uint op = !spass ? sfail : !zpass ? szfail : szpass;
                uint ns = stencil_op(op, sv, sref);
                nv = (nv & ~swmask) | (ns & swmask);
            }
            if (spass && zpass && zen && zwr) {
                nv = (nz << 8) | (nv & 0xffu);
            }
            if (nv != cur) {
                ED_ST(a, nv);
            }
            if (!(spass && zpass)) {
                cov &= ~(1u << s);
            }
        }
        if (!cov) {
            return;
        }
    }
    if ((rbreg(st, 0x2208u) & 7u) == 5u) {
        return;                                     /* depth-only pass */
    }

    /* colour targets 0..3 */
    float4 k = float4(regf(st, 0x2105u), regf(st, 0x2106u), regf(st, 0x2107u),
                      regf(st, 0x2108u));
    uint cmask = rbreg(st, 0x2104u);
    for (uint rt = 0u; rt < 4u; rt++) {
        uint mask = (cmask >> (rt * 4u)) & 0xfu;
        if (!mask || (rt > 0u && !((io.written >> rt) & 1u))) {
            continue;
        }
        uint ci = rbreg(st, rt == 0u ? 0x2001u : 0x2002u + rt);
        uint fmt = (ci >> 16) & 0xfu;
        bool wide = rt_wide(fmt);
        int bias = int(ci << 6) >> 26;
        float4 src = rt == 0u ? io.o[0] : rt == 1u ? io.o[1] : rt == 2u ? io.o[2] : io.o[3];
        if (bias) {
            src *= ldexp(1.0f, bias);
        }
        src = rt_clamp_src(fmt, src);
        uint bc = rbreg(st, rt == 0u ? 0x2201u : 0x2208u + rt);
        bool blending = bc != 0x00010001u;
        bool4 wm = bool4((mask & 1u) != 0u, (mask & 2u) != 0u, (mask & 4u) != 0u,
                         (mask & 8u) != 0u);
        uint2 packed_src = rt_pack(fmt, src);
        if (blending && blend_is_noop(bc, src, k, mask)) {
            continue;               /* dst unchanged: skip the ordered RMW */
        }
        bool replace = blending && mask == 0xfu && blend_is_replace(bc, src, k);
        if (replace) {
            /* result does not depend on dst (e.g. opaque srcalpha blend) */
            packed_src = rt_pack(fmt, do_blend(bc, src, float4(0.0f), k));
        }
        for (uint s = 0u; s < nsamp; s++) {
            if (!((cov >> s) & 1u)) {
                continue;
            }
            uint xs = px * sxn + (sxn == 2u ? (s & 1u) : 0u);
            uint ys = py * syn + (syn == 2u ? (sxn == 2u ? (s >> 1) : s) : 0u);
            uint a = edram_addr(ci & 0xfffu, pitch * sxn, xs, ys, wide);
            uint a1 = (a + 1u) % XE_EDRAM_WORDS;
#ifdef XE_ABL_NOREAD
            uint2 old = uint2(0u);
#else
            bool need_old = !((!blending && mask == 0xfu) || replace);
            uint2 old = need_old ? uint2(ED_LD(a), wide ? ED_LD(a1) : 0u) : uint2(0u);
#endif
            uint2 nw;
            if ((!blending && mask == 0xfu) || replace) {
                nw = packed_src;
            } else {
                float4 dst = rt_unpack(fmt, old.x, old.y);
                float4 res = blending ? do_blend(bc, src, dst, k) : src;
                res = select(dst, res, wm);
                nw = rt_pack(fmt, res);
            }
            if (need_old ? nw.x != old.x : true) {
                ED_ST(a, nw.x);
            }
            if (wide && (need_old ? nw.y != old.y : true)) {
                ED_ST(a1, nw.y);
            }
        }
    }
}

/*
 * Host render targets: the same pixel shader, but colour, depth, blending
 * and MSAA are left to the hardware.  Each colour output is the value the
 * host attachment stores (see xe_hr_host_value); alpha test and kills
 * discard, alpha to coverage is the output sample mask.
 */
struct XeHrOut {
    float4 c0 [[color(0)]];
    float4 c1 [[color(1)]];
    float4 c2 [[color(2)]];
    float4 c3 [[color(3)]];
    uint mask [[sample_mask]];
#ifdef XE_PS_ZEXPORT
    float depth [[depth(any)]];
#endif
};

fragment XeHrOut xe_ps_hr(XeV2F in [[stage_in]],
                          XE_RAM ram [[buffer(1)]],
                          device const uint *st [[buffer(2)]],
                          constant XeDraw &d [[buffer(3)]],
                          device uint *sink [[buffer(0)]],
                          array<texture2d<float>, 16> tex [[texture(0)]],
                          array<sampler, 16> smp [[sampler(0)]])
{
    bool front = in.face > 0.5f;
    XeIO io;
    io.in[0] = in.v0; io.in[1] = in.v1; io.in[2] = in.v2; io.in[3] = in.v3;
    io.in[4] = in.v4; io.in[5] = in.v5; io.in[6] = in.v6; io.in[7] = in.v7;
    io.in[8] = in.v8; io.in[9] = in.v9; io.in[10] = in.v10; io.in[11] = in.v11;
    io.in[12] = in.v12; io.in[13] = in.v13; io.in[14] = in.v14; io.in[15] = in.v15;
    for (int i = 0; i < 16; i++) {
        io.o[i] = float4(0.0f);
    }
    io.pos = float4(0.0f);
    io.misc = float4(0.0f);
    io.depth = in.pos.z;
    io.written = 0u;
    io.killed = false;
    io.vindex = 0u;
    io.front = front;
    {
        float pc = (reg(st, 0x2302u) & 1u) ? 0.5f : 0.0f;
        io.ppos = floor(in.pos.xy) + pc;
    }
    guest_main(io, ram, st, tex, smp);
    /*
     * Kills and the alpha test clear the sample mask (no discard: the
     * outputs are simply not written).
     */
    XeHrOut out;
    float4 c0 = io.o[0];
    uint cc = rbreg(st, 0x2202u);
    /* depth-only mode: no pixel shader effects (see xe_ps) */
    bool zonly = (rbreg(st, 0x2208u) & 7u) == 5u && !((io.written >> 16) & 1u);
    bool keep = zonly || (!io.killed &&
                !((cc & 8u) && !xcmpf(cc & 7u, c0.w, regf(st, 0x210eu))));
    uint si = rbreg(st, 0x2000u), ms = (si >> 16) & 3u;
    uint nsamp = ms == 0u ? 1u : ms == 1u ? 2u : 4u;
    /*
     * Only the pass's sample bits: with 0xffffffff (bits past the sample
     * count) Apple GPUs drop the fragment, while a constant all-ones mask
     * is optimised away.
     */
    uint m = (1u << nsamp) - 1u;
    if (((cc >> 4) & 1u) && !zonly) {           /* alpha to coverage */
        uint px = uint(in.pos.x), py = uint(in.pos.y);
        uint oi = ((px & 1u) << 1) | (py & 1u);
        float off = float((cc >> (24u + oi * 2u)) & 3u);
        m = 0u;
        if (nsamp == 4u) {
            m |= (c0.w >= 0.75f - off / 16.0f) ? 1u : 0u;
            m |= (c0.w >= 0.25f - off / 16.0f) ? 2u : 0u;
            m |= (c0.w >= 0.5f - off / 16.0f) ? 4u : 0u;
            m |= (c0.w >= 1.0f - off / 16.0f) ? 8u : 0u;
        } else if (nsamp == 2u) {
            m |= (c0.w >= 0.5f - off / 8.0f) ? 1u : 0u;
            m |= (c0.w >= 1.0f - off / 8.0f) ? 2u : 0u;
        } else {
            m = (c0.w >= 1.0f - off / 4.0f) ? 1u : 0u;
        }
    }
    /*
     * When coverage depends on the guest shader's result (alpha test,
     * alpha to coverage, kills), Apple GPUs evaluate that dependence in an
     * early visibility pass that gets the guest's alpha wrong (sample mask,
     * discard and hardware alpha to coverage all do).  A possible device
     * write (never taken: d.dbg is never this value) keeps the shader whole.
     * Only compiled in where coverage depends on the shader, so the rest
     * keeps hidden surface removal.
     */
#ifndef XE_PS_KILLS
    if (cc & 0x18u)
#endif
    {
        if (d.dbg == 0xdeadbeefu) {
            sink[0] = as_type<uint>(c0.w);
        }
    }
    out.mask = keep ? m : 0u;
    float4 o[4];
    for (uint rt = 0u; rt < 4u; rt++) {
        uint ci = rbreg(st, rt == 0u ? 0x2001u : 0x2002u + rt);
        uint fmt = (ci >> 16) & 0xfu;
        int bias = int(ci << 6) >> 26;
        float4 src = io.o[rt];
        if (bias) {
            src *= ldexp(1.0f, bias);
        }
        /* fmt 1 (gamma) is kept linear in an RGBA16Float target */
        o[rt] = rt_clamp_src(fmt, src);
    }
    out.c0 = o[0]; out.c1 = o[1]; out.c2 = o[2]; out.c3 = o[3];
#ifdef XE_HR_RED
    out.c0 = float4(1.0f, 0.0f, 0.0f, 1.0f);    /* debugging: coverage */
#endif
    if (d.dbg & 64u) {
        /* debugging: r = alpha is NaN, g = alpha >= ref, b = ref >= 0.25 */
        float rf = regf(st, 0x210eu);
        out.c0 = float4(isnan(c0.w) ? 1.0f : 0.0f, c0.w >= rf ? 1.0f : 0.0f,
                        rf >= 0.25f ? 1.0f : 0.0f, 1.0f);
        out.mask = m;
    }
    if (d.dbg & 128u) {
        out.mask = m;                           /* debugging: ignore keep */
    }
    if (d.dbg & 512u) {
        /* debugging: r = (cc & 7) / 7, g = xcmpf result, b = keep */
        out.c0 = float4(float(cc & 7u) / 7.0f,
                        xcmpf(cc & 7u, c0.w, regf(st, 0x210eu)) ? 1.0f : 0.0f,
                        keep ? 1.0f : 0.0f, 1.0f);
        out.mask = m;
    }
    if (d.dbg & 256u) {
        /* debugging: dropped fragments magenta, killed ones cyan */
        out.mask = m;
        if (io.killed) {
            out.c0 = float4(0.0f, 1.0f, 1.0f, 1.0f);
        } else if (!keep) {
            out.c0 = float4(1.0f, 0.0f, 1.0f, 1.0f);
        }
    }
    if (d.dbg & 32u) {
        /* debugging: r = keep, g = killed, b = alpha test on, a = 1 */
        out.c0 = float4(keep ? 1.0f : 0.0f, io.killed ? 1.0f : 0.0f,
                        (cc & 8u) ? 1.0f : 0.0f, 1.0f);
        out.mask = m;
    }
    if (d.dbg & 16u) {
        /* debugging: r = alpha, g = (alpha - 1) * 2^20 + 0.5, b = ref */
        out.c0 = float4(clamp(c0.w, 0.0f, 1.0f),
                        clamp(0.5f + (c0.w - 1.0f) * 1048576.0f, 0.0f, 1.0f),
                        clamp(regf(st, 0x210eu), 0.0f, 1.0f), 1.0f);
        out.mask = m;
    }
#ifdef XE_PS_ZEXPORT
    float z = io.depth;
    out.depth = clamp(isnan(z) ? 0.0f : z, 0.0f, 1.0f);
#endif
    return out;
}
#endif

/* ------------------------------------------------------------------ */
/* resolve and clear (compute)                                         */

#ifdef XE_BASE
static inline uint fmt_log_bpb(uint fmt)
{
    bool block;
    return tex_log_bpb(fmt, block);
}

/* pack one colour for a resolve destination format; bits in a dword */
static inline uint2 dst_pack(uint fmt, float4 c)
{
    switch (fmt) {
    case 2u: case 8u: case 9u: return uint2(unorm(c.x, 255.0f), 0u);
    case 3u: return uint2(unorm(c.x, 31.0f) | unorm(c.y, 31.0f) << 5 |
                          unorm(c.z, 31.0f) << 10 | unorm(c.w, 1.0f) << 15, 0u);
    case 4u: return uint2(unorm(c.x, 31.0f) | unorm(c.y, 63.0f) << 5 |
                          unorm(c.z, 31.0f) << 11, 0u);
    case 10u: return uint2(unorm(c.x, 255.0f) | unorm(c.y, 255.0f) << 8, 0u);
    case 15u: return uint2(unorm(c.x, 15.0f) | unorm(c.y, 15.0f) << 4 |
                           unorm(c.z, 15.0f) << 8 | unorm(c.w, 15.0f) << 12, 0u);
    case 24u: return uint2(unorm(c.x, 65535.0f), 0u);
    case 30u: return uint2(f2xhalf(c.x), 0u);
    case 7u: return uint2(unorm(c.x, 1023.0f) | unorm(c.y, 1023.0f) << 10 |
                          unorm(c.z, 1023.0f) << 20 | unorm(c.w, 3.0f) << 30, 0u);
    case 25u: return uint2(unorm(c.x, 65535.0f) | unorm(c.y, 65535.0f) << 16, 0u);
    case 26u: return uint2(unorm(c.x, 65535.0f) | unorm(c.y, 65535.0f) << 16,
                           unorm(c.z, 65535.0f) | unorm(c.w, 65535.0f) << 16);
    case 31u: return uint2(f2xhalf(c.x) | f2xhalf(c.y) << 16, 0u);
    case 32u: return uint2(f2xhalf(c.x) | f2xhalf(c.y) << 16,
                           f2xhalf(c.z) | f2xhalf(c.w) << 16);
    case 36u: return uint2(as_type<uint>(c.x), 0u);
    case 37u: return uint2(as_type<uint>(c.x), as_type<uint>(c.y));
    }
    /* 8_8_8_8 and anything else 32bpp */
    return uint2(unorm(c.x, 255.0f) | unorm(c.y, 255.0f) << 8 |
                 unorm(c.z, 255.0f) << 16 | unorm(c.w, 255.0f) << 24, 0u);
}

/* one EDRAM sample of the resolve source, decoded */
static inline float4 rs_sample(device const uint *edram, device const uint *st,
                               bool depth, uint ci, uint fmt, bool wide,
                               uint pitch, uint sxn, uint syn, uint x, uint y,
                               uint s, thread uint &raw)
{
    uint xs = x * sxn + (sxn == 2u ? (s & 1u) : 0u);
    uint ys = y * syn + (syn == 2u ? (sxn == 2u ? (s >> 1) : s) : 0u);
    uint a = depth ? edram_daddr(ci & 0xfffu, pitch * sxn, xs, ys)
                   : edram_addr(ci & 0xfffu, pitch * sxn, xs, ys, wide);
    raw = edram[a];
    if (depth) {
        bool dfloat = ((reg(st, 0x2002u) >> 16) & 1u) != 0u;
        float z = dfloat ? f20e4_to_f32(raw >> 8) : float(raw >> 8) / 16777215.0f;
        return float4(z, 0.0f, 0.0f, 1.0f);
    }
    return rt_unpack(fmt, raw, wide ? edram[(a + 1u) % XE_EDRAM_WORDS] : 0u);
}

/*
 * Resolve: one thread per destination dword (1, 2 or 4 pixels, or one
 * 64-bit pixel), so partial dwords at the edges are merged without races.
 */
/*
 * The resolve body, shared by the EDRAM source (xe_resolve) and the host
 * render target sources (xe_resolve_t*): RS_SAMPLE(x, y, s, raw) gives a
 * decoded sample (raw: the 32-bit EDRAM word, for raw depth copies).
 */
#define XE_RESOLVE_BODY \
    uint cc = reg(st, 0x2318u), dbase = reg(st, 0x2319u); \
    uint dp = reg(st, 0x231au), dinfo = reg(st, 0x231bu); \
    uint dpitch = dp & 0x3fffu, dheight = (dp >> 16) & 0x3fffu; \
    uint si = reg(st, 0x2000u), pitch = si & 0x3fffu, ms = (si >> 16) & 3u; \
    uint sxn = ms >= 2u ? 2u : 1u, syn = ms >= 1u ? 2u : 1u; \
    uint src_sel = cc & 7u, sample_sel = (cc >> 4) & 7u; \
    uint dendian = dinfo & 7u, dfmt = (dinfo >> 7) & 0x3fu; \
    bool dswap = ((dinfo >> 24) & 1u) != 0u; \
    int dbias = int(dinfo << 10) >> 26; \
    bool depth = src_sel >= 4u; \
    uint ci = reg(st, src_sel == 0u ? 0x2001u : src_sel == 1u ? 0x2003u : \
                      src_sel == 2u ? 0x2004u : src_sel == 3u ? 0x2005u : 0x2002u); \
    uint sfmt = (ci >> 16) & 0xfu; \
    bool wide = !depth && rt_wide(sfmt); \
    uint lb = fmt_log_bpb(dfmt); \
    uint per = lb >= 2u ? 1u : (4u >> lb);          /* pixels per dword */ \
    uint nsamp = ms == 0u ? 1u : ms == 1u ? 2u : 4u; \
 \
    int y = r.y0 + int(gid.y); \
    int xg = (r.x0 & ~int(per - 1u)) + int(gid.x * per);   /* first pixel */ \
    if (y >= r.y1 || xg >= r.x1) { \
        return; \
    } \
    int dy = y - (r.y0 & ~31); \
    if (dy < 0 || (dheight && dy >= int(dheight))) { \
        return; \
    } \
    uint wpitch = dpitch ? dpitch : 32u; \
    uint word = 0u, wmask = 0u, word_addr = 0u; \
    bool have = false; \
    for (uint j = 0u; j < per; j++) { \
        int x = xg + int(j); \
        int dx = x - (r.x0 & ~31); \
        if (x < r.x0 || x >= r.x1 || dx < 0 || (dpitch && dx >= int(dpitch))) { \
            continue; \
        } \
        float4 c = float4(0.0f); \
        uint raw = 0u; \
        uint s0 = 0u, ns = 1u; \
        if (nsamp > 1u) { \
            if (sample_sel <= 3u) { \
                s0 = min(sample_sel, nsamp - 1u); \
            } else if (sample_sel == 4u) { \
                ns = 2u; \
            } else if (sample_sel == 5u) { \
                s0 = nsamp == 4u ? 2u : 0u; ns = 2u; \
            } else { \
                ns = nsamp; \
            } \
            if (depth) { \
                ns = 1u;                            /* depth: one sample */ \
            } \
        } \
        for (uint s = s0; s < s0 + ns; s++) { \
            c += RS_SAMPLE(uint(x), uint(y), s, raw); \
        } \
        c /= float(ns); \
        if (dswap) { \
            c = c.zyxw; \
        } \
        if (dbias) { \
            c *= ldexp(1.0f, dbias); \
        } \
        uint idx = tiled_offset(uint(dx), uint(dy), wpitch, lb); \
        uint addr = dbase + (idx << lb); \
        uint2 v; \
        if (depth && (dfmt == 6u || dfmt == 22u || dfmt == 23u || dfmt == 33u)) { \
            v = uint2(raw, 0u);                     /* raw 24:8 depth/stencil */ \
        } else { \
            v = dst_pack(dfmt, c); \
        } \
        if (lb >= 2u) { \
            ram[(addr & XE_RAM_MASK) >> 2] = gswap(v.x, dendian); \
            if (lb == 3u) { \
                ram[((addr + 4u) & XE_RAM_MASK) >> 2] = gswap(v.y, dendian); \
            } \
            return; \
        } \
        /* sub-dword: merge in the (unswapped) dword */ \
        uint sh = (addr & 3u) * 8u; \
        uint m = (lb == 0u ? 0xffu : 0xffffu) << sh; \
        word |= (v.x << sh) & m; \
        wmask |= m; \
        word_addr = addr & ~3u; \
        have = true; \
    } \
    if (have) { \
        device uint *p = &ram[(word_addr & XE_RAM_MASK) >> 2]; \
        uint cur = gswap(*p, dendian); \
        *p = gswap((cur & ~wmask) | word, dendian); \
    }

#define RS_SAMPLE(px_, py_, ps_, raw_) rs_sample(edram, st, depth, ci, sfmt, wide, pitch, \
                                          sxn, syn, px_, py_, ps_, raw_)
kernel void xe_resolve(uint2 gid [[thread_position_in_grid]],
                       device const uint *edram [[buffer(0)]],
                       device uint *ram [[buffer(1)]],
                       device const uint *st [[buffer(2)]],
                       constant XeResolveArgs &r [[buffer(3)]])
{
    XE_RESOLVE_BODY
}
#undef RS_SAMPLE

/* host render target sources (X360_HOSTRT): colour textures hold decoded
 * values; depth is quantized like EDRAM, stencil from the stencil view */
static inline uint hr_raw_depth(constant XeResolveArgs &r, float z, uint sv)
{
    z = clamp(isnan(z) ? 0.0f : z, 0.0f, 1.0f);
    uint q = r.pad ? f32_to_20e4(z) : min(uint(rint(z * 16777215.0f)), 0xffffffu);
    return (q << 8) | (sv & 0xffu);
}

static inline float4 hr_rs_depth(constant XeResolveArgs &r, uint w)
{
    float z = r.pad ? f20e4_to_f32(w >> 8) : float(w >> 8) / 16777215.0f;
    return float4(z, 0.0f, 0.0f, 1.0f);
}

#define RS_SAMPLE(px_, py_, ps_, raw_) (raw_ = 0u, tc.read(uint2(px_, py_)))
kernel void xe_resolve_tc(uint2 gid [[thread_position_in_grid]],
                          texture2d<float, access::read> tc [[texture(0)]],
                          device uint *ram [[buffer(1)]],
                          device const uint *st [[buffer(2)]],
                          constant XeResolveArgs &r [[buffer(3)]])
{
    XE_RESOLVE_BODY
}
#undef RS_SAMPLE
#define RS_SAMPLE(px_, py_, ps_, raw_) (raw_ = 0u, tc.read(uint2(px_, py_), ps_))
kernel void xe_resolve_tcm(uint2 gid [[thread_position_in_grid]],
                           texture2d_ms<float, access::read> tc [[texture(0)]],
                           device uint *ram [[buffer(1)]],
                           device const uint *st [[buffer(2)]],
                           constant XeResolveArgs &r [[buffer(3)]])
{
    XE_RESOLVE_BODY
}
#undef RS_SAMPLE
#define RS_SAMPLE(px_, py_, ps_, raw_) (raw_ = hr_raw_depth(r, tz.read(uint2(px_, py_)), \
                                                    sv.read(uint2(px_, py_)).x), \
                                 hr_rs_depth(r, raw_))
kernel void xe_resolve_tz(uint2 gid [[thread_position_in_grid]],
                          depth2d<float, access::read> tz [[texture(0)]],
                          texture2d<uint, access::read> sv [[texture(1)]],
                          device uint *ram [[buffer(1)]],
                          device const uint *st [[buffer(2)]],
                          constant XeResolveArgs &r [[buffer(3)]])
{
    XE_RESOLVE_BODY
}
#undef RS_SAMPLE
#define RS_SAMPLE(px_, py_, ps_, raw_) (raw_ = hr_raw_depth(r, tz.read(uint2(px_, py_), ps_), \
                                                    sv.read(uint2(px_, py_), ps_).x), \
                                 hr_rs_depth(r, raw_))
kernel void xe_resolve_tzm(uint2 gid [[thread_position_in_grid]],
                           depth2d_ms<float, access::read> tz [[texture(0)]],
                           texture2d_ms<uint, access::read> sv [[texture(1)]],
                           device uint *ram [[buffer(1)]],
                           device const uint *st [[buffer(2)]],
                           constant XeResolveArgs &r [[buffer(3)]])
{
    XE_RESOLVE_BODY
}
#undef RS_SAMPLE

/* command-processor memory writes, in order, on the GPU timeline */
kernel void xe_memwrite(device uint *ram [[buffer(0)]],
                        constant uint2 *w [[buffer(1)]],
                        constant uint &n [[buffer(2)]])
{
    for (uint i = 0u; i < n; i++) {
        ram[(w[i].x & XE_RAM_MASK) >> 2] = w[i].y;
    }
}

/* decode the base level of a texture into a host texture */
struct XeUntile {
    uint base, pitch, width, height, fmt, endian, tiled, pad;
};

kernel void xe_untile(uint2 gid [[thread_position_in_grid]],
                      texture2d<float, access::write> out [[texture(0)]],
                      device const uint *ram [[buffer(0)]],
                      constant XeUntile &u [[buffer(1)]])
{
    /* pad: dim << 16 | depth; 3D slices / cube faces are stacked
     * vertically in the host texture */
    uint depth = max(u.pad & 0xffffu, 1u);
    if (gid.x >= u.width || gid.y >= u.height * depth) {
        return;
    }
    XeTex t;
    t.base = u.base; t.pitch = u.pitch; t.width = u.width; t.height = u.height;
    t.fmt = u.fmt; t.endian = u.endian; t.tiled = u.tiled != 0u;
    t.swz = 0x688u; t.signs = 0u; t.exp_adj = 0;
    t.dim = ((u.pad >> 16) & 0xffu) ? ((u.pad >> 16) & 0xffu) : 1u;
    t.depth = depth;
    out.write(texel(ram, t, int(gid.x), int(gid.y % u.height),
                    int(gid.y / u.height)), gid);
}

kernel void xe_clear(uint2 gid [[thread_position_in_grid]],
                     device uint *edram [[buffer(0)]],
                     device const uint *st [[buffer(2)]],
                     constant XeResolveArgs &r [[buffer(3)]])
{
    int x = r.x0 + int(gid.x), y = r.y0 + int(gid.y);
    if (x >= r.x1 || y >= r.y1) {
        return;
    }
    uint cc = reg(st, 0x2318u);
    uint si = reg(st, 0x2000u), pitch = si & 0x3fffu, ms = (si >> 16) & 3u;
    uint sxn = ms >= 2u ? 2u : 1u, syn = ms >= 1u ? 2u : 1u;
    uint src_sel = cc & 7u;
    for (uint ys = uint(y) * syn; ys < uint(y + 1) * syn; ys++) {
        for (uint xs = uint(x) * sxn; xs < uint(x + 1) * sxn; xs++) {
            if (r.clear_color && src_sel < 4u) {
                uint ci = reg(st, src_sel == 0u ? 0x2001u : 0x2002u + src_sel);
                bool wide = rt_wide((ci >> 16) & 0xfu);
                uint a = edram_addr(ci & 0xfffu, pitch * sxn, xs, ys, wide);
                edram[a] = reg(st, 0x231fu);        /* RB_COLOR_CLEAR_LO */
                if (wide) {
                    edram[(a + 1u) % XE_EDRAM_WORDS] = reg(st, 0x231eu);
                }
            }
            if (r.clear_depth) {
                uint a = edram_daddr(reg(st, 0x2002u) & 0xfffu, pitch * sxn, xs, ys);
                edram[a] = reg(st, 0x231du);        /* RB_DEPTH_CLEAR */
            }
        }
    }
}

/* ------------------------------------------------------------------ */
/* host render targets: EDRAM <-> host attachments                     */

/* must match XeHrArgs in xenos_metal.m */
struct XeHrArgs {
    uint base[4];       /* colour slot base tile */
    uint fmt[4];        /* colour slot RB_COLOR_INFO format, 0xff = none */
    uint dbase;         /* depth base tile */
    uint dfloat;        /* depth is 20e4 float */
    uint dused;         /* depth slot used */
    uint pitch;         /* surface pitch (pixels) */
    uint ms;            /* RB_SURFACE_INFO msaa field */
    int x0, y0, x1, y1; /* pixel rectangle */
    uint slot;          /* store: which colour slot */
    int dround;         /* load: +1 / -1 = half a step up / down (see below) */
};

static inline uint hr_addr(constant XeHrArgs &a, uint base, bool wide,
                           uint x, uint y, uint s)
{
    uint sxn = a.ms >= 2u ? 2u : 1u, syn = a.ms >= 1u ? 2u : 1u;
    uint xs = x * sxn + (sxn == 2u ? (s & 1u) : 0u);
    uint ys = y * syn + (syn == 2u ? (sxn == 2u ? (s >> 1) : s) : 0u);
    return edram_addr(base, a.pitch * sxn, xs, ys, wide);
}

static inline uint hr_daddr(constant XeHrArgs &a, uint x, uint y, uint s)
{
    uint sxn = a.ms >= 2u ? 2u : 1u, syn = a.ms >= 1u ? 2u : 1u;
    uint xs = x * sxn + (sxn == 2u ? (s & 1u) : 0u);
    uint ys = y * syn + (syn == 2u ? (sxn == 2u ? (s >> 1) : s) : 0u);
    return edram_daddr(a.dbase, a.pitch * sxn, xs, ys);
}

static inline float4 hr_ld_color(device const uint *edram, constant XeHrArgs &a,
                                 uint k, uint x, uint y, uint s)
{
    uint fmt = a.fmt[k];
    if (fmt == 0xffu) {
        return float4(0.0f);
    }
    bool wide = rt_wide(fmt);
    uint ad = hr_addr(a, a.base[k], wide, x, y, s);
    /* fmt 1 (gamma) comes back linear, as the host target keeps it */
    return rt_unpack(fmt, edram[ad], wide ? edram[(ad + 1u) % XE_EDRAM_WORDS] : 0u);
}

/*
 * EDRAM depth is quantized; host depth is a full float.  Geometry drawn
 * again over depth loaded from EDRAM must still pass LEQUAL (GEQUAL) as it
 * does on the real GPU, where both sides are quantized, so the loaded value
 * sits half a step towards the test direction (dround).
 */
static inline float hr_ld_depth(device const uint *edram, constant XeHrArgs &a,
                                uint x, uint y, uint s)
{
    uint w = edram[hr_daddr(a, x, y, s)] >> 8;
    if (a.dfloat) {
        float z = f20e4_to_f32(w);
        if (a.dround > 0 && w < 0xffffffu) {
            z = 0.5f * (z + f20e4_to_f32(w + 1u));
        } else if (a.dround < 0 && w > 0u) {
            z = 0.5f * (z + f20e4_to_f32(w - 1u));
        }
        return z;
    }
    return clamp((float(w) + 0.5f * float(a.dround)) / 16777215.0f, 0.0f, 1.0f);
}

vertex float4 xe_hr_fs_vs(uint vid [[vertex_id]])
{
    float2 p = float2(vid == 1u ? 3.0f : -1.0f, vid == 2u ? 3.0f : -1.0f);
    return float4(p, 0.0f, 1.0f);
}

struct XeHrLoadOut {
    float4 c0 [[color(0)]];
    float4 c1 [[color(1)]];
    float4 c2 [[color(2)]];
    float4 c3 [[color(3)]];
};

struct XeHrLoadOutZ {
    float4 c0 [[color(0)]];
    float4 c1 [[color(1)]];
    float4 c2 [[color(2)]];
    float4 c3 [[color(3)]];
    float depth [[depth(any)]];
    uint stencil [[stencil]];
};

/* per sample ([[sample_id]]): host sample s = guest sample s */
fragment XeHrLoadOut xe_hr_load(float4 pos [[position]], uint sid [[sample_id]],
                                device const uint *edram [[buffer(0)]],
                                constant XeHrArgs &a [[buffer(1)]])
{
    uint x = uint(pos.x), y = uint(pos.y);
    XeHrLoadOut o;
    o.c0 = hr_ld_color(edram, a, 0u, x, y, sid);
    o.c1 = hr_ld_color(edram, a, 1u, x, y, sid);
    o.c2 = hr_ld_color(edram, a, 2u, x, y, sid);
    o.c3 = hr_ld_color(edram, a, 3u, x, y, sid);
    return o;
}

fragment XeHrLoadOutZ xe_hr_load_z(float4 pos [[position]], uint sid [[sample_id]],
                                   device const uint *edram [[buffer(0)]],
                                   constant XeHrArgs &a [[buffer(1)]])
{
    uint x = uint(pos.x), y = uint(pos.y);
    XeHrLoadOutZ o;
    o.c0 = hr_ld_color(edram, a, 0u, x, y, sid);
    o.c1 = hr_ld_color(edram, a, 1u, x, y, sid);
    o.c2 = hr_ld_color(edram, a, 2u, x, y, sid);
    o.c3 = hr_ld_color(edram, a, 3u, x, y, sid);
    o.depth = hr_ld_depth(edram, a, x, y, sid);
    o.stencil = edram[hr_daddr(a, x, y, sid)] & 0xffu;
    return o;
}

static inline void hr_st_color(device uint *edram, constant XeHrArgs &a,
                               uint x, uint y, uint s, float4 c)
{
    uint fmt = a.fmt[a.slot];
    bool wide = rt_wide(fmt);
    uint ad = hr_addr(a, a.base[a.slot], wide, x, y, s);
    uint2 v = rt_pack(fmt, c);
    edram[ad] = v.x;
    if (wide) {
        edram[(ad + 1u) % XE_EDRAM_WORDS] = v.y;
    }
}

static inline void hr_st_depth(device uint *edram, constant XeHrArgs &a,
                               uint x, uint y, uint s, float z, uint sv)
{
    uint ad = hr_daddr(a, x, y, s);
    z = clamp(isnan(z) ? 0.0f : z, 0.0f, 1.0f);
    uint q = a.dfloat ? f32_to_20e4(z) : min(uint(rint(z * 16777215.0f)), 0xffffffu);
    edram[ad] = (q << 8) | (sv & 0xffu);
}

/* store kernels: one thread per pixel of the rectangle, all samples */
kernel void xe_hr_store_c(uint2 gid [[thread_position_in_grid]],
                          texture2d<float, access::read> t [[texture(0)]],
                          device uint *edram [[buffer(0)]],
                          constant XeHrArgs &a [[buffer(1)]])
{
    uint x = uint(a.x0) + gid.x, y = uint(a.y0) + gid.y;
    if (int(x) >= a.x1 || int(y) >= a.y1) {
        return;
    }
    hr_st_color(edram, a, x, y, 0u, t.read(uint2(x, y)));
}

kernel void xe_hr_store_cms(uint2 gid [[thread_position_in_grid]],
                            texture2d_ms<float, access::read> t [[texture(0)]],
                            device uint *edram [[buffer(0)]],
                            constant XeHrArgs &a [[buffer(1)]])
{
    uint x = uint(a.x0) + gid.x, y = uint(a.y0) + gid.y;
    if (int(x) >= a.x1 || int(y) >= a.y1) {
        return;
    }
    for (uint s = 0u; s < t.get_num_samples(); s++) {
        hr_st_color(edram, a, x, y, s, t.read(uint2(x, y), s));
    }
}

kernel void xe_hr_store_z(uint2 gid [[thread_position_in_grid]],
                          depth2d<float, access::read> t [[texture(0)]],
                          texture2d<uint, access::read> sv [[texture(1)]],
                          device uint *edram [[buffer(0)]],
                          constant XeHrArgs &a [[buffer(1)]])
{
    uint x = uint(a.x0) + gid.x, y = uint(a.y0) + gid.y;
    if (int(x) >= a.x1 || int(y) >= a.y1) {
        return;
    }
    hr_st_depth(edram, a, x, y, 0u, t.read(uint2(x, y)), sv.read(uint2(x, y)).x);
}

kernel void xe_hr_store_zms(uint2 gid [[thread_position_in_grid]],
                            depth2d_ms<float, access::read> t [[texture(0)]],
                            texture2d_ms<uint, access::read> sv [[texture(1)]],
                            device uint *edram [[buffer(0)]],
                            constant XeHrArgs &a [[buffer(1)]])
{
    uint x = uint(a.x0) + gid.x, y = uint(a.y0) + gid.y;
    if (int(x) >= a.x1 || int(y) >= a.y1) {
        return;
    }
    for (uint s = 0u; s < t.get_num_samples(); s++) {
        hr_st_depth(edram, a, x, y, s, t.read(uint2(x, y), s), sv.read(uint2(x, y), s).x);
    }
}
#endif

/*
 * Xenos (Xbox 360 GPU) on Metal.
 *
 * Draws are recorded on the command-processor thread and executed in
 * batches: one compute pass runs the translated vertex shaders of every
 * pending draw into a post-transform buffer, then render passes rasterise
 * them with the host GPU while the translated pixel shaders do the render
 * backend's work on the emulated EDRAM (a raster-order-group buffer: exact
 * formats, blending, per-sample depth/stencil and MSAA).  Resolves and
 * clears are compute kernels writing straight into guest RAM, which the
 * GPU sees without a copy (unified memory).
 *
 * Synchronisation is conservative: xenos_metal_sync() is called by the
 * command processor before anything the guest CPU can observe (memory
 * writes, interrupts, the read pointer), so the guest never sees the GPU
 * "ahead" of the work it really finished.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */

#include "qemu/osdep.h"
#ifndef CGETENV
/* getenv() cached per call site: the hot GPU paths check debug switches */
#define CGETENV(n) ({ static const char *cge_v; static int cge_i; \
    if (!qatomic_read(&cge_i)) { cge_v = getenv(n); qatomic_set(&cge_i, 1); } cge_v; })
#endif

#include "qemu/log.h"
#include "qemu/thread.h"
#include "qemu/timer.h"
#include "qemu/atomic.h"
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#include <dlfcn.h>
#include "xenos_gpu.h"
#include "xenos_metal.h"
#include "xenos_translate.h"

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc23-extensions"
static const char common_msl[] = {
#embed "xenos_common.metal"
    , 0
};
#pragma clang diagnostic pop

/* must match XeDraw / XeResolveArgs in xenos_common.metal */
typedef struct XeDraw {
    uint32_t count, prim, index_mode, index_base, index_endian, index32;
    uint32_t ninterp, vtx_base, stride, rt_w, rt_h, corner_base;
    uint32_t dbg;
} XeDraw;

typedef struct XeResolveArgs {
    int32_t x0, y0, x1, y1;
    uint32_t copy, clear_color, clear_depth, pad;
} XeResolveArgs;

#define ST_WORDS        (1024 + 0xa00)      /* 0x2000-0x23ff, 0x4000-0x49ff */
#define ST_BYTES        (ST_WORDS * 4)
#define ST_RING         (512u << 20)
#define VTX_RING        (256u << 20)
#define IMM_RING        (16u << 20)
#define RT_SIZE         8192
#define TEX_BUDGET      (1536ull << 20)  /* host texture cache */

typedef struct XeUntile {
    uint32_t base, pitch, width, height, fmt, endian, tiled, pad;
} XeUntile;

/* a callback that runs once the GPU work before it has completed */
typedef struct XeAfter {
    void (*fn)(void *);
    void *opaque;
} XeAfter;

/* a guest texture's base level decoded into a host texture */
typedef struct TexEntry {
    XeUntile key;
    id<MTLTexture> tex;
    uint64_t batch;                 /* last batch it was checked for */
    uint32_t epoch;                 /* guest RAM write epoch at decode */
    uint32_t frame;                 /* xenos_metal_frame at decode */
    int64_t mip_us;                 /* host mip chain last generated */
    bool mip_pending;
    bool decoded;
} TexEntry;

/*
 * A guest pixel shader's Metal library, shared by all its pipeline variants.
 * Built on a worker thread; `done` is left when lib (or failed) is set.
 */
typedef struct PsLib {
    uint64_t code_key;              /* hash of the microcode (+ defines) */
    id<MTLLibrary> lib;
    XenosShaderInfo info;
    dispatch_group_t done;
    bool failed;
} PsLib;

/* a pipeline being built on a worker thread (state: 0 building, 1 ok, 2 failed) */
typedef struct ShaderJob {
    int state;
    id pso;
    dispatch_semaphore_t sig;               /* signalled when state != 0 */
} ShaderJob;

typedef struct PendingDraw {
    id<MTLComputePipelineState> vs;
    id<MTLRenderPipelineState> ps;
    id<MTLTexture> tex[16];
    id<MTLSamplerState> smp[16];
    unsigned ntex;
    XeDraw d;
    uint32_t st_off, imm_off, nverts, nsamp;
    MTLScissorRect sc;
    bool clamp_depth;
    /*
     * Render targets (both paths: the ROV path uses them for EDRAM
     * ownership).  cfmt[k] is slot k's RB_COLOR_INFO format or 0xff when
     * the draw doesn't write slot k; zused: depth (or stencil) accessed.
     */
    uint8_t cfmt[4];
    uint16_t cbase[4];
    uint16_t zbase;
    bool zused, zfloat;
    uint8_t ms;
    uint32_t pitch;
    /* host render target path */
    bool hr;
    struct PsLib *pl;
    uint32_t fcv[14];
    uint32_t dc;                    /* RB_DEPTHCONTROL */
    uint32_t srm;                   /* RB_STENCILREFMASK (front) */
    uint32_t srmb;                  /* RB_STENCILREFMASK_BF */
    bool cw_front;                  /* PA_SU_SC_MODE_CNTL face: CW is front */
    float blend[4];                 /* RB_BLEND_RED..ALPHA */
    float zbias, zslope;
    bool vs_only;                   /* memory export only: no rasterization */
} PendingDraw;

static struct {
    bool on;
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    id<MTLBuffer> ram, edram, st, vtx, imm;
    id<MTLTexture> edram_tex;               /* R32Uint view of edram */
    id<MTLLibrary> base;
    id<MTLFunction> asm_vs;
    id<MTLComputePipelineState> resolve, clear, untile, memwrite;
    GArray *post;                           /* (addr, value) GPU-timeline writes */
    GArray *after;                          /* XeAfter: run when the next batch completes */
    bool vs_commit;                         /* committing a batch's vertex work */
    GHashTable *tex_cache;                  /* XeUntile -> TexEntry */
    GHashTable *smp_cache;                  /* descriptor bits -> sampler */
    GArray *decodes;                        /* TexEntry * to decode */
    uint64_t batch, tex_bytes, tex_decodes;
    MTLCompileOptions *opts;
    GHashTable *vs_cache, *ps_cache;        /* key -> pipeline */
    GHashTable *vs_jobs, *ps_jobs, *ps_libs;    /* builds in flight; libraries */
    dispatch_queue_t sq;                    /* shader build workers */
    dispatch_semaphore_t sq_slots;          /* concurrent builds */
    bool async_shaders;                     /* skip draws until built */
    int64_t shader_wait_ns;                 /* async: wait this long first */
    bool shader_must_wait;                  /* this draw: never skip it */
    char *cache_dir;                        /* on-disk pipeline cache */
    uint64_t arch_hits, arch_misses, arch_fail, skipped_draws;
    int64_t stall_ns;                       /* CP waiting for a build */
    uint32_t st_used, vtx_used, imm_used;   /* ring fill (bytes) */
    uint32_t last_st;                       /* offset of the last snapshot */
    bool have_last_st;
    PendingDraw *pend;
    unsigned npend, cap;
    id<MTLCommandBuffer> cmd;               /* being recorded */
    id<MTLCommandBuffer> inflight;          /* last committed */
    uint64_t draws, flushes, syncs, compiles, sw_draws;
    int64_t compile_ns, wait_ns, gpu_ns, gpu_vs_ns;
    int64_t pso_ns;                         /* pipeline creation (backend) */
    int64_t busy_ns;                        /* union of GPU busy spans */
    double busy_end;
    uint64_t cbs;                           /* command buffers completed */
    uint64_t pso_builds;                    /* specialised pipelines built */
    /*
     * CP timeline writes made by the CPU once the command buffer committed
     * last before them completes (see post_writes_cpu).  Tags are commit
     * sequence numbers; done_seq is the newest completed one.
     */
    pthread_mutex_t dlock;
    GArray *deferred;                       /* DeferredWrite */
    uint64_t commit_seq, done_seq;
    uint64_t cpu_posts;
    GHashTable *mx_cache;                   /* shader hash -> XenosMemExport */
    bool mx_draw;                           /* this draw exports to memory */
    uint64_t mx_draws;
} m;

typedef struct DeferredWrite {
    uint64_t seq;
    uint32_t addr, val;
} DeferredWrite;

static inline void ram_store_le(uint32_t addr, uint32_t le_value)
{
    if (addr + 4 <= m.ram.length) {
        qatomic_store_release((uint32_t *)((uint8_t *)m.ram.contents + addr),
                              le_value);
    }
}

/* command buffer seq completed: make the writes that waited for it */
static void deferred_done(uint64_t seq)
{
    pthread_mutex_lock(&m.dlock);
    if (seq > m.done_seq) {
        m.done_seq = seq;
    }
    unsigned k = 0;
    for (unsigned i = 0; i < m.deferred->len; i++) {
        DeferredWrite *w = &g_array_index(m.deferred, DeferredWrite, i);
        if (w->seq <= m.done_seq) {
            ram_store_le(w->addr, w->val);
        } else {
            g_array_index(m.deferred, DeferredWrite, k++) = *w;
        }
    }
    g_array_set_size(m.deferred, k);
    pthread_mutex_unlock(&m.dlock);
}

unsigned xenos_metal_framelog;
int xenos_metal_vsconc = 1;

/* X360_FRAMELOG=first,count: describe draws/resolves first..first+count */
static bool frame_log(void)
{
    static long first = -1, cnt;
    static uint64_t n;
    if (first < 0) {
        const char *e = getenv("X360_FRAMELOG");
        first = e ? strtol(e, NULL, 10) : 0;
        cnt = e && strchr(e, ',') ? strtol(strchr(e, ',') + 1, NULL, 10) : 0;
    }
    n++;
    if (xenos_metal_framelog) {             /* X360_CTL framelog=N: next N */
        xenos_metal_framelog--;
        return true;
    }
    return cnt && n >= (uint64_t)first && n < (uint64_t)(first + cnt);
}

static void log_textures(XenosGPU *g)
{
    /* every texture slot the pixel shader fetches (tfetch const index) */
    uint32_t seen = 0;
    for (unsigned i = 0; i + 2 < g->ps_size; i += 3) {
        const uint32_t *w = &g->ps[i];
        if ((w[0] & 0x1f) == 1 && ((w[0] >> 19) & 1) == 0) {
            seen |= 1u << ((w[0] >> 20) & 0x1f);
        }
    }
    for (int sl = 0; sl < 32; sl++) {
        if (!(seen >> sl & 1)) {
            continue;
        }
        const uint32_t *f = &g->regs[0x4800 + sl * 6];
        fprintf(stderr, "   t%d base %08x fmt %u %ux%u pitch %u tiled %u dim %u sw %03x sign %02x\n",
                sl, f[1] & 0xfffff000, f[1] & 0x3f, (f[2] & 0x1fff) + 1,
                ((f[2] >> 13) & 0x1fff) + 1, ((f[0] >> 22) & 0x1ff) * 32, f[0] >> 31,
                (f[5] >> 9) & 3, (f[3] >> 1) & 0xfff, (f[0] >> 2) & 0xff);
    }
}

static bool mtl_log(void)
{
    static int v = -1;
    if (v < 0) {
        v = getenv("X360_MTLLOG") != NULL;
    }
    return v;
}

/* ------------------------------------------------------------------ */
/* shaders                                                             */

static uint64_t hash_code(const uint32_t *c, unsigned n, uint64_t seed)
{
    uint64_t h = 1469598103934665603ull ^ seed;
    for (unsigned i = 0; i < n; i++) {
        h = (h ^ c[i]) * 1099511628211ull;
    }
    return h ^ n;
}

static id<MTLLibrary> compile_defs(const char *define, const uint32_t *code,
                                   unsigned n, bool pixel, XenosShaderInfo *info,
                                   const char *rt_defs);

static id<MTLLibrary> compile(const char *define, const uint32_t *code,
                              unsigned n, bool pixel, XenosShaderInfo *info)
{
    return compile_defs(define, code, n, pixel, info, xenos_metal_defs);
}

/* thread-safe: also runs on the shader workers (rt_defs: X360_CTL defs=) */
static id<MTLLibrary> compile_defs(const char *define, const uint32_t *code,
                                   unsigned n, bool pixel, XenosShaderInfo *info,
                                   const char *rt_defs)
{
    int64_t t0 = get_clock();
    char *body = code ? xenos_msl_translate(code, n, pixel, info) : g_strdup("");
    GString *defs = g_string_new(NULL);
    const char *only = getenv("X360_MTLDEFS_PS");
    bool match = !only;             /* X360_MTLDEFS_PS: hash[,hash...] */
    if (only && code) {
        char hs[9];
        snprintf(hs, sizeof(hs), "%08x", (uint32_t)hash_code(code, n, 0));
        match = strstr(only, hs) != NULL;
    }
    if (getenv("X360_MTLDEFS") && match) {      /* debugging: extra defines */
        char **v = g_strsplit(getenv("X360_MTLDEFS"), ",", -1);
        for (char **d = v; *d; d++) {
            g_string_append_printf(defs, "#define %s 1\n", *d);
        }
        g_strfreev(v);
    }
    if (rt_defs[0]) {
        char **v = g_strsplit(rt_defs, ",", -1);
        for (char **d = v; *d; d++) {
            if (**d) {
                g_string_append_printf(defs, "#define %s 1\n", *d);
            }
        }
        g_strfreev(v);
    }
    if (pixel && strstr(body, "io.written |= 65536u")) {
        g_string_append(defs, "#define XE_PS_ZEXPORT 1\n");   /* oDepth */
    }
    if (pixel && strstr(body, "io.killed = true")) {
        g_string_append(defs, "#define XE_PS_KILLS 1\n");     /* see xe_ps_hr */
    }
    if (strstr(body, "xe_memexport(")) {
        g_string_append(defs, "#define XE_MEMEXPORT 1\n");    /* writes RAM */
    }
    NSString *src = [NSString stringWithFormat:@"#define %s 1\n%s%s\n%s",
                     define, defs->str, common_msl, body];
    g_string_free(defs, true);
    if (getenv("X360_MSLDUMP") && code) {      /* debugging: keep sources */
        char path[512];
        snprintf(path, sizeof(path), "%s/%s_%08x.metal", getenv("X360_MSLDUMP"),
                 pixel ? "ps" : "vs", (uint32_t)hash_code(code, n, 0));
        FILE *df = fopen(path, "w");
        if (df) {
            fputs(body, df);
            fclose(df);
        }
    }
    NSError *err = nil;
    id<MTLLibrary> lib = [m.dev newLibraryWithSource:src options:m.opts
                                                error:&err];
    if (!lib) {
        fprintf(stderr, "xenos-metal: shader compile failed: %s\n",
                err.localizedDescription.UTF8String);
        if (mtl_log()) {
            fprintf(stderr, "%s\n", body);
        }
    }
    g_free(body);
    qatomic_inc(&m.compiles);
    qatomic_add(&m.compile_ns, get_clock() - t0);
    return lib;
}

/* ------------------------------------------------------------------ */
/* persistent pipeline cache (MTLBinaryArchive)                        */

/*
 * Each pipeline (the GPU-specific back end of a specialised shader) is
 * saved as its own small binary archive, named by a hash of the guest
 * shader, the render-backend state it is specialised for and any extra
 * defines, and looked up there before compiling: a shader the game used on
 * an earlier run costs no back-end compile.  One file per pipeline, because
 * one pipeline that can't be archived (Metal refuses some whose fragment
 * stage compiles to nothing) made saving a shared archive fail as a whole.
 * The directory name carries a hash of the shared shader source, so a
 * rebuilt emulator with different shader code starts afresh (older
 * directories are deleted).  X360_SHADER_CACHE=<dir> picks the directory,
 * =0 turns the cache off.
 */
static void archive_open(void)
{
    const char *e = getenv("X360_SHADER_CACHE");
    char *dir;

    if (e && !strcmp(e, "0")) {
        return;
    }
    if (e) {
        dir = g_strdup(e);
    } else {
        char *base = g_build_filename(g_get_home_dir(), "Library", "Caches",
                                      "x360-qemu", NULL);
        char *name = g_strdup_printf("pipelines-%016" PRIx64,
                                     hash_code((const uint32_t *)common_msl,
                                               sizeof(common_msl) / 4,
                                               0x41524348 + XENOS_TRANSLATE_VERSION));
        g_mkdir_with_parents(base, 0755);
        GDir *d = g_dir_open(base, 0, NULL);  /* drop other shader versions */
        const char *f;
        while (d && (f = g_dir_read_name(d))) {
            if ((g_str_has_prefix(f, "pipelines-") || g_str_has_prefix(f, "xenos-pipelines-")) &&
                strcmp(f, name)) {
                char *old = g_build_filename(base, f, NULL);
                char *cmd = g_strdup_printf("rm -rf '%s'", old);
                if (system(cmd)) {
                    /* best effort */
                }
                g_free(cmd);
                g_free(old);
            }
        }
        if (d) {
            g_dir_close(d);
        }
        dir = g_build_filename(base, name, NULL);
        g_free(base);
        g_free(name);
    }
    g_mkdir_with_parents(dir, 0755);
    m.cache_dir = dir;
    if (mtl_log() || CGETENV("X360_PERF")) {
        fprintf(stderr, "xenos-metal: shader cache %s\n", dir);
    }
}

static id<MTLBinaryArchive> archive_load(const char *path)
{
    MTLBinaryArchiveDescriptor *ad = [MTLBinaryArchiveDescriptor new];
    NSError *err = nil;
    id<MTLBinaryArchive> a = nil;
    if (path) {
        ad.url = [NSURL fileURLWithPath:@(path)];
    }
    a = [m.dev newBinaryArchiveWithDescriptor:ad error:&err];
    [ad release];
    return a;
}

static void archive_store(id<MTLBinaryArchive> a, const char *path)
{
    char *tmp = g_strdup_printf("%s.%d.tmp", path, (int)getpid());
    NSError *err = nil;
    if ([a serializeToURL:[NSURL fileURLWithPath:@(tmp)] error:&err]) {
        rename(tmp, path);
    } else {
        unlink(tmp);
        qatomic_inc(&m.arch_fail);
        if (mtl_log()) {
            fprintf(stderr, "xenos-metal: not cached %s: %s\n", path,
                    err.localizedDescription.UTF8String);
        }
    }
    g_free(tmp);
}

static char *archive_path(char kind, uint64_t key)
{
    return m.cache_dir ? g_strdup_printf("%s/%c%016" PRIx64 ".bin", m.cache_dir,
                                         kind, key) : NULL;
}

static id<MTLRenderPipelineState> make_render_pso(MTLRenderPipelineDescriptor *d,
                                                  uint64_t pkey)
{
    NSError *err = nil;
    id<MTLRenderPipelineState> p = nil;
    int64_t t0 = get_clock();
    char *path = archive_path('p', pkey);

    if (path && g_file_test(path, G_FILE_TEST_EXISTS)) {
        id<MTLBinaryArchive> a = archive_load(path);
        if (a) {
            d.binaryArchives = @[a];
            p = [m.dev newRenderPipelineStateWithDescriptor:d
                    options:MTLPipelineOptionFailOnBinaryArchiveMiss
                    reflection:nil error:&err];
            d.binaryArchives = nil;
            [a release];
        }
        if (p) {
            qatomic_inc(&m.arch_hits);
            goto out;
        }
        err = nil;
    }
    p = [m.dev newRenderPipelineStateWithDescriptor:d error:&err];
    if (!p) {
        fprintf(stderr, "xenos-metal: pipeline failed: %s\n",
                err.localizedDescription.UTF8String);
    } else if (path) {
        qatomic_inc(&m.arch_misses);
        id<MTLBinaryArchive> a = archive_load(NULL);
        if (a && [a addRenderPipelineFunctionsWithDescriptor:d error:&err]) {
            archive_store(a, path);
        }
        [a release];
    }
out:
    g_free(path);
    qatomic_add(&m.pso_ns, get_clock() - t0);
    return p;
}

static id<MTLComputePipelineState> make_compute_pso(id<MTLFunction> f, uint64_t pkey)
{
    MTLComputePipelineDescriptor *d = [MTLComputePipelineDescriptor new];
    NSError *err = nil;
    id<MTLComputePipelineState> p = nil;
    int64_t t0 = get_clock();
    char *path = archive_path('v', pkey);

    d.computeFunction = f;
    if (path && g_file_test(path, G_FILE_TEST_EXISTS)) {
        id<MTLBinaryArchive> a = archive_load(path);
        if (a) {
            d.binaryArchives = @[a];
            p = [m.dev newComputePipelineStateWithDescriptor:d
                    options:MTLPipelineOptionFailOnBinaryArchiveMiss
                    reflection:nil error:&err];
            d.binaryArchives = nil;
            [a release];
        }
        if (p) {
            qatomic_inc(&m.arch_hits);
            goto out;
        }
        err = nil;
    }
    p = [m.dev newComputePipelineStateWithDescriptor:d options:0
                                          reflection:nil error:&err];
    if (p && path) {
        qatomic_inc(&m.arch_misses);
        id<MTLBinaryArchive> a = archive_load(NULL);
        if (a && [a addComputePipelineFunctionsWithDescriptor:d error:&err]) {
            archive_store(a, path);
        }
        [a release];
    }
out:
    [d release];
    g_free(path);
    qatomic_add(&m.pso_ns, get_clock() - t0);
    return p;
}

/* ------------------------------------------------------------------ */
/* async builds                                                        */

/*
 * Pipelines are built on worker threads (X360_SHADER_THREADS at a time,
 * default 4), several in parallel, instead of one after another on the
 * command processor thread.  With async shaders on (default;
 * X360_ASYNC_SHADERS=0 waits instead), a draw whose pipeline is still being
 * built is skipped, so things can be missing for a few frames when new
 * shaders first appear.
 */
static void job_finish(ShaderJob *j, id pso)
{
    j->pso = pso;
    qatomic_store_release(&j->state, pso ? 1 : 2);
    dispatch_semaphore_signal(j->sig);
}

/* CP thread: the finished pipeline, nil if failed or (pending) still building */
extern uint32_t xenos_metal_frame;

/*
 * Until the guest has shown a few frames, build shaders synchronously:
 * skipping the boot screens' draws while the cold Metal compiler works can
 * make the guest kernel halt.
 */
static bool shader_sync_now(void)
{
    return !m.async_shaders || qatomic_read(&xenos_metal_frame) < 30;
}

static id job_poll(GHashTable *jobs, GHashTable *cache, uint64_t key,
                   ShaderJob *j, bool *pending)
{
    int st = qatomic_load_acquire(&j->state);
    if (st == 0 && (shader_sync_now() || m.shader_must_wait)) {
        int64_t t0 = get_clock();
        dispatch_semaphore_wait(j->sig, DISPATCH_TIME_FOREVER);
        dispatch_semaphore_signal(j->sig);
        m.stall_ns += get_clock() - t0;
        st = qatomic_load_acquire(&j->state);
    }
    if (st == 0 && m.shader_wait_ns) {
        /*
         * Async: give it a moment first (a pipeline from the on-disk cache
         * takes a few ms), so cached shaders don't pop in a frame late.
         */
        int64_t t0 = get_clock();
        if (!dispatch_semaphore_wait(j->sig,
                                     dispatch_time(DISPATCH_TIME_NOW, m.shader_wait_ns))) {
            dispatch_semaphore_signal(j->sig);
        }
        m.stall_ns += get_clock() - t0;
        st = qatomic_load_acquire(&j->state);
    }
    if (st == 0) {
        *pending = true;
        return nil;
    }
    id p = j->pso;
    if (p) {
        uint64_t *k = g_new(uint64_t, 1);
        *k = key;
        g_hash_table_insert(cache, k, p);
    }
    g_hash_table_remove(jobs, &key);        /* frees j (a failed one is retried) */
    return p;
}

static void job_free(gpointer p)
{
    ShaderJob *j = p;
    dispatch_release(j->sig);
    g_free(j);
}

static id<MTLComputePipelineState> get_vs(XenosGPU *g, bool *pending)
{
    uint64_t key = hash_code(g->vs, g->vs_size, 0x5653 + ((uint64_t)xenos_metal_defs_gen << 32));
    id<MTLComputePipelineState> p = g_hash_table_lookup(m.vs_cache, &key);
    if (p) {
        return p;
    }
    ShaderJob *j = g_hash_table_lookup(m.vs_jobs, &key);
    if (!j) {
        j = g_new0(ShaderJob, 1);
        j->sig = dispatch_semaphore_create(0);
        uint64_t *k = g_new(uint64_t, 1);
        *k = key;
        g_hash_table_insert(m.vs_jobs, k, j);
        uint32_t *code = g_memdup2(g->vs, g->vs_size * 4);
        unsigned n = g->vs_size;
        char *defs = g_strdup(xenos_metal_defs);
        uint64_t pkey = hash_code(code, n, 0x5653 ^ g_str_hash(defs));
        dispatch_async(m.sq, ^{
            @autoreleasepool {
                dispatch_semaphore_wait(m.sq_slots, DISPATCH_TIME_FOREVER);
                id<MTLComputePipelineState> ps_ = nil;
                id<MTLLibrary> lib = compile_defs("XE_VS", code, n, false, NULL, defs);
                if (lib) {
                    id<MTLFunction> f = [lib newFunctionWithName:@"xe_vs"];
                    ps_ = make_compute_pso(f, pkey);
                    [f release];
                    [lib release];
                }
                dispatch_semaphore_signal(m.sq_slots);
                g_free(code);
                g_free(defs);
                job_finish(j, ps_);
            }
        });
    }
    return job_poll(m.vs_jobs, m.vs_cache, key, j, pending);
}

/* the library of the current pixel shader (built on a worker if new) */
static PsLib *ps_lib(XenosGPU *g)
{
    uint64_t lkey = hash_code(g->ps, g->ps_size, 0x4c4942 + ((uint64_t)xenos_metal_defs_gen << 32));
    PsLib *pl = g_hash_table_lookup(m.ps_libs, &lkey);
    if (pl) {
        return pl;
    }
    pl = g_new0(PsLib, 1);
    pl->code_key = lkey;
    pl->done = dispatch_group_create();
    uint64_t *k = g_new(uint64_t, 1);
    *k = lkey;
    g_hash_table_insert(m.ps_libs, k, pl);
    uint32_t *code = g_memdup2(g->ps, g->ps_size * 4);
    unsigned n = g->ps_size;
    char *defs = g_strdup(xenos_metal_defs);
    dispatch_group_async(pl->done, m.sq, ^{
        @autoreleasepool {
            dispatch_semaphore_wait(m.sq_slots, DISPATCH_TIME_FOREVER);
            pl->lib = compile_defs("XE_PS", code, n, true, &pl->info, defs);
            pl->failed = !pl->lib;
            dispatch_semaphore_signal(m.sq_slots);
            g_free(code);
            g_free(defs);
        }
    });
    return pl;
}

static id<MTLRenderPipelineState> get_ps(XenosGPU *g, unsigned nsamp,
                                         const XenosShaderInfo **info,
                                         bool *pending)
{
    /* render-backend registers baked in as function constants (xe_fc_*) */
    static const uint16_t fc_regs[14] = {
        0x2000, 0x2001, 0x2003, 0x2004, 0x2005, 0x2104, 0x2201, 0x2209,
        0x220a, 0x220b, 0x2202, 0x2200, 0x2002, 0x2208,
    };
    static int spec = -1;
    if (spec < 0) {
        spec = !getenv("X360_MTL_NOSPEC");
    }
    uint32_t fcv[14];
    for (unsigned i = 0; i < 14; i++) {
        fcv[i] = spec ? g->regs[fc_regs[i]] : 0;
    }
    PsLib *pl = ps_lib(g);
    *info = &pl->info;          /* valid once a pipeline from it exists */
    uint64_t key = hash_code(g->ps, g->ps_size, 0x5053 + nsamp + ((uint64_t)xenos_metal_defs_gen << 32));
    key = hash_code(fcv, 14, key);
    id<MTLRenderPipelineState> p = g_hash_table_lookup(m.ps_cache, &key);
    if (p) {
        return p;
    }
    ShaderJob *j = g_hash_table_lookup(m.ps_jobs, &key);
    if (!j) {
        j = g_new0(ShaderJob, 1);
        j->sig = dispatch_semaphore_create(0);
        uint64_t *k = g_new(uint64_t, 1);
        *k = key;
        g_hash_table_insert(m.ps_jobs, k, j);
        uint32_t *fc = g_memdup2(fcv, sizeof(fcv));
        bool on = spec;
        uint64_t pkey = hash_code(fcv, 14, hash_code(g->ps, g->ps_size,
                                  (0x5053 + nsamp + on) ^ g_str_hash(xenos_metal_defs)));
        qatomic_inc(&m.pso_builds);
        dispatch_async(m.sq, ^{
            @autoreleasepool {
                /* the library first (not holding a slot while waiting) */
                dispatch_group_wait(pl->done, DISPATCH_TIME_FOREVER);
                id<MTLRenderPipelineState> ps_ = nil;
                if (!pl->failed) {
                    dispatch_semaphore_wait(m.sq_slots, DISPATCH_TIME_FOREVER);
                    MTLFunctionConstantValues *cv = [MTLFunctionConstantValues new];
                    bool on_ = on;
                    [cv setConstantValue:&on_ type:MTLDataTypeBool atIndex:0];
                    for (unsigned i = 0; i < 14; i++) {
                        [cv setConstantValue:&fc[i] type:MTLDataTypeUInt atIndex:1 + i];
                    }
                    int64_t t0 = get_clock();
                    NSError *ferr = nil;
                    id<MTLFunction> f = [pl->lib newFunctionWithName:@"xe_ps"
                                                      constantValues:cv error:&ferr];
                    [cv release];
                    qatomic_add(&m.compile_ns, get_clock() - t0);
                    if (!f) {
                        fprintf(stderr, "xenos-metal: specialising xe_ps failed: %s\n",
                                ferr.localizedDescription.UTF8String);
                    } else {
                        MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
                        d.vertexFunction = m.asm_vs;
                        d.fragmentFunction = f;
                        d.rasterSampleCount = nsamp;
                        d.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
                        ps_ = make_render_pso(d, pkey);
                        [d release];
                        [f release];
                    }
                    dispatch_semaphore_signal(m.sq_slots);
                }
                g_free(fc);
                job_finish(j, ps_);
            }
        });
    }
    return job_poll(m.ps_jobs, m.ps_cache, key, j, pending);
}

/* ------------------------------------------------------------------ */
/* rings                                                               */

static void reset_rings(void)
{
    m.st_used = m.vtx_used = m.imm_used = 0;
    m.have_last_st = false;
}

/* register snapshot for the next GPU operation (deduplicated) */
static uint32_t snapshot(XenosGPU *g)
{
    /*
     * The ring is write-combined: compare against a cached host copy of
     * the last snapshot instead of reading it back (that read was a
     * large share of the command processor's time per draw).
     */
    static uint32_t last_copy[ST_WORDS];
    uint8_t *base = m.st.contents;
    uint32_t *tmp;

    if (m.have_last_st &&
        !memcmp(last_copy, &g->regs[0x2000], 1024 * 4) &&
        !memcmp(last_copy + 1024, &g->regs[0x4000], 0xa00 * 4)) {
        return m.last_st;
    }
    memcpy(last_copy, &g->regs[0x2000], 1024 * 4);
    memcpy(last_copy + 1024, &g->regs[0x4000], 0xa00 * 4);
    uint32_t off = m.st_used;
    m.st_used += (ST_BYTES + 255) & ~255u;
    tmp = (uint32_t *)(base + off);
    memcpy(tmp, last_copy, ST_BYTES);
    m.last_st = off;
    m.have_last_st = true;
    return off;
}

/* ------------------------------------------------------------------ */
/* command buffers                                                     */

static id<MTLCommandBuffer> cmdbuf(void)
{
    if (!m.cmd) {
        m.cmd = [[m.q commandBufferWithUnretainedReferences] retain];
    }
    return m.cmd;
}

static char cmd_label[256];

/* commits per source line (perf line "commits L:n"), to find tiny ones */
static uint64_t commit_sites[4096];

static void commit_at(int line)
{
    if (!m.cmd) {
        return;
    }
    commit_sites[line & 4095]++;
    if (!m.vs_commit && m.after->len) {
        /* deferred xenos_metal_after() callbacks ride on this batch */
        unsigned n = m.after->len;
        XeAfter *cbs = g_memdup2(m.after->data, n * sizeof(XeAfter));
        g_array_set_size(m.after, 0);
        [m.cmd addCompletedHandler:^(id<MTLCommandBuffer> c) {
            for (unsigned i = 0; i < n; i++) {
                cbs[i].fn(cbs[i].opaque);
            }
            g_free(cbs);
        }];
    }
    bool prof = (xenos_metal_prof || CGETENV("X360_MTLPROF"));
    char *label = prof ? g_strdup(cmd_label) : NULL;
    cmd_label[0] = 0;
    bool is_vs = m.vs_commit;
    [m.cmd addCompletedHandler:^(id<MTLCommandBuffer> cb) {
        if (cb.status == MTLCommandBufferStatusError) {
            static int nerr;
            if (nerr++ < 20) {
                fprintf(stderr, "xenos-metal: command buffer failed: %s (%s)\n",
                        cb.error.localizedDescription.UTF8String,
                        label ? label : "");
            }
        }
        double t = cb.GPUEndTime - cb.GPUStartTime;
        qatomic_add(&m.gpu_ns, (int64_t)(t * 1e9));
        if (is_vs) {
            qatomic_add(&m.gpu_vs_ns, (int64_t)(t * 1e9));
        }
        {   /* completion handlers run serially: track the busy union */
            double st = MAX(cb.GPUStartTime, m.busy_end);
            if (cb.GPUEndTime > st) {
                m.busy_ns += (int64_t)((cb.GPUEndTime - st) * 1e9);
            }
            m.busy_end = MAX(m.busy_end, cb.GPUEndTime);
            m.cbs++;
        }
        if (label) {
            fprintf(stderr, "prof %.3f ms %s\n", t * 1e3, label);
            g_free(label);
        }
    }];
    {
        uint64_t seq = ++m.commit_seq;
        [m.cmd addCompletedHandler:^(id<MTLCommandBuffer> c) {
            deferred_done(seq);
        }];
    }
    [m.cmd commit];
    if (m.inflight) {
        [m.inflight release];
    }
    m.inflight = m.cmd;
    m.cmd = nil;
}

#define commit() commit_at(__LINE__)

static void set_sample_positions(MTLRenderPassDescriptor *rp, unsigned n)
{
    /* Xenos positions (Xenia draw_util.h), 1/16 px from the centre */
    static const int8_t p2[2][2] = { { -4, 4 }, { 4, -4 } };
    static const int8_t p4[4][2] = { { -2, -2 }, { 2, 2 }, { -6, 6 }, { 6, -6 } };
    MTLSamplePosition pos[4];
    for (unsigned i = 0; i < n; i++) {
        const int8_t *s = n == 2 ? p2[i] : p4[i];
        pos[i] = MTLSamplePositionMake((8 + s[0]) / 16.0f, (8 + s[1]) / 16.0f);
    }
    if (n > 1 && m.dev.programmableSamplePositionsSupported) {
        [rp setSamplePositions:pos count:n];
    }
}

/*
 * Memory writes the command processor makes on the GPU timeline (fences,
 * scratch registers, read pointer): they land after all earlier work.
 */
/* X360_TLADDR=<hex pa>: timeline of GPU-timeline writes to that word */
static uint32_t tl_addr(void)
{
    static int64_t a = -1;
    if (a < 0) {
        const char *e = getenv("X360_TLADDR");
        a = e ? (int64_t)(strtoull(e, NULL, 16) & 0x1ffffffc) : 0;
    }
    return (uint32_t)a;
}

static void emit_post_writes(id<MTLCommandBuffer> cb)
{
    if (!m.post->len) {
        return;
    }
    if (tl_addr()) {
        for (unsigned i = 0; i < m.post->len; i += 2) {
            if (g_array_index(m.post, uint32_t, i) == tl_addr()) {
                uint32_t v = g_array_index(m.post, uint32_t, i + 1);
                fprintf(stderr, "TL %" PRId64 " postemit %08x\n", get_clock() / 1000, v);
                [cb addCompletedHandler:^(id<MTLCommandBuffer> c) {
                    fprintf(stderr, "TL %" PRId64 " postdone %08x gpu %.2f-%.2f ms ago\n",
                            get_clock() / 1000, v,
                            (CACurrentMediaTime() - c.GPUStartTime) * 1e3,
                            (CACurrentMediaTime() - c.GPUEndTime) * 1e3);
                }];
            }
        }
    }
    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
    [ce setComputePipelineState:m.memwrite];
    [ce setBuffer:m.ram offset:0 atIndex:0];
    unsigned writes = m.post->len / 2;          /* (addr, value) pairs */
    for (unsigned i = 0; i < writes; i += 256) {
        uint32_t n = MIN(writes - i, 256u);
        [ce setBytes:&g_array_index(m.post, uint32_t, i * 2) length:n * 8 atIndex:1];
        [ce setBytes:&n length:4 atIndex:2];
        [ce dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    }
    [ce endEncoding];
    g_array_set_size(m.post, 0);
}

/* ------------------------------------------------------------------ */
/* host render targets                                                 */
/*
 * Draws that the hardware can do as-is (no stencil, formats with a host
 * equivalent) render into persistent host textures, one per EDRAM surface
 * (base tile, pitch, MSAA, format), with hardware depth test, blending and
 * MSAA instead of the per-sample EDRAM read-modify-write of xe_ps.
 *
 * EDRAM stays the reference for everything else (resolves, clears, the
 * ROV path).  A surface has a valid rectangle (its texture equals or is
 * newer than EDRAM there) and a dirty rectangle (newer than EDRAM).  Before
 * anything reads an EDRAM range, dirty surfaces overlapping it are stored
 * back; before anything writes one, overlapping surfaces are stored and
 * then invalidated.  A surface is loaded from EDRAM only where it is not
 * valid, so a game that keeps drawing to the same targets never round-trips
 * through EDRAM (and its depth values keep full precision, which equal /
 * less-equal tests of multi-pass rendering rely on).
 *
 * X360_HOSTRT=0: everything through the ROV path.
 */

/* must match XeHrArgs in xenos_common.metal */
typedef struct XeHrArgs {
    uint32_t base[4], fmt[4];
    uint32_t dbase, dfloat, dused, pitch, ms;
    int32_t x0, y0, x1, y1;
    uint32_t slot;
    int32_t dround;
} XeHrArgs;

typedef struct HrRect {
    int x0, y0, x1, y1;
} HrRect;

static inline bool hr_empty(HrRect r)
{
    return r.x1 <= r.x0 || r.y1 <= r.y0;
}

static inline bool hr_contains(HrRect a, HrRect b)
{
    return hr_empty(b) || (!hr_empty(a) && a.x0 <= b.x0 && a.y0 <= b.y0 &&
                           a.x1 >= b.x1 && a.y1 >= b.y1);
}

static inline HrRect hr_union(HrRect a, HrRect b)
{
    if (hr_empty(a)) {
        return b;
    }
    if (hr_empty(b)) {
        return a;
    }
    return (HrRect){ MIN(a.x0, b.x0), MIN(a.y0, b.y0),
                     MAX(a.x1, b.x1), MAX(a.y1, b.y1) };
}

#define HR_MAX_SURF 32
#define HR_DEPTH 0xfe                   /* HrSurf.fmt of a depth surface */

typedef struct HrSurf {
    bool used;
    uint16_t base;
    uint8_t fmt;                        /* guest colour format or HR_DEPTH */
    bool dfloat;
    uint8_t ms, nsamp;
    uint32_t pitch;
    id<MTLTexture> tex;
    id<MTLTexture> sview;               /* depth: X32_Stencil8 view */
    HrRect valid, dirty;
    /* pending clear: the next pass starts this attachment with a hardware
     * clear (valid is the cleared rectangle, EDRAM was cleared too) */
    bool pclear;
    MTLClearColor pc;
    double pz;
    uint32_t pst;
    uint64_t lru;
} HrSurf;

/* X360_HOSTRT_LOG=pitch: log passes / stores / drops for that pitch */
static int hr_log_pitch(void)
{
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("X360_HOSTRT_LOG");
        v = e ? atoi(e) : 0;
    }
    return v;
}

static struct {
    int on;
    HrSurf s[HR_MAX_SURF];
    uint64_t clock;
    id<MTLFunction> vs;
    id<MTLComputePipelineState> st_c, st_cms, st_z, st_zms;
    id<MTLComputePipelineState> rs_c, rs_cms, rs_z, rs_zms;    /* resolves */
    uint64_t tex_resolves, clear_drops, hw_clears;
    GHashTable *load_cache;             /* sig|which -> render PSO */
    GHashTable *load_jobs;
    GHashTable *ds_cache;               /* state bits -> depth-stencil state */
    GHashTable *ds_cache2;              /* GBytes (front, back bits) -> state */
    GHashTable *jobs, *cache;           /* draw pipelines */
    uint64_t draws, rov_draws, passes, loads, stores, evicts, skipped, alias_draws;
} hr;

/* host format of a guest colour format; Invalid = not supported here */
static MTLPixelFormat hr_pf(unsigned f)
{
    switch (f) {
    case 0: return MTLPixelFormatRGBA8Unorm;
    case 1: return MTLPixelFormatRGBA16Float;      /* gamma: kept linear */
    case 2: case 10: return MTLPixelFormatRGB10A2Unorm;
    case 3: case 12: return MTLPixelFormatRGBA16Float;
    case 6: return MTLPixelFormatRG16Float;
    case 7: return MTLPixelFormatRGBA16Float;
    case 14: return MTLPixelFormatR32Float;
    case 15: return MTLPixelFormatRG32Float;
    }
    return MTLPixelFormatInvalid;
}

static inline bool hr_wide(unsigned f)
{
    return f == 5 || f == 7 || f == 15;
}

/*
 * EDRAM tiles a surface's pixel rows [y0, y1) occupy: start tile and
 * count (the range wraps at 2048 like the EDRAM itself).
 */
static void hr_tiles(unsigned base, unsigned pitch, unsigned ms, bool wide,
                     int y0, int y1, unsigned *start, unsigned *len)
{
    unsigned sxn = ms >= 2 ? 2 : 1, syn = ms >= 1 ? 2 : 1;
    unsigned tiles_x = MAX((pitch * sxn + 79) / 80, 1u) * (wide ? 2 : 1);
    unsigned r0 = (unsigned)MAX(y0, 0) * syn / 16;
    unsigned r1 = ((unsigned)MAX(y1, 0) * syn + 15) / 16;
    *start = (base + r0 * tiles_x) % 2048;
    *len = MIN(MAX(r1, r0 + 1) - r0, 2048u) * tiles_x;
    if (*len > 2048) {
        *len = 2048;
    }
}

static bool hr_overlap(unsigned s0, unsigned l0, unsigned s1, unsigned l1)
{
    /* both ranges may wrap: compare in a doubled space */
    for (int a = 0; a < 2; a++) {
        for (int b = 0; b < 2; b++) {
            unsigned x0 = s0 + a * 2048, y0 = s1 + b * 2048;
            if (x0 < y0 + l1 && y0 < x0 + l0) {
                return true;
            }
        }
    }
    return false;
}

static void hr_surf_tiles(HrSurf *s, HrRect r, unsigned *start, unsigned *len)
{
    hr_tiles(s->base, s->pitch, s->ms,
             s->fmt != HR_DEPTH && hr_wide(s->fmt), r.y0, r.y1, start, len);
}

static void hr_args_for(HrSurf *s, XeHrArgs *a)
{
    memset(a, 0, sizeof(*a));
    for (int k = 0; k < 4; k++) {
        a->fmt[k] = 0xff;
    }
    a->pitch = s->pitch;
    a->ms = s->ms;
    if (s->fmt == HR_DEPTH) {
        a->dbase = s->base;
        a->dfloat = s->dfloat;
        a->dused = 1;
    } else {
        a->base[0] = s->base;
        a->fmt[0] = s->fmt;
        a->slot = 0;
    }
}

/* why stores happen (perf "storewhy"): set by the caller before hr_store */
enum { SW_OTHER, SW_ROV, SW_ALIAS, SW_RESOLVE, SW_CLEAR, SW_CLEARW, SW_GROW, SW_SYNC, SW_EVICT, SW_N };
static int hr_sw;
/* X360_CTL swlog=N: log the next N stores (why, surface, forcing access) */
unsigned xenos_metal_swlog;
static const char *const hr_swname[] = { "other", "rov", "alias", "resolve", "clear", "clearw", "grow", "sync", "evict" };
static uint64_t hr_swn[SW_N];

/* write the dirty part of s back to EDRAM (a compute pass in cb) */
static void hr_store(HrSurf *s)
{
    if (!s->used || hr_empty(s->dirty)) {
        return;
    }
    XeHrArgs a;
    hr_args_for(s, &a);
    a.x0 = s->dirty.x0; a.y0 = s->dirty.y0; a.x1 = s->dirty.x1; a.y1 = s->dirty.y1;
    bool z = s->fmt == HR_DEPTH, msaa = s->nsamp > 1;
    id<MTLComputeCommandEncoder> ce = [cmdbuf() computeCommandEncoder];
    [ce setComputePipelineState:z ? (msaa ? hr.st_zms : hr.st_z)
                                  : (msaa ? hr.st_cms : hr.st_c)];
    [ce setTexture:s->tex atIndex:0];
    if (z) {
        [ce setTexture:s->sview atIndex:1];
    }
    [ce setBuffer:m.edram offset:0 atIndex:0];
    [ce setBytes:&a length:sizeof(a) atIndex:1];
    [ce dispatchThreads:MTLSizeMake(a.x1 - a.x0, a.y1 - a.y0, 1)
        threadsPerThreadgroup:MTLSizeMake(16, 8, 1)];
    [ce endEncoding];
    if (hr_log_pitch() == (int)s->pitch) {
        fprintf(stderr, "hrlog store base %u fmt %u %d,%d-%d,%d\n", s->base, s->fmt,
                a.x0, a.y0, a.x1, a.y1);
    }
    s->dirty = (HrRect){ 0, 0, 0, 0 };
    if (xenos_metal_swlog) {
        xenos_metal_swlog--;
        fprintf(stderr, "swlog %s surf base %u pitch %u ms %u fmt %u valid %d,%d-%d,%d dirty %d,%d-%d,%d\n",
                hr_swname[hr_sw], s->base, s->pitch, s->ms, s->fmt, s->valid.x0, s->valid.y0,
                s->valid.x1, s->valid.y1, a.x0, a.y0, a.x1, a.y1);
    }
    hr.stores++;
    hr_swn[hr_sw]++;
    hr_sw = SW_OTHER;
}

/*
 * EDRAM tiles [start, start+len) are about to be read (write = false) or
 * written (write = true) by something other than `except`.
 */
static void hr_edram_access(unsigned start, unsigned len, bool write,
                            HrSurf *const *except, int nex)
{
    for (int i = 0; i < HR_MAX_SURF; i++) {
        HrSurf *s = &hr.s[i];
        bool skip = !s->used || hr_empty(s->valid);
        for (int e = 0; e < nex && !skip; e++) {
            skip = except[e] == s;
        }
        if (skip) {
            continue;
        }
        unsigned ss, sl;
        hr_surf_tiles(s, s->valid, &ss, &sl);
        if (!hr_overlap(start, len, ss, sl)) {
            continue;
        }
        int why = hr_sw;
        if (xenos_metal_swlog && !hr_empty(s->dirty)) {
            fprintf(stderr, "swlog access %s tiles %u+%u (surf tiles %u+%u)\n",
                    write ? "write" : "read", start, len, ss, sl);
        }
        hr_store(s);
        hr_sw = why;
        if (write) {
            if (hr_log_pitch() == (int)s->pitch) {
                fprintf(stderr, "hrlog drop base %u fmt %u (tiles %u+%u)\n", s->base,
                        s->fmt, start, len);
            }
            s->valid = (HrRect){ 0, 0, 0, 0 };
        }
    }
}

/* everything back in EDRAM (and nothing cached) */
static void hr_flush_all(bool invalidate)
{
    for (int i = 0; i < HR_MAX_SURF; i++) {
        hr_sw = SW_SYNC;
        hr_store(&hr.s[i]);
        if (invalidate) {
            hr.s[i].valid = (HrRect){ 0, 0, 0, 0 };
        }
    }
}

static void hr_release_later(id<MTLTexture> t)
{
    /* the texture may still be in use by recorded or in-flight work */
    [cmdbuf() addCompletedHandler:^(id<MTLCommandBuffer> c) {
        [t release];
    }];
}

static HrSurf *hr_surface(unsigned base, unsigned pitch, unsigned ms,
                          unsigned fmt, bool dfloat)
{
    unsigned nsamp = ms == 0 ? 1 : ms == 1 ? 2 : 4;
    HrSurf *free_ = NULL, *old = NULL;
    for (int i = 0; i < HR_MAX_SURF; i++) {
        HrSurf *s = &hr.s[i];
        if (!s->used) {
            free_ = free_ ? free_ : s;
            continue;
        }
        if (s->base == base && s->pitch == pitch && s->ms == ms && s->fmt == fmt &&
            (fmt != HR_DEPTH || s->dfloat == dfloat)) {
            s->lru = ++hr.clock;
            return s;
        }
        if (!old || s->lru < old->lru) {
            old = s;
        }
    }
    if (!free_) {
        hr_sw = SW_EVICT;
        hr_store(old);
        hr_release_later(old->tex);
        if (old->sview) {
            hr_release_later(old->sview);
        }
        old->used = false;
        free_ = old;
        hr.evicts++;
    }
    HrSurf *s = free_;
    memset(s, 0, sizeof(*s));
    unsigned sxn = ms >= 2 ? 2 : 1, syn = ms >= 1 ? 2 : 1;
    /* as tall as any draw's scissor can reach (xenos_metal_draw's clamp) */
    unsigned tiles_x = MAX((pitch * sxn + 79) / 80, 1u);
    unsigned rows = MIN(2048 / tiles_x * 16 / syn, 4096u);
    MTLTextureDescriptor *td = [MTLTextureDescriptor new];
    td.textureType = nsamp > 1 ? MTLTextureType2DMultisample : MTLTextureType2D;
    td.pixelFormat = fmt == HR_DEPTH ? MTLPixelFormatDepth32Float_Stencil8 : hr_pf(fmt);
    td.width = MAX(pitch, 1u);
    td.height = MAX(rows, 16u);
    td.sampleCount = nsamp;
    td.storageMode = MTLStorageModePrivate;
    td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead |
               (fmt == HR_DEPTH ? MTLTextureUsagePixelFormatView : 0);
    s->tex = [m.dev newTextureWithDescriptor:td];
    [td release];
    if (!s->tex) {
        return NULL;
    }
    if (fmt == HR_DEPTH) {
        s->sview = [s->tex newTextureViewWithPixelFormat:MTLPixelFormatX32_Stencil8];
    }
    s->used = true;
    s->base = base;
    s->pitch = pitch;
    s->ms = ms;
    s->nsamp = nsamp;
    s->fmt = fmt;
    s->dfloat = dfloat;
    s->lru = ++hr.clock;
    return s;
}

/* guest EDRAM words -> host values (as xenos_common.metal decodes them) */
static float hr_c_half(uint32_t h)
{
    uint32_t sg = (h >> 15) & 1, e = (h >> 10) & 0x1f, mt = h & 0x3ff;
    float v = e == 0 ? mt * 5.9604644775390625e-8f : ldexpf((float)(mt | 0x400), (int)e - 25);
    return sg ? -v : v;
}

static float hr_c_7e3(uint32_t f)
{
    f &= 0x3ff;
    if (!f) {
        return 0.0f;
    }
    uint32_t mant = f & 0x7f, ex = f >> 7;
    if (!ex) {
        uint32_t lz = __builtin_clz(mant) - 24;
        ex = 1 - lz;
        mant = (mant << lz) & 0x7f;
    }
    uint32_t b = ((ex + 124) << 23) | (mant << 16);
    float r;
    memcpy(&r, &b, 4);
    return r;
}

static float hr_c_20e4(uint32_t f)
{
    f &= 0xffffff;
    if (!f) {
        return 0.0f;
    }
    uint32_t mant = f & 0xfffff, ex = f >> 20;
    if (!ex) {
        uint32_t lz = __builtin_clz(mant) - 11;
        ex = 1 - lz;
        mant = (mant << lz) & 0xfffff;
    }
    uint32_t b = ((ex + 112) << 23) | (mant << 3);
    float r;
    memcpy(&r, &b, 4);
    return r;
}

static float hr_c_pwl(float g)
{
    g = isnan(g) ? 0.0f : fminf(fmaxf(g, 0.0f), 1.0f);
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
    l += truncf(l * scale);
    return l * (1.0f / 1023.0f);
}

/* rt_unpack on the CPU, for hardware clears (supported formats only) */
static MTLClearColor hr_c_unpack(unsigned fmt, uint32_t w0, uint32_t w1)
{
    float v[4] = { 0, 0, 0, 1 };
    float f0, f1;
    memcpy(&f0, &w0, 4);
    memcpy(&f1, &w1, 4);
    switch (fmt) {
    case 0: case 1:
        for (int i = 0; i < 4; i++) {
            v[i] = ((w0 >> (8 * i)) & 0xff) / 255.0f;
        }
        if (fmt == 1) {
            for (int i = 0; i < 3; i++) {
                v[i] = hr_c_pwl(v[i]);
            }
        }
        break;
    case 2: case 10:
        v[0] = (w0 & 0x3ff) / 1023.0f; v[1] = ((w0 >> 10) & 0x3ff) / 1023.0f;
        v[2] = ((w0 >> 20) & 0x3ff) / 1023.0f; v[3] = (w0 >> 30) / 3.0f;
        break;
    case 3: case 12:
        v[0] = hr_c_7e3(w0); v[1] = hr_c_7e3(w0 >> 10); v[2] = hr_c_7e3(w0 >> 20);
        v[3] = (w0 >> 30) / 3.0f;
        break;
    case 6:
        v[0] = hr_c_half(w0 & 0xffff); v[1] = hr_c_half(w0 >> 16); v[2] = 0;
        break;
    case 7:
        v[0] = hr_c_half(w0 & 0xffff); v[1] = hr_c_half(w0 >> 16);
        v[2] = hr_c_half(w1 & 0xffff); v[3] = hr_c_half(w1 >> 16);
        break;
    case 14:
        v[0] = f0; v[1] = 0; v[2] = 0;
        break;
    case 15:
        v[0] = f0; v[1] = f1; v[2] = 0;
        break;
    }
    return MTLClearColorMake(v[0], v[1], v[2], v[3]);
}

/* an existing surface with this key, or NULL */
static HrSurf *hr_find(unsigned base, unsigned pitch, unsigned ms, unsigned fmt,
                       bool dfloat)
{
    for (int i = 0; i < HR_MAX_SURF; i++) {
        HrSurf *s = &hr.s[i];
        if (s->used && s->base == base && s->pitch == pitch && s->ms == ms &&
            s->fmt == fmt && (fmt != HR_DEPTH || s->dfloat == dfloat)) {
            return s;
        }
    }
    return NULL;
}

/* signature of a pass's attachments: guest fmt per slot, depth, samples */
typedef struct HrSig {
    uint8_t cfmt[4];                    /* 0xff = none */
    uint8_t depth;                      /* depth attachment present */
    uint8_t nsamp;
} HrSig;

static uint64_t hr_sig_key(const HrSig *g)
{
    return (uint64_t)g->cfmt[0] | (uint64_t)g->cfmt[1] << 8 |
           (uint64_t)g->cfmt[2] << 16 | (uint64_t)g->cfmt[3] << 24 |
           (uint64_t)g->depth << 32 | (uint64_t)g->nsamp << 40;
}

static void hr_set_formats(MTLRenderPipelineDescriptor *d, const HrSig *g)
{
    for (int k = 0; k < 4; k++) {
        d.colorAttachments[k].pixelFormat =
            g->cfmt[k] == 0xff ? MTLPixelFormatInvalid : hr_pf(g->cfmt[k]);
    }
    d.depthAttachmentPixelFormat = g->depth ? MTLPixelFormatDepth32Float_Stencil8
                                            : MTLPixelFormatInvalid;
    d.stencilAttachmentPixelFormat = d.depthAttachmentPixelFormat;
    d.rasterSampleCount = g->nsamp;
}

/*
 * Load pipeline writing colour slot `which` (0-3) or depth (4).  Built on
 * the shader workers: compiling on the command processor thread took
 * hundreds of ms per pipeline with a cold Metal cache, long enough for
 * the guest kernel's GPU watchdog to halt the console at boot.
 */
static id<MTLRenderPipelineState> hr_load_pso(const HrSig *g, int which, bool *pending)
{
    uint64_t key = hr_sig_key(g) | (uint64_t)which << 48;
    id<MTLRenderPipelineState> p = g_hash_table_lookup(hr.load_cache, &key);
    if (p) {
        return p;
    }
    ShaderJob *j = g_hash_table_lookup(hr.load_jobs, &key);
    if (!j) {
        j = g_new0(ShaderJob, 1);
        j->sig = dispatch_semaphore_create(0);
        uint64_t *k = g_new(uint64_t, 1);
        *k = key;
        g_hash_table_insert(hr.load_jobs, k, j);
        HrSig sig = *g;
        dispatch_async(m.sq, ^{
            @autoreleasepool {
                dispatch_semaphore_wait(m.sq_slots, DISPATCH_TIME_FOREVER);
                MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
                d.vertexFunction = hr.vs;
                id<MTLFunction> f = [m.base newFunctionWithName:which == 4 ? @"xe_hr_load_z"
                                                                           : @"xe_hr_load"];
                d.fragmentFunction = f;
                hr_set_formats(d, &sig);
                for (int c = 0; c < 4; c++) {
                    d.colorAttachments[c].writeMask = c == which ? MTLColorWriteMaskAll
                                                                 : MTLColorWriteMaskNone;
                }
                NSError *err = nil;
                id<MTLRenderPipelineState> ps_ =
                    [m.dev newRenderPipelineStateWithDescriptor:d error:&err];
                if (!ps_) {
                    fprintf(stderr, "xenos-metal: host RT load pipeline failed: %s\n",
                            err.localizedDescription.UTF8String);
                }
                [f release];
                [d release];
                dispatch_semaphore_signal(m.sq_slots);
                job_finish(j, ps_);
            }
        });
    }
    return job_poll(hr.load_jobs, hr.load_cache, key, j, pending);
}

/*
 * Stencil state for hr_ds: 0 = untouched; HR_STENCIL_LOAD = write the
 * shader-exported value; else HR_STENCIL_ON | func | sfail << 3 |
 * zpass << 6 | zfail << 9 | read mask << 12 | write mask << 20 (Xenos
 * encodings; back faces: hr_stencil_bits_bf, same layout).
 */
#define HR_STENCIL_ON (1ull << 28)
#define HR_STENCIL_LOAD (1ull << 29)

static uint64_t hr_stencil_bits(uint32_t dc, uint32_t srm)
{
    if (!(dc & 1)) {
        return 0;
    }
    return HR_STENCIL_ON | ((dc >> 8) & 7) | ((dc >> 11) & 7) << 3 |
           (uint64_t)((dc >> 14) & 7) << 6 | (uint64_t)((dc >> 17) & 7) << 9 |
           (uint64_t)((srm >> 8) & 0xff) << 12 | (uint64_t)((srm >> 16) & 0xff) << 20;
}

/* back-face stencil (RB_DEPTHCONTROL bit 7), or 0: the front state for both */
static uint64_t hr_stencil_bits_bf(uint32_t dc, uint32_t srmb)
{
    if (!(dc & 1) || !(dc & 0x80)) {
        return 0;
    }
    return HR_STENCIL_ON | ((dc >> 20) & 7) | ((dc >> 23) & 7) << 3 |
           (uint64_t)((dc >> 26) & 7) << 6 | (uint64_t)((dc >> 29) & 7) << 9 |
           (uint64_t)((srmb >> 8) & 0xff) << 12 | (uint64_t)((srmb >> 16) & 0xff) << 20;
}

static id<MTLDepthStencilState> hr_ds2(bool test, unsigned func, bool write, uint64_t sten,
                                       uint64_t sten_bf)
{
    /* front and back stencil state: 39 + 30 bits, two keys mixed */
    uint64_t key = (test ? 1 : 0) | (func & 7) << 1 | (write ? 16 : 0) | sten << 8;
    uint64_t kb = sten_bf;
    id<MTLDepthStencilState> s;
    if (!kb) {
        s = g_hash_table_lookup(hr.ds_cache, &key);
    } else {
        uint64_t k2[2] = { key, kb };
        GBytes *b = g_bytes_new_static(k2, sizeof(k2));
        s = g_hash_table_lookup(hr.ds_cache2, b);
        g_bytes_unref(b);
    }
    if (s) {
        return s;
    }
    static const MTLCompareFunction cf[8] = {
        MTLCompareFunctionNever, MTLCompareFunctionLess, MTLCompareFunctionEqual,
        MTLCompareFunctionLessEqual, MTLCompareFunctionGreater,
        MTLCompareFunctionNotEqual, MTLCompareFunctionGreaterEqual,
        MTLCompareFunctionAlways,
    };
    static const MTLStencilOperation so[8] = {
        MTLStencilOperationKeep, MTLStencilOperationZero, MTLStencilOperationReplace,
        MTLStencilOperationIncrementClamp, MTLStencilOperationDecrementClamp,
        MTLStencilOperationInvert, MTLStencilOperationIncrementWrap,
        MTLStencilOperationDecrementWrap,
    };
    MTLDepthStencilDescriptor *d = [MTLDepthStencilDescriptor new];
    d.depthCompareFunction = test ? cf[func & 7] : MTLCompareFunctionAlways;
    d.depthWriteEnabled = write;
    if (sten) {
        MTLStencilDescriptor *sd = [MTLStencilDescriptor new];
        if (sten & HR_STENCIL_LOAD) {
            sd.stencilCompareFunction = MTLCompareFunctionAlways;
            sd.depthStencilPassOperation = MTLStencilOperationReplace;
            sd.readMask = 0xff;
            sd.writeMask = 0xff;
        } else {
            sd.stencilCompareFunction = cf[sten & 7];
            sd.stencilFailureOperation = so[(sten >> 3) & 7];
            sd.depthStencilPassOperation = so[(sten >> 6) & 7];
            sd.depthFailureOperation = so[(sten >> 9) & 7];
            sd.readMask = (sten >> 12) & 0xff;
            sd.writeMask = (sten >> 20) & 0xff;
        }
        d.frontFaceStencil = sd;
        d.backFaceStencil = sd;
        [sd release];
        if (kb) {
            MTLStencilDescriptor *bd = [MTLStencilDescriptor new];
            bd.stencilCompareFunction = cf[kb & 7];
            bd.stencilFailureOperation = so[(kb >> 3) & 7];
            bd.depthStencilPassOperation = so[(kb >> 6) & 7];
            bd.depthFailureOperation = so[(kb >> 9) & 7];
            bd.readMask = (kb >> 12) & 0xff;
            bd.writeMask = (kb >> 20) & 0xff;
            d.backFaceStencil = bd;
            [bd release];
        }
    }
    s = [m.dev newDepthStencilStateWithDescriptor:d];
    [d release];
    if (kb) {
        uint64_t k2[2] = { key, kb };
        g_hash_table_insert(hr.ds_cache2, g_bytes_new(k2, sizeof(k2)), s);
        return s;
    }
    uint64_t *k = g_new(uint64_t, 1);
    *k = key;
    g_hash_table_insert(hr.ds_cache, k, s);
    return s;
}

static id<MTLDepthStencilState> hr_ds(bool test, unsigned func, bool write, uint64_t sten)
{
    return hr_ds2(test, func, write, sten, 0);
}

static MTLBlendFactor hr_bf(unsigned f)
{
    switch (f) {
    case 0: return MTLBlendFactorZero;
    case 1: return MTLBlendFactorOne;
    case 4: return MTLBlendFactorSourceColor;
    case 5: return MTLBlendFactorOneMinusSourceColor;
    case 6: return MTLBlendFactorSourceAlpha;
    case 7: return MTLBlendFactorOneMinusSourceAlpha;
    case 8: return MTLBlendFactorDestinationColor;
    case 9: return MTLBlendFactorOneMinusDestinationColor;
    case 10: return MTLBlendFactorDestinationAlpha;
    case 11: return MTLBlendFactorOneMinusDestinationAlpha;
    case 12: return MTLBlendFactorBlendColor;
    case 13: return MTLBlendFactorOneMinusBlendColor;
    case 14: return MTLBlendFactorBlendAlpha;
    case 15: return MTLBlendFactorOneMinusBlendAlpha;
    case 16: return MTLBlendFactorSourceAlphaSaturated;
    }
    return MTLBlendFactorOne;
}

static MTLBlendOperation hr_bo(unsigned o)
{
    switch (o) {
    case 1: return MTLBlendOperationSubtract;
    case 2: return MTLBlendOperationMin;
    case 3: return MTLBlendOperationMax;
    case 4: return MTLBlendOperationReverseSubtract;
    }
    return MTLBlendOperationAdd;
}

/* colour write mask of slot k for a draw (fcv: the get_ps registers) */
static unsigned hr_draw_mask(const uint32_t *fcv, const XenosShaderInfo *info, int k)
{
    if ((fcv[13] & 7) == 5) {
        return 0;                       /* depth-only pass */
    }
    unsigned mask = (fcv[5] >> (k * 4)) & 0xf;
    if (k > 0 && !((info->written >> k) & 1)) {
        return 0;                       /* the shader doesn't export it */
    }
    return mask;
}

/* the draw's pipeline for a pass with attachments g (async build) */
static id<MTLRenderPipelineState> hr_draw_pso(PendingDraw *p, const HrSig *g,
                                              bool *pending)
{
    PsLib *pl = p->pl;
    uint64_t key = hash_code(p->fcv, 14, (uint64_t)(uintptr_t)pl * 0x9e3779b97f4a7c15ull);
    key = hash_code((const uint32_t *)g, sizeof(*g) / 4, key ^ 0x48525053);
    key ^= (uint64_t)xenos_metal_defs_gen << 56;
    id<MTLRenderPipelineState> ps = g_hash_table_lookup(hr.cache, &key);
    if (ps) {
        return ps;
    }
    ShaderJob *j = g_hash_table_lookup(hr.jobs, &key);
    if (!j) {
        j = g_new0(ShaderJob, 1);
        j->sig = dispatch_semaphore_create(0);
        uint64_t *k = g_new(uint64_t, 1);
        *k = key;
        g_hash_table_insert(hr.jobs, k, j);
        uint32_t *fc = g_memdup2(p->fcv, sizeof(p->fcv));
        HrSig sig = *g;
        /* on-disk archive key: shader + registers + attachments */
        uint64_t pkey = hash_code((const uint32_t *)&sig, sizeof(sig) / 4,
                                  hash_code(fc, 14, pl->code_key ^ 0x4852 ^
                                            g_str_hash(xenos_metal_defs)));
        qatomic_inc(&m.pso_builds);
        dispatch_async(m.sq, ^{
            @autoreleasepool {
                dispatch_group_wait(pl->done, DISPATCH_TIME_FOREVER);
                id<MTLRenderPipelineState> ps_ = nil;
                if (!pl->failed) {
                    dispatch_semaphore_wait(m.sq_slots, DISPATCH_TIME_FOREVER);
                    MTLFunctionConstantValues *cv = [MTLFunctionConstantValues new];
                    bool on_ = true;
                    [cv setConstantValue:&on_ type:MTLDataTypeBool atIndex:0];
                    for (unsigned i = 0; i < 14; i++) {
                        [cv setConstantValue:&fc[i] type:MTLDataTypeUInt atIndex:1 + i];
                    }
                    NSError *ferr = nil;
                    int64_t t0 = get_clock();
                    id<MTLFunction> f = [pl->lib newFunctionWithName:@"xe_ps_hr"
                                                      constantValues:cv error:&ferr];
                    [cv release];
                    qatomic_add(&m.compile_ns, get_clock() - t0);
                    if (!f) {
                        fprintf(stderr, "xenos-metal: specialising xe_ps_hr failed: %s\n",
                                ferr.localizedDescription.UTF8String);
                    } else {
                        MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
                        d.vertexFunction = m.asm_vs;
                        d.fragmentFunction = f;
                        d.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
                        hr_set_formats(d, &sig);
                        for (int k = 0; k < 4; k++) {
                            if (sig.cfmt[k] == 0xff) {
                                continue;
                            }
                            MTLRenderPipelineColorAttachmentDescriptor *c = d.colorAttachments[k];
                            unsigned wm = hr_draw_mask(fc, &pl->info, k);
                            uint32_t ci = fc[1 + k];
                            /* a slot this draw doesn't own (pass union) */
                            if (((ci >> 16) & 0xf) != sig.cfmt[k]) {
                                wm = 0;
                            }
                            c.writeMask = (wm & 1 ? MTLColorWriteMaskRed : 0) |
                                          (wm & 2 ? MTLColorWriteMaskGreen : 0) |
                                          (wm & 4 ? MTLColorWriteMaskBlue : 0) |
                                          (wm & 8 ? MTLColorWriteMaskAlpha : 0);
                            uint32_t bc = fc[6 + k];
                            if (wm && bc != 0x00010001u) {
                                c.blendingEnabled = YES;
                                c.sourceRGBBlendFactor = hr_bf(bc & 0x1f);
                                c.rgbBlendOperation = hr_bo((bc >> 5) & 7);
                                c.destinationRGBBlendFactor = hr_bf((bc >> 8) & 0x1f);
                                c.sourceAlphaBlendFactor = hr_bf((bc >> 16) & 0x1f);
                                c.alphaBlendOperation = hr_bo((bc >> 21) & 7);
                                c.destinationAlphaBlendFactor = hr_bf((bc >> 24) & 0x1f);
                            }
                        }
                        ps_ = make_render_pso(d, pkey);
                        [d release];
                        [f release];
                    }
                    dispatch_semaphore_signal(m.sq_slots);
                }
                g_free(fc);
                job_finish(j, ps_);
            }
        });
    }
    return job_poll(hr.jobs, hr.cache, key, j, pending);
}

/* this draw's attachments as a signature */
static HrSig hr_draw_sig(const PendingDraw *p)
{
    HrSig g;
    memset(&g, 0, sizeof(g));
    for (int k = 0; k < 4; k++) {
        g.cfmt[k] = p->cfmt[k];
    }
    g.depth = p->zused;
    g.nsamp = p->nsamp;
    return g;
}

/* can draw q join a pass with attachments g / surfaces as in p0? */
static bool hr_compatible(const PendingDraw *p0, const HrSig *g,
                          const uint16_t *cbase, uint16_t zbase,
                          const PendingDraw *q)
{
    if (!q->hr || q->nsamp != p0->nsamp || q->pitch != p0->pitch || q->ms != p0->ms) {
        return false;
    }
    for (int k = 0; k < 4; k++) {
        if (q->cfmt[k] != 0xff && g->cfmt[k] != 0xff &&
            (q->cfmt[k] != g->cfmt[k] || q->cbase[k] != cbase[k])) {
            return false;
        }
    }
    if (q->zused && g->depth && (q->zbase != zbase || q->zfloat != p0->zfloat)) {
        return false;
    }
    return true;
}

/* EDRAM tiles a draw (either path) writes, over its scissor */
static void hr_draw_ranges(const PendingDraw *p, unsigned st[5], unsigned ln[5])
{
    int y0 = p->sc.y, y1 = p->sc.y + p->sc.height;
    for (int k = 0; k < 4; k++) {
        ln[k] = 0;
        if (p->cfmt[k] != 0xff) {
            hr_tiles(p->cbase[k], p->pitch, p->ms, hr_wide(p->cfmt[k]), y0, y1,
                     &st[k], &ln[k]);
        }
    }
    ln[4] = 0;
    if (p->zused) {
        hr_tiles(p->zbase, p->pitch, p->ms, false, y0, y1, &st[4], &ln[4]);
    }
}

/* do a draw's own targets overlap each other in EDRAM over its scissor? */
static bool hr_draw_aliases(const PendingDraw *p)
{
    unsigned st[5], ln[5];
    hr_draw_ranges(p, st, ln);
    for (int a = 0; a < 5; a++) {
        for (int b = a + 1; b < 5; b++) {
            if (ln[a] && ln[b] && hr_overlap(st[a], ln[a], st[b], ln[b])) {
                return true;
            }
        }
    }
    return false;
}

/* before a ROV draw: its EDRAM ranges must be current and uncached */
static void hr_before_rov(const PendingDraw *p)
{
    unsigned st[5], ln[5];
    hr_draw_ranges(p, st, ln);
    for (int k = 0; k < 5; k++) {
        if (ln[k]) {
            hr_sw = SW_ROV;
            hr_edram_access(st[k], ln[k], true, NULL, 0);
        }
    }
}

/*
 * Encode draws [i, ...) that share a pass; returns the index after the
 * last one.  cb: the command buffer being recorded.
 */
static unsigned hr_pass(unsigned i)
{
    PendingDraw *p0 = &m.pend[i];
    HrSig g = hr_draw_sig(p0);
    uint16_t cbase[4], zbase = p0->zbase;
    memcpy(cbase, p0->cbase, sizeof(cbase));
    HrRect r = { p0->sc.x, p0->sc.y, (int)(p0->sc.x + p0->sc.width),
                 (int)(p0->sc.y + p0->sc.height) };
    unsigned j = i + 1;
    for (; j < m.npend; j++) {
        PendingDraw *q = &m.pend[j];
        if (!hr_compatible(p0, &g, cbase, zbase, q)) {
            break;
        }
        /* slots joining the union must not alias the others in EDRAM */
        HrRect qr = { q->sc.x, q->sc.y, (int)(q->sc.x + q->sc.width),
                      (int)(q->sc.y + q->sc.height) };
        HrRect nr = hr_union(r, qr);
        HrSig ng = g;
        uint16_t ncb[4];
        memcpy(ncb, cbase, sizeof(ncb));
        uint16_t nzb = zbase;
        for (int k = 0; k < 4; k++) {
            if (q->cfmt[k] != 0xff) {
                ng.cfmt[k] = q->cfmt[k];
                ncb[k] = q->cbase[k];
            }
        }
        if (q->zused) {
            ng.depth = 1;
            nzb = q->zbase;
        }
        unsigned st[5], ln[5];
        for (int k = 0; k < 5; k++) {
            ln[k] = 0;
            if (k < 4 && ng.cfmt[k] != 0xff) {
                hr_tiles(ncb[k], p0->pitch, p0->ms, hr_wide(ng.cfmt[k]),
                         nr.y0, nr.y1, &st[k], &ln[k]);
            } else if (k == 4 && ng.depth) {
                hr_tiles(nzb, p0->pitch, p0->ms, false, nr.y0, nr.y1, &st[k], &ln[k]);
            }
        }
        bool alias = false;
        for (int a = 0; a < 5 && !alias; a++) {
            for (int b = a + 1; b < 5 && !alias; b++) {
                alias = ln[a] && ln[b] && hr_overlap(st[a], ln[a], st[b], ln[b]);
            }
        }
        if (alias) {
            break;
        }
        g = ng;
        memcpy(cbase, ncb, sizeof(cbase));
        zbase = nzb;
        r = nr;
    }

    /* the surfaces, made current over r */
    HrSurf *sf[5] = { NULL };
    for (int k = 0; k < 5; k++) {
        if (k < 4 && g.cfmt[k] != 0xff) {
            sf[k] = hr_surface(cbase[k], p0->pitch, p0->ms, g.cfmt[k], false);
        } else if (k == 4 && g.depth) {
            sf[k] = hr_surface(zbase, p0->pitch, p0->ms, HR_DEPTH, p0->zfloat);
        } else {
            continue;
        }
        if (!sf[k]) {
            hr.skipped += j - i;        /* out of memory: drop the pass */
            return j;
        }
    }
    /* other surfaces over these EDRAM ranges: store and drop */
    for (int k = 0; k < 5; k++) {
        if (sf[k]) {
            unsigned ts, tl;
            hr_surf_tiles(sf[k], r, &ts, &tl);
            hr_sw = SW_ALIAS;
            hr_edram_access(ts, tl, true, sf, 5);
        }
    }
    bool need_load[5] = { false };
    HrRect load_r[5];
    for (int k = 0; k < 5; k++) {
        HrSurf *s = sf[k];
        if (!s) {
            continue;
        }
        if (s->pclear && !hr_contains(s->valid, r)) {
            s->pclear = false;              /* EDRAM holds the clear too */
        }
        if (!hr_contains(s->valid, r)) {
            HrRect l = r;
            if (!hr_empty(s->valid)) {
                hr_sw = SW_GROW;
                hr_store(s);                    /* keep what it had */
                l = hr_union(s->valid, r);
            }
            need_load[k] = true;
            load_r[k] = l;
            s->valid = l;
        }
    }

    /* load pipelines first: while one is still building, skip the pass
     * (as for draws whose pipeline is building) and keep surfaces as they
     * are */
    id<MTLRenderPipelineState> lps[5] = { nil };
    for (int k = 0; k < 5; k++) {
        if (need_load[k]) {
            bool pend = false;
            lps[k] = hr_load_pso(&g, k, &pend);
            if (!lps[k]) {
                for (int q = 0; q < 5; q++) {
                    if (need_load[q]) {
                        sf[q]->valid = (HrRect){ 0, 0, 0, 0 };   /* not loaded */
                    }
                }
                hr.skipped += j - i;
                m.skipped_draws += j - i;
                return j;
            }
        }
    }
    /* everything stays inside the smallest attachment */
    int tw = INT_MAX, th = INT_MAX;
    for (int k = 0; k < 5; k++) {
        if (sf[k]) {
            tw = MIN(tw, (int)sf[k]->tex.width);
            th = MIN(th, (int)sf[k]->tex.height);
        }
    }
    r.x1 = MIN(r.x1, tw);
    r.y1 = MIN(r.y1, th);
    if (hr_empty(r)) {
        hr.skipped += j - i;
        return j;
    }
    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
    for (int k = 0; k < 4; k++) {
        if (sf[k]) {
            rp.colorAttachments[k].texture = sf[k]->tex;
            rp.colorAttachments[k].loadAction = sf[k]->pclear ? MTLLoadActionClear
                                                              : MTLLoadActionLoad;
            rp.colorAttachments[k].clearColor = sf[k]->pc;
            rp.colorAttachments[k].storeAction = MTLStoreActionStore;
        }
    }
    if (sf[4]) {
        rp.depthAttachment.texture = sf[4]->tex;
        rp.depthAttachment.loadAction = sf[4]->pclear ? MTLLoadActionClear : MTLLoadActionLoad;
        rp.depthAttachment.clearDepth = sf[4]->pz;
        rp.depthAttachment.storeAction = MTLStoreActionStore;
        rp.stencilAttachment.texture = sf[4]->tex;
        rp.stencilAttachment.loadAction = rp.depthAttachment.loadAction;
        rp.stencilAttachment.clearStencil = sf[4]->pst;
        rp.stencilAttachment.storeAction = MTLStoreActionStore;
    }
    for (int k = 0; k < 5; k++) {
        if (sf[k] && sf[k]->pclear) {
            sf[k]->pclear = false;
            hr.hw_clears++;
        }
    }
    set_sample_positions(rp, g.nsamp);
    id<MTLRenderCommandEncoder> re = [cmdbuf() renderCommandEncoderWithDescriptor:rp];
    /*
     * The same pass size as the EDRAM path (rounded up to 64): it sets the
     * pixel -> NDC mapping, and interpolants that should be exactly 1.0
     * come out 1 ulp low with other sizes.
     */
    int rw = MIN((r.x1 + 63) & ~63, tw), rh = MIN((r.y1 + 63) & ~63, th);
    MTLViewport vp = { 0, 0, rw, rh, 0, 1 };
    [re setViewport:vp];
    [re setCullMode:MTLCullModeNone];

    /* loads: one full-screen triangle per stale attachment */
    for (int k = 0; k < 5; k++) {
        if (!need_load[k]) {
            continue;
        }
        id<MTLRenderPipelineState> lp = lps[k];
        XeHrArgs a;
        hr_args_for(sf[k], &a);
        if (k == 4) {
            /* round towards the direction of the pass's depth tests */
            for (unsigned n = i; n < j; n++) {
                unsigned f = (m.pend[n].dc >> 4) & 7;
                if ((m.pend[n].dc & 2) && f != 7) {
                    a.dround = (f == 1 || f == 3) ? 1 : (f == 4 || f == 6) ? -1 : 0;
                    break;
                }
            }
        }
        if (k < 4) {
            /* the load shader writes slot k from fmt/base[k] */
            for (int q = 0; q < 4; q++) {
                a.fmt[q] = 0xff;
            }
            a.fmt[k] = g.cfmt[k];
            a.base[k] = cbase[k];
        }
        [re setRenderPipelineState:lp];
        [re setDepthStencilState:hr_ds(k == 4, 7, k == 4, k == 4 ? HR_STENCIL_LOAD : 0)];
        [re setFragmentBuffer:m.edram offset:0 atIndex:0];
        [re setFragmentBytes:&a length:sizeof(a) atIndex:1];
        HrRect l = load_r[k];
        l.x1 = MIN(l.x1, rw);
        l.y1 = MIN(l.y1, rh);
        if (hr_empty(l)) {
            continue;
        }
        [re setScissorRect:(MTLScissorRect){ l.x0, l.y0, l.x1 - l.x0, l.y1 - l.y0 }];
        [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        if (hr_log_pitch() == (int)p0->pitch) {
            fprintf(stderr, "hrlog load slot %d base %u %d,%d-%d,%d\n", k, sf[k]->base,
                    l.x0, l.y0, l.x1, l.y1);
        }
        hr.loads++;
    }

    [re setVertexBuffer:m.vtx offset:0 atIndex:0];
    [re setVertexBuffer:m.imm offset:0 atIndex:3];
    [re setFragmentBuffer:m.ram offset:0 atIndex:1];
    [re setFragmentBuffer:m.edram offset:0 atIndex:0];  /* xe_ps_hr sink */
    for (unsigned n = i; n < j; n++) {
        PendingDraw *p = &m.pend[n];
        bool pending = false;
        id<MTLRenderPipelineState> ps = hr_draw_pso(p, &g, &pending);
        if (!ps) {
            hr.skipped++;
            m.skipped_draws++;
            continue;
        }
        MTLScissorRect sc = p->sc;
        if ((int)sc.x >= rw || (int)sc.y >= rh) {
            continue;
        }
        sc.width = MIN(sc.width, (NSUInteger)(rw - (int)sc.x));
        sc.height = MIN(sc.height, (NSUInteger)(rh - (int)sc.y));
        p->d.rt_w = rw;
        p->d.rt_h = rh;
        [re setRenderPipelineState:ps];
        bool zen = p->zused && (p->dc & 2);
        static int dbg = -1;            /* X360_HOSTRT_DBG: 1 no bias, 2 ztest always */
        if (dbg < 0) {
            dbg = getenv("X360_HOSTRT_DBG") ? atoi(getenv("X360_HOSTRT_DBG")) : 0;
        }
        uint64_t sten = p->zused ? hr_stencil_bits(p->dc, p->srm) : 0;
        uint64_t sten_bf = sten ? hr_stencil_bits_bf(p->dc, p->srmb) : 0;
        [re setDepthStencilState:hr_ds2(zen, (dbg & 2) ? 7 : (p->dc >> 4) & 7,
                                        zen && (p->dc & 4), sten, sten_bf)];
        if (sten_bf) {
            /*
             * Xenos facing is visual (screen space, like the ROV path's
             * area test); Metal's winding is too.  X360_HOSTRT_WIND=1 flips
             * it (debugging).
             */
            static int wflip = -1;
            if (wflip < 0) {
                wflip = getenv("X360_HOSTRT_WIND") ? atoi(getenv("X360_HOSTRT_WIND")) : 0;
            }
            [re setFrontFacingWinding:(p->cw_front ^ wflip) ? MTLWindingClockwise
                                                            : MTLWindingCounterClockwise];
            [re setStencilFrontReferenceValue:p->srm & 0xff
                           backReferenceValue:p->srmb & 0xff];
        } else if (sten) {
            [re setStencilReferenceValue:p->srm & 0xff];
        }
        if (dbg & 1) {
            [re setDepthBias:0 slopeScale:0 clamp:0.0f];
        } else {
            [re setDepthBias:p->zbias slopeScale:p->zslope clamp:0.0f];
        }
        [re setBlendColorRed:p->blend[0] green:p->blend[1] blue:p->blend[2]
                       alpha:p->blend[3]];
        [re setVertexBytes:&p->d length:sizeof(p->d) atIndex:1];
        [re setVertexBuffer:m.st offset:p->st_off atIndex:2];
        [re setFragmentBuffer:m.st offset:p->st_off atIndex:2];
        [re setFragmentBytes:&p->d length:sizeof(p->d) atIndex:3];
        if (p->ntex) {
            [re setFragmentTextures:p->tex withRange:NSMakeRange(0, p->ntex)];
            [re setFragmentSamplerStates:p->smp withRange:NSMakeRange(0, p->ntex)];
        }
        [re setScissorRect:sc];
        [re setDepthClipMode:p->clamp_depth ? MTLDepthClipModeClamp
                                            : MTLDepthClipModeClip];
        [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0
               vertexCount:p->nverts];
        if (hr_log_pitch() == (int)p0->pitch) {
            fprintf(stderr, "hrlog draw ps %08x n %u dc %08x cc %08x mask %04x ntex %u sc %d,%d %ux%u rt %dx%d\n",
                    (uint32_t)p->pl->code_key, p->nverts, p->dc, p->fcv[10], p->fcv[5],
                    p->ntex, (int)sc.x, (int)sc.y,
                    (unsigned)sc.width, (unsigned)sc.height, rw, rh);
        }
        hr.draws++;
        if (strlen(cmd_label) < 200) {
            char t[64];
            snprintf(t, sizeof(t), " H%u:%ux%u", p->nsamp,
                     (unsigned)p->sc.width, (unsigned)p->sc.height);
            strcat(cmd_label, t);
        }
    }
    [re endEncoding];
    for (int k = 0; k < 5; k++) {
        if (sf[k]) {
            sf[k]->dirty = hr_union(sf[k]->dirty, r);
            sf[k]->lru = ++hr.clock;
        }
    }
    if (CGETENV("X360_HOSTRT_DBG") && (atoi(CGETENV("X360_HOSTRT_DBG")) & 4)) {
        for (int k = 0; k < 5; k++) {   /* debugging: no persistence */
            if (sf[k]) {
                hr_store(sf[k]);
                sf[k]->valid = (HrRect){ 0, 0, 0, 0 };
            }
        }
    }
    hr.passes++;
    return j;
}

/* registers allow the host RT path (no stencil, supported formats) */
static bool hr_keep_on_sync;

/* X360_HOSTRT_EDRAMRESOLVE=1 (debugging): resolves always read EDRAM */
static bool xenos_metal_hr_no_texresolve(void)
{
    static int v = -1;
    if (v < 0) {
        v = getenv("X360_HOSTRT_EDRAMRESOLVE") != NULL;
    }
    return v;
}

/* X360_CTL hostrt=0|1: new draws use host RTs (the bookkeeping stays on) */
int xenos_metal_hostrt_live = 1;

/* why draws took the EDRAM path (perf line "rovwhy") */
static uint64_t hr_why[8];
enum { WHY_ATEST, WHY_EQ, WHY_STENCIL, WHY_PITCH, WHY_FMT, WHY_KILL, WHY_ALIAS, WHY_COMPILE };

static bool hr_regs_ok(const uint32_t *R)
{
    {
        /* EQUAL / NOTEQUAL depth tests need the quantized EDRAM compare */
        unsigned f = (R[0x2200] >> 4) & 7;
        if ((R[0x2200] & 2) && (f == 2 || f == 5)) {
            hr_why[WHY_EQ]++;
            return false;
        }
    }
    /*
     * X360_HOSTRT_EXCL (debugging): bits of draw classes left to the EDRAM
     * path: 1 depth, 2 MSAA, 4 blending, 8 64bpp, 16 not RGBA8, 32 all.
     */
    static int excl = -1;
    if (excl < 0) {
        const char *e = getenv("X360_HOSTRT_EXCL");
        excl = e ? (int)strtol(e, NULL, 0) : 0;
    }
    if ((R[0x2200] & 1) && (R[0x2200] & 0x80) && CGETENV("X360_HOSTRT_NO2SIDE")) {
        hr_why[WHY_STENCIL]++;
        return false;                   /* two-sided stencil: EDRAM path (debugging) */
    }
    if (!(R[0x2000] & 0x3fff)) {
        hr_why[WHY_PITCH]++;
        return false;                   /* no pitch: no size for a texture */
    }
    if (excl) {
        if ((excl & 32) || ((excl & 1) && (R[0x2200] & 2)) ||
            ((excl & 2) && ((R[0x2000] >> 16) & 3))) {
            return false;
        }
        for (int k = 0; k < 4; k++) {
            if (!((R[0x2104] >> (k * 4)) & 0xf)) {
                continue;
            }
            unsigned f = (R[k == 0 ? 0x2001 : 0x2002 + k] >> 16) & 0xf;
            uint32_t bc = R[k == 0 ? 0x2201 : 0x2208 + k];
            if (((excl & 4) && bc != 0x00010001u) || ((excl & 8) && hr_wide(f)) ||
                ((excl & 16) && f != 0)) {
                return false;
            }
        }
    }
    if ((R[0x2208] & 7) == 5) {
        return true;
    }
    for (int k = 0; k < 4; k++) {
        if (!((R[0x2104] >> (k * 4)) & 0xf)) {
            continue;
        }
        unsigned f = (R[k == 0 ? 0x2001 : 0x2002 + k] >> 16) & 0xf;
        if (hr_pf(f) == MTLPixelFormatInvalid) {
            hr_why[WHY_FMT]++;
            return false;
        }
        uint32_t bc = R[k == 0 ? 0x2201 : 0x2208 + k];
        if ((f == 14 || f == 15) && bc != 0x00010001u) {
            hr_why[WHY_FMT]++;
            return false;               /* no 32-bit float blending */
        }
    }
    return true;
}

static bool hr_init(void)
{
    /*
     * Opt-in (X360_HOSTRT=1): every alpha-tested draw over a host surface
     * forces a store + reload, which makes it slower than the EDRAM path
     * for typical content.
     */
    const char *e = getenv("X360_HOSTRT");
    hr.on = e && atoi(e);
    if (!hr.on) {
        return true;
    }
    NSError *err = nil;
    hr.vs = [m.base newFunctionWithName:@"xe_hr_fs_vs"];
    const char *names[8] = { "xe_hr_store_c", "xe_hr_store_cms", "xe_hr_store_z",
                             "xe_hr_store_zms", "xe_resolve_tc", "xe_resolve_tcm",
                             "xe_resolve_tz", "xe_resolve_tzm" };
    id<MTLComputePipelineState> *dst[8] = { &hr.st_c, &hr.st_cms, &hr.st_z, &hr.st_zms,
                                            &hr.rs_c, &hr.rs_cms, &hr.rs_z, &hr.rs_zms };
    for (int k = 0; k < 8; k++) {
        id<MTLFunction> f = [m.base newFunctionWithName:@(names[k])];
        *dst[k] = f ? [m.dev newComputePipelineStateWithFunction:f error:&err] : nil;
        [f release];
        if (!*dst[k]) {
            fprintf(stderr, "xenos-metal: host RT %s failed, using EDRAM only\n", names[k]);
            hr.on = 0;
            return true;
        }
    }
    hr.load_cache = g_hash_table_new_full(g_int64_hash, g_int64_equal, g_free, NULL);
    hr.load_jobs = g_hash_table_new_full(g_int64_hash, g_int64_equal, g_free, job_free);
    hr.ds_cache = g_hash_table_new_full(g_int64_hash, g_int64_equal, g_free, NULL);
    hr.ds_cache2 = g_hash_table_new_full(g_bytes_hash, g_bytes_equal,
                                         (GDestroyNotify)g_bytes_unref, NULL);
    hr.jobs = g_hash_table_new_full(g_int64_hash, g_int64_equal, g_free, job_free);
    hr.cache = g_hash_table_new_full(g_int64_hash, g_int64_equal, g_free, NULL);
    return true;
}

/* X360_MTL_CPUPOST=0: CP timeline writes always go through the GPU */
static bool xenos_metal_cpu_posts(void)
{
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("X360_MTL_CPUPOST");
        v = !e || atoi(e) != 0;
    }
    return v;
}

/* execute all recorded draws (and queued memory writes) */
static void flush_draws(void)
{
    if (!m.npend) {
        if (m.post->len && !m.cmd && !tl_addr() && xenos_metal_cpu_posts()) {
            /*
             * Only CP timeline writes (fences, scratch registers): no
             * command buffer of their own.  The CPU makes them as soon as
             * everything committed before them has completed.
             */
            pthread_mutex_lock(&m.dlock);
            uint64_t tag = m.commit_seq;
            bool now = tag <= m.done_seq;
            for (unsigned i = 0; i < m.post->len; i += 2) {
                uint32_t a = g_array_index(m.post, uint32_t, i);
                uint32_t v = g_array_index(m.post, uint32_t, i + 1);
                if (now) {
                    ram_store_le(a, v);
                } else {
                    DeferredWrite w = { tag, a, v };
                    g_array_append_val(m.deferred, w);
                }
            }
            pthread_mutex_unlock(&m.dlock);
            m.cpu_posts++;
            g_array_set_size(m.post, 0);
            return;
        }
        if (m.post->len) {
            @autoreleasepool {
                emit_post_writes(cmdbuf());
                commit();
            }
        }
        return;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = cmdbuf();
        /*
         * Concurrent dispatch: the texture decodes and the per-draw vertex
         * shader dispatches write disjoint memory (each draw has its own
         * post-VS range), so they need no barrier between them.  A serial
         * encoder put one after every tiny dispatch, and the VS pass cost
         * more GPU time than all the pixel work (X360_CTL vsconc=0: off).
         */
        MTLDispatchType dt = xenos_metal_vsconc ? MTLDispatchTypeConcurrent
                                                : MTLDispatchTypeSerial;
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoderWithDispatchType:dt];
        [ce setBuffer:m.ram offset:0 atIndex:0];
        unsigned prof_draws = m.npend, prof_verts = 0, prof_dec = m.decodes->len;
        unsigned prof_texels = 0;
        for (unsigned i = 0; i < m.npend; i++) {
            prof_verts += m.pend[i].d.count;
        }
        for (unsigned i = 0; i < m.decodes->len; i++) {
            TexEntry *t = g_array_index(m.decodes, TexEntry *, i);
            prof_texels += t->key.width * t->key.height * MAX(t->key.pad & 0xffff, 1u);
        }
        if (m.decodes->len) {
            /* textures used by this batch, decoded from guest memory */
            [ce setComputePipelineState:m.untile];
            for (unsigned i = 0; i < m.decodes->len; i++) {
                TexEntry *t = g_array_index(m.decodes, TexEntry *, i);
                [ce setTexture:t->tex atIndex:0];
                [ce setBytes:&t->key length:sizeof(t->key) atIndex:1];
                [ce dispatchThreads:MTLSizeMake(t->key.width,
                                                t->key.height * MAX(t->key.pad & 0xffff, 1u), 1)
                    threadsPerThreadgroup:MTLSizeMake(16, 8, 1)];
            }
            m.tex_decodes += m.decodes->len;
            /*
             * Textures are decoded again for every batch that uses them;
             * their mip chains are refreshed at most once per 16 ms (a
             * frame).
             */
            bool mips = false;
            int64_t now_us = g_get_monotonic_time();
            for (unsigned i = 0; i < m.decodes->len; i++) {
                TexEntry *t = g_array_index(m.decodes, TexEntry *, i);
                t->mip_pending = t->tex.mipmapLevelCount > 1 &&
                                 now_us - t->mip_us >= 16000;
                mips |= t->mip_pending;
            }
            if (mips) {
                [ce endEncoding];
                id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
                for (unsigned i = 0; i < m.decodes->len; i++) {
                    TexEntry *t = g_array_index(m.decodes, TexEntry *, i);
                    if (t->mip_pending) {
                        [be generateMipmapsForTexture:t->tex];
                        t->mip_us = now_us;
                    }
                }
                [be endEncoding];
                ce = [cb computeCommandEncoderWithDispatchType:dt];
                [ce setBuffer:m.ram offset:0 atIndex:0];
            }
            g_array_set_size(m.decodes, 0);
        }
        [ce setBuffer:m.vtx offset:0 atIndex:3];
        [ce setBuffer:m.imm offset:0 atIndex:4];
        for (unsigned i = 0; i < m.npend; i++) {
            PendingDraw *p = &m.pend[i];
            [ce setComputePipelineState:p->vs];
            [ce setBuffer:m.st offset:p->st_off atIndex:1];
            [ce setBytes:&p->d length:sizeof(p->d) atIndex:2];
            NSUInteger tw = MIN(p->vs.maxTotalThreadsPerThreadgroup, 64u);
            [ce dispatchThreads:MTLSizeMake(p->d.count, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tw, 1, 1)];
        }
        [ce endEncoding];
        /*
         * Vertex work goes in its own command buffer: with the compute
         * pass and the render passes that consume it in one command
         * buffer, the M-series GPU stalls for milliseconds per batch.
         */
        {
            char keep[256];
            snprintf(keep, sizeof(keep), "%s", cmd_label);
            snprintf(cmd_label, sizeof(cmd_label), " VS draws %u verts %u dec %u texels %u%s",
                     prof_draws, prof_verts, prof_dec, prof_texels, keep);
            m.vs_commit = true;
            commit();
            m.vs_commit = false;
            snprintf(cmd_label, sizeof(cmd_label), "%s", keep);
            cb = cmdbuf();
        }

        unsigned i = 0;
        while (i < m.npend) {
            if (m.pend[i].vs_only) {
                i++;                        /* memory export only */
                continue;
            }
            if (m.pend[i].hr) {
                i = hr_pass(i);             /* host render targets */
                continue;
            }
            unsigned ns = m.pend[i].nsamp, j;
            /* the pass only needs to cover what the scissors allow */
            NSUInteger rw = 64, rh = 64;
            for (j = i; j < m.npend && m.pend[j].nsamp == ns && !m.pend[j].hr &&
                        !m.pend[j].vs_only; j++) {
                rw = MAX(rw, m.pend[j].sc.x + m.pend[j].sc.width);
                rh = MAX(rh, m.pend[j].sc.y + m.pend[j].sc.height);
            }
            rw = (rw + 63) & ~63ul;
            rh = (rh + 63) & ~63ul;
            if (hr.on) {
                /* EDRAM written behind the host targets' back */
                for (unsigned k = i; k < j; k++) {
                    hr_before_rov(&m.pend[k]);
                }
                hr.rov_draws += j - i;
            }
            MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
            rp.renderTargetWidth = rw;
            rp.renderTargetHeight = rh;
            rp.defaultRasterSampleCount = ns;
            set_sample_positions(rp, ns);
            id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
            MTLViewport vp = { 0, 0, rw, rh, 0, 1 };
            [re setViewport:vp];
            [re setCullMode:MTLCullModeNone];
            [re setVertexBuffer:m.vtx offset:0 atIndex:0];
            [re setVertexBuffer:m.imm offset:0 atIndex:3];
            [re setFragmentBuffer:m.edram offset:0 atIndex:0];
            [re setFragmentTexture:m.edram_tex atIndex:16];
            [re setFragmentBuffer:m.ram offset:0 atIndex:1];
            for (; i < j; i++) {
                PendingDraw *p = &m.pend[i];
                p->d.rt_w = rw;
                p->d.rt_h = rh;
                [re setRenderPipelineState:p->ps];
                [re setVertexBytes:&p->d length:sizeof(p->d) atIndex:1];
                [re setVertexBuffer:m.st offset:p->st_off atIndex:2];
                [re setFragmentBuffer:m.st offset:p->st_off atIndex:2];
                [re setFragmentBytes:&p->d length:sizeof(p->d) atIndex:3];
                if (p->ntex) {
                    [re setFragmentTextures:p->tex withRange:NSMakeRange(0, p->ntex)];
                    [re setFragmentSamplerStates:p->smp withRange:NSMakeRange(0, p->ntex)];
                }
                [re setScissorRect:p->sc];
                [re setDepthClipMode:p->clamp_depth ? MTLDepthClipModeClamp
                                                    : MTLDepthClipModeClip];
                [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0
                       vertexCount:p->nverts];
                if (strlen(cmd_label) < 200) {
                    char t[64];
                    snprintf(t, sizeof(t), " d%u:%ux%u", ns,
                             (unsigned)p->sc.width, (unsigned)p->sc.height);
                    strcat(cmd_label, t);
                }
            }
            [re endEncoding];
        }
        m.npend = 0;
        m.flushes++;
        m.batch++;                          /* textures decode again */
        emit_post_writes(cb);
        commit();
    }
}

static void tex_trim(void);

/*
 * X360_VTXDBG=1 (debugging, with xenos-replay --every): after each sync,
 * report every recorded draw's post-VS positions (screen x/y, clip W).
 */
typedef struct VtxDbg {
    uint64_t draw;
    uint32_t base, count, stride, prim, vte, vs;
} VtxDbg;
static VtxDbg vdbg[4096];
static unsigned vdbg_n;

static void vdbg_report(void)
{
    const float *v = m.vtx ? (const float *)m.vtx.contents : NULL;
    for (unsigned i = 0; v && i < vdbg_n; i++) {
        VtxDbg *e = &vdbg[i];
        float x0 = 1e30f, x1 = -1e30f, y0 = 1e30f, y1 = -1e30f;
        float w0 = 1e30f, w1 = -1e30f, z0 = 1e30f, z1 = -1e30f;
        unsigned bad = 0, neg = 0;
        for (uint32_t k = 0; k < e->count; k++) {
            const float *q = v + (size_t)(e->base + k * e->stride) * 4;
            if (!isfinite(q[0]) || !isfinite(q[1]) || !isfinite(q[3])) {
                bad++;
                continue;
            }
            x0 = MIN(x0, q[0]); x1 = MAX(x1, q[0]);
            y0 = MIN(y0, q[1]); y1 = MAX(y1, q[1]);
            w0 = MIN(w0, q[3]); w1 = MAX(w1, q[3]);
            z0 = MIN(z0, q[2]); z1 = MAX(z1, q[2]);
            neg += q[3] <= 0.0f;
        }
        fprintf(stderr, "vtx draw %" PRIu64 " prim %u n %u vs %08x vte %03x"
                " x %.0f..%.0f y %.0f..%.0f z %.4g..%.4g w %.3g..%.3g wneg %u bad %u\n",
                e->draw, e->prim, e->count, e->vs, e->vte, x0, x1, y0, y1,
                z0, z1, w0, w1, neg, bad);
    }
    vdbg_n = 0;
}

void xenos_metal_sync(void)
{
    if (!m.on) {
        return;
    }
    if (CGETENV("X360_SYNCLOG")) {           /* which callers force waits */
        static GHashTable *h;
        static unsigned n;
        Dl_info di;
        void *ra = __builtin_return_address(0);
        if (!h) {
            h = g_hash_table_new(g_direct_hash, g_direct_equal);
        }
        g_hash_table_insert(h, ra, GUINT_TO_POINTER(
            GPOINTER_TO_UINT(g_hash_table_lookup(h, ra)) + 1));
        if (++n % 2000 == 0) {
            GHashTableIter it;
            gpointer k, v;
            g_hash_table_iter_init(&it, h);
            while (g_hash_table_iter_next(&it, &k, &v)) {
                if (dladdr(k, &di) && di.dli_sname) {
                    fprintf(stderr, "sync from %s+%#lx: %u\n", di.dli_sname,
                            (unsigned long)((char *)k - (char *)di.dli_saddr),
                            GPOINTER_TO_UINT(v));
                }
            }
        }
    }
    flush_draws();
    if (hr.on && !hr_keep_on_sync) {
        @autoreleasepool {
            /* EDRAM complete (and owned) for whoever syncs: the software
             * renderer may read or write it from the CPU next */
            /* X360_HOSTRT_SYNCKEEP=1 (replay testing): store, keep valid */
            hr_flush_all(!CGETENV("X360_HOSTRT_SYNCKEEP"));
        }
    }
    commit();
    if (m.inflight) {
        int64_t t0 = get_clock();
        [m.inflight waitUntilCompleted];
        m.wait_ns += get_clock() - t0;
        if (m.inflight.status == MTLCommandBufferStatusError) {
            fprintf(stderr, "xenos-metal: GPU error: %s\n",
                    m.inflight.error.localizedDescription.UTF8String);
        }
        [m.inflight release];
        m.inflight = nil;
        m.syncs++;
        deferred_done(m.commit_seq);        /* (handlers may lag the wait) */
    }
    vdbg_report();
    reset_rings();
    if (m.tex_bytes > TEX_BUDGET) {         /* nothing in flight: trim */
        tex_trim();
    }
}

bool xenos_metal_enabled(void)
{
    return m.on;
}

/*
 * Snapshots (machine vmstate): before saving, everything the GPU owes the
 * guest is done -- draws flushed, host render targets stored to EDRAM (and
 * dropped), fences and memory writes delivered; EDRAM is plain shared
 * memory that the machine saves.  After loading, host caches derived from
 * guest memory are stale: textures and the last register snapshot.
 */
void xenos_metal_mig_pre_save(void)
{
    if (m.on) {
        @autoreleasepool {
            xenos_metal_sync();
        }
    }
}

void xenos_metal_mig_post_load(void)
{
    if (!m.on) {
        return;
    }
    @autoreleasepool {
        xenos_metal_sync();
        g_hash_table_remove_all(m.tex_cache);
        m.tex_bytes = 0;
        m.have_last_st = false;
    }
}

/* X360_GPU_SYNC=1: CP fences/interrupts wait for the GPU (debugging) */
static bool gpu_sync_mode(void)
{
    static int v = -1;
    if (v < 0) {
        v = getenv("X360_GPU_SYNC") != NULL;
    }
    return v;
}

bool xenos_metal_mem_write(uint32_t addr, uint32_t le_value)
{
    if (!m.on) {
        return false;
    }
    if (gpu_sync_mode()) {
        xenos_metal_sync();
        return false;                       /* caller writes it now */
    }
    uint32_t w[2] = { addr & 0x1ffffffc, le_value };
    x360_ram_gpu_wrote(w[0], 4);
    if (tl_addr() && w[0] == tl_addr()) {
        fprintf(stderr, "TL %" PRId64 " postq %08x pend %u\n", get_clock() / 1000,
                le_value, m.npend);
    }
    g_array_append_vals(m.post, w, 2);
    if (m.post->len >= 8192) {
        flush_draws();
    }
    return true;
}

__thread bool xenos_metal_on_cp_thread;

void xenos_metal_after(void (*fn)(void *), void *opaque)
{
    if (!m.on || gpu_sync_mode()) {
        xenos_metal_sync();
        fn(opaque);
        return;
    }
    /*
     * Run it with the next batch that gets committed (its completion
     * means the work recorded before now is done), instead of flushing
     * and committing an empty command buffer per request: D3D issues
     * these for many resource updates, and each one split the draws
     * into another tiny batch.  The CP commits at the latest when it
     * runs out of packets or blocks on a wait (xenos_metal_flush).
     */
    if (!xenos_metal_on_cp_thread) {
        /* e.g. a guest MMIO write: no CP run follows to commit it */
        flush_draws();
        @autoreleasepool {
            id<MTLCommandBuffer> cb = cmdbuf();
            [cb addCompletedHandler:^(id<MTLCommandBuffer> c) {
                fn(opaque);
            }];
            commit();
        }
        return;
    }
    XeAfter a = { fn, opaque };
    g_array_append_val(m.after, a);
}

void xenos_metal_flush(void)
{
    if (m.on) {
        flush_draws();
        if (m.after->len) {
            @autoreleasepool {
                cmdbuf();                   /* carries the callbacks */
                commit();
            }
        }
        commit();
    }
}

/* make room in the rings, waiting for the GPU if needed */
static void ensure_space(uint32_t st, uint32_t vtx, uint32_t imm)
{
    if (m.st_used + st > ST_RING || m.vtx_used + vtx > VTX_RING ||
        m.imm_used + imm > IMM_RING) {
        hr_keep_on_sync = true;         /* only the rings: keep host RTs */
        xenos_metal_sync();
        hr_keep_on_sync = false;
    }
}

/* ------------------------------------------------------------------ */
/* textures                                                            */

static guint untile_hash(gconstpointer k)
{
    const uint32_t *w = k;
    guint h = 2166136261u;
    for (unsigned i = 0; i < sizeof(XeUntile) / 4; i++) {
        h = (h ^ w[i]) * 16777619u;
    }
    return h;
}

static gboolean untile_equal(gconstpointer a, gconstpointer b)
{
    return !memcmp(a, b, sizeof(XeUntile));
}

static void tex_entry_free(gpointer p)
{
    TexEntry *e = p;
    [e->tex release];
    g_free(e);
}

/* 1: decode every texture for every batch (X360_MTL_TEXDECODE_ALL, ctl) */
int xenos_metal_decode_all = -1;
/*
 * Displayed frames (bumped on flip).  By default a texture is decoded at
 * most once per frame, plus whenever its guest bytes were written by the
 * GPU or announced coherent since (X360_TEXDECODE=batch: every batch;
 * X360_MTL_TEXCACHE=1: only when written).
 */
uint32_t xenos_metal_frame;
static int tex_per_frame = -1;

void xenos_metal_new_frame(void)
{
    qatomic_inc(&xenos_metal_frame);
}
/* debugging (ctl skipps=<hash>): drop draws with this pixel shader */
uint32_t xenos_metal_skip_ps;
char xenos_metal_defs[128];
int xenos_metal_prof;
unsigned xenos_metal_defs_gen;

/* bytes of guest memory a texture's base level is decoded from */
static uint32_t tex_src_bytes(const XeUntile *k)
{
    unsigned lb;
    bool block = false;
    switch (k->fmt) {
    case 51: block = true; lb = 3; break;   /* DXT1_AS_16_16_16_16 */
    case 52: case 53: block = true; lb = 4; break;  /* DXT2_3/4_5_AS_16.. */
    case 2: case 8: case 9: case 0: case 1: lb = 0; break;
    case 3: case 4: case 5: case 10: case 11: case 13: case 15:
    case 24: case 27: case 30: lb = 1; break;
    case 18: case 58: case 59: case 60: block = true; lb = 3; break;
    case 19: case 20: case 49: block = true; lb = 4; break;
    case 26: case 29: case 32: case 34: case 37: lb = 3; break;
    case 35: case 38: lb = 4; break;
    default: lb = 2;
    }
    /* tiled surfaces are laid out in 32x32 (block) tiles */
    uint64_t w = MAX(k->pitch, k->width), h = k->height;
    if (block) {
        w = (w + 3) / 4;
        h = (h + 3) / 4;
    }
    w = (w + 31) & ~31ull;
    h = (h + 31) & ~31ull;
    /* 3D: depth in 4-slice tiles; cube: 6 faces, 4 KiB aligned */
    uint64_t d = MAX(k->pad & 0xffff, 1u);
    if (((k->pad >> 16) & 0xff) == 2) {
        d = (d + 3) & ~3ull;
    } else if (((k->pad >> 16) & 0xff) == 3) {
        return (uint32_t)MIN(((((w * h) << lb) + 4095) & ~4095ull) * 6,
                             (uint64_t)256 << 20);
    }
    return (uint32_t)MIN((w * h * d) << lb, (uint64_t)256 << 20);
}

/* host storage format for a decoded guest texture */
static MTLPixelFormat tex_pixel_format(const XeUntile *k)
{
    /*
     * The decoder writes unsigned normalised values (sign, gamma and
     * exponent are applied when sampling), so formats with up to 8 bits
     * per channel fit RGBA8 exactly enough; 16-bit unorm keeps 16 bits,
     * 32-bit and depth formats stay float.  X360_MTL_TEXFMT=32 keeps
     * everything RGBA32Float.
     */
    static int mode = -1;
    if (mode < 0) {
        const char *e = getenv("X360_MTL_TEXFMT");
        mode = e && !strcmp(e, "32") ? 2 : e && !strcmp(e, "16") ? 1 : 0;
    }
    if (mode == 2) {
        return MTLPixelFormatRGBA32Float;
    }
    if (mode == 1) {
        return MTLPixelFormatRGBA16Float;
    }
    switch (k->fmt) {
    case 0: case 1: case 2: case 3: case 4: case 5: case 6: case 8: case 9:
    case 10: case 14: case 15: case 18: case 19: case 20: case 49: case 58:
    case 59: case 60:
        return MTLPixelFormatRGBA8Unorm;
    case 24: case 25: case 26:
        return MTLPixelFormatRGBA16Unorm;
    case 22: case 23: case 33: case 34: case 35: case 36: case 37: case 38:
    case 57:
        return MTLPixelFormatRGBA32Float;
    }
    return MTLPixelFormatRGBA16Float;
}

static unsigned tex_host_bpp(const XeUntile *k)
{
    switch (tex_pixel_format(k)) {
    case MTLPixelFormatRGBA8Unorm: return 4;
    case MTLPixelFormatRGBA32Float: return 16;
    default: return 8;
    }
}

typedef struct TexUse {
    uint64_t batch, bytes;
} TexUse;

static int tex_use_newer(const void *a, const void *b)
{
    uint64_t x = ((const TexUse *)a)->batch, y = ((const TexUse *)b)->batch;
    return x > y ? -1 : x < y;
}

static gboolean tex_older(gpointer key, gpointer value, gpointer cutoff)
{
    TexEntry *e = value;
    uint64_t eb = e->batch == ~0ull ? 0 : e->batch;
    if (eb < *(uint64_t *)cutoff) {
        m.tex_bytes -= (uint64_t)e->key.width * e->key.height *
                       MAX(e->key.pad & 0xffff, 1u) * tex_host_bpp(&e->key);
        return TRUE;
    }
    return FALSE;
}

/* evict the least recently used textures down to 3/4 of the budget */
static void tex_trim(void)
{
    guint n = g_hash_table_size(m.tex_cache), i = 0;
    TexUse *u = g_new(TexUse, n);
    GHashTableIter it;
    gpointer k, v;
    g_hash_table_iter_init(&it, m.tex_cache);
    while (g_hash_table_iter_next(&it, &k, &v)) {
        TexEntry *e = v;
        u[i].batch = e->batch == ~0ull ? 0 : e->batch;
        u[i].bytes = (uint64_t)e->key.width * e->key.height * tex_host_bpp(&e->key);
        i++;
    }
    qsort(u, n, sizeof(*u), tex_use_newer);
    uint64_t keep = 0, cutoff = 0;
    for (i = 0; i < n; i++) {
        keep += u[i].bytes;
        if (keep > TEX_BUDGET * 3 / 4) {
            cutoff = u[i].batch + 1;        /* this one and older go */
            break;
        }
    }
    g_hash_table_foreach_remove(m.tex_cache, tex_older, &cutoff);
    g_free(u);
}

/* host texture for a fetch constant, decoded once per batch */
static id<MTLTexture> get_texture(XenosGPU *g, unsigned slot)
{
    const uint32_t *f = &g->regs[0x4800 + slot * 6];
    XeUntile k = { 0 };
    k.tiled = f[0] >> 31;
    k.pitch = ((f[0] >> 22) & 0x1ff) * 32;
    k.fmt = f[1] & 0x3f;
    k.endian = (f[1] >> 6) & 3;
    k.base = f[1] & 0xfffff000;
    unsigned dim = (f[5] >> 9) & 3, depth = 1;
    if (CGETENV("X360_NO_TEX3D")) {         /* A/B: everything as 2D */
        dim = 1;
    }
    if (dim == 2) {                         /* 3D: 11/11/10-bit sizes */
        k.width = (f[2] & 0x7ff) + 1;
        k.height = ((f[2] >> 11) & 0x7ff) + 1;
        depth = ((f[2] >> 22) & 0x3ff) + 1;
    } else {
        k.width = (f[2] & 0x1fff) + 1;
        k.height = ((f[2] >> 13) & 0x1fff) + 1;
        depth = dim == 3 ? 6 : 1;
    }
    /* 3D slices / cube faces are decoded stacked vertically */
    if (dim == 2 || dim == 3) {
        k.pad = dim << 16 | depth;
        if ((uint64_t)k.height * depth > 16384) {
            depth = 16384 / k.height;
            k.pad = dim << 16 | depth;
        }
    }
    if (!k.pitch) {
        k.pitch = (k.width + 31) & ~31u;
    }
    /*
     * Mipmaps: the guest's own mip chain is not decoded; for 2D textures
     * the fetch constant allows mips on (mip_max_level > 0) a host chain is
     * generated from the base level after each decode, so minified
     * surfaces filter instead of shimmering.  X360_NO_MIPS=1 turns it off.
     */
    if (dim <= 1 && ((f[4] >> 6) & 0xf) && !CGETENV("X360_NO_MIPS")) {
        unsigned full = 1, sz = MAX(k.width, k.height);
        while (sz > 1) {
            sz >>= 1;
            full++;
        }
        k.pad |= MIN(full, ((f[4] >> 6) & 0xf) + 1u) << 24;
    }
    TexEntry *e = g_hash_table_lookup(m.tex_cache, &k);
    if (CGETENV("X360_TEXLOG_DRAW") &&
        g->draws == (uint64_t)atoll(CGETENV("X360_TEXLOG_DRAW"))) {
        fprintf(stderr, "draw %" PRIu64 " slot %u fmt %u %ux%u tiled %u endian %u"
                " base %08x fetch %08x %08x %08x %08x %08x %08x\n", g->draws,
                slot, k.fmt, k.width, k.height, k.tiled, k.endian, k.base, f[0],
                f[1], f[2], f[3], f[4], f[5]);
    }
    if (!e && CGETENV("X360_TEXLOG")) {     /* debugging: new textures */
        fprintf(stderr, "tex fmt %u %ux%u tiled %u endian %u base %08x"
                " fetch %08x %08x %08x %08x %08x %08x\n", k.fmt, k.width,
                k.height, k.tiled, k.endian, k.base, f[0], f[1], f[2], f[3],
                f[4], f[5]);
    }
    if (!e) {
        MTLTextureDescriptor *d = [MTLTextureDescriptor
            texture2DDescriptorWithPixelFormat:tex_pixel_format(&k)
                                         width:k.width
                                        height:k.height * MAX(k.pad & 0xffff, 1u)
                                     mipmapped:NO];
        if (k.pad >> 24) {
            d.mipmapLevelCount = k.pad >> 24;
        }
        d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        d.storageMode = MTLStorageModePrivate;
        e = g_new0(TexEntry, 1);
        e->key = k;
        e->tex = [m.dev newTextureWithDescriptor:d];
        e->batch = ~0ull;
        g_hash_table_insert(m.tex_cache, &e->key, e);
        m.tex_bytes += (uint64_t)k.width * k.height * MAX(k.pad & 0xffff, 1u) *
                       tex_host_bpp(&k);
    }
    /*
     * With X360_MTL_TEXCACHE=1, decode again only if the guest bytes
     * behind it were written since the last decode (GPU writes, and
     * ranges the guest makes coherent), checked once per batch.
     */
    int all = xenos_metal_decode_all;
    if (e->batch != m.batch) {
        e->batch = m.batch;
        if (tex_per_frame < 0) {
            const char *v = getenv("X360_TEXDECODE");
            tex_per_frame = !(v && !strcmp(v, "batch"));
        }
        uint32_t fr = qatomic_read(&xenos_metal_frame);
        if (!e->decoded ||
            (all && !(tex_per_frame && e->frame == fr)) ||
            x360_ram_written_epoch(k.base, tex_src_bytes(&k)) > e->epoch) {
            e->decoded = true;
            e->frame = fr;
            e->epoch = x360_ram_epoch_now();
            g_array_append_val(m.decodes, e);
        }
    }
    return e->tex;
}

static id<MTLSamplerState> get_sampler(XenosGPU *g, unsigned slot, unsigned filt)
{
    static const MTLSamplerAddressMode am[8] = {
        MTLSamplerAddressModeRepeat, MTLSamplerAddressModeMirrorRepeat,
        MTLSamplerAddressModeClampToEdge, MTLSamplerAddressModeMirrorClampToEdge,
        MTLSamplerAddressModeClampToEdge, MTLSamplerAddressModeMirrorClampToEdge,
        MTLSamplerAddressModeClampToBorderColor, MTLSamplerAddressModeClampToBorderColor,
    };
    const uint32_t *f = &g->regs[0x4800 + slot * 6];
    if (filt == 3) {
        filt = (f[3] >> 19) & 3;
    }
    unsigned cx = (f[0] >> 10) & 7, cy = (f[0] >> 13) & 7, border = f[5] & 3;
    /* mip filter (fetch constant): 0 point, otherwise linear; none when the
     * texture has no host mip chain (see get_texture) */
    unsigned mipf = 0;
    if (((f[5] >> 9) & 3) <= 1 && ((f[4] >> 6) & 0xf) && !CGETENV("X360_NO_MIPS")) {
        mipf = ((f[3] >> 23) & 3) == 0 ? 1 : 2;
    }
    /*
     * Anisotropy the guest asked for (fetch constant aniso_filter: 0/1 off,
     * 2..5 = 2:1..16:1); only useful with a mip chain.
     */
    unsigned aniso = (f[3] >> 25) & 7, maxa = 1;
    if (mipf && aniso >= 2 && aniso <= 5 && !CGETENV("X360_NO_ANISO")) {
        maxa = 1u << (aniso - 1);
    }
    uint64_t key = filt | cx << 2 | cy << 5 | border << 8 | (uint64_t)mipf << 10 |
                   (uint64_t)maxa << 12;
    id<MTLSamplerState> s = g_hash_table_lookup(m.smp_cache, &key);
    if (s) {
        return s;
    }
    MTLSamplerDescriptor *d = [MTLSamplerDescriptor new];
    d.minFilter = d.magFilter = filt == 0 ? MTLSamplerMinMagFilterNearest
                                          : MTLSamplerMinMagFilterLinear;
    d.maxAnisotropy = maxa;
    d.mipFilter = mipf == 1 ? MTLSamplerMipFilterNearest :
                  mipf == 2 ? MTLSamplerMipFilterLinear :
                              MTLSamplerMipFilterNotMipmapped;
    d.sAddressMode = am[cx];
    d.tAddressMode = am[cy];
    d.borderColor = border == 0 ? MTLSamplerBorderColorTransparentBlack :
                    border == 1 ? MTLSamplerBorderColorOpaqueBlack
                                : MTLSamplerBorderColorOpaqueWhite;
    s = [m.dev newSamplerStateWithDescriptor:d];
    [d release];
    uint64_t *k = g_new(uint64_t, 1);
    *k = key;
    g_hash_table_insert(m.smp_cache, k, s);
    return s;
}

/* ------------------------------------------------------------------ */
/* draws                                                               */

static unsigned vertices_for(unsigned prim, unsigned count)
{
    switch (prim) {
    case 4: return count / 3 * 3;
    case 5: case 6: return count >= 3 ? (count - 2) * 3 : 0;
    case 8: return count / 3 * 6;
    case 13: return count / 4 * 6;
    }
    return 0;
}

static inline uint32_t xe_gswap(uint32_t v, unsigned e)
{
    switch (e & 3) {
    case 1: return ((v & 0x00ff00ffu) << 8) | ((v >> 8) & 0x00ff00ffu);
    case 2: return __builtin_bswap32(v);
    case 3: return (v << 16) | (v >> 16);
    }
    return v;
}

/* index number tid of a draw's index stream, as xe_vs reads it */
static uint32_t read_index(const XeDraw *d, const uint32_t *imm, unsigned tid)
{
    const uint32_t *ram = m.ram.contents;
    uint32_t mask = (uint32_t)m.ram.length - 1;
    if (d->index_mode == 1) {
        uint32_t w = imm[d->index32 ? tid : tid >> 1];
        return d->index32 ? w : (w >> ((tid & 1) * 16)) & 0xffff;
    }
    if (d->index32) {
        return xe_gswap(ram[((d->index_base + tid * 4) & mask) >> 2], d->index_endian);
    }
    uint32_t a = d->index_base + tid * 2, hi = (a >> 1) & 1;
    uint32_t raw = ram[(a & mask) >> 2];
    unsigned e = d->index_endian;
    if (e == 1 || e == 2) {
        uint32_t be = xe_gswap(raw, 2);
        return hi ? (be & 0xffff) : (be >> 16);
    }
    return (xe_gswap(raw, e) >> (hi * 16)) & 0xffff;
}

/*
 * Primitive restart (PA_SU_SC_MODE_CNTL.multi_prim_ib_ena): an index equal
 * to VGT_MULTI_PRIM_IB_RESET_INDX ends the strip/fan/list and starts a new
 * one.  Expand the stream into explicit triangle corners (positions in the
 * index stream, i.e. post-VS vertex numbers) so the assembler neither
 * bridges the cut with a stray triangle nor flips the winding parity of
 * everything after an odd-length strip.
 * Returns the triangle count; *out gets 3 corners per triangle.
 */
static uint64_t restart_draws;

static unsigned restart_corners(const XeDraw *d, const uint32_t *imm,
                                uint32_t reset, uint32_t *out, unsigned cap)
{
    unsigned n = 0, run = 0;
    uint32_t c0 = 0, c1 = 0;                /* fan centre / previous two */
    uint32_t prev2 = 0, prev1 = 0;
    uint32_t rmask = d->index32 ? 0xffffffffu : 0xffff;
    for (unsigned tid = 0; tid < d->count; tid++) {
        uint32_t idx = read_index(d, imm, tid);
        if ((idx & rmask) == (reset & rmask)) {
            run = 0;
            continue;
        }
        switch (d->prim) {
        case 4:                             /* list */
            if (run == 0) {
                c0 = tid;
            } else if (run == 1) {
                c1 = tid;
            } else if (n + 1 <= cap) {
                out[n * 3] = c0; out[n * 3 + 1] = c1; out[n * 3 + 2] = tid;
                n++;
            }
            run = run == 2 ? 0 : run + 1;
            continue;
        case 5:                             /* fan */
            if (run == 0) {
                c0 = tid;
            } else if (run >= 2 && n + 1 <= cap) {
                out[n * 3] = c0; out[n * 3 + 1] = prev1; out[n * 3 + 2] = tid;
                n++;
            }
            break;
        default:                            /* strip */
            if (run >= 2 && n + 1 <= cap) {
                if ((run - 2) & 1) {
                    out[n * 3] = prev1; out[n * 3 + 1] = prev2;
                } else {
                    out[n * 3] = prev2; out[n * 3 + 1] = prev1;
                }
                out[n * 3 + 2] = tid;
                n++;
            }
            break;
        }
        prev2 = prev1;
        prev1 = tid;
        run++;
    }
    return n;
}

static bool draw_body(XenosGPU *g, uint32_t initiator, const uint32_t *imm,
                      unsigned nimm, uint32_t index_base, uint32_t index_info)
{
    uint32_t *R = g->regs;
    unsigned prim = initiator & 0x3f, srcsel = (initiator >> 6) & 3;
    unsigned count = initiator >> 16;
    unsigned mode = R[0x2208] & 7;
    unsigned nverts = vertices_for(prim, count);

    if (!m.on) {
        return false;
    }
    if (CGETENV("X360_SWLOG")) {            /* why draws fall back to software */
        static unsigned n;
        bool fb = (mode != 4 && mode != 5) ||
                  (!nverts && !(prim == 4 || prim == 5 || prim == 6 || prim == 8 || prim == 13));
        static unsigned hist[8][64];
        if (fb) {
            hist[mode & 7][prim & 63]++;
            if (n++ < 100) {
                fprintf(stderr, "swdraw mode %u prim %u count %u srcsel %u\n",
                        mode, prim, count, srcsel);
            }
            if (!(n % 2000)) {
                fprintf(stderr, "swdraw hist after %u:", n);
                for (int a = 0; a < 8; a++) {
                    for (int b = 0; b < 64; b++) {
                        if (hist[a][b]) {
                            fprintf(stderr, " m%u/p%u=%u", a, b, hist[a][b]);
                        }
                    }
                }
                fprintf(stderr, "\n");
                memset(hist, 0, sizeof(hist));
            }
        }
    }
    if (mode != 4 && mode != 5) {
        return false;
    }
    if (prim == 1 && !CGETENV("X360_POINTS_SW")) {
        /*
         * Point lists (particles) are not rendered by either path yet;
         * skip them here rather than wait for the GPU to go idle for the
         * software fallback.
         */
        return true;
    }
    if (!nverts) {
        return prim == 4 || prim == 5 || prim == 6 || prim == 8 || prim == 13;
    }
    @autoreleasepool {
        unsigned ms = (R[0x2000] >> 16) & 3;
        unsigned nsamp = ms == 0 ? 1 : ms == 1 ? 2 : 4;
        const XenosShaderInfo *info = NULL;
        if (xenos_metal_skip_ps &&
            (uint32_t)hash_code(g->ps, g->ps_size, 0) == xenos_metal_skip_ps) {
            return true;
        }
        bool pending = false;
        /*
         * Host render target path: needs only the shader library here (the
         * pipeline depends on the pass's attachments, known at flush).
         */
        bool want_hr = hr.on && xenos_metal_hostrt_live && hr_regs_ok(R);
        {
            /* X360_HOSTRT_EXCLPS=hash,hash (debugging): those PS via EDRAM;
             * mode 64 bit in X360_HOSTRT_EXCL: depth-only draws too */
            static char *ex = (char *)-1;
            if (ex == (char *)-1) {
                ex = getenv("X360_HOSTRT_EXCLPS");
            }
            if (want_hr && ex) {
                char h[16];
                snprintf(h, sizeof(h), "%08x", (uint32_t)hash_code(g->ps, g->ps_size, 0));
                want_hr = !strstr(ex, h);
            }
            const char *xe = getenv("X360_HOSTRT_EXCL");
            if (want_hr && xe && (strtol(xe, NULL, 0) & 64) && (R[0x2208] & 7) == 5) {
                want_hr = false;
            }
        }
        /*
         * Screen-space passes (a quad or a rect: post-processing, the HUD)
         * wait for their pipeline: skipping one leaves the frame half
         * composed, skipping a mesh only hides it for a frame.
         * X360_SHADER_SKIP_QUADS=1: skip them too.
         */
        m.shader_must_wait = (count <= 4 && !CGETENV("X360_SHADER_SKIP_QUADS")) ||
                             m.mx_draw;
        PsLib *hpl = NULL;
        if (want_hr) {
            /*
             * Library still building: this draw takes the EDRAM path, which
             * waits or skips as configured (skipping here would lose every
             * draw while the shader cache is cold).
             */
            hpl = ps_lib(g);
            if (dispatch_group_wait(hpl->done, shader_sync_now() || m.shader_must_wait
                                               ? DISPATCH_TIME_FOREVER
                                                                 : DISPATCH_TIME_NOW) ||
                hpl->failed) {
                hr_why[WHY_COMPILE]++;
                want_hr = false;
            }
        }
        id<MTLComputePipelineState> vs = get_vs(g, &pending);
        id<MTLRenderPipelineState> ps = nil;
        if (want_hr) {
            info = &hpl->info;
        } else {
            ps = get_ps(g, nsamp, &info, &pending);
        }
        if (pending) {
            m.skipped_draws++;          /* pipeline still building */
            return true;
        }
        if (!vs || (!ps && !want_hr)) {
            if (CGETENV("X360_SWLOG")) {
                fprintf(stderr, "swdraw: shader compile failed (vs %p ps %p)\n", vs, ps);
            }
            return false;
        }
        unsigned ninterp = MIN(((R[0x2180] >> 20) & 0xf) + 1, 16u);
        unsigned stride = 1 + ninterp;
        uint32_t vbytes = count * stride * 16;
        uint32_t ibytes = srcsel == 1 ? (nimm * 4 + 255) & ~255u : 0;

        bool restart = ((R[0x2205] >> 21) & 1) && srcsel != 2 &&
                       (prim == 4 || prim == 5 || prim == 6);
        uint32_t cbytes = restart ? (count * 3 * 4 + 255) & ~255u : 0;
        ensure_space(ST_BYTES + 256, vbytes + 256, ibytes + cbytes);

        PendingDraw p = { .vs = vs, .ps = ps, .nverts = nverts, .nsamp = nsamp };
        p.ntex = info->ntex;
        for (unsigned k = 0; k < p.ntex; k++) {
            p.tex[k] = get_texture(g, info->tex_slot[k]);
            p.smp[k] = get_sampler(g, info->tex_slot[k], info->tex_filter[k]);
        }
        p.st_off = snapshot(g);
        p.d.count = count;
        p.d.prim = prim;
        p.d.index_mode = srcsel == 2 ? 2 : srcsel == 1 ? 1 : 0;
        p.d.index32 = (initiator >> 11) & 1;
        p.d.index_endian = (index_info >> 30) & 3;
        p.d.index_base = index_base;
        if (srcsel == 1) {
            memcpy((uint8_t *)m.imm.contents + m.imm_used, imm, nimm * 4);
            p.d.index_base = m.imm_used / 4;
            m.imm_used += ibytes;
        }
        p.d.ninterp = ninterp;
        p.d.stride = stride;
        if (restart && m.imm_used + cbytes <= IMM_RING) {
            /* primitive restart: explicit corner table in the imm ring */
            {
                const uint32_t *iw = (const uint32_t *)m.imm.contents + p.d.index_base;
                uint32_t *out = (uint32_t *)((uint8_t *)m.imm.contents + m.imm_used);
                unsigned ntri = restart_corners(&p.d, iw, R[0x2103], out, count);
                p.d.corner_base = m.imm_used / 4;
                p.d.prim = 0x40;
                p.nverts = ntri * 3;
                m.imm_used += cbytes;
                restart_draws++;
                if (!ntri) {
                    return true;
                }
            }
        }
        p.d.vtx_base = m.vtx_used / 16;
        m.vtx_used += (vbytes + 255) & ~255u;
        if (CGETENV("X360_VTXDBG") && vdbg_n < G_N_ELEMENTS(vdbg)) {
            vdbg[vdbg_n++] = (VtxDbg){ g->draws, p.d.vtx_base, count, stride,
                                       prim, R[0x2206],
                                       (uint32_t)hash_code(g->vs, g->vs_size, 0) };
        }

        /* scissor: window scissor (+ window offset) within screen scissor */
        uint32_t tl = R[0x2081], br = R[0x2082], woff = R[0x2080];
        int x0 = tl & 0x7fff, y0 = (tl >> 16) & 0x7fff;
        int x1 = br & 0x7fff, y1 = (br >> 16) & 0x7fff;
        if (!(tl >> 31)) {
            int ox = ((int32_t)(woff << 17)) >> 17, oy = ((int32_t)(woff << 1)) >> 17;
            x0 += ox; x1 += ox; y0 += oy; y1 += oy;
        }
        uint32_t stl = R[0x200e], sbr = R[0x200f];
        x0 = MAX(x0, (int)(stl & 0x7fff)); y0 = MAX(y0, (int)((stl >> 16) & 0x7fff));
        x1 = MIN(x1, (int)(sbr & 0x7fff)); y1 = MIN(y1, (int)((sbr >> 16) & 0x7fff));
        x0 = MAX(x0, 0); y0 = MAX(y0, 0);
        x1 = MIN(x1, RT_SIZE); y1 = MIN(y1, RT_SIZE);
        {
            /*
             * Nothing lands outside the surface pitch or past the end of
             * the EDRAM (rows from the lowest bound base tile), so a pass
             * never needs to be bigger than that.
             */
            unsigned pitch = R[0x2000] & 0x3fff;
            unsigned sxn = ms >= 2 ? 2 : 1, syn = ms >= 1 ? 2 : 1;
            unsigned tiles_x = MAX((pitch * sxn + 79) / 80, 1u);
            unsigned base = R[0x2002] & 0xfff;
            for (int rt = 0; rt < 4; rt++) {
                uint32_t ci = R[rt == 0 ? 0x2001 : 0x2002 + rt];
                if (rt == 0 || ((R[0x2104] >> (rt * 4)) & 0xf)) {
                    base = MIN(base, ci & 0xfff);
                }
            }
            unsigned rows = (2048 - MIN(base, 2047u)) / tiles_x * 16 / syn;
            if (pitch) {
                x1 = MIN(x1, (int)pitch);
            }
            y1 = MIN(y1, (int)MAX(rows, 16u));
        }
        if (x1 <= x0 || y1 <= y0) {
            return true;                        /* fully scissored */
        }
        p.sc = (MTLScissorRect){ x0, y0, x1 - x0, y1 - y0 };
        p.clamp_depth = ((R[0x2204] >> 16) & 1) ||  /* PA_CL_CLIP_CNTL.clip_disable */
                        CGETENV("X360_MTL_NOZCLIP");
        /* render targets this draw writes (EDRAM ownership, host RTs) */
        {
            bool depth_only = (R[0x2208] & 7) == 5;
            p.ms = ms;
            p.pitch = R[0x2000] & 0x3fff;
            p.dc = R[0x2200];
            p.srm = R[0x210d];
            p.srmb = R[0x210c];
            p.cw_front = (R[0x2205] >> 2) & 1;
            for (int k = 0; k < 4; k++) {
                uint32_t ci = R[k == 0 ? 0x2001 : 0x2002 + k];
                unsigned msk = (R[0x2104] >> (k * 4)) & 0xf;
                p.cfmt[k] = 0xff;
                if (!depth_only && msk && (k == 0 || ((info->written >> k) & 1))) {
                    p.cfmt[k] = (ci >> 16) & 0xf;
                    p.cbase[k] = ci & 0xfff;
                }
            }
            p.zused = (p.dc & 3) != 0;
            p.zbase = R[0x2002] & 0xfff;
            p.zfloat = (R[0x2002] >> 16) & 1;
            if (want_hr && hr_draw_aliases(&p)) {
                /*
                 * Its targets overlap in EDRAM within the scissor (games
                 * rely on not drawing there): whole-rectangle stores of
                 * host surfaces would clobber each other, the EDRAM path
                 * only writes what is rasterized.
                 */
                want_hr = false;
                ps = get_ps(g, nsamp, &info, &pending);
                if (pending) {
                    m.skipped_draws++;
                    return true;
                }
                if (!ps) {
                    return false;
                }
                p.ps = ps;
                hr.alias_draws++;
                hr_why[WHY_ALIAS]++;
            }
            p.hr = want_hr;
            if (want_hr) {
                static const uint16_t fc_regs[14] = {
                    0x2000, 0x2001, 0x2003, 0x2004, 0x2005, 0x2104, 0x2201, 0x2209,
                    0x220a, 0x220b, 0x2202, 0x2200, 0x2002, 0x2208,
                };
                for (int k = 0; k < 14; k++) {
                    p.fcv[k] = R[fc_regs[k]];
                }
                if (CGETENV("X360_HOSTRT_DBG") && (atoi(CGETENV("X360_HOSTRT_DBG")) & 8)) {
                    p.fcv[10] &= ~8u;           /* debugging: no alpha test */
                }
                if (CGETENV("X360_HOSTRT_DBG") &&
                    (!CGETENV("X360_HOSTRT_DBG_PITCH") ||
                     atoi(CGETENV("X360_HOSTRT_DBG_PITCH")) == (int)p.pitch)) {
                    p.d.dbg = atoi(CGETENV("X360_HOSTRT_DBG"));
                }
                p.pl = hpl;
                memcpy(p.blend, &R[0x2105], sizeof(p.blend));
                uint32_t sc_mode = R[0x2205];
                float scale = 0.0f, off = 0.0f;
                if ((sc_mode >> 11) & 1) {
                    memcpy(&scale, &R[0x2380], 4);
                    memcpy(&off, &R[0x2381], 4);
                } else if ((sc_mode >> 12) & 1) {
                    memcpy(&scale, &R[0x2382], 4);
                    memcpy(&off, &R[0x2383], 4);
                }
                p.zslope = isfinite(scale) ? scale / 16.0f : 0.0f;
                p.zbias = isfinite(off) ? off * 16777216.0f : 0.0f;
                if (!p.zused && p.cfmt[0] == 0xff && p.cfmt[1] == 0xff &&
                    p.cfmt[2] == 0xff && p.cfmt[3] == 0xff) {
                    return true;                /* writes nothing */
                }
                /* start building its pipeline for its own attachments */
                HrSig sg = hr_draw_sig(&p);
                bool pd = false;
                hr_draw_pso(&p, &sg, &pd);
            }
        }

        if (frame_log()) {
            fprintf(stderr, "draw prim %u n %u mode %u ms %u pitch %u ci %08x %08x %08x %08x di %08x "
                    "dc %08x mask %04x bc %08x sc %d,%d %ux%u vte %03x ps %08x vs %08x\n",
                    prim, count, mode, ms, R[0x2000] & 0x3fff, R[0x2001], R[0x2003], R[0x2004],
                    R[0x2005], R[0x2002], R[0x2200], R[0x2104], R[0x2201], x0, y0, x1 - x0,
                    y1 - y0, R[0x2206], (uint32_t)hash_code(g->ps, g->ps_size, 0),
                    (uint32_t)hash_code(g->vs, g->vs_size, 0));
            log_textures(g);
            for (unsigned sl = 0; sl < 96; sl++) {   /* vertex fetch constants */
                uint32_t f0 = R[0x4800 + sl * 2], f1 = R[0x4800 + sl * 2 + 1];
                if ((f0 & 3) == 3 && (f0 & ~3u)) {
                    fprintf(stderr, "   vf%u addr %08x size %u endian %u\n", sl,
                            f0 & ~3u, (f1 >> 2) & 0xffffff, f1 & 3);
                }
            }
            fprintf(stderr, "   const vs %08x ps %08x\n", R[0x2307], R[0x2308]);
            fprintf(stderr, "   src %u idx32 %u restart_ena %u reset %08x indx_off %08x min %08x max %08x ib %08x info %08x\n",
                    srcsel, (initiator >> 11) & 1, (R[0x2205] >> 21) & 1, R[0x2103], R[0x2102],
                    R[0x2101], R[0x2100], index_base, index_info);
        }
        if (m.npend == m.cap) {
            m.cap = m.cap ? m.cap * 2 : 256;
            m.pend = g_renew(PendingDraw, m.pend, m.cap);
        }
        m.pend[m.npend++] = p;
        m.draws++;
        if (xenos_metal_prof || CGETENV("X360_MTLPROF")) {
            size_t ll = strlen(cmd_label);
            snprintf(cmd_label + ll, sizeof(cmd_label) - ll, " ps%08x/%u/n%u",
                     (uint32_t)hash_code(g->ps, g->ps_size, 0), prim, count);
            uint32_t vb = p.d.vtx_base, st_ = p.d.stride;
            /* (a sync per draw: only on request, it splits every batch) */
            if (count <= 4 && CGETENV("X360_MTLPROF_VERTS")) {
                xenos_metal_sync();
                float *v = (float *)m.vtx.contents;
                fprintf(stderr, "verts ps%08x:", (uint32_t)hash_code(g->ps, g->ps_size, 0));
                for (unsigned k = 0; k < count; k++) {
                    float *q = v + (vb + k * st_) * 4;
                    fprintf(stderr, " (%g %g %g %g)", q[0], q[1], q[2], q[3]);
                }
                fprintf(stderr, " vte %03x clip %08x\n", R[0x2206], R[0x2204]);
            }
        }
    }
    return true;
}

/* ------------------------------------------------------------------ */
/* memory export                                                       */

static const XenosMemExport *mx_info(const uint32_t *code, unsigned n)
{
    uint64_t key = hash_code(code, n, 0x4d58);
    XenosMemExport *mx = g_hash_table_lookup(m.mx_cache, &key);

    if (!mx) {
        uint64_t *k = g_new(uint64_t, 1);
        *k = key;
        mx = g_new0(XenosMemExport, 1);
        if (code && n) {
            xenos_memexport_scan(code, n, mx);
        }
        g_hash_table_insert(m.mx_cache, k, mx);
    }
    return mx;
}

/* bytes per element of a memory export format, 0 if unsupported */
static unsigned mx_elem_bytes(unsigned fmt)
{
    switch (fmt) {
    case 2: case 8: case 9:
        return 1;
    case 3: case 4: case 5: case 10: case 15: case 24: case 30:
        return 2;
    case 6: case 7: case 14: case 16: case 17: case 25: case 31: case 36:
    case 50: case 54: case 55: case 56:
        return 4;
    case 26: case 32: case 37:
        return 8;
    case 38:
        return 16;
    }
    return 0;
}

/*
 * The guest memory a draw's exports can write, from the stream constants
 * the shader builds eA from: textures decoded from it are stale afterwards.
 */
static void mx_mark(XenosGPU *g, const XenosMemExport *mx, bool pixel)
{
    uint32_t *R = g->regs;
    unsigned base = R[pixel ? 0x2308 : 0x2307] & 0x1ff;

    if (mx->em && !mx->nstreams) {
        static bool warned;
        if (!warned) {
            warned = true;
            qemu_log_mask(LOG_UNIMP, "xenos: memory export with an address "
                          "not taken from a constant\n");
        }
    }
    for (unsigned i = 0; i < mx->nstreams; i++) {
        unsigned c = base + mx->stream[i];
        if (c >= 512) {
            continue;
        }
        const uint32_t *s = &R[0x4000 + c * 4];
        if ((s[0] >> 30) != 1 || (s[2] >> 20) != 0x4b0 ||
            (s[3] >> 23) != 0x96) {
            continue;                           /* not set up as a stream */
        }
        unsigned bytes = mx_elem_bytes((s[2] >> 8) & 0x3f);
        uint64_t len = (uint64_t)(s[3] & 0x7fffff) * bytes;
        if (len) {
            x360_ram_gpu_wrote((s[0] << 2) & 0x1fffffff,
                               (uint32_t)MIN(len, 0x20000000ull));
        }
    }
}

/*
 * A draw that rasterizes nothing (memory export draws often set no EDRAM
 * mode, use point lists or are scissored away) still runs its vertex
 * shader for the exports.
 */
static void mx_vs_only(XenosGPU *g, uint32_t initiator, const uint32_t *imm,
                       unsigned nimm, uint32_t index_base, uint32_t index_info)
{
    unsigned srcsel = (initiator >> 6) & 3, count = initiator >> 16;
    bool pending = false;

    if (!count) {
        return;
    }
    m.shader_must_wait = true;
    id<MTLComputePipelineState> vs = get_vs(g, &pending);
    if (!vs) {
        return;
    }
    unsigned ninterp = MIN(((g->regs[0x2180] >> 20) & 0xf) + 1, 16u);
    unsigned stride = 1 + ninterp;
    uint32_t vbytes = count * stride * 16;
    uint32_t ibytes = srcsel == 1 ? (nimm * 4 + 255) & ~255u : 0;
    ensure_space(ST_BYTES + 256, vbytes + 256, ibytes);

    PendingDraw p = { .vs = vs, .vs_only = true };
    p.st_off = snapshot(g);
    p.d.count = count;
    p.d.prim = initiator & 0x3f;
    p.d.index_mode = srcsel == 2 ? 2 : srcsel == 1 ? 1 : 0;
    p.d.index32 = (initiator >> 11) & 1;
    p.d.index_endian = (index_info >> 30) & 3;
    p.d.index_base = index_base;
    if (srcsel == 1) {
        memcpy((uint8_t *)m.imm.contents + m.imm_used, imm, nimm * 4);
        p.d.index_base = m.imm_used / 4;
        m.imm_used += ibytes;
    }
    p.d.ninterp = ninterp;
    p.d.stride = stride;
    p.d.vtx_base = m.vtx_used / 16;
    m.vtx_used += (vbytes + 255) & ~255u;
    if (m.npend == m.cap) {
        m.cap = m.cap ? m.cap * 2 : 256;
        m.pend = g_renew(PendingDraw, m.pend, m.cap);
    }
    m.pend[m.npend++] = p;
}

bool xenos_metal_draw(XenosGPU *g, uint32_t initiator, const uint32_t *imm,
                      unsigned nimm, uint32_t index_base, uint32_t index_info)
{
    if (!m.on) {
        return false;
    }
    const XenosMemExport *vmx = mx_info(g->vs, g->vs_size);
    const XenosMemExport *pmx = mx_info(g->ps, g->ps_size);
    if (!vmx->em && !pmx->em) {
        return draw_body(g, initiator, imm, nimm, index_base, index_info);
    }
    /*
     * Exports write guest memory that later draws may fetch from (and
     * earlier ones may still read): the draw gets a batch of its own, and
     * its pipelines are never skipped.
     */
    @autoreleasepool {
        flush_draws();
        uint64_t queued = m.draws;
        m.mx_draw = true;
        bool ok = draw_body(g, initiator, imm, nimm, index_base, index_info);
        m.mx_draw = false;
        bool full = m.draws != queued;
        if (!full && vmx->em) {
            mx_vs_only(g, initiator, imm, nimm, index_base, index_info);
            ok = true;
        }
        if (full || vmx->em) {
            m.mx_draws++;
            mx_mark(g, vmx, false);
        }
        if (full) {
            mx_mark(g, pmx, true);
        }
        flush_draws();
        return ok;
    }
}

/* ------------------------------------------------------------------ */
/* resolve                                                             */

void xenos_metal_resolve(XenosGPU *g, int x0, int y0, int x1, int y1)
{
    uint32_t *R = g->regs;
    uint32_t cc = R[0x2318];
    unsigned cmd = (cc >> 20) & 3;
    bool copy = cmd != 3 && R[0x2319];
    bool cl_color = (cc >> 8) & 1, cl_depth = (cc >> 9) & 1;

    if (CGETENV("X360_RSLOG")) {
        fprintf(stderr, "resolve rect %d,%d-%d,%d copy %d clear %d/%d\n", x0, y0, x1, y1,
                copy, cl_color, cl_depth);
    }
    if (x1 <= x0 || y1 <= y0 || (!copy && !cl_color && !cl_depth)) {
        return;
    }
    if (frame_log() || CGETENV("X360_RSLOG")) {
        fprintf(stderr, "resolve %d,%d-%d,%d cc %08x dst %08x pitch %08x info %08x ci %08x %08x di %08x ms %u\n",
                x0, y0, x1, y1, cc, R[0x2319], R[0x231a], R[0x231b], R[0x2001], R[0x2003],
                R[0x2002], (R[0x2000] >> 16) & 3);
    }
    flush_draws();
    HrSurf *rs_src = NULL;              /* resolve straight from this surface */
    if (hr.on) {
        /* the resolve reads EDRAM, the clear writes it */
        unsigned pitch = R[0x2000] & 0x3fff, ms = (R[0x2000] >> 16) & 3;
        unsigned src_sel = cc & 7;
        uint32_t ci = R[src_sel == 0 ? 0x2001 : 0x2002 + (src_sel & 3)];
        uint32_t di = R[0x2002];
        HrRect rr = { x0, y0, x1, y1 };
        unsigned ts, tl;
        if (copy) {
            /*
             * A host surface holding the whole source rectangle resolves
             * directly: no store to EDRAM first.
             */
            HrSurf *s = src_sel < 4 ? hr_find(ci & 0xfff, pitch, ms, (ci >> 16) & 0xf, false)
                                    : hr_find(di & 0xfff, pitch, ms, HR_DEPTH, (di >> 16) & 1);
            if (s && !s->pclear && hr_contains(s->valid, rr) &&
                !xenos_metal_hr_no_texresolve()) {
                rs_src = s;
                hr.tex_resolves++;
            } else if (src_sel < 4) {
                hr_tiles(ci & 0xfff, pitch, ms, hr_wide((ci >> 16) & 0xf), y0, y1, &ts, &tl);
                hr_sw = SW_RESOLVE;
                hr_edram_access(ts, tl, false, NULL, 0);
            } else {
                hr_tiles(di & 0xfff, pitch, ms, false, y0, y1, &ts, &tl);
                hr_sw = SW_RESOLVE;
                hr_edram_access(ts, tl, false, NULL, 0);
            }
        }
        /*
         * A clear overwrites the whole dirty part of the surface it targets:
         * that part needs no store first.
         */
        HrSurf *cs[2] = {
            cl_color && src_sel < 4 ? hr_find(ci & 0xfff, pitch, ms, (ci >> 16) & 0xf, false)
                                    : NULL,
            cl_depth ? hr_find(di & 0xfff, pitch, ms, HR_DEPTH, (di >> 16) & 1) : NULL,
        };
        for (int k = 0; k < 2; k++) {
            HrSurf *t = cs[k];
            if (!t) {
                continue;
            }
            if (!hr_empty(t->dirty) && hr_contains(rr, t->dirty)) {
                t->dirty = (HrRect){ 0, 0, 0, 0 };  /* all overwritten */
                hr.clear_drops++;
            }
            hr_sw = SW_CLEAR;
            hr_store(t);                    /* what lies outside the clear */
            /*
             * The surface becomes the cleared rectangle, cleared by the next
             * pass's load action (EDRAM is cleared as well below).
             */
            t->valid = rr;
            t->pclear = true;
            if (k == 0) {
                unsigned f = (ci >> 16) & 0xf;
                t->pc = hr_c_unpack(f, R[0x231f], R[0x231e]);
            } else {
                uint32_t w = R[0x231d];
                t->pz = (di >> 16) & 1 ? hr_c_20e4(w >> 8) : (w >> 8) / 16777215.0;
                t->pst = w & 0xff;
            }
        }
        if (cl_color && src_sel < 4) {
            hr_tiles(ci & 0xfff, pitch, ms, hr_wide((ci >> 16) & 0xf), y0, y1, &ts, &tl);
            hr_sw = SW_CLEARW;
            hr_edram_access(ts, tl, true, cs, 2);
        }
        if (cl_depth) {
            hr_tiles(di & 0xfff, pitch, ms, false, y0, y1, &ts, &tl);
            hr_sw = SW_CLEARW;
            hr_edram_access(ts, tl, true, cs, 2);
        }
    }
    ensure_space(ST_BYTES + 256, 0, 0);
    @autoreleasepool {
        uint32_t st = snapshot(g);
        XeResolveArgs a = { x0, y0, x1, y1, copy, cl_color, cl_depth, 0 };
        id<MTLComputeCommandEncoder> ce = [cmdbuf() computeCommandEncoder];
        [ce setBuffer:m.edram offset:0 atIndex:0];
        [ce setBuffer:m.ram offset:0 atIndex:1];
        [ce setBuffer:m.st offset:st atIndex:2];
        [ce setBytes:&a length:sizeof(a) atIndex:3];
        if (copy) {
            unsigned dfmt = (R[0x231b] >> 7) & 0x3f;
            bool block;
            unsigned lb;
            switch (dfmt) {
            case 2: case 8: case 9: lb = 0; break;
            case 3: case 4: case 10: case 15: case 24: case 30: lb = 1; break;
            case 26: case 32: case 37: lb = 3; break;
            default: lb = 2;
            }
            (void)block;
            unsigned per = lb >= 2 ? 1 : 4 >> lb;
            unsigned w = (x1 - (x0 & ~(int)(per - 1)) + per - 1) / per;
            {   /* the resolve writes guest RAM behind QEMU's back */
                uint32_t dp = R[0x231a];
                uint64_t dw = (dp & 0x3fff) ? (dp & 0x3fff) : (uint32_t)x1;
                uint64_t dh = ((dp >> 16) & 0x3fff) ? ((dp >> 16) & 0x3fff)
                                                  : (uint32_t)(y1 - (y0 & ~31));
                dw = (dw + 31) & ~31ull;
                dh = (dh + 31) & ~31ull;
                x360_ram_gpu_wrote(R[0x2319] & 0x1fffffff,
                                   (uint32_t)MIN((dw * dh) << lb, (uint64_t)64 << 20));
            }
            if (rs_src) {
                bool z = rs_src->fmt == HR_DEPTH, msa = rs_src->nsamp > 1;
                [ce setComputePipelineState:z ? (msa ? hr.rs_zms : hr.rs_z)
                                              : (msa ? hr.rs_cms : hr.rs_c)];
                [ce setTexture:rs_src->tex atIndex:0];
                if (z) {
                    [ce setTexture:rs_src->sview atIndex:1];
                }
                XeResolveArgs ra = a;
                ra.pad = rs_src->dfloat;        /* (texture depth: 20e4 or not) */
                [ce setBytes:&ra length:sizeof(ra) atIndex:3];
            } else {
                [ce setComputePipelineState:m.resolve];
            }
            [ce dispatchThreads:MTLSizeMake(w, y1 - y0, 1)
                threadsPerThreadgroup:MTLSizeMake(16, 8, 1)];
            if (rs_src) {
                [ce setBytes:&a length:sizeof(a) atIndex:3];     /* (the clear) */
            }
        }
        if (cl_color || cl_depth) {
            [ce setComputePipelineState:m.clear];
            [ce dispatchThreads:MTLSizeMake(x1 - x0, y1 - y0, 1)
                threadsPerThreadgroup:MTLSizeMake(16, 8, 1)];
        }
        [ce endEncoding];
        if (strlen(cmd_label) < 200) {
            char t[64];
            snprintf(t, sizeof(t), " R%dx%d", x1 - x0, y1 - y0);
            strcat(cmd_label, t);
        }
        commit();
    }
}

/* ------------------------------------------------------------------ */
/* setup                                                               */

void xenos_metal_counters(uint64_t c[5])
{
    c[0] = m.draws;
    c[1] = m.tex_decodes;
    c[2] = m.flushes;
    c[3] = m.pso_builds;
    c[4] = m.tex_bytes;
}

void xenos_metal_stats(char *buf, size_t len)
{
    snprintf(buf, len, "metal draws %" PRIu64 " flushes %" PRIu64 " syncs %"
             PRIu64 " shaders %" PRIu64 " (%" PRId64 " ms, pso %" PRIu64 "/%" PRId64 " ms, cache %" PRIu64 "/%" PRIu64
             " (%" PRIu64 " uncacheable), skipped %" PRIu64 ", stall %" PRId64 " ms) wait %" PRId64
             " ms gpu %" PRId64 " ms (vs %" PRId64 ") busy %" PRId64 " ms cbs %" PRIu64
             " restart %" PRIu64,
             m.draws, m.flushes,
             m.syncs, m.compiles, m.compile_ns / 1000000, m.pso_builds, m.pso_ns / 1000000,
             m.arch_hits, m.arch_hits + m.arch_misses, m.arch_fail, m.skipped_draws,
             m.stall_ns / 1000000,
             m.wait_ns / 1000000,
             qatomic_read(&m.gpu_ns) / 1000000,
             qatomic_read(&m.gpu_vs_ns) / 1000000, m.busy_ns / 1000000, m.cbs,
             restart_draws);
    size_t l = strlen(buf);
    if (hr.on && l + 500 < len) {
        l += snprintf(buf + l, len - l, " hostrt draws %" PRIu64 " rov %" PRIu64
                      " passes %" PRIu64 " loads %" PRIu64 " stores %" PRIu64
                      " evict %" PRIu64 " skip %" PRIu64 " alias %" PRIu64,
                      hr.draws, hr.rov_draws, hr.passes, hr.loads, hr.stores,
                      hr.evicts, hr.skipped, hr.alias_draws);
        l += snprintf(buf + l, len - l, " texres %" PRIu64 " cleardrop %" PRIu64
                      " hwclear %" PRIu64, hr.tex_resolves, hr.clear_drops, hr.hw_clears);
        l += snprintf(buf + l, len - l, " rovwhy atest %" PRIu64 " eq %" PRIu64
                      " stencil %" PRIu64 " fmt %" PRIu64 " kill %" PRIu64,
                      hr_why[WHY_ATEST], hr_why[WHY_EQ], hr_why[WHY_STENCIL],
                      hr_why[WHY_FMT], hr_why[WHY_KILL]);
        l += snprintf(buf + l, len - l, " storewhy rov %" PRIu64 " alias %" PRIu64
                      " resolve %" PRIu64 " clear %" PRIu64 " clearw %" PRIu64 " grow %" PRIu64
                      " sync %" PRIu64 " evict %" PRIu64 " other %" PRIu64,
                      hr_swn[SW_ROV], hr_swn[SW_ALIAS], hr_swn[SW_RESOLVE], hr_swn[SW_CLEAR],
                      hr_swn[SW_CLEARW], hr_swn[SW_GROW], hr_swn[SW_SYNC], hr_swn[SW_EVICT],
                      hr_swn[SW_OTHER]);
    }
    if (l + 40 < len) {
        if (m.mx_draws) {
            l += snprintf(buf + l, len - l, " memexport %" PRIu64, m.mx_draws);
        }
        l += snprintf(buf + l, len - l, " cpuposts %" PRIu64 " commits", m.cpu_posts);
    }
    for (int i = 0; i < 4096 && l + 24 < len; i++) {
        if (commit_sites[i]) {
            l += snprintf(buf + l, len - l, " %d:%" PRIu64, i, commit_sites[i]);
        }
    }
}

/*
 * GPU keep-alive.  macOS scales the GPU clock with how busy it is, and an
 * emulated frame is a burst of dependent work followed by idle time, so the
 * GPU settles at low clocks and frames take much longer.  While the guest
 * renders, keep one threadgroup (32 threads: a sliver of one core) spinning
 * on a queue of its own so the GPU stays clocked up.  X360_GPU_KEEPALIVE=0
 * turns it off.
 */
static void *keepalive_fn(void *opaque)
{
    @autoreleasepool {
        static const char *src =
            "#include <metal_stdlib>\n"
            "using namespace metal;\n"
            "kernel void spin(device float *o [[buffer(0)]],\n"
            "                 uint id [[thread_position_in_grid]]) {\n"
            "    float x = float(id);\n"
            "    for (int i = 0; i < 40000; i++) { x = fma(x, 1.0000001f, 0.5f); }\n"
            "    o[id] = x;\n"
            "}\n";
        NSError *err = nil;
        id<MTLLibrary> lib = [m.dev newLibraryWithSource:@(src) options:nil error:&err];
        id<MTLFunction> f = [lib newFunctionWithName:@"spin"];
        id<MTLComputePipelineState> pso =
            [m.dev newComputePipelineStateWithFunction:f error:&err];
        id<MTLCommandQueue> q = [m.dev newCommandQueue];
        id<MTLBuffer> buf = [m.dev newBufferWithLength:4096
                                               options:MTLResourceStorageModeShared];
        if (!pso || !q || !buf) {
            fprintf(stderr, "xenos-metal: GPU keep-alive unavailable\n");
            return NULL;
        }
        uint64_t last_draws = 0;
        int64_t last_active = 0;
        for (;;) {
            int64_t now = get_clock();
            uint64_t d = qatomic_read(&m.draws);
            if (d != last_draws) {
                last_draws = d;
                last_active = now;
            }
            if (now - last_active > 500 * 1000000LL) {
                g_usleep(20000);                /* guest not rendering */
                continue;
            }
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                [e setComputePipelineState:pso];
                [e setBuffer:buf offset:0 atIndex:0];
                [e dispatchThreads:MTLSizeMake(32, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [e endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }
        }
    }
    return NULL;
}

bool xenos_metal_init(XenosGPU *g, void *ram, size_t ram_size)
{
    const char *e = getenv("X360_GPU");

    if (e && !strcmp(e, "soft")) {
        return false;
    }
    @autoreleasepool {
        m.dev = MTLCreateSystemDefaultDevice();
        if (!m.dev || !m.dev.rasterOrderGroupsSupported) {
            fprintf(stderr, "xenos-metal: no suitable Metal device, "
                    "using the software renderer\n");
            return false;
        }
        size_t page = getpagesize();
        if (((uintptr_t)ram & (page - 1)) || (ram_size & (page - 1))) {
            fprintf(stderr, "xenos-metal: guest RAM not page aligned\n");
            return false;
        }
        /*
         * The default queue allows 64 command buffers in flight, about
         * what one emulated frame makes (VS + draws per flush, resolves,
         * fences).
         */
        m.q = [m.dev newCommandQueueWithMaxCommandBufferCount:512];
        m.ram = [m.dev newBufferWithBytesNoCopy:ram length:ram_size
                                        options:MTLResourceStorageModeShared
                                    deallocator:nil];
        /* the texture cache trusts COHER requests: opt-in for now */
        /*
         * Decode a texture again only when its guest bytes were written
         * (CPU/device writes via the dirty log, GPU writes, COHER ranges).
         * X360_MTL_TEXCACHE=0 decodes every texture once per frame; so
         * does running without CPU write tracking (X360_TEXDIRTY=0).
         */
        {
            const char *tc = getenv("X360_MTL_TEXCACHE");
            xenos_metal_decode_all = tc ? !atoi(tc) : !x360_ram_tracks_cpu();
        }
        m.edram = [m.dev newBufferWithLength:XENOS_EDRAM_SIZE
                                     options:MTLResourceStorageModeShared];
        {
            MTLTextureDescriptor *td = [MTLTextureDescriptor
                texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint
                                             width:2048 height:1280 mipmapped:NO];
            td.storageMode = MTLStorageModeShared;
            td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
            m.edram_tex = [m.edram newTextureWithDescriptor:td offset:0
                                                bytesPerRow:2048 * 4];
        }
        m.st = [m.dev newBufferWithLength:ST_RING
                                  options:MTLResourceStorageModeShared |
                                          MTLResourceCPUCacheModeWriteCombined];
        m.vtx = [m.dev newBufferWithLength:VTX_RING
                                   options:getenv("X360_VTXPRIV") ?
                                           MTLResourceStorageModePrivate :
                                           MTLResourceStorageModeShared];
        m.imm = [m.dev newBufferWithLength:IMM_RING
                                   options:MTLResourceStorageModeShared |
                                           MTLResourceCPUCacheModeWriteCombined];
        if (!m.ram || !m.edram || !m.st || !m.vtx || !m.imm) {
            fprintf(stderr, "xenos-metal: buffer allocation failed\n");
            return false;
        }
        m.opts = [MTLCompileOptions new];
        m.opts.mathMode = MTLMathModeSafe;      /* IEEE: NaN/inf matter */
        m.base = compile("XE_BASE", NULL, 0, false, NULL);
        if (!m.base) {
            return false;
        }
        m.asm_vs = [m.base newFunctionWithName:@"xe_asm_vs"];
        NSError *err = nil;
        id<MTLFunction> f = [m.base newFunctionWithName:@"xe_resolve"];
        m.resolve = [m.dev newComputePipelineStateWithFunction:f error:&err];
        [f release];
        f = [m.base newFunctionWithName:@"xe_clear"];
        m.clear = [m.dev newComputePipelineStateWithFunction:f error:&err];
        [f release];
        f = [m.base newFunctionWithName:@"xe_untile"];
        m.untile = [m.dev newComputePipelineStateWithFunction:f error:&err];
        [f release];
        f = [m.base newFunctionWithName:@"xe_memwrite"];
        m.memwrite = [m.dev newComputePipelineStateWithFunction:f error:&err];
        [f release];
        m.post = g_array_new(false, false, sizeof(uint32_t));
        m.deferred = g_array_new(false, false, sizeof(DeferredWrite));
        pthread_mutex_init(&m.dlock, NULL);
        m.after = g_array_new(false, false, sizeof(XeAfter));
        m.tex_cache = g_hash_table_new_full(untile_hash, untile_equal, NULL,
                                            tex_entry_free);
        m.smp_cache = g_hash_table_new_full(g_int64_hash, g_int64_equal, g_free, NULL);
        m.decodes = g_array_new(false, false, sizeof(TexEntry *));
        if (!m.asm_vs || !m.resolve || !m.clear || !m.untile || !m.memwrite) {
            fprintf(stderr, "xenos-metal: base pipelines failed\n");
            return false;
        }
        hr_init();
        m.vs_jobs = g_hash_table_new_full(g_int64_hash, g_int64_equal, g_free, job_free);
        m.ps_jobs = g_hash_table_new_full(g_int64_hash, g_int64_equal, g_free, job_free);
        m.ps_libs = g_hash_table_new_full(g_int64_hash, g_int64_equal, g_free, NULL);
        {
            const char *e = getenv("X360_ASYNC_SHADERS");
            m.async_shaders = !e || atoi(e) != 0;
            e = getenv("X360_SHADER_WAIT_MS");
            m.shader_wait_ns = (int64_t)((e ? atof(e) : 4.0) * 1e6);
            e = getenv("X360_SHADER_THREADS");
            int nt = e ? MAX(atoi(e), 1) : 4;
            m.sq = dispatch_queue_create("xenos-shaders",
                       dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_CONCURRENT,
                                                               QOS_CLASS_USER_INITIATED, 0));
            m.sq_slots = dispatch_semaphore_create(nt);
            archive_open();
        }
        m.vs_cache = g_hash_table_new_full(g_int64_hash, g_int64_equal, g_free, NULL);
        m.mx_cache = g_hash_table_new_full(g_int64_hash, g_int64_equal, g_free, g_free);
        m.ps_cache = g_hash_table_new_full(g_int64_hash, g_int64_equal, g_free, NULL);
        /* the EDRAM lives in the Metal buffer; the CPU paths share it */
        g_free(g->edram);
        g->edram = m.edram.contents;
        memset(g->edram, 0, XENOS_EDRAM_SIZE);
        m.on = true;
        {
            const char *ka = getenv("X360_GPU_KEEPALIVE");
            if (!ka || strcmp(ka, "0")) {
                static QemuThread kt;
                qemu_thread_create(&kt, "xenos-keepalive", keepalive_fn, NULL,
                                   QEMU_THREAD_DETACHED);
            }
        }
        fprintf(stderr, "xenos-metal: hardware rendering on %s\n",
                m.dev.name.UTF8String);
    }
    return true;
}

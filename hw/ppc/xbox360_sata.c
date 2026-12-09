/*
 * Xbox 360 southbridge SATA controllers (0xEA001200 DVD, 0xEA001300 HDD).
 *
 * Each controller has one device behind an ATA taskfile with a few
 * Xenon specifics (layout as in xenon-emu's SATA.h, checked against the
 * kernel's PCI setup: BAR0 = taskfile, BAR1 = BAR0 + 0x20 = bus-master
 * DMA block):
 *
 *   BAR0 +0 data, +1 error/features, +2 count (ATAPI: interrupt reason),
 *        +3/+4/+5 LBA low/mid/high (ATAPI: +4/+5 byte count), +6 device,
 *        +7 status/command, +0xA alt status/device control,
 *        +0x10 SStatus, +0x14 SError, +0x18 SControl, +0x1C SActive
 *   BAR1 +0 DMA command (bit 0 start, bit 3 device-to-memory),
 *        +2 DMA status (bit 0 active, 1 error, 2 interrupt; 1 and 2 are
 *        write-1-to-clear), +4 PRD table address
 *
 * PRD entries are 8 bytes, little-endian: buffer address, byte count
 * (0 = 64 KiB), flags (bit 15 = last entry).
 *
 * The hard disk is a plain LBA48 ATA disk (READ/WRITE DMA [EXT], PIO
 * sector transfers, IDENTIFY, ...).  The DVD drive is an ATAPI device
 * presenting a disc image as 2048-byte sectors, with the identity of a
 * retail PLDS DG-16D5S and its MODE SELECT/SENSE page 0x3B challenge
 * (AES-128-CBC with the console's DVD key), as implemented by xenon-emu.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */
#include "qemu/osdep.h"
#include "migration/vmstate.h"
#include "qemu/error-report.h"
#include "qemu/log.h"
#include "qapi/error.h"
#include "crypto/aes.h"
#include "system/address-spaces.h"
#include "system/block-backend.h"
#include "system/memory.h"
#include "block/block.h"
#include "xbox360_sata.h"
#include "hw/core/cpu.h"
#include "target/ppc/cpu.h"

#define ST_ERR   0x01
#define ST_DRQ   0x08
#define ST_DSC   0x10
#define ST_DRDY  0x40
#define ST_BSY   0x80

#define ERR_ABRT 0x04
#define ERR_IDNF 0x10

#define DEVCTL_NIEN 0x02
#define DEVCTL_SRST 0x04
#define DEVCTL_HOB  0x80

#define IR_COD 0x01                     /* ATAPI interrupt reason */
#define IR_IO  0x02

#define DMA_START 0x01
#define DMA_TOMEM 0x08
#define DS_ACTIVE 0x01
#define DS_ERR    0x02
#define DS_INTR   0x04

#define CD_SECTOR 2048

enum { XF_NONE, XF_PIO_IN, XF_PIO_OUT, XF_DMA_IN, XF_DMA_OUT, XF_PACKET };

struct X360Sata {
    MemoryRegion mr;
    char *name;
    bool atapi;
    BlockBackend *blk;
    void (*irq)(void *);
    void *irq_opaque;
    bool log;

    /* taskfile; hob_* hold the previous byte written (LBA48) */
    uint8_t feat, err, count, lbal, lbam, lbah, dev, status, devctl, cmd;
    uint8_t hob_feat, hob_count, hob_lbal, hob_lbam, hob_lbah;
    uint32_t sstatus, serror, scontrol, sactive;
    uint8_t dmacmd, dmastat;
    uint32_t prd;

    /* current transfer */
    int mode;
    uint8_t *buf;
    uint32_t cap, len, pos;
    uint32_t drq_len;                   /* ATAPI PIO: bytes in this DRQ block */
    uint64_t lba;                       /* HDD writes: where buf goes */
    void (*out_done)(X360Sata *d);      /* after PIO/DMA data-out */

    /* ATAPI */
    uint8_t cdb[12];
    uint8_t sense_key, asc, ascq;
    bool media_event;                   /* report "new media" once */
    uint8_t page3b[128];                /* MODE SELECT page 0x3B data */
    uint32_t page3b_len;
    uint8_t dvd_key[16];
    uint8_t page20_level;               /* MODE page 0x20 byte 2 */
    bool have_dvd_key;
};

static uint64_t sata_sectors(X360Sata *d, unsigned secsize)
{
    int64_t n = d->blk && blk_is_inserted(d->blk) ? blk_getlength(d->blk) : 0;
    return n > 0 ? (uint64_t)n / secsize : 0;
}

static void sata_irq(X360Sata *d)
{
    if (!(d->devctl & DEVCTL_NIEN)) {
        d->irq(d->irq_opaque);
    }
}

static void sata_buf(X360Sata *d, uint32_t len)
{
    if (len > d->cap) {
        d->cap = MAX(len, 64 * 1024);
        d->buf = g_realloc(d->buf, d->cap);
    }
    memset(d->buf, 0, len);
    d->len = len;
    d->pos = 0;
}

static void sata_signature(X360Sata *d)
{
    d->count = 1;
    d->lbal = 1;
    d->lbam = d->atapi ? 0x14 : 0x00;
    d->lbah = d->atapi ? 0xEB : 0x00;
    d->dev = 0;
}

static void sata_reset(X360Sata *d)
{
    sata_signature(d);
    d->err = 1;                         /* diagnostics passed */
    d->status = ST_DRDY | ST_DSC;
    d->mode = XF_NONE;
    d->dmastat &= ~(DS_ACTIVE | DS_INTR | DS_ERR);
}

/* ------------------------------------------------------------------ */
/* completion helpers                                                  */

static void ata_ok(X360Sata *d)
{
    d->mode = XF_NONE;
    d->status = ST_DRDY | ST_DSC;
    d->err = 0;
    if (d->atapi) {
        d->count = IR_COD | IR_IO;
    }
    sata_irq(d);
}

static void ata_abort(X360Sata *d, uint8_t err)
{
    d->mode = XF_NONE;
    d->status = ST_DRDY | ST_ERR;
    d->err = err;
    if (d->atapi) {
        d->count = IR_COD | IR_IO;
    }
    sata_irq(d);
}

/* ------------------------------------------------------------------ */
/* DMA                                                                 */

/* run the pending DMA transfer through the PRD table */
static void sata_dma_run(X360Sata *d)
{
    uint32_t p = d->prd & 0x1fffffff;
    bool in = d->mode == XF_DMA_IN;

    if (d->mode != XF_DMA_IN && d->mode != XF_DMA_OUT) {
        return;
    }
    d->dmastat |= DS_ACTIVE;
    for (int n = 0; n < 4096; n++, p += 8) {
        uint32_t addr = ldl_le_phys(&address_space_memory, p);
        uint32_t cnt = lduw_le_phys(&address_space_memory, p + 4);
        uint16_t flags = lduw_le_phys(&address_space_memory, p + 6);
        uint32_t chunk = MIN(cnt ? cnt : 0x10000, d->len - d->pos);

        if (chunk) {
            address_space_rw(&address_space_memory, addr & 0x1fffffff,
                             MEMTXATTRS_UNSPECIFIED, d->buf + d->pos, chunk,
                             in);
            d->pos += chunk;
        }
        if ((flags & 0x8000) || d->pos >= d->len) {
            break;
        }
    }
    if (d->log) {
        fprintf(stderr, "%s: DMA %s %u bytes\n", d->name, in ? "in" : "out",
                d->pos);
    }
    d->dmastat = (d->dmastat & ~DS_ACTIVE) | DS_INTR;
    if (!in && d->out_done) {
        d->out_done(d);                 /* completes the command */
        return;
    }
    ata_ok(d);
}

/* a command's data is ready: DMA, or a PIO data-in phase */
static void sata_data_in(X360Sata *d, bool dma)
{
    if (dma) {
        d->mode = XF_DMA_IN;
        d->status = ST_DRDY | ST_BSY;
        if (d->atapi) {
            d->count = IR_IO;
        }
        if (d->dmacmd & DMA_START) {
            sata_dma_run(d);
        }
        return;
    }
    d->mode = XF_PIO_IN;
    d->status = ST_DRDY | ST_DRQ;
    if (d->atapi) {
        /* one DRQ block of at most the host's byte count limit */
        uint32_t lim = d->lbam | d->lbah << 8;
        if (!lim || lim == 0xffff) {
            lim = 0xfffe;
        }
        d->drq_len = MIN(d->len - d->pos, lim & ~1u);
        d->lbam = d->drq_len;
        d->lbah = d->drq_len >> 8;
        d->count = IR_IO;
    }
    sata_irq(d);
}

static void sata_data_out(X360Sata *d, bool dma, void (*done)(X360Sata *))
{
    d->out_done = done;
    if (dma) {
        d->mode = XF_DMA_OUT;
        d->status = ST_DRDY | ST_BSY;
        if (d->atapi) {
            d->count = 0;
        }
        if (d->dmacmd & DMA_START) {
            sata_dma_run(d);
        }
        return;
    }
    d->mode = XF_PIO_OUT;
    d->status = ST_DRDY | ST_DRQ;
    if (d->atapi) {
        d->lbam = d->len;
        d->lbah = d->len >> 8;
        d->count = 0;
        sata_irq(d);
    }
}

/* ------------------------------------------------------------------ */
/* hard disk (ATA)                                                     */

static void put_str(uint8_t *id, unsigned word, unsigned words, const char *s)
{
    for (unsigned i = 0; i < words * 2; i++) {
        char c = i < strlen(s) ? s[i] : ' ';
        id[word * 2 + (i ^ 1)] = c;     /* first char in the high byte */
    }
}

static void hdd_identify(X360Sata *d)
{
    uint64_t n = sata_sectors(d, 512);
    uint8_t *id;

    sata_buf(d, 512);
    id = d->buf;
#define W(i, v) stw_le_p(id + (i) * 2, (v))
    W(0, 0x0040);                       /* fixed ATA device */
    W(1, 16383); W(3, 16); W(6, 63);
    put_str(id, 10, 10, "QEMUX360HDD0000001");
    put_str(id, 23, 4, "1.0");
    put_str(id, 27, 20, "QEMU Xbox 360 HDD");
    W(47, 0x8010);
    W(49, 0x0300);                      /* LBA, DMA */
    W(53, 0x0006);
    W(59, 0x0110);
    W(60, MIN(n, 0x0fffffffULL)); W(61, MIN(n, 0x0fffffffULL) >> 16);
    W(63, 0x0007);
    W(64, 0x0003);
    W(65, 120); W(66, 120); W(67, 120); W(68, 120);
    W(80, 0x01f0); W(81, 0);
    W(82, 0x4000); W(83, 0x7400);       /* LBA48, FLUSH CACHE EXT */
    W(84, 0x4000); W(85, 0x4000); W(86, 0x3400); W(87, 0x4000);
    W(88, 0x203f);                      /* UDMA 0-5, mode 5 selected */
    W(93, 0x407f);
    W(100, n); W(101, n >> 16); W(102, n >> 32); W(103, n >> 48);
#undef W
    sata_data_in(d, false);
}

static uint64_t hdd_lba(X360Sata *d, bool ext, uint32_t *count)
{
    if (ext) {
        *count = d->count | d->hob_count << 8;
        if (!*count) {
            *count = 0x10000;
        }
        return (uint64_t)d->lbal | (uint64_t)d->lbam << 8 |
               (uint64_t)d->lbah << 16 | (uint64_t)d->hob_lbal << 24 |
               (uint64_t)d->hob_lbam << 32 | (uint64_t)d->hob_lbah << 40;
    }
    *count = d->count ? d->count : 256;
    return d->lbal | d->lbam << 8 | d->lbah << 16 |
           (uint64_t)(d->dev & 0x0f) << 24;
}

static void hdd_write_done(X360Sata *d)
{
    if (blk_pwrite(d->blk, d->lba * 512, d->len, d->buf, 0) < 0) {
        ata_abort(d, ERR_ABRT);
        return;
    }
    ata_ok(d);
}

static void hdd_command(X360Sata *d, uint8_t cmd)
{
    bool ext = cmd == 0x25 || cmd == 0x35 || cmd == 0x24 || cmd == 0x34;
    uint32_t count;
    uint64_t lba, total = sata_sectors(d, 512);

    switch (cmd) {
    case 0xEC:                          /* IDENTIFY DEVICE */
        hdd_identify(d);
        return;
    case 0xC8: case 0x25:               /* READ DMA [EXT] */
    case 0x20: case 0x24:               /* READ SECTORS [EXT] */
        lba = hdd_lba(d, ext, &count);
        if (lba + count > total) {
            ata_abort(d, ERR_IDNF | ERR_ABRT);
            return;
        }
        sata_buf(d, count * 512);
        if (blk_pread(d->blk, lba * 512, d->len, d->buf, 0) < 0) {
            ata_abort(d, ERR_ABRT);
            return;
        }
        sata_data_in(d, cmd == 0xC8 || cmd == 0x25);
        return;
    case 0xCA: case 0x35:               /* WRITE DMA [EXT] */
    case 0x30: case 0x34:               /* WRITE SECTORS [EXT] */
        lba = hdd_lba(d, ext, &count);
        if (lba + count > total) {
            ata_abort(d, ERR_IDNF | ERR_ABRT);
            return;
        }
        sata_buf(d, count * 512);
        d->lba = lba;
        sata_data_out(d, cmd == 0xCA || cmd == 0x35, hdd_write_done);
        return;
    case 0xE7: case 0xEA:               /* FLUSH CACHE [EXT] */
        blk_flush(d->blk);
        ata_ok(d);
        return;
    case 0xF8:                          /* READ NATIVE MAX ADDRESS */
        lba = MIN(total, 0x10000000ULL) - 1;
        d->lbal = lba; d->lbam = lba >> 8; d->lbah = lba >> 16;
        d->dev = (d->dev & 0xf0) | ((lba >> 24) & 0x0f);
        ata_ok(d);
        return;
    case 0x27:                          /* READ NATIVE MAX ADDRESS EXT */
        lba = total - 1;
        d->lbal = lba; d->lbam = lba >> 8; d->lbah = lba >> 16;
        d->hob_lbal = lba >> 24;
        d->hob_lbam = lba >> 32;
        d->hob_lbah = lba >> 40;
        ata_ok(d);
        return;
    case 0xE5:                          /* CHECK POWER MODE */
        d->count = 0xff;
        ata_ok(d);
        return;
    case 0xEF:                          /* SET FEATURES */
    case 0x91:                          /* INITIALIZE DEVICE PARAMETERS */
    case 0xC6:                          /* SET MULTIPLE MODE */
    case 0xE0: case 0xE1: case 0xE2: case 0xE3: /* standby / idle */
    case 0xF5:                          /* SECURITY FREEZE LOCK */
    case 0x10 ... 0x1F:                 /* RECALIBRATE */
    case 0x40: case 0x42:               /* READ VERIFY SECTORS [EXT] */
        ata_ok(d);
        return;
    }
    qemu_log_mask(LOG_UNIMP, "%s: unsupported ATA command %02x\n", d->name,
                  cmd);
    ata_abort(d, ERR_ABRT);
}

/* ------------------------------------------------------------------ */
/* DVD drive (ATAPI)                                                   */

/* identity of a retail PLDS DG-16D5S (from xenon-emu) */
static const uint8_t odd_identify[512] = {
    0xC0, 0x85, [20] = 0x38, 0x44, 0x33, 0x31, 0x42, 0x42, 0x34, 0x32, 0x36,
    0x36, 0x32, 0x31, 0x30, 0x30, 0x48, 0x36, 0x20, 0x4A, 0x20, 0x20,
    [46] = 0x35, 0x31, 0x32, 0x33, 0x20, 0x20, 0x20, 0x20, 0x4C, 0x50, 0x53,
    0x44, 0x20, 0x20, 0x20, 0x20, 0x47, 0x44, 0x31, 0x2D, 0x44, 0x36, 0x53,
    0x35, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20,
    [99] = 0x0F, 0x00, 0x40, 0x00, 0x04, 0x00, 0x02, 0x06,
    [128] = 0x03, 0x00, 0x78, 0x00, 0x78, 0x00, 0x78, 0x00, 0x78,
    [146] = 0xF8, 0x00, 0x10, 0x02, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x60,
    [160] = 0xF8, 0x00, 0x10, 0x02,
    [176] = 0x3F, 0x20,
};

static const uint8_t odd_inquiry[36] = {
    0x05, 0x80, 0x00, 0x32, 0x5B, 0x00, 0x00, 0x00, 'P', 'L', 'D', 'S',
    ' ',  ' ',  ' ',  ' ',  'D',  'G',  '-',  '1',  '6', 'D', '5', 'S',
    ' ',  ' ',  ' ',  ' ',  ' ',  ' ',  ' ',  ' ',  '1', '5', '3', '2',
};

static bool odd_media(X360Sata *d)
{
    return sata_sectors(d, CD_SECTOR) > 0;
}

static void odd_check(X360Sata *d, uint8_t key, uint8_t asc, uint8_t ascq)
{
    d->sense_key = key;
    d->asc = asc;
    d->ascq = ascq;
    ata_abort(d, key << 4);
}

static void odd_good(X360Sata *d)
{
    d->sense_key = d->asc = d->ascq = 0;
    ata_ok(d);
}

/* reply with len bytes of d->buf (truncated to the allocation length) */
static void odd_reply(X360Sata *d, uint32_t len, uint32_t alloc)
{
    d->len = MIN(len, alloc);
    d->pos = 0;
    d->sense_key = d->asc = d->ascq = 0;
    if (!d->len) {
        ata_ok(d);
        return;
    }
    sata_data_in(d, d->feat & 1);
}

static void aes_cbc(const uint8_t key[16], const uint8_t iv[16],
                    const uint8_t *in, uint8_t *out, size_t len, bool enc)
{
    AES_KEY k;
    uint8_t chain[16], tmp[16];

    memcpy(chain, iv, 16);
    if (enc) {
        AES_set_encrypt_key(key, 128, &k);
        for (size_t i = 0; i < len; i += 16) {
            for (int j = 0; j < 16; j++) {
                tmp[j] = in[i + j] ^ chain[j];
            }
            AES_encrypt(tmp, out + i, &k);
            memcpy(chain, out + i, 16);
        }
    } else {
        AES_set_decrypt_key(key, 128, &k);
        for (size_t i = 0; i < len; i += 16) {
            memcpy(tmp, in + i, 16);
            AES_decrypt(in + i, out + i, &k);
            for (int j = 0; j < 16; j++) {
                out[i + j] ^= chain[j];
            }
            memcpy(chain, tmp, 16);
        }
    }
}

/*
 * Drive authentication: MODE SELECT page 0x3B carried a session key and a
 * challenge encrypted with the DVD key (IV at +42); answer with the
 * challenge encrypted under the session key.
 */
static uint32_t odd_auth_page(X360Sata *d, uint8_t *out)
{
    uint8_t plain[32], resp[32] = { 0 };
    const uint8_t *iv = &d->page3b[42];

    if (!d->have_dvd_key) {
        warn_report_once("xbox360-sata: no DVD key (dvd-key=): the drive "
                         "authentication will fail");
    }
    aes_cbc(d->dvd_key, iv, &d->page3b[10], plain, 32, false);
    memcpy(&resp[16], &plain[16], 16);
    memset(out, 0, 74);
    out[1] = 0x38;
    out[8] = 0x3B;
    out[9] = 0x30;
    aes_cbc(plain, iv, resp, &out[10], 32, true);
    return 74;
}

static void odd_mode_select_done(X360Sata *d)
{
    if (d->len >= 9 && d->buf[8] == 0x3B) {
        d->page3b_len = MIN(d->len, sizeof(d->page3b));
        memcpy(d->page3b, d->buf, d->page3b_len);
    } else if (d->len >= 11 && d->buf[8] == 0x20) {
        d->page20_level = d->buf[10];
    }
    odd_good(d);
}

static void odd_read(X360Sata *d, uint64_t lba, uint32_t n)
{
    uint64_t total = sata_sectors(d, CD_SECTOR);

    if (!total) {
        odd_check(d, 2, 0x3A, 0);       /* medium not present */
        return;
    }
    if (lba + n > total) {
        odd_check(d, 5, 0x21, 0);       /* LBA out of range */
        return;
    }
    sata_buf(d, n * CD_SECTOR);
    if (n && blk_pread(d->blk, lba * CD_SECTOR, d->len, d->buf, 0) < 0) {
        odd_check(d, 3, 0x11, 0);       /* unrecovered read error */
        return;
    }
    odd_reply(d, d->len, d->len);
}

static void odd_packet(X360Sata *d)
{
    const uint8_t *c = d->cdb;
    uint32_t alloc16 = c[7] << 8 | c[8];
    uint64_t total = sata_sectors(d, CD_SECTOR);
    uint8_t *b;

    if (d->log && c[0] == 0x5A && current_cpu) {
        /* debugging: who asks (PC, LR, back chain of saved LRs) */
        CPUPPCState *env = cpu_env(current_cpu);
        uint32_t sp = env->gpr[1];
        fprintf(stderr, "%s: MODE SENSE %02x from pc %08x lr %08x chain",
                d->name, c[2], (uint32_t)env->nip, (uint32_t)env->lr);
        for (int i = 0; i < 8 && sp; i++) {
            uint8_t b[4];
            uint32_t prev;
            if (cpu_memory_rw_debug(current_cpu, sp, b, 4, false)) {
                break;
            }
            prev = ldl_be_p(b);
            if (!prev ||
                cpu_memory_rw_debug(current_cpu, prev - 8, b, 4, false)) {
                break;
            }
            fprintf(stderr, " %08x", ldl_be_p(b));
            sp = prev;
        }
        fprintf(stderr, "\n");
    }
    if (d->log) {
        fprintf(stderr,
                "%s: SCSI %02x %02x %02x %02x %02x %02x %02x %02x %02x %02x\n",
                d->name, c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8],
                c[9]);
    }
    switch (c[0]) {
    case 0x00:                          /* TEST UNIT READY */
        if (!total) {
            odd_check(d, 2, 0x3A, 0);
        } else {
            odd_good(d);
        }
        return;
    case 0x03: {                        /* REQUEST SENSE */
        sata_buf(d, 18);
        b = d->buf;
        b[0] = 0x70;
        b[2] = d->sense_key;
        b[7] = 10;
        b[12] = d->asc;
        b[13] = d->ascq;
        odd_reply(d, 18, c[4]);         /* (clears the sense data) */
        return;
    }
    case 0x12:                          /* INQUIRY */
        sata_buf(d, sizeof(odd_inquiry));
        memcpy(d->buf, odd_inquiry, sizeof(odd_inquiry));
        odd_reply(d, sizeof(odd_inquiry), c[4]);
        return;
    case 0x1B:                          /* START STOP UNIT */
    case 0x1E:                          /* PREVENT ALLOW MEDIUM REMOVAL */
    case 0xBB:                          /* SET CD SPEED */
    case 0xB6:                          /* SET STREAMING */
    case 0x2B:                          /* SEEK */
        odd_good(d);
        return;
    case 0x25:                          /* READ CAPACITY */
        if (!total) {
            odd_check(d, 2, 0x3A, 0);
            return;
        }
        sata_buf(d, 8);
        stl_be_p(d->buf, total - 1);
        stl_be_p(d->buf + 4, CD_SECTOR);
        odd_reply(d, 8, 8);
        return;
    case 0x28:                          /* READ(10) */
        odd_read(d, ldl_be_p(c + 2), lduw_be_p(c + 7));
        return;
    case 0xA8:                          /* READ(12) */
        odd_read(d, ldl_be_p(c + 2), ldl_be_p(c + 6));
        return;
    case 0x43: {                        /* READ TOC (format 0) */
        if (!total) {
            odd_check(d, 2, 0x3A, 0);
            return;
        }
        sata_buf(d, 20);
        b = d->buf;
        stw_be_p(b, 18);
        b[2] = 1; b[3] = 1;             /* first / last track */
        b[5] = 0x14; b[6] = 1;          /* track 1: data */
        stl_be_p(b + 8, 0);
        b[13] = 0x14; b[14] = 0xAA;     /* lead-out */
        stl_be_p(b + 16, total);
        odd_reply(d, 20, alloc16);
        return;
    }
    case 0x46:                          /* GET CONFIGURATION */
        sata_buf(d, 8);
        stl_be_p(d->buf, 4);
        stw_be_p(d->buf + 6, total ? 0x0010 : 0);   /* DVD-ROM */
        odd_reply(d, 8, alloc16);
        return;
    case 0x4A:                          /* GET EVENT STATUS NOTIFICATION */
        sata_buf(d, 8);
        b = d->buf;
        if (c[4] & 0x10) {
            stw_be_p(b, 6);
            b[2] = 0x04;                /* media class */
            b[3] = 0x10;
            b[4] = d->media_event ? 2 : 0;  /* new media */
            b[5] = total ? 0x02 : 0x00;     /* present, door closed */
            d->media_event = false;
            odd_reply(d, 8, alloc16);
        } else {
            stw_be_p(b, 2);
            b[2] = 0x80;
            b[3] = 0x10;
            odd_reply(d, 4, alloc16);
        }
        return;
    case 0xAD: {                        /* READ DVD STRUCTURE */
        if (!total) {
            odd_check(d, 2, 0x3A, 0);
            return;
        }
        uint32_t alloc = c[8] << 8 | c[9];   /* (READ DVD STRUCTURE) */
        sata_buf(d, 4 + 2048);
        b = d->buf;
        /*
         * The Xbox security sector request (address 0xFF02FDFF, layer
         * 0xFE) is answered like an ordinary DVD's physical format
         * structure: the kernel then treats the disc as a non-Xbox
         * (data/video) disc.  An error here makes it retry forever.
         */
        if (c[7] == 0x00 || ldl_be_p(c + 2) == 0xFF02FDFF) {
            /* physical format information */
            bool dual = total > 2298496;
            stw_be_p(b, 2048 + 2);
            b[4] = 0x01;                /* DVD-ROM, version 1 */
            b[5] = 0x02;                /* 120 mm, max rate 10.08 Mbps */
            b[6] = dual ? 0x31 : 0x01;  /* layers, OTP, embossed */
            b[7] = 0x10;
            stl_be_p(b + 8, 0x30000);
            stl_be_p(b + 12, 0x30000 + total - 1);
            odd_reply(d, 4 + 2048, alloc);
        } else {
            odd_check(d, 5, 0x24, 0);   /* invalid field in CDB */
        }
        return;
    }
    case 0x5A: {                        /* MODE SENSE(10) */
        uint8_t page = c[2] & 0x3f;
        sata_buf(d, 256);
        b = d->buf;
        if (page == 0x3B && d->page3b_len) {
            odd_reply(d, odd_auth_page(d, b), alloc16);
        } else if (page == 0x3E) {
            /*
             * Xbox security page (layout of the original Xbox's, per
             * xboxdevwiki; the 360 kernel asks for a longer page).  A
             * plain disc image: video partition selected, not an
             * authenticated Xbox disc, DVD-ROM book type.
             */
            uint32_t plen = alloc16 > 8 ? MIN(alloc16 - 8, 0xf0u) : 20;
            stw_be_p(b, 6 + plen);
            b[8] = 0x3E;
            b[9] = plen - 2;
            b[10] = 0x00;               /* partition select: video */
            b[11] = 0x01;
            b[12] = 0x00;               /* not authenticated */
            b[13] = 0x01;               /* book type DVD-ROM, version 1 */
            odd_reply(d, 8 + plen, alloc16);
        } else if (page == 0x20) {
            /*
             * Vendor page: byte 2 is a level the kernel reads, then sets
             * with MODE SELECT (2, or 3 if the drive reports more than 2;
             * kernel 17559 around 0x8009a060).  It polls for as long as
             * the drive reports 0.
             */
            uint32_t plen = alloc16 > 8 ? MIN(alloc16 - 8, 0xf0u) : 12;
            stw_be_p(b, 6 + plen);
            b[8] = 0x20;
            b[9] = plen - 2;
            b[10] = d->page20_level;
            odd_reply(d, 8 + plen, alloc16);
        } else if (page == 0x2A || page == 0x3f) {
            stw_be_p(b, 26);
            b[8] = 0x2A;
            b[9] = 0x12;
            b[10] = 0x1F;               /* reads DVD-ROM/-R/-RAM, CD-R/RW */
            odd_reply(d, 28, alloc16);
        } else {
            odd_check(d, 5, 0x24, 0);
        }
        return;
    }
    case 0x55:                          /* MODE SELECT(10) */
        sata_buf(d, MIN(alloc16, 4096u));
        if (!d->len) {
            odd_good(d);
            return;
        }
        sata_data_out(d, d->feat & 1, odd_mode_select_done);
        return;
    }
    qemu_log_mask(LOG_UNIMP, "%s: unsupported SCSI command %02x\n", d->name,
                  c[0]);
    odd_check(d, 5, 0x20, 0);           /* invalid command operation code */
}

static void odd_command(X360Sata *d, uint8_t cmd)
{
    switch (cmd) {
    case 0xA0:                          /* PACKET */
        d->mode = XF_PACKET;
        d->len = 12;
        d->pos = 0;
        d->status = ST_DRDY | ST_DRQ;
        d->count = IR_COD;
        return;
    case 0xA1:                          /* IDENTIFY PACKET DEVICE */
        sata_buf(d, 512);
        memcpy(d->buf, odd_identify, 512);
        sata_data_in(d, false);
        return;
    case 0xEC:                          /* IDENTIFY DEVICE: not ATA */
        sata_signature(d);
        ata_abort(d, ERR_ABRT);
        return;
    case 0x08:                          /* DEVICE RESET */
        sata_reset(d);
        sata_irq(d);
        return;
    case 0xEF:                          /* SET FEATURES */
    case 0xE0: case 0xE1: case 0xE2: case 0xE3: case 0xE5:
        ata_ok(d);
        return;
    }
    qemu_log_mask(LOG_UNIMP, "%s: unsupported ATA command %02x\n", d->name,
                  cmd);
    ata_abort(d, ERR_ABRT);
}

/* ------------------------------------------------------------------ */
/* registers                                                           */

/*
 * A device is attached when an image was given: for the DVD drive, a disc
 * image (without one the port stays empty).
 */
static bool sata_present(X360Sata *d)
{
    return d->blk && (d->atapi || sata_sectors(d, 512));
}

static uint32_t sata_pio_read(X360Sata *d, unsigned size)
{
    uint32_t v = 0;

    if (d->mode != XF_PIO_IN) {
        return 0;
    }
    for (unsigned i = 0; i < size && d->pos < d->len; i++) {
        v |= (uint32_t)d->buf[d->pos++] << (i * 8);
    }
    if (d->atapi && d->drq_len) {
        d->drq_len -= MIN(d->drq_len, size);
        if (!d->drq_len && d->pos < d->len) {
            sata_data_in(d, false);     /* next DRQ block */
            return v;
        }
    }
    if (d->pos >= d->len) {
        if (d->atapi) {
            ata_ok(d);
        } else {
            d->mode = XF_NONE;
            d->status = ST_DRDY | ST_DSC;
        }
    }
    return v;
}

static void sata_pio_write(X360Sata *d, uint32_t v, unsigned size)
{
    if (d->mode != XF_PIO_OUT && d->mode != XF_PACKET) {
        return;
    }
    for (unsigned i = 0; i < size && d->pos < d->len; i++) {
        uint8_t b = v >> (i * 8);
        if (d->mode == XF_PACKET) {
            d->cdb[d->pos++] = b;
        } else {
            d->buf[d->pos++] = b;
        }
    }
    if (d->pos < d->len) {
        return;
    }
    if (d->mode == XF_PACKET) {
        d->mode = XF_NONE;
        d->status = ST_DRDY | ST_BSY;
        odd_packet(d);
    } else if (d->out_done) {
        d->out_done(d);
    }
}

static uint64_t sata_read(void *opaque, hwaddr addr, unsigned size)
{
    X360Sata *d = opaque;
    bool hob = d->devctl & DEVCTL_HOB;
    uint64_t v = 0;

    if (addr >= 0x20) {                 /* BAR1: DMA block */
        switch (addr - 0x20) {
        case 0:
            v = d->dmacmd;
            break;
        case 2:
            v = d->dmastat;
            break;
        case 4:
            v = d->prd;
            break;
        }
        return v;
    }
    if (!sata_present(d) && addr < 0x10) {
        return 0x7f;                    /* empty port: floating bus */
    }
    switch (addr) {
    case 0x0:
        v = sata_pio_read(d, size);
        break;
    case 0x1:
        v = d->err;
        break;
    case 0x2:
        v = hob ? d->hob_count : d->count;
        break;
    case 0x3:
        v = hob ? d->hob_lbal : d->lbal;
        break;
    case 0x4:
        v = hob ? d->hob_lbam : d->lbam;
        break;
    case 0x5:
        v = hob ? d->hob_lbah : d->lbah;
        break;
    case 0x6:
        v = d->dev;
        break;
    case 0x7:
    case 0xA:
        v = d->status;
        break;
    case 0x10:
        v = d->sstatus;
        break;
    case 0x14:
        v = d->serror;
        break;
    case 0x18:
        v = d->scontrol;
        break;
    case 0x1C:
        v = d->sactive;
        break;
    }
    if (d->log && addr != 0) {
        fprintf(stderr, "%s: R %02x -> %02x\n", d->name, (unsigned)addr,
                (unsigned)v);
    }
    return v;
}

static void sata_write(void *opaque, hwaddr addr, uint64_t val, unsigned size)
{
    X360Sata *d = opaque;

    if (d->log && addr != 0) {
        fprintf(stderr, "%s: W %02x <- %02x\n", d->name, (unsigned)addr,
                (unsigned)val);
    }
    if (addr >= 0x20) {
        switch (addr - 0x20) {
        case 0: {
            uint8_t old = d->dmacmd;
            d->dmacmd = val;
            if ((val & DMA_START) && !(old & DMA_START)) {
                sata_dma_run(d);
            }
            break;
        }
        case 2: {
            /* error/interrupt are write-1-to-clear, bits 5-6 plain */
            uint8_t w1c = d->dmastat & (DS_ERR | DS_INTR) & ~val;
            d->dmastat = (d->dmastat & DS_ACTIVE) | w1c | (val & 0x60);
            break;
        }
        case 4:
            d->prd = val;
            break;
        }
        return;
    }
    if (!sata_present(d) && addr < 0x10) {
        return;
    }
    switch (addr) {
    case 0x0:
        sata_pio_write(d, val, size);
        break;
    case 0x1:
        d->hob_feat = d->feat;
        d->feat = val;
        break;
    case 0x2:
        d->hob_count = d->count;
        d->count = val;
        break;
    case 0x3:
        d->hob_lbal = d->lbal;
        d->lbal = val;
        break;
    case 0x4:
        d->hob_lbam = d->lbam;
        d->lbam = val;
        break;
    case 0x5:
        d->hob_lbah = d->lbah;
        d->lbah = val;
        break;
    case 0x6:
        d->dev = val;
        break;
    case 0x7:
        d->cmd = val;
        d->err = 0;
        d->status = ST_DRDY | ST_BSY;
        if (d->atapi) {
            odd_command(d, val);
        } else {
            hdd_command(d, val);
        }
        break;
    case 0xA:
        if ((d->devctl & DEVCTL_SRST) && !(val & DEVCTL_SRST)) {
            sata_reset(d);              /* end of software reset */
        }
        d->devctl = val;
        if (val & DEVCTL_SRST) {
            d->status = ST_BSY;
        }
        break;
    case 0x14:
        d->serror &= ~val;
        break;
    case 0x18:
        d->scontrol = val;
        break;
    case 0x1C:
        d->sactive = val;
        break;
    }
}

static const MemoryRegionOps sata_ops = {
    .read = sata_read,
    .write = sata_write,
    .endianness = DEVICE_LITTLE_ENDIAN,
    .valid = { .min_access_size = 1, .max_access_size = 4 },
    .impl = { .min_access_size = 1, .max_access_size = 4 },
};

/*
 * Snapshots only between commands: transfers are synchronous, but a PIO
 * transfer spans guest accesses (buffer + completion callback), so refuse
 * then; the snapshot tool retries.
 */
static int sata_pre_save(void *opaque)
{
    X360Sata *d = opaque;
    if (d->mode != XF_NONE) {
        error_report("%s: busy (mode %d), retry the snapshot", d->name,
                     d->mode);
        return -EBUSY;
    }
    return 0;
}

static const VMStateDescription vmstate_x360_sata = {
    .name = "xbox360-sata",
    .version_id = 1,
    .minimum_version_id = 1,
    .pre_save = sata_pre_save,
    .fields = (const VMStateField[]) {
        VMSTATE_UINT8(feat, X360Sata), VMSTATE_UINT8(err, X360Sata),
        VMSTATE_UINT8(count, X360Sata), VMSTATE_UINT8(lbal, X360Sata),
        VMSTATE_UINT8(lbam, X360Sata), VMSTATE_UINT8(lbah, X360Sata),
        VMSTATE_UINT8(dev, X360Sata), VMSTATE_UINT8(status, X360Sata),
        VMSTATE_UINT8(devctl, X360Sata), VMSTATE_UINT8(cmd, X360Sata),
        VMSTATE_UINT8(hob_feat, X360Sata), VMSTATE_UINT8(hob_count, X360Sata),
        VMSTATE_UINT8(hob_lbal, X360Sata), VMSTATE_UINT8(hob_lbam, X360Sata),
        VMSTATE_UINT8(hob_lbah, X360Sata),
        VMSTATE_UINT32(sstatus, X360Sata), VMSTATE_UINT32(serror, X360Sata),
        VMSTATE_UINT32(scontrol, X360Sata), VMSTATE_UINT32(sactive, X360Sata),
        VMSTATE_UINT8(dmacmd, X360Sata), VMSTATE_UINT8(dmastat, X360Sata),
        VMSTATE_UINT32(prd, X360Sata),
        VMSTATE_UINT8_ARRAY(cdb, X360Sata, 12),
        VMSTATE_UINT8(sense_key, X360Sata), VMSTATE_UINT8(asc, X360Sata),
        VMSTATE_UINT8(ascq, X360Sata),
        VMSTATE_BOOL(media_event, X360Sata),
        VMSTATE_UINT8_ARRAY(page3b, X360Sata, 128),
        VMSTATE_UINT32(page3b_len, X360Sata),
        VMSTATE_UINT8(page20_level, X360Sata),
        VMSTATE_END_OF_LIST()
    },
};

X360Sata *x360_sata_new(const char *name, bool atapi, BlockBackend *blk,
                        void (*irq)(void *), void *opaque, MemoryRegion **mr)
{
    X360Sata *d = g_new0(X360Sata, 1);

    d->name = g_strdup(name);
    d->atapi = atapi;
    d->blk = blk;
    d->irq = irq;
    d->irq_opaque = opaque;
    d->log = getenv("X360_SATALOG") != NULL;
    if (blk) {
        Error *err = NULL;
        uint64_t perm =
            BLK_PERM_CONSISTENT_READ |
            (atapi || !blk_supports_write_perm(blk) ? 0 : BLK_PERM_WRITE);
        if (blk_set_perm(blk, perm, BLK_PERM_ALL, &err) < 0) {
            error_report_err(err);
            exit(1);
        }
        if (getenv("X360_SATALOG")) {
            uint64_t p, sh;
            blk_get_perm(blk, &p, &sh);
            fprintf(stderr, "%s: writable %d perm %" PRIx64 "\n", name,
                    blk_is_writable(blk), p);
        }
    }
    d->sstatus = sata_present(d) ? 0x113 : 0;
    d->scontrol = 0x300;
    d->media_event = atapi && blk && odd_media(d);
    d->page20_level = 2;
    sata_reset(d);
    memory_region_init_io(&d->mr, NULL, &sata_ops, d, name, 0x40);
    vmstate_register(NULL, atapi ? 0 : 1, &vmstate_x360_sata, d);
    *mr = &d->mr;
    return d;
}

void x360_sata_set_dvd_key(X360Sata *d, const uint8_t key[16])
{
    memcpy(d->dvd_key, key, 16);
    d->have_dvd_key = true;
}

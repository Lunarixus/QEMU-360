/*
 * Xbox 360 southbridge Fast Ethernet controller (0xEA001400), with packets
 * going to a QEMU network backend (-nic user / vmnet / tap ...).
 *
 * Register layout and descriptor format follow libxenon's lwIP driver
 * (drivers/lwip/xenon/netif/enet.c) and xenon-emu's ETHERNET model, which
 * documents values seen on hardware:
 *
 *   0x00 TX_CONFIG   bit 0 enable, bit 4 / 5 start ring 0 / 1,
 *                    bit 16 = following TX_BASE write sets ring 1
 *   0x04 TX_BASE     descriptor ring base (ring selected by bit 16)
 *   0x0C TX_CUR      current ring-0 descriptor (read)
 *   0x10 RX_CONFIG   bit 0 DMA enable, bit 4 receive enable
 *   0x14 RX_BASE     receive ring base
 *   0x1C RX_CUR      current receive descriptor (read)
 *   0x20 INT_STATUS  0x04 TX ring 0, 0x08 TX ring 1, 0x20000040 RX;
 *                    cleared by reading (also write-1-to-clear)
 *   0x24 INT_MASK
 *   0x28 CONFIG_0    bit 15 soft reset
 *   0x44 PHY_CONTROL MDIO: bits 11-15 register, bit 5 write (data in
 *                    bits 16-31), bit 4 busy; read result in bits 16-31
 *   0x60.. 0x7f      MAC address / multicast filter (stored)
 *
 * Descriptors are 16 bytes, little-endian in memory:
 *   [0] length (TX: frame length; RX: filled in by hardware)
 *   [1] status, bit 31 = owned by hardware
 *   [2] buffer physical address
 *   [3] buffer length | bit 31 = last descriptor of the ring (wrap)
 * One descriptor carries one frame.  On receive the hardware writes the
 * length with flags 0x01030000 and sets status bits 0x00060000 (values
 * seen in hardware dumps, per xenon-emu).  The PHY is a Marvell 88E1111;
 * the link is up at 100 Mbit full duplex while a backend is attached.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */
#include "qemu/osdep.h"
#include "migration/vmstate.h"
#include "qemu/log.h"
#include "qemu/error-report.h"
#include "qemu/timer.h"
#include "qemu/main-loop.h"
#include "net/net.h"
#include "system/address-spaces.h"
#include "system/memory.h"
#include "xbox360_enet.h"
#include <zlib.h>

#define ENET_INT_TX0    0x00000004u
#define ENET_INT_TX1    0x00000008u
#define ENET_INT_RX     0x20000040u
#define ENET_MAX_DESC   256
#define ENET_MAX_FRAME  1522

struct X360Enet {
    MemoryRegion mr;
    NICState *nic;
    NICConf conf;
    MemReentrancyGuard guard;       /* required by the net layer */
    uint8_t reg[0x80];
    uint16_t mdio[32];
    uint32_t tx_base[2];
    unsigned tx_idx[2];
    uint32_t rx_base;
    unsigned rx_idx;
    bool tx_sel1;
    uint32_t isr;
    QEMUTimer *poll;
    void (*irq)(void *opaque);
    void *irq_opaque;
    uint64_t tx_frames, rx_frames, rx_dropped;
    bool log;
    bool dryrun;                    /* X360_NET_DRYRUN: keep traffic local */
};

static uint32_t enet_r32(X360Enet *e, unsigned off)
{
    return ldl_le_p(e->reg + off);
}

static void enet_w32(X360Enet *e, unsigned off, uint32_t v)
{
    stl_le_p(e->reg + off, v);
}

static uint32_t ram_ld32(uint32_t pa)
{
    return ldl_le_phys(&address_space_memory, pa & 0x1fffffff);
}

static void ram_st32(uint32_t pa, uint32_t v)
{
    stl_le_phys(&address_space_memory, pa & 0x1fffffff, v);
}

static bool enet_link_up(X360Enet *e)
{
    NetClientState *nc = qemu_get_queue(e->nic);
    return nc->peer && !nc->link_down;
}

static void enet_reset_phy(X360Enet *e)
{
    static const uint16_t init[32] = {
        [0] = 0x1140, [1] = 0x78e9, [2] = 0x0141, [3] = 0x0cc2,
        [4] = 0x01e1, [5] = 0x45e1, [6] = 0x000f, [9] = 0x0300,
        [10] = 0x7c00, [17] = 0xa800,
    };
    memcpy(e->mdio, init, sizeof(init));
}

/* Link state in the PHY: BMSR link/autoneg-complete, 88E1111 status. */
static void enet_update_phy(X360Enet *e)
{
    if (enet_link_up(e)) {
        e->mdio[1] |= 0x0024;
        e->mdio[17] = 0x6c00;           /* 100 Mbit, full, resolved, link */
    } else {
        e->mdio[1] &= ~0x0024;
        e->mdio[17] = 0x0000;
    }
}

static void enet_update_irq(X360Enet *e)
{
    if (e->isr & enet_r32(e, 0x24)) {
        e->irq(e->irq_opaque);
    }
}

static void enet_raise(X360Enet *e, uint32_t bits)
{
    uint32_t old = e->isr & enet_r32(e, 0x24);

    e->isr |= bits;
    if ((e->isr & enet_r32(e, 0x24)) != old || (bits & enet_r32(e, 0x24))) {
        enet_update_irq(e);
    }
}

/* ------------------------------------------------------------------ */
/* transmit                                                            */

/*
 * Dry run (X360_NET_DRYRUN=1): IPv4 unicast to a host outside the
 * console's /24 (i.e. anything past the NAT: Xbox Live, DNS-resolved
 * servers) is logged and dropped; local traffic, DNS to the NAT's
 * resolver, broadcast and multicast still flow.  Lets us watch what the
 * console tries to reach without sending its identity anywhere.
 */
static bool enet_dryrun_drop(X360Enet *e, const uint8_t *f, unsigned len)
{
    const uint8_t *ip = f + 14;
    unsigned hl;

    if (!e->dryrun || len < 34 || lduw_be_p(f + 12) != 0x0800) {
        return false;
    }
    if (ip[16] >= 224 || !memcmp(ip + 12, ip + 16, 3) ||
        ldl_be_p(ip + 16) == 0xffffffffu) {
        return false;
    }
    hl = (ip[0] & 15) * 4;
    if ((ip[9] == 6 || ip[9] == 17) && len >= 14 + hl + 4) {
        error_report("xbox360-enet: dry run: dropped %s %u.%u.%u.%u:%u -> "
                     "%u.%u.%u.%u:%u (%u bytes)", ip[9] == 6 ? "TCP" : "UDP",
                     ip[12], ip[13], ip[14], ip[15], lduw_be_p(ip + hl),
                     ip[16], ip[17], ip[18], ip[19], lduw_be_p(ip + hl + 2),
                     len);
    } else {
        error_report("xbox360-enet: dry run: dropped proto %u -> "
                     "%u.%u.%u.%u (%u bytes)", ip[9],
                     ip[16], ip[17], ip[18], ip[19], len);
    }
    return true;
}

static void enet_tx_ring(X360Enet *e, int ring)
{
    uint8_t buf[ENET_MAX_FRAME + 64];
    unsigned done = 0;

    if (!(enet_r32(e, 0x00) & 1) || !e->tx_base[ring]) {
        return;
    }
    for (int n = 0; n < ENET_MAX_DESC; n++) {
        uint32_t d = e->tx_base[ring] + e->tx_idx[ring] * 16;
        uint32_t st = ram_ld32(d + 4);
        uint32_t len, addr, d3;

        if (!(st & 0x80000000u)) {
            break;
        }
        len = ram_ld32(d) & 0xffff;
        addr = ram_ld32(d + 8);
        d3 = ram_ld32(d + 12);
        if (len && len <= sizeof(buf)) {
            address_space_read(&address_space_memory, addr & 0x1fffffff,
                               MEMTXATTRS_UNSPECIFIED, buf, len);
            if (e->log) {
                qemu_log("enet: tx ring %d #%u len %u st %08x d3 %08x\n",
                         ring, e->tx_idx[ring], len, st, d3);
            }
            if (!enet_dryrun_drop(e, buf, len)) {
                qemu_send_packet(qemu_get_queue(e->nic), buf, len);
            }
            e->tx_frames++;
        }
        ram_st32(d + 4, st & ~0x80000000u);
        e->tx_idx[ring] = (d3 & 0x80000000u) ? 0 :
                          (e->tx_idx[ring] + 1) % ENET_MAX_DESC;
        done++;
    }
    if (done) {
        enet_raise(e, ring ? ENET_INT_TX1 : ENET_INT_TX0);
    }
}

static void enet_tx(X360Enet *e)
{
    enet_tx_ring(e, 0);
    enet_tx_ring(e, 1);
}

/* ------------------------------------------------------------------ */
/* receive                                                             */

static bool enet_rx_enabled(X360Enet *e)
{
    return (enet_r32(e, 0x10) & 0x11) == 0x11 && e->rx_base;
}

static bool enet_rx_free(X360Enet *e)
{
    uint32_t d = e->rx_base + e->rx_idx * 16;
    return enet_rx_enabled(e) && (ram_ld32(d + 4) & 0x80000000u);
}

static bool enet_can_receive(NetClientState *nc)
{
    X360Enet *e = qemu_get_nic_opaque(nc);
    return enet_rx_free(e);
}

static ssize_t enet_receive(NetClientState *nc, const uint8_t *data,
                            size_t size)
{
    X360Enet *e = qemu_get_nic_opaque(nc);
    uint8_t buf[ENET_MAX_FRAME + 4];
    uint32_t d, st, addr, cap, len, crc;

    if (!enet_rx_enabled(e)) {
        e->rx_dropped++;
        return size;                    /* receiver off: drop */
    }
    if (!enet_rx_free(e)) {
        return 0;                       /* ring full: queue, retry later */
    }
    if (size > ENET_MAX_FRAME) {
        e->rx_dropped++;
        return size;
    }
    /* pad runts to 60 bytes and append the FCS, as the MAC delivers it */
    len = MAX(size, 60);
    memset(buf, 0, len);
    memcpy(buf, data, size);
    crc = crc32(0, buf, len);
    stl_le_p(buf + len, crc);
    len += 4;

    d = e->rx_base + e->rx_idx * 16;
    st = ram_ld32(d + 4);
    addr = ram_ld32(d + 8);
    cap = ram_ld32(d + 12);
    len = MIN(len, cap & 0xffff);
    address_space_write(&address_space_memory, addr & 0x1fffffff,
                        MEMTXATTRS_UNSPECIFIED, buf, len);
    ram_st32(d, len | 0x01030000u);
    ram_st32(d + 4, (st & ~0x80000000u) | 0x00060000u);
    if (e->log) {
        qemu_log("enet: rx #%u len %u\n", e->rx_idx, len);
    }
    e->rx_idx = (cap & 0x80000000u) ? 0 : (e->rx_idx + 1) % ENET_MAX_DESC;
    e->rx_frames++;
    enet_raise(e, ENET_INT_RX);
    return size;
}

static void enet_link_status_changed(NetClientState *nc)
{
    X360Enet *e = qemu_get_nic_opaque(nc);
    enet_update_phy(e);
}

/*
 * Polling, 1 ms: transmit descriptors the driver handed over without a
 * TX_CONFIG write, and deliver queued frames once the driver has given
 * receive descriptors back (it does that in memory only).
 */
static void enet_poll(void *opaque)
{
    X360Enet *e = opaque;

    enet_tx(e);
    if (enet_rx_free(e)) {
        qemu_flush_queued_packets(qemu_get_queue(e->nic));
    }
    timer_mod(e->poll, qemu_clock_get_ms(QEMU_CLOCK_VIRTUAL) + 1);
}

/* ------------------------------------------------------------------ */
/* registers                                                           */

static uint64_t enet_read(void *opaque, hwaddr addr, unsigned size)
{
    X360Enet *e = opaque;

    if (size == 4) {
        switch (addr) {
        case 0x0c:
            return e->tx_base[0] + e->tx_idx[0] * 16;
        case 0x1c:
            return e->rx_base + e->rx_idx * 16;
        case 0x20: {
            /*
             * Read-to-clear: the kernel's ISR masks (0x24 <- 0), reads
             * this once, services the rings and unmasks; it never writes
             * 0x20, so bits that stayed set would re-raise forever.
             */
            uint32_t v = e->isr;
            if (e->log) {
                qemu_log("enet: R 20 -> %08x (mask %08x)\n", v,
                         enet_r32(e, 0x24));
            }
            e->isr = 0;
            return v;
        }
        case 0x44: {
            uint32_t c = enet_r32(e, 0x44);
            if (c & 0x10) {             /* pending MDIO read */
                c = (uint32_t)e->mdio[(c >> 11) & 31] << 16;
                enet_w32(e, 0x44, c);
            }
            return c;
        }
        }
    }
    return ldn_le_p(e->reg + addr, size);
}

static void enet_write(void *opaque, hwaddr addr, uint64_t val, unsigned size)
{
    X360Enet *e = opaque;

    if (e->log) {
        qemu_log("enet: W %02x <- %08" PRIx64 "\n", (unsigned)addr, val);
    }
    if (size != 4) {
        stn_le_p(e->reg + addr, size, val);
        return;
    }
    switch (addr) {
    case 0x00:                          /* TX_CONFIG */
        enet_w32(e, 0x00, val);
        e->tx_sel1 = val & 0x10000;
        if (val & 1) {
            enet_tx(e);
        }
        return;
    case 0x04:                          /* TX_BASE (ring by TX_CONFIG.16) */
        e->tx_base[e->tx_sel1] = val & 0x1fffffff;
        e->tx_idx[e->tx_sel1] = 0;
        enet_w32(e, 0x04, val);
        return;
    case 0x10:                          /* RX_CONFIG */
        enet_w32(e, 0x10, val);
        if (enet_rx_free(e)) {
            qemu_flush_queued_packets(qemu_get_queue(e->nic));
        }
        return;
    case 0x14:                          /* RX_BASE */
        e->rx_base = val & 0x1fffffff;
        e->rx_idx = 0;
        enet_w32(e, 0x14, val);
        return;
    case 0x20:                          /* INT_STATUS: write 1 to clear */
        e->isr &= ~(uint32_t)val;
        return;
    case 0x24:                          /* INT_MASK */
        enet_w32(e, 0x24, val);
        enet_update_irq(e);
        return;
    case 0x28:                          /* CONFIG_0 */
        if (val & 0x8000) {             /* soft reset */
            e->tx_idx[0] = e->tx_idx[1] = e->rx_idx = 0;
            e->isr = 0;
        }
        enet_w32(e, 0x28, val);
        return;
    case 0x44: {                        /* PHY_CONTROL (MDIO) */
        unsigned reg = (val >> 11) & 31;
        uint16_t v = val >> 16;
        enet_w32(e, 0x44, val);
        if (val & 0x20) {               /* MDIO write */
            if (reg == 0 && (v & 0x8000)) {
                enet_reset_phy(e);
                enet_update_phy(e);
            } else if (reg != 1 && reg != 2 && reg != 3 && reg != 17) {
                e->mdio[reg] = v;
            }
            enet_w32(e, 0x44, val & ~0x10u);
        }
        return;
    }
    }
    enet_w32(e, addr, val);
}

static const MemoryRegionOps enet_ops = {
    .read = enet_read,
    .write = enet_write,
    .endianness = DEVICE_LITTLE_ENDIAN,
    .valid = { .min_access_size = 1, .max_access_size = 4 },
    .impl = { .min_access_size = 1, .max_access_size = 4 },
};

static NetClientInfo enet_info = {
    .type = NET_CLIENT_DRIVER_NIC,
    .size = sizeof(NICState),
    .can_receive = enet_can_receive,
    .receive = enet_receive,
    .link_status_changed = enet_link_status_changed,
};

/* snapshots: registers and ring indices (host connections are not kept) */
static const VMStateDescription vmstate_x360_enet = {
    .name = "xbox360-enet",
    .version_id = 1,
    .minimum_version_id = 1,
    .fields = (const VMStateField[]) {
        VMSTATE_UINT8_ARRAY(reg, X360Enet, 0x80),
        VMSTATE_UINT16_ARRAY(mdio, X360Enet, 32),
        VMSTATE_UINT32_ARRAY(tx_base, X360Enet, 2),
        VMSTATE_UINT32_ARRAY(tx_idx, X360Enet, 2),
        VMSTATE_UINT32(rx_base, X360Enet),
        VMSTATE_UINT32(rx_idx, X360Enet),
        VMSTATE_BOOL(tx_sel1, X360Enet),
        VMSTATE_UINT32(isr, X360Enet),
        VMSTATE_TIMER_PTR(poll, X360Enet),
        VMSTATE_END_OF_LIST()
    },
};

X360Enet *x360_enet_new(MemoryRegion **mr, void (*irq)(void *), void *opaque)
{
    X360Enet *e = g_new0(X360Enet, 1);
    NICInfo *nd = qemu_find_nic_info("xbox360-enet", true, NULL);

    e->irq = irq;
    e->irq_opaque = opaque;
    e->log = getenv("X360_ENETLOG") != NULL;
    e->dryrun = getenv("X360_NET_DRYRUN") && *getenv("X360_NET_DRYRUN") &&
                strcmp(getenv("X360_NET_DRYRUN"), "0");
    memory_region_init_io(&e->mr, NULL, &enet_ops, e, "xbox360.ethernet",
                          0x80);
    if (nd) {
        nd->instantiated = true;
        e->conf.macaddr = nd->macaddr;
        e->conf.peers.ncs[0] = nd->netdev;
    }
    qemu_macaddr_default_if_unset(&e->conf.macaddr);
    e->nic = qemu_new_nic(&enet_info, &e->conf, "xbox360-enet", "enet0",
                          &e->guard, e);
    enet_reset_phy(e);
    enet_update_phy(e);
    e->poll = timer_new_ms(QEMU_CLOCK_VIRTUAL, enet_poll, e);
    timer_mod(e->poll, qemu_clock_get_ms(QEMU_CLOCK_VIRTUAL) + 1);
    vmstate_register(NULL, 0, &vmstate_x360_enet, e);
    *mr = &e->mr;
    return e;
}

void x360_enet_stats(X360Enet *e, uint64_t *tx, uint64_t *rx)
{
    *tx = e->tx_frames;
    *rx = e->rx_frames;
}

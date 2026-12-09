/*
 * Xbox 360 southbridge SATA controllers: DVD drive (ATAPI) and hard disk.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */
#ifndef HW_PPC_XBOX360_SATA_H
#define HW_PPC_XBOX360_SATA_H

#include "system/memory.h"
#include "system/block-backend.h"

typedef struct X360Sata X360Sata;

/*
 * A controller with one device: atapi = DVD drive (blk: a disc image, may
 * be NULL for an empty tray), else a hard disk (blk: the disk image, NULL
 * = no disk).  Its registers (BAR0 + 0x20 BAR1 DMA block) are *mr, 0x40
 * bytes.  irq(opaque) raises the controller's interrupt.
 */
X360Sata *x360_sata_new(const char *name, bool atapi, BlockBackend *blk,
                        void (*irq)(void *), void *opaque, MemoryRegion **mr);

/* the console's DVD key (key vault +0x100) for the drive authentication */
void x360_sata_set_dvd_key(X360Sata *d, const uint8_t key[16]);

#endif

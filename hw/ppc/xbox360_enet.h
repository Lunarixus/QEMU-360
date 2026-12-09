/*
 * Xbox 360 Fast Ethernet controller.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */
#ifndef HW_PPC_XBOX360_ENET_H
#define HW_PPC_XBOX360_ENET_H

#include "system/memory.h"

typedef struct X360Enet X360Enet;

/*
 * Creates the controller and its NIC (model "xbox360-enet"); *mr is the
 * 0x80-byte register window, irq is called when an enabled interrupt
 * condition is raised.
 */
X360Enet *x360_enet_new(MemoryRegion **mr, void (*irq)(void *),
                        void *opaque);
void x360_enet_stats(X360Enet *e, uint64_t *tx, uint64_t *rx);

#endif

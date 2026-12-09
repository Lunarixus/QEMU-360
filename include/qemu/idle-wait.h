/*
 * Wait on / wake a 32-bit word with a short timeout (vCPU idle sleeps).
 * macOS: os_sync_wait_on_address (14.4+), else nanosleep polling.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */
#ifndef QEMU_IDLE_WAIT_H
#define QEMU_IDLE_WAIT_H

#ifdef HAVE_OS_SYNC_WAIT_ON_ADDRESS_H
#include <os/os_sync_wait_on_address.h>
#include <os/clock.h>

/* sleep up to timeout_ns while *addr == val */
static inline void qemu_idle_wait(uint32_t *addr, uint32_t val,
                                  uint64_t timeout_ns)
{
    if (__builtin_available(macOS 14.4, *)) {
        os_sync_wait_on_address_with_timeout(addr, val, 4,
                                             OS_SYNC_WAIT_ON_ADDRESS_NONE,
                                             OS_CLOCK_MACH_ABSOLUTE_TIME,
                                             timeout_ns);
        return;
    }
    struct timespec ts = { 0, (long)timeout_ns };
    nanosleep(&ts, NULL);
}

static inline void qemu_idle_wake(uint32_t *addr)
{
    if (__builtin_available(macOS 14.4, *)) {
        os_sync_wake_by_address_any(addr, 4, OS_SYNC_WAKE_BY_ADDRESS_NONE);
    }
}
#else
static inline void qemu_idle_wait(uint32_t *addr, uint32_t val,
                                  uint64_t timeout_ns)
{
    struct timespec ts = { 0, (long)timeout_ns };
    nanosleep(&ts, NULL);
}

static inline void qemu_idle_wake(uint32_t *addr)
{
}
#endif

#endif

/* SPDX-License-Identifier: GPL-2.0-or-later */
#ifndef XR_TIMER_H
#define XR_TIMER_H
#include <time.h>
static inline int64_t get_clock(void)
{
    return (int64_t)clock_gettime_nsec_np(CLOCK_MONOTONIC);
}
#endif

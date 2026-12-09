/*
 * Xbox 360 controller emulation: no host game controller support on this
 * platform (keyboard input via x360pad_set_extra still works).
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */
#include "qemu/osdep.h"
#include "x360pad.h"

void x360pad_host_init(void)
{
}

bool x360pad_host_poll(X360PadInput *in)
{
    memset(in, 0, sizeof(*in));
    return false;
}

const char *x360pad_host_name(void)
{
    return "";
}

void x360pad_host_rumble(uint8_t big, uint8_t small)
{
}

/*
 * Xbox 360 wired controller: host-side input source.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */
#ifndef HW_USB_X360PAD_H
#define HW_USB_X360PAD_H

/* Button bits as in the controller's input report (bytes 2-3, LE). */
enum {
    X360PAD_DUP     = 1 << 0,
    X360PAD_DDOWN   = 1 << 1,
    X360PAD_DLEFT   = 1 << 2,
    X360PAD_DRIGHT  = 1 << 3,
    X360PAD_START   = 1 << 4,
    X360PAD_BACK    = 1 << 5,
    X360PAD_LTHUMB  = 1 << 6,
    X360PAD_RTHUMB  = 1 << 7,
    X360PAD_LB      = 1 << 8,
    X360PAD_RB      = 1 << 9,
    X360PAD_GUIDE   = 1 << 10,
    X360PAD_A       = 1 << 12,
    X360PAD_B       = 1 << 13,
    X360PAD_X       = 1 << 14,
    X360PAD_Y       = 1 << 15,
};

typedef struct X360PadInput {
    uint16_t buttons;
    uint8_t lt, rt;
    int16_t lx, ly, rx, ry;     /* +y = up, as the controller reports */
} X360PadInput;

/*
 * Host game controller (macOS GameController framework; a stub elsewhere).
 * x360pad_host_poll returns false when no host controller is connected.
 */
void x360pad_host_init(void);
bool x360pad_host_poll(X360PadInput *in);
void x360pad_host_rumble(uint8_t big, uint8_t small);
const char *x360pad_host_name(void);

/* Extra input merged into the pad (e.g. keyboard), set by the machine. */
void x360pad_set_extra(const X360PadInput *in);

#endif

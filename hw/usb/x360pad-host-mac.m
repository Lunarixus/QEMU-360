/*
 * Xbox 360 controller emulation: host input from the macOS GameController
 * framework (any controller macOS supports: Xbox One/Series, DualShock,
 * DualSense, MFi...).  The handler block runs on a private dispatch queue
 * and stores a snapshot that the USB device reads under a lock.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */
#include "qemu/osdep.h"
#include "qemu/thread.h"
#import <GameController/GameController.h>
#include "x360pad.h"

static QemuMutex lock;
static X360PadInput snap;
static bool have_pad;
static char pad_name[64];
static dispatch_queue_t queue;
static GCController *current;

static int16_t axis(float v)
{
    v = v < -1 ? -1 : v > 1 ? 1 : v;
    return (int16_t)(v * 32767.0f);
}

static void read_pad(GCExtendedGamepad *g)
{
    X360PadInput in = { 0 };
    uint16_t b = 0;

    if (g.dpad.up.pressed)          b |= X360PAD_DUP;
    if (g.dpad.down.pressed)        b |= X360PAD_DDOWN;
    if (g.dpad.left.pressed)        b |= X360PAD_DLEFT;
    if (g.dpad.right.pressed)       b |= X360PAD_DRIGHT;
    if (g.buttonMenu.pressed)       b |= X360PAD_START;
    if (g.buttonOptions.pressed)    b |= X360PAD_BACK;
    if (g.leftThumbstickButton.pressed)  b |= X360PAD_LTHUMB;
    if (g.rightThumbstickButton.pressed) b |= X360PAD_RTHUMB;
    if (g.leftShoulder.pressed)     b |= X360PAD_LB;
    if (g.rightShoulder.pressed)    b |= X360PAD_RB;
    if (@available(macOS 11.0, *)) {
        if (g.buttonHome.pressed)   b |= X360PAD_GUIDE;
    }
    if (g.buttonA.pressed)          b |= X360PAD_A;
    if (g.buttonB.pressed)          b |= X360PAD_B;
    if (g.buttonX.pressed)          b |= X360PAD_X;
    if (g.buttonY.pressed)          b |= X360PAD_Y;
    in.buttons = b;
    in.lt = (uint8_t)(g.leftTrigger.value * 255.0f);
    in.rt = (uint8_t)(g.rightTrigger.value * 255.0f);
    in.lx = axis(g.leftThumbstick.xAxis.value);
    in.ly = axis(g.leftThumbstick.yAxis.value);
    in.rx = axis(g.rightThumbstick.xAxis.value);
    in.ry = axis(g.rightThumbstick.yAxis.value);

    qemu_mutex_lock(&lock);
    snap = in;
    qemu_mutex_unlock(&lock);
}

static void attach(GCController *c)
{
    if (!c.extendedGamepad) {
        return;
    }
    current = c;
    c.handlerQueue = queue;
    c.extendedGamepad.valueChangedHandler =
        ^(GCExtendedGamepad *g, GCControllerElement *e) {
            read_pad(g);
        };
    if (@available(macOS 11.0, *)) {
        /* Guide/Home would otherwise open the macOS Launchpad overlay */
        c.extendedGamepad.buttonHome.preferredSystemGestureState =
            GCSystemGestureStateDisabled;
    }
    qemu_mutex_lock(&lock);
    have_pad = true;
    snprintf(pad_name, sizeof(pad_name), "%s",
             c.vendorName ? c.vendorName.UTF8String : "game controller");
    memset(&snap, 0, sizeof(snap));
    qemu_mutex_unlock(&lock);
    read_pad(c.extendedGamepad);
}

static void pick_any(void)
{
    for (GCController *c in [GCController controllers]) {
        if (c.extendedGamepad) {
            attach(c);
            return;
        }
    }
    qemu_mutex_lock(&lock);
    have_pad = false;
    memset(&snap, 0, sizeof(snap));
    qemu_mutex_unlock(&lock);
}

void x360pad_host_init(void)
{
    static bool done;

    if (done) {
        return;
    }
    done = true;
    qemu_mutex_init(&lock);
    queue = dispatch_queue_create("qemu.x360pad", DISPATCH_QUEUE_SERIAL);
    if (@available(macOS 11.3, *)) {
        /* keep receiving input when the QEMU window isn't focused */
        GCController.shouldMonitorBackgroundEvents = YES;
    }
    NSNotificationCenter *nc = [NSNotificationCenter defaultCenter];
    NSOperationQueue *oq = [[NSOperationQueue alloc] init];
    [nc addObserverForName:GCControllerDidConnectNotification object:nil
                     queue:oq usingBlock:^(NSNotification *n) {
        dispatch_async(queue, ^{
            if (!current) {
                attach(n.object);
            }
        });
    }];
    [nc addObserverForName:GCControllerDidDisconnectNotification object:nil
                     queue:oq usingBlock:^(NSNotification *n) {
        dispatch_async(queue, ^{
            if (current == n.object) {
                current = nil;
                pick_any();
            }
        });
    }];
    dispatch_async(queue, ^{ pick_any(); });
    [GCController startWirelessControllerDiscoveryWithCompletionHandler:nil];
}

bool x360pad_host_poll(X360PadInput *in)
{
    bool ok;

    qemu_mutex_lock(&lock);
    ok = have_pad;
    *in = snap;
    qemu_mutex_unlock(&lock);
    return ok;
}

const char *x360pad_host_name(void)
{
    return pad_name;
}

void x360pad_host_rumble(uint8_t big, uint8_t small)
{
    /* Rumble needs CoreHaptics engines per motor; not wired up yet. */
}

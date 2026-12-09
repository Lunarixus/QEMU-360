/*
 * Xbox 360 wired controller (USB device "usb-x360pad").
 *
 * A full-speed vendor-class device (VID 045e, PID 028e) with the interface
 * layout of the wired controller: interface 0 = gamepad (interrupt IN
 * reports of 20 bytes, interrupt OUT for LEDs/rumble), interface 1 =
 * headset/expansion port, interface 2 = plug-in module, interface 3 =
 * security.  Input comes from the host game controller (x360pad_host_*)
 * merged with x360pad_set_extra() (keyboard).
 *
 * Input report: 00 14 | buttons (LE16) | LT RT | LX LY RX RY (LE16) | 6 x 0
 * Output: 00 08 00 big small 00 00 00 = rumble, 01 03 n = LED pattern.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */
#include "qemu/osdep.h"
#include "qemu/log.h"
#include "qemu/error-report.h"
#include "qemu/module.h"
#include "qemu/timer.h"
#include "hw/usb/usb.h"
#include "migration/vmstate.h"
#include "desc.h"
#include "qom/object.h"
#include "x360pad.h"

#define TYPE_USB_X360PAD "usb-x360pad"
OBJECT_DECLARE_SIMPLE_TYPE(USBX360PadState, USB_X360PAD)

struct USBX360PadState {
    USBDevice dev;
    USBEndpoint *intr;
    uint8_t last[20];
    bool have_last;
    uint8_t msg[4][8];          /* queued status messages (LED etc.) */
    uint8_t msg_len[4];
    unsigned nmsg;
    uint8_t led;
    bool logged_host;
    uint16_t prev_buttons;
    int64_t held_until[16];     /* minimum press time per button (ms) */
};

static X360PadInput extra_input;

void x360pad_set_extra(const X360PadInput *in)
{
    extra_input = *in;
}

enum {
    STR_MANUFACTURER = 1,
    STR_PRODUCT,
    STR_SERIALNUMBER,
    STR_SECURITY,
};

static const USBDescStrings desc_strings = {
    [STR_MANUFACTURER] = "Microsoft",
    [STR_PRODUCT]      = "Controller",
    [STR_SERIALNUMBER] = "0E2B6F1",
    [STR_SECURITY]     = "Xbox Security Method 3, Version 1.00, "
                         "\xa9 2005 Microsoft Corporation. All rights reserved.",
};

/* Class-specific (type 0x21 / 0x41) descriptors of each interface. */
static const uint8_t if0_extra[] = {
    0x11, 0x21, 0x00, 0x01, 0x01, 0x25, 0x81, 0x14, 0x00, 0x00, 0x00, 0x00,
    0x13, 0x01, 0x08, 0x00, 0x00,
};
static const uint8_t if1_extra[] = {
    0x1b, 0x21, 0x00, 0x01, 0x01, 0x01, 0x82, 0x40, 0x01, 0x02, 0x20, 0x16,
    0x83, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x16, 0x03, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00,
};
static const uint8_t if2_extra[] = {
    0x09, 0x21, 0x00, 0x01, 0x01, 0x22, 0x84, 0x07, 0x00,
};
static const uint8_t if3_extra[] = {
    0x06, 0x41, 0x00, 0x01, 0x01, 0x03,
};

static const USBDescIface desc_ifaces[] = {
    {
        .bInterfaceNumber = 0,
        .bNumEndpoints = 2,
        .bInterfaceClass = 0xff,
        .bInterfaceSubClass = 0x5d,
        .bInterfaceProtocol = 0x01,
        .ndesc = 1,
        .descs = (USBDescOther[]) {
            {
                .length = sizeof(if0_extra),
                .data = if0_extra,
            },
        },
        .eps = (USBDescEndpoint[]) {
            {
                .bEndpointAddress = USB_DIR_IN | 1,
                .bmAttributes = USB_ENDPOINT_XFER_INT,
                .wMaxPacketSize = 32,
                .bInterval = 4,
            },
            {
                .bEndpointAddress = USB_DIR_OUT | 1,
                .bmAttributes = USB_ENDPOINT_XFER_INT,
                .wMaxPacketSize = 32,
                .bInterval = 8,
            },
        },
    },
    {
        .bInterfaceNumber = 1,
        .bNumEndpoints = 4,
        .bInterfaceClass = 0xff,
        .bInterfaceSubClass = 0x5d,
        .bInterfaceProtocol = 0x03,
        .ndesc = 1,
        .descs = (USBDescOther[]) {
            {
                .length = sizeof(if1_extra),
                .data = if1_extra,
            },
        },
        .eps = (USBDescEndpoint[]) {
            {
                .bEndpointAddress = USB_DIR_IN | 2,
                .bmAttributes = USB_ENDPOINT_XFER_INT,
                .wMaxPacketSize = 32,
                .bInterval = 2,
            },
            {
                .bEndpointAddress = USB_DIR_OUT | 2,
                .bmAttributes = USB_ENDPOINT_XFER_INT,
                .wMaxPacketSize = 32,
                .bInterval = 4,
            },
            {
                .bEndpointAddress = USB_DIR_IN | 3,
                .bmAttributes = USB_ENDPOINT_XFER_INT,
                .wMaxPacketSize = 32,
                .bInterval = 64,
            },
            {
                .bEndpointAddress = USB_DIR_OUT | 3,
                .bmAttributes = USB_ENDPOINT_XFER_INT,
                .wMaxPacketSize = 32,
                .bInterval = 16,
            },
        },
    },
    {
        .bInterfaceNumber = 2,
        .bNumEndpoints = 1,
        .bInterfaceClass = 0xff,
        .bInterfaceSubClass = 0x5d,
        .bInterfaceProtocol = 0x02,
        .ndesc = 1,
        .descs = (USBDescOther[]) {
            {
                .length = sizeof(if2_extra),
                .data = if2_extra,
            },
        },
        .eps = (USBDescEndpoint[]) {
            {
                .bEndpointAddress = USB_DIR_IN | 4,
                .bmAttributes = USB_ENDPOINT_XFER_INT,
                .wMaxPacketSize = 32,
                .bInterval = 16,
            },
        },
    },
    {
        .bInterfaceNumber = 3,
        .bNumEndpoints = 0,
        .bInterfaceClass = 0xff,
        .bInterfaceSubClass = 0xfd,
        .bInterfaceProtocol = 0x13,
        .iInterface = STR_SECURITY,
        .ndesc = 1,
        .descs = (USBDescOther[]) {
            {
                .length = sizeof(if3_extra),
                .data = if3_extra,
            },
        },
    },
};

static const USBDescDevice desc_device = {
    .bcdUSB             = 0x0200,
    .bDeviceClass       = 0xff,
    .bDeviceSubClass    = 0xff,
    .bDeviceProtocol    = 0xff,
    .bMaxPacketSize0    = 8,
    .bNumConfigurations = 1,
    .confs = (USBDescConfig[]) {
        {
            .bNumInterfaces      = 4,
            .bConfigurationValue = 1,
            .bmAttributes        = USB_CFG_ATT_ONE | USB_CFG_ATT_WAKEUP,
            .bMaxPower           = 250,
            .nif = ARRAY_SIZE(desc_ifaces),
            .ifs = desc_ifaces,
        },
    },
};

static const USBDesc desc_x360pad = {
    .id = {
        .idVendor          = 0x045e,
        .idProduct         = 0x028e,
        .bcdDevice         = 0x0114,
        .iManufacturer     = STR_MANUFACTURER,
        .iProduct          = STR_PRODUCT,
        .iSerialNumber     = STR_SERIALNUMBER,
    },
    .full  = &desc_device,
    .str   = desc_strings,
};

static bool pad_log(void)
{
    static int on = -1;
    if (on < 0) {
        on = getenv("X360_PADLOG") != NULL;
    }
    return on;
}

static void pad_queue_msg(USBX360PadState *s, const uint8_t *m, unsigned len)
{
    if (s->nmsg < ARRAY_SIZE(s->msg)) {
        memcpy(s->msg[s->nmsg], m, len);
        s->msg_len[s->nmsg++] = len;
    }
}

static void pad_build_report(USBX360PadState *s, uint8_t *r)
{
    X360PadInput in = { 0 };
    bool host = x360pad_host_poll(&in);

    if (host != s->logged_host) {
        s->logged_host = host;
        info_report("x360pad: host controller %s%s",
                    host ? "connected: " : "disconnected",
                    host ? x360pad_host_name() : "");
    }
    in.buttons |= extra_input.buttons;
    in.lt = MAX(in.lt, extra_input.lt);
    in.rt = MAX(in.rt, extra_input.rt);
    if (extra_input.lx || extra_input.ly) {
        in.lx = extra_input.lx;
        in.ly = extra_input.ly;
    }
    if (extra_input.rx || extra_input.ry) {
        in.rx = extra_input.rx;
        in.ry = extra_input.ry;
    }
    /*
     * The guest may sample the pad only once per rendered frame, which can
     * take longer than a quick tap: report every press for at least
     * X360_PAD_HOLD_MS (default 300 ms).
     */
    {
        static int64_t hold_ms = -1;
        int64_t now = qemu_clock_get_ms(QEMU_CLOCK_REALTIME);
        uint16_t pressed = in.buttons & ~s->prev_buttons;

        if (hold_ms < 0) {
            const char *e = getenv("X360_PAD_HOLD_MS");
            hold_ms = e ? atoi(e) : 300;
        }
        s->prev_buttons = in.buttons;
        for (int b = 0; b < 16; b++) {
            if (pressed & (1u << b)) {
                s->held_until[b] = now + hold_ms;
            }
            if (s->held_until[b] > now) {
                in.buttons |= 1u << b;
            }
        }
    }
    memset(r, 0, 20);
    r[0] = 0x00;
    r[1] = 0x14;
    stw_le_p(r + 2, in.buttons);
    r[4] = in.lt;
    r[5] = in.rt;
    stw_le_p(r + 6, in.lx);
    stw_le_p(r + 8, in.ly);
    stw_le_p(r + 10, in.rx);
    stw_le_p(r + 12, in.ry);
}

static void usb_x360pad_handle_reset(USBDevice *dev)
{
    USBX360PadState *s = USB_X360PAD(dev);

    s->have_last = false;
    s->nmsg = 0;
}

static void usb_x360pad_handle_control(USBDevice *dev, USBPacket *p,
                                       int request, int value, int index,
                                       int length, uint8_t *data)
{
    int ret;

    ret = usb_desc_handle_control(dev, p, request, value, index, length, data);
    if (ret >= 0) {
        if (pad_log()) {
            qemu_log("x360pad: std req %04x val %04x idx %04x len %d\n",
                     request, value, index, length);
        }
        return;
    }
    if (pad_log() || (request >> 8 & 0x60)) {
        qemu_log("x360pad: req %04x val %04x idx %04x len %d", request,
                 value, index, length);
        if (!(request >> 8 & USB_DIR_IN)) {
            for (int i = 0; i < length && i < 48; i++) {
                qemu_log(" %02x", data[i]);
            }
        }
        qemu_log("\n");
    }

    switch (request) {
    case VendorInterfaceRequest | 0x81:
        /*
         * Security interface: device identification.  The console's kernel
         * checks a fixed 5-byte header and an XOR checksum over the next
         * 23 bytes, then reads an identity record: 15 bytes (the last is
         * the device type, 2 = gamepad), the raw idVendor/idProduct bytes,
         * and a few type bytes.  Layout from the kernel's own parser.
         */
        if (length >= 29) {
            static const uint8_t hdr[5] = { 0x49, 0x4b, 0x00, 0x00, 0x17 };
            static const uint8_t id[23] = {
                'Q', 'E', 'M', 'U', '0', '0', '0', '1', '3', '6', '0', 0x00,
                0x00, 0x00, 0x02,           /* [14] device type 2: gamepad */
                0x5e, 0x04, 0x8e, 0x02,     /* idVendor, idProduct (raw) */
                0x01,                       /* subtype */
                0x14, 0x01,                 /* bcdDevice (raw) */
                0x10,
            };
            uint8_t x = 0;

            memcpy(data, hdr, 5);
            memcpy(data + 5, id, 23);
            for (int i = 0; i < 23; i++) {
                x ^= id[i];
            }
            data[28] = x;
            p->actual_length = 29;
            return;
        }
        break;
    case VendorInterfaceRequest | 0x86:
        /* security: challenge processing state, 2 = response ready */
        data[0] = 0x02;
        data[1] = 0x00;
        p->actual_length = MIN(length, 2);
        return;
    case VendorInterfaceRequest | 0x83:
        /*
         * security: challenge response, framed as the kernel expects
         * (header "IL", size byte, payload, XOR checksum).  The payload
         * can't be computed without the controller's secret keys; the
         * kernel's check of it is bypassed (rsa-bypass, x360_patch_xsm3).
         */
        if (length == 46 || length == 22) {
            unsigned n = length - 6;
            uint8_t x = 0;

            memset(data, 0, length);
            data[0] = 0x49;
            data[1] = 0x4c;
            data[4] = n;
            for (unsigned i = 0; i < n; i++) {
                data[5 + i] = (uint8_t)(0x5a + i * 7);
                x ^= data[5 + i];
            }
            data[5 + n] = x;
            p->actual_length = length;
            return;
        }
        break;
    case VendorInterfaceRequest | 0x01:
        /* GET_CAPABILITIES (value 0x0100: input caps, 0x0000: rumble) */
        memset(data, 0, length);
        if (value == 0x0100 && length >= 20) {
            static const uint8_t caps[20] = {
                0x00, 0x14, 0xff, 0xf7, 0xff, 0xff, 0xc0, 0xff, 0xc0, 0xff,
                0xc0, 0xff, 0xc0, 0xff,
            };
            memcpy(data, caps, 20);
            p->actual_length = 20;
        } else {
            static const uint8_t rumble[8] = { 0x00, 0x08, 0x00, 0xff, 0xff };
            memcpy(data, rumble, MIN(length, 8));
            p->actual_length = MIN(length, 8);
        }
        return;
    case InterfaceRequest | USB_REQ_GET_STATUS:
    case DeviceRequest | USB_REQ_GET_STATUS:
        data[0] = 0;
        data[1] = 0;
        p->actual_length = MIN(length, 2);
        return;
    }
    if (request & (USB_DIR_IN << 8)) {
        /* unknown vendor read: answer zeros rather than stall */
        memset(data, 0, length);
        p->actual_length = length;
        return;
    }
    if ((request >> 8 & 0x60) == USB_TYPE_VENDOR) {
        return;                         /* accept vendor writes */
    }
    p->status = USB_RET_STALL;
}

static void usb_x360pad_handle_data(USBDevice *dev, USBPacket *p)
{
    USBX360PadState *s = USB_X360PAD(dev);
    uint8_t buf[32];

    if (p->pid == USB_TOKEN_IN && p->ep->nr == 1) {
        if (s->nmsg) {
            unsigned n = MIN(s->msg_len[0], p->iov.size);
            usb_packet_copy(p, s->msg[0], n);
            s->nmsg--;
            memmove(s->msg[0], s->msg[1], sizeof(s->msg[0]) * s->nmsg);
            memmove(s->msg_len, s->msg_len + 1, s->nmsg);
            return;
        }
        pad_build_report(s, buf);
        if (s->have_last && !memcmp(buf, s->last, 20)) {
            p->status = USB_RET_NAK;
            return;
        }
        memcpy(s->last, buf, 20);
        s->have_last = true;
        if (pad_log()) {
            qemu_log("x360pad: in %04x lt %d rt %d\n", lduw_le_p(buf + 2),
                     buf[4], buf[5]);
        }
        usb_packet_copy(p, buf, MIN(20, p->iov.size));
        return;
    }
    if (p->pid == USB_TOKEN_OUT && p->ep->nr == 1) {
        size_t n = MIN(p->iov.size, sizeof(buf));
        usb_packet_copy(p, buf, n);
        if (pad_log()) {
            qemu_log("x360pad: out");
            for (size_t i = 0; i < n; i++) {
                qemu_log(" %02x", buf[i]);
            }
            qemu_log("\n");
        }
        if (n >= 5 && buf[0] == 0x00 && buf[1] == 0x08) {
            x360pad_host_rumble(buf[3], buf[4]);
        } else if (n >= 3 && buf[0] == 0x01) {
            uint8_t m[3] = { 0x01, 0x03, buf[2] };
            s->led = buf[2];
            pad_queue_msg(s, m, 3);     /* report the new LED state */
        }
        return;
    }
    if (pad_log()) {
        static int n;
        if (n++ < 20) {
            qemu_log("x360pad: data pid %x ep %d len %zu\n", p->pid,
                     p->ep->nr, p->iov.size);
        }
    }
    /* headset / module endpoints: nothing attached */
    p->status = p->pid == USB_TOKEN_IN ? USB_RET_NAK : USB_RET_SUCCESS;
}

static void usb_x360pad_realize(USBDevice *dev, Error **errp)
{
    USBX360PadState *s = USB_X360PAD(dev);

    usb_desc_create_serial(dev);
    usb_desc_init(dev);
    s->intr = usb_ep_get(dev, USB_TOKEN_IN, 1);
    x360pad_host_init();
}

static const VMStateDescription vmstate_x360pad = {
    .name = "usb-x360pad",
    .version_id = 1,
    .minimum_version_id = 1,
    .fields = (const VMStateField[]) {
        VMSTATE_USB_DEVICE(dev, USBX360PadState),
        VMSTATE_UINT8_ARRAY(last, USBX360PadState, 20),
        VMSTATE_BOOL(have_last, USBX360PadState),
        VMSTATE_UINT8_2DARRAY(msg, USBX360PadState, 4, 8),
        VMSTATE_UINT8_ARRAY(msg_len, USBX360PadState, 4),
        VMSTATE_UINT32(nmsg, USBX360PadState),
        VMSTATE_UINT8(led, USBX360PadState),
        VMSTATE_UINT16(prev_buttons, USBX360PadState),
        VMSTATE_END_OF_LIST()
    },
};

static void usb_x360pad_class_init(ObjectClass *klass, const void *data)
{
    DeviceClass *dc = DEVICE_CLASS(klass);
    USBDeviceClass *uc = USB_DEVICE_CLASS(klass);

    uc->product_desc   = "Xbox 360 Controller";
    uc->usb_desc       = &desc_x360pad;
    uc->realize        = usb_x360pad_realize;
    uc->handle_reset   = usb_x360pad_handle_reset;
    uc->handle_control = usb_x360pad_handle_control;
    uc->handle_data    = usb_x360pad_handle_data;
    dc->vmsd = &vmstate_x360pad;
    set_bit(DEVICE_CATEGORY_INPUT, dc->categories);
}

static const TypeInfo x360pad_info = {
    .name          = TYPE_USB_X360PAD,
    .parent        = TYPE_USB_DEVICE,
    .instance_size = sizeof(USBX360PadState),
    .class_init    = usb_x360pad_class_init,
};

static void usb_x360pad_register_types(void)
{
    type_register_static(&x360pad_info);
}

type_init(usb_x360pad_register_types)

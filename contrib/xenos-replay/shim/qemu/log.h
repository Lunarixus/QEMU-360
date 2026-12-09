/* SPDX-License-Identifier: GPL-2.0-or-later */
#ifndef XR_LOG_H
#define XR_LOG_H
#define LOG_GUEST_ERROR (1 << 11)
#define LOG_UNIMP (1 << 10)
extern int replay_verbose;
void qemu_log(const char *fmt, ...) G_GNUC_PRINTF(1, 2);
#define qemu_log_mask(mask, ...)   \
    do {                           \
        if (replay_verbose) {      \
            qemu_log(__VA_ARGS__); \
        }                          \
    } while (0)
#endif

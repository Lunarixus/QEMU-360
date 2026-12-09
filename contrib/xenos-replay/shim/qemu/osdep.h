/* SPDX-License-Identifier: GPL-2.0-or-later */
/* xenos-replay: minimal stand-ins for the QEMU headers the renderer uses */
#ifndef XR_OSDEP_H
#define XR_OSDEP_H
#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <inttypes.h>
#include <unistd.h>
#include <math.h>
#include <float.h>
#include <pthread.h>
#include <glib.h>
#define CONFIG_DARWIN 1
#ifndef ARRAY_SIZE
#define ARRAY_SIZE(x) (sizeof(x) / sizeof((x)[0]))
#endif
#define QEMU_UNINITIALIZED __attribute__((uninitialized))
#endif
#include "qemu/atomic.h"

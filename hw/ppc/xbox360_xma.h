/*
 * Xbox 360 XMA decoding through FFmpeg's xma2 decoder (xbox360_xma.c).
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */
#ifndef HW_PPC_XBOX360_XMA_H
#define HW_PPC_XBOX360_XMA_H

#include <stdbool.h>
#include <stdint.h>

#define X360_XMA_CONTEXTS   320
#define X360_XMA_PACKET     2048

/* true if XMA can be decoded (FFmpeg was found at build time) */
bool x360_xma_available(void);

/* forget a context's decoder state (context cleared or reconfigured) */
void x360_xma_reset(unsigned ctx);

/*
 * Decode one 2 KiB XMA packet of context ctx.  Appends the PCM it completes
 * to out as 16-bit big-endian samples, interleaved when stereo, and returns
 * the number of samples per channel written (0 when the packet only fed
 * frames still incomplete), or -1 on a decoder error.  out must have room
 * for max_frames samples per channel.
 */
int x360_xma_decode(unsigned ctx, const uint8_t *packet, bool stereo,
                    unsigned rate, uint8_t *out, unsigned max_frames);

/*
 * Frame boundaries of one XMA packet (bit offsets within the packet):
 * starts[]/ends[] of the frames that start in it and end in it, in order,
 * at most max entries; returns the count.  *first gets the packet's first
 * frame offset (where a frame continued from the previous packet ends) and
 * *split whether its last frame continues into the next packet.
 */
unsigned x360_xma_packet_frames(const uint8_t *packet, uint32_t *starts,
                                uint32_t *ends, unsigned max,
                                uint32_t *first, bool *split);

#endif

/*
 * Xbox 360 XMA decoding through FFmpeg's xma2 decoder.
 *
 * Every hardware XMA context gets its own decoder, fed the context's 2 KiB
 * packets in order, so frames that straddle packets decode as on hardware.
 * A context is one XMA stream of one or two channels; FFmpeg is told so
 * with a 34-byte XMA2WAVEFORMATEX extradata block (it derives the stream
 * layout from the channel count).
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */

#include "qemu/osdep.h"
#include "xbox360_xma.h"


/* big-endian bit reader over one packet */
static uint32_t xma_bits(const uint8_t *p, uint32_t pos, unsigned n)
{
    uint32_t v = 0;
    for (unsigned i = 0; i < n; i++, pos++) {
        v = v << 1 | ((p[pos >> 3] >> (7 - (pos & 7))) & 1);
    }
    return v;
}

unsigned x360_xma_packet_frames(const uint8_t *packet, uint32_t *starts,
                                uint32_t *ends, unsigned max,
                                uint32_t *first, bool *split)
{
    const uint32_t bits = X360_XMA_PACKET * 8;
    uint32_t pos = xma_bits(packet, 6, 15) + 32;    /* first frame offset */
    unsigned n = 0;

    *first = pos;
    *split = false;
    while (n < max && pos + 15 <= bits) {
        uint32_t len = xma_bits(packet, pos, 15);
        if (len < 16 || len == 0x7fff) {
            break;
        }
        if (pos + len > bits) {
            *split = true;                          /* ends in next packet */
            break;
        }
        starts[n] = pos;
        ends[n] = pos + len;
        n++;
        if (!xma_bits(packet, pos + len - 1, 1)) {
            break;                                  /* last frame of stream */
        }
        pos += len;
    }
    if (!*split && pos + 15 > bits && pos < bits &&
        (!n || xma_bits(packet, ends[n - 1] - 1, 1))) {
        *split = true;                              /* length field split */
    }
    return n;
}

#ifdef CONFIG_X360_XMA
#include <libavcodec/avcodec.h>
#include <libavutil/channel_layout.h>
#include <libavutil/frame.h>

typedef struct XmaDec {
    AVCodecContext *c;
    AVPacket *pkt;
    AVFrame *frame;
    bool stereo;
    unsigned rate;
} XmaDec;

static XmaDec xma_dec[X360_XMA_CONTEXTS];

bool x360_xma_available(void)
{
    return avcodec_find_decoder(AV_CODEC_ID_XMA2) != NULL;
}

void x360_xma_reset(unsigned ctx)
{
    XmaDec *d;

    if (ctx >= X360_XMA_CONTEXTS) {
        return;
    }
    d = &xma_dec[ctx];
    avcodec_free_context(&d->c);
    av_packet_free(&d->pkt);
    av_frame_free(&d->frame);
}

static bool xma_open(XmaDec *d, bool stereo, unsigned rate)
{
    const AVCodec *codec = avcodec_find_decoder(AV_CODEC_ID_XMA2);

    if (!codec) {
        return false;
    }
    d->c = avcodec_alloc_context3(codec);
    d->pkt = av_packet_alloc();
    d->frame = av_frame_alloc();
    if (!d->c || !d->pkt || !d->frame) {
        return false;
    }
    av_channel_layout_default(&d->c->ch_layout, stereo ? 2 : 1);
    d->c->sample_rate = rate;
    d->c->block_align = X360_XMA_PACKET;
    d->c->extradata = av_mallocz(34 + AV_INPUT_BUFFER_PADDING_SIZE);
    if (!d->c->extradata) {
        return false;
    }
    d->c->extradata_size = 34;              /* XMA2WAVEFORMATEX */
    d->c->extradata[0] = 1;                 /* NumStreams (little-endian u16) */
    if (avcodec_open2(d->c, codec, NULL) < 0) {
        return false;
    }
    d->stereo = stereo;
    d->rate = rate;
    return true;
}

static inline void put_s16be(uint8_t *p, float v)
{
    int s = (int)lrintf(v * 32767.0f);
    s = s < -32768 ? -32768 : s > 32767 ? 32767 : s;
    p[0] = (uint8_t)(s >> 8);
    p[1] = (uint8_t)s;
}

int x360_xma_decode(unsigned ctx, const uint8_t *packet, bool stereo,
                    unsigned rate, uint8_t *out, unsigned max_frames)
{
    XmaDec *d;
    unsigned ch = stereo ? 2 : 1, n = 0;

    if (ctx >= X360_XMA_CONTEXTS) {
        return -1;
    }
    d = &xma_dec[ctx];
    if (d->c && (d->stereo != stereo || d->rate != rate)) {
        x360_xma_reset(ctx);
    }
    if (!d->c && !xma_open(d, stereo, rate)) {
        x360_xma_reset(ctx);
        return -1;
    }
    if (av_new_packet(d->pkt, X360_XMA_PACKET) < 0) {
        return -1;
    }
    memcpy(d->pkt->data, packet, X360_XMA_PACKET);
    if (avcodec_send_packet(d->c, d->pkt) < 0) {
        av_packet_unref(d->pkt);
        return -1;
    }
    av_packet_unref(d->pkt);
    while (avcodec_receive_frame(d->c, d->frame) == 0) {
        AVFrame *f = d->frame;
        unsigned fch = f->ch_layout.nb_channels;
        unsigned cnt = MIN((unsigned)f->nb_samples, max_frames - n);
        for (unsigned i = 0; i < cnt; i++) {
            for (unsigned c = 0; c < ch; c++) {
                const float *src =
                    (const float *)f->extended_data[MIN(c, fch - 1)];
                float v = f->format == AV_SAMPLE_FMT_FLTP ? src[i] : 0.0f;
                put_s16be(out + ((n + i) * ch + c) * 2, v);
            }
        }
        n += cnt;
        av_frame_unref(f);
    }
    return n;
}

#else

bool x360_xma_available(void)
{
    return false;
}

void x360_xma_reset(unsigned ctx)
{
}

int x360_xma_decode(unsigned ctx, const uint8_t *packet, bool stereo,
                    unsigned rate, uint8_t *out, unsigned max_frames)
{
    return -1;
}

#endif

/* SPDX-License-Identifier: GPL-2.0-or-later */
#ifndef XR_THREAD_H
#define XR_THREAD_H
typedef struct QemuThread { pthread_t t; } QemuThread;
typedef struct QemuSemaphore {
    pthread_mutex_t m;
    pthread_cond_t c;
    int n;
} QemuSemaphore;
#define QEMU_THREAD_DETACHED 1
static inline void qemu_thread_create(QemuThread *th, const char *name,
                                      void *(*fn)(void *), void *arg, int mode)
{
    pthread_create(&th->t, NULL, fn, arg);
    pthread_detach(th->t);
}
static inline void qemu_sem_init(QemuSemaphore *s, int v)
{
    pthread_mutex_init(&s->m, NULL);
    pthread_cond_init(&s->c, NULL);
    s->n = v;
}
static inline void qemu_sem_post(QemuSemaphore *s)
{
    pthread_mutex_lock(&s->m);
    s->n++;
    pthread_cond_signal(&s->c);
    pthread_mutex_unlock(&s->m);
}
static inline void qemu_sem_wait(QemuSemaphore *s)
{
    pthread_mutex_lock(&s->m);
    while (s->n <= 0) {
        pthread_cond_wait(&s->c, &s->m);
    }
    s->n--;
    pthread_mutex_unlock(&s->m);
}
#endif

#define _POSIX_C_SOURCE 200809L    /* clock_gettime */
#include "util.h"
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#ifdef FCM_USE_MPI
#include <mpi.h>
#endif

void fcm_error(const char* fmt, ...) {
    // any fatal error on any rank takes the whole MPI job down (a plain exit would leave the other ranks
    // waiting in a collective forever)
    va_list ap;
    int r = 0;
#ifdef FCM_USE_MPI
    MPI_Comm_rank(MPI_COMM_WORLD, &r);
#endif
    fprintf(stderr, "error (rank %d): ", r);
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fprintf(stderr, "\n");
    fflush(stderr);
#ifdef FCM_USE_MPI
    MPI_Abort(MPI_COMM_WORLD, 1);
#endif
    exit(1);
}

void* xmalloc(size_t n) {
    void* p = malloc(n ? n : 1);
    if (!p) fcm_error("out of memory (%zu bytes)", n);
    return p;
}

void* xcalloc(size_t n, size_t size) {
    void* p = calloc(n ? n : 1, size ? size : 1);
    if (!p) fcm_error("out of memory (%zu x %zu bytes)", n, size);
    return p;
}

void* xrealloc(void* p, size_t n) {
    void* q = realloc(p, n ? n : 1);
    if (!q) fcm_error("out of memory (%zu bytes)", n);
    return q;
}

double fcm_wtime(void) {
#ifdef _OPENMP
    return omp_get_wtime();
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
#endif
}

/* Kernels shared by the serial (fcm.c) and MPI (fcm_mpi.c) solvers: Gaussian stencil weights, the Fourier-space
   Stokes operator, the parity of the fields, and the ordering of the cells in the spreading and averaging loops. */
#ifndef FCM_KERNELS_H
#define FCM_KERNELS_H
#include <complex.h>
#include <math.h>
#include <stdlib.h>
#include "util.h"

#define FCM_MAXW 64                  /* stencil arrays: 2P + 1 <= 64 points per direction */

/* parity of the fields under z -> -z: f_x, f_y even, f_z odd, rho even (u likewise) */
static const double SIGMA_Z[4] = {1.0, 1.0, -1.0, 1.0};

/* Gaussian weights of _weights() in pointsq.py */
static inline void weights(double x0, double h, double s, int P, int Ng, int* idx, double* w, double* dw) {
    long i0 = (long)floor(x0 / h);
    for (int m = 0; m < 2 * P + 1; m++) {
        long ii = i0 + m - P;
        double d = ii * h - x0;
        idx[m] = (int)pymodi(ii, Ng);
        w[m] = exp(-d * d / (2 * s * s));
        dw[m] = -d / (s * s) * w[m];
    }
}

/* Stokes operator in Fourier space for the wavevector (ax, ay, az) with |k|^2 = k2: velocity u of the force
   density (f0, f1, f2) and of the source density rh */
static inline void stokes_op(double ax, double ay, double az, double k2, double complex f0, double complex f1,
                             double complex f2, double complex rh, double complex u[3]) {
    double complex kf = (ax * f0 + ay * f1 + az * f2) / k2;
    u[0] = (f0 - ax * kf) / k2 + I * ax * rh / k2 * (4 * M_PI);
    u[1] = (f1 - ay * kf) / k2 + I * ay * rh / k2 * (4 * M_PI);
    u[2] = (f2 - az * kf) / k2 + I * az * rh / k2 * (4 * M_PI);
}

/* cell index with its grid-order key, sorted by (key, index) */
typedef struct {
    long key;
    int p;
} KeyIdx;

static inline int cmp_keyidx(const void* a, const void* b) {
    const KeyIdx* x = (const KeyIdx*)a;
    const KeyIdx* y = (const KeyIdx*)b;
    if (x->key != y->key) return x->key < y->key ? -1 : 1;
    return (x->p > y->p) - (x->p < y->p);
}

/* cells grouped by x-block (counting sort): block b holds cell[start[b] .. start[b + 1] - 1], in increasing cell
   index; blk[p] is the block of cell p, or -1 to leave the cell out; start has nb + 1 entries */
static inline void group_by_block(int n, const int* blk, int nb, int* start, int* cell) {
    for (int b = 0; b <= nb; b++) start[b] = 0;
    for (int p = 0; p < n; p++) if (blk[p] >= 0) start[blk[p] + 1]++;
    for (int b = 0; b < nb; b++) start[b + 1] += start[b];
    int* fill = (int*)xmalloc(sizeof(int) * (size_t)nb);
    for (int b = 0; b < nb; b++) fill[b] = start[b];
    for (int p = 0; p < n; p++) if (blk[p] >= 0) cell[fill[blk[p]]++] = p;
    free(fill);
}

#endif

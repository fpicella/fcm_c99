/* MPI + OpenMP slab solver (half domain, cosine/sine transform in z), the production version of FCMSlab.
   The grid is split along x over the MPI ranks (FFTW-MPI); every rank holds all cells (they are cheap) and
   spreads / interpolates only on its own x planes; the cell velocities are summed with MPI_Allreduce.
   With one rank it gives the same result as FCMSlab to round-off. */
#ifndef FCM_MPI_H
#define FCM_MPI_H
#include <complex.h>
#include <stddef.h>
#include <mpi.h>
#include <fftw3-mpi.h>

#include "fcm.h"

typedef struct {
    double Lv[3];                    /* doubled box (Lx, Ly, 2H) */
    double s, h;
    int Ns[3], P;
    double self_t, self_r, self_d;
    int noslip, k0fix, noslip_top;
    double t_spread, t_fft, t_wall, t_interp;
    int rank, nranks;
    /* private */
    MPI_Comm comm;
    int nzh, nzz, Nyc, Nyp;
    ptrdiff_t nxl, x0, nyl, y0;      /* local x planes (real layout), local ky columns (transposed layout) */
    size_t nreal;                    /* doubles per field */
    double* g[4];
    fftw_plan pz_even, pz_odd, pzc_even, pzc_odd, p2f, p2b;
    double* kv[3];
    double* fbar;
} FCMSlabMPI;

void fcm_slab_mpi_init(FCMSlabMPI* f, const double L[3], double sigma, double h, int P, int noslip, int planMeasure,
                       int fftgood, MPI_Comm comm);
void fcm_slab_mpi_free(FCMSlabMPI* f);
/* n real cells, every rank passes the same arrays and gets the same U, W */
void fcm_slab_mpi_raw(FCMSlabMPI* f, int n, const double* X, const double* F, const double* T, const double* S,
                      const double* q, double* U, double* W);

#endif

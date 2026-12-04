/* Parallel back end: MPI + OpenMP (FCMSlabMPI) when built with MPI, OpenMP only (FCMSlab) otherwise.
   The serial build needs no MPI headers or libraries: the few MPI calls of the driver become no-ops. */
#ifndef FCM_PAR_H
#define FCM_PAR_H
#include <stdlib.h>
#include "fcm.h"
#ifdef FCM_USE_MPI
#include "fcm_mpi.h"
typedef FCMSlabMPI SlabSolver;
static inline void slab_solver_init(SlabSolver* s, const double L[3], double sigma, double h, int P, int noslip,
                                    int planMeasure, int fftgood) {
    fcm_slab_mpi_init(s, L, sigma, h, P, noslip, planMeasure, fftgood, MPI_COMM_WORLD);
}
static inline void slab_solver_raw(SlabSolver* s, int n, const double* X, const double* F, const double* T,
                                   const double* S, const double* q, double* U, double* W) {
    fcm_slab_mpi_raw(s, n, X, F, T, S, q, U, W);
}
static inline void slab_solver_free(SlabSolver* s) { fcm_slab_mpi_free(s); }
#else
typedef int MPI_Comm;
#define MPI_COMM_WORLD 0
#define MPI_THREAD_FUNNELED 0
static inline int MPI_Init_thread(int* argc, char*** argv, int required, int* provided) {
    (void)argc; (void)argv; (void)required; *provided = 0; return 0;
}
static inline int MPI_Finalize(void) { return 0; }
static inline int MPI_Comm_rank(MPI_Comm comm, int* r) { (void)comm; *r = 0; return 0; }
static inline int MPI_Comm_size(MPI_Comm comm, int* n) { (void)comm; *n = 1; return 0; }
static inline void fftw_mpi_init(void) {}
typedef FCMSlab SlabSolver;
static inline void slab_solver_init(SlabSolver* s, const double L[3], double sigma, double h, int P, int noslip,
                                    int planMeasure, int fftgood) {
    fcm_slab_init(s, L, sigma, h, P, noslip, planMeasure, fftgood);
}
static inline void slab_solver_raw(SlabSolver* s, int n, const double* X, const double* F, const double* T,
                                   const double* S, const double* q, double* U, double* W) {
    fcm_slab_raw(s, n, X, F, T, S, q, U, W);
}
static inline void slab_solver_free(SlabSolver* s) { fcm_slab_free(s); }
#endif
#endif

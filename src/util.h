/* Helpers shared by the solvers and the driver: fatal errors, checked allocation, wall-clock time,
   numpy-compatible modulo, min/max that return the first argument on ties, OpenMP stubs for builds
   without OpenMP. */
#ifndef FCM_UTIL_H
#define FCM_UTIL_H
#include <math.h>
#include <stddef.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#ifndef M_PI                       /* not defined by <math.h> in strict C99 */
#define M_PI 3.14159265358979323846
#endif

#if defined(__GNUC__)
#define FCM_ERROR_ATTR __attribute__((noreturn, format(printf, 1, 2)))
#else
#define FCM_ERROR_ATTR
#endif

/* prints "error (rank r): <message>" and stops the run (MPI_Abort on every rank in the MPI build) */
FCM_ERROR_ATTR void fcm_error(const char* fmt, ...);
/* malloc / calloc that stop with an error when out of memory (never return NULL, also for 0 bytes) */
void* xmalloc(size_t n);
void* xcalloc(size_t n, size_t size);
void* xrealloc(void* p, size_t n);
/* wall-clock time in seconds (omp_get_wtime, or a monotonic clock without OpenMP) */
double fcm_wtime(void);

#ifndef _OPENMP
static inline int omp_get_max_threads(void) { return 1; }
static inline void omp_set_num_threads(int n) { (void)n; }
#endif

/* numpy's np.mod for floats (result in [0, L], sign of the divisor) */
static inline double pymod(double x, double L) {
    double m = fmod(x, L);
    if (m != 0.0) { if ((L < 0) != (m < 0)) m += L; }
    else m = copysign(0.0, L);
    return m;
}
static inline long pymodi(long i, long n) { long r = i % n; return r < 0 ? r + n : r; }

static inline int imin(int a, int b) { return b < a ? b : a; }
static inline int imax(int a, int b) { return a < b ? b : a; }
static inline double dmin(double a, double b) { return b < a ? b : a; }
static inline double dmax(double a, double b) { return a < b ? b : a; }

#endif
